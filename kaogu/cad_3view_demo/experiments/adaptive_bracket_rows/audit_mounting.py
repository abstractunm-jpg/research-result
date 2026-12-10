#!/usr/bin/env python3
"""Compare every changed-input category after mounting with the current Stage 2 code."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "stage2_assembly"), str(ROOT / "line_enhanced_sfm")]
import run_stage2_pipeline as assembly
from common_io import project_pts_colmap, read_colmap_cameras_bin, read_colmap_images_bin, read_colmap_points3d_bin

BRACKET_IDS = {f"SJ-{index}" for index in range(30, 36)}


def load_groups(matches, cad_cloud, planes, roof):
    scene = assembly.SceneAssembler()
    assembly.mount_stage1_components(scene, matches, ROOT / "stage1_components/models",
                                     roof, cad_cloud, col_planes=planes)
    return {item["id"]: (item, scene.verts[i], scene.faces[i][0])
            for i, item in enumerate(scene.instances) if item["cid"] in BRACKET_IDS}


def score_view(xyz, camera, photo):
    u, v, z = project_pts_colmap(assembly.cad_to_enu(xyz), photo["R"], photo["tvec"], camera)
    positive = z > .5
    return np.column_stack((u, v))[positive]


def run(sfm_dir, output, result_path):
    points_path = sfm_dir / "points3D.bin"
    enu_filtered, rgb = assembly.load_colmap_points3d_bin(points_path)
    cloud = assembly.enu_to_cad(enu_filtered)
    _, planes = assembly.build_verified_column_inventory(cloud, rgb)
    roof = assembly.build_roof_structure_lines(cloud)
    baseline_path = ROOT / "stage1_components/elevation_matches/final_generalized_report.json"
    trial_path = output / "trial_elevation_matches.json"
    old = load_groups(baseline_path, cloud, planes, roof)
    new = load_groups(trial_path, cloud, planes, roof)
    cases = json.loads((output / "row_replay.json").read_text())
    points, _ = read_colmap_points3d_bin(str(points_path))
    tree = cKDTree(assembly.enu_to_cad(points))
    photo_names = {}
    for version in ("v10_1", "v10"):
        stats = json.loads((ROOT / f"stage3_refinement/stage3_{version}_facade_report.json").read_text())
        photo_names.update({item["id"]: item["best_vis_view"] for item in stats["items"]
                            if item.get("best_vis_view")})
    cameras = read_colmap_cameras_bin(str(sfm_dir / "cameras.bin"))
    photos = read_colmap_images_bin(str(sfm_dir / "images.bin"))
    results = []
    unavailable_photos = []
    regressed = []
    for component in sorted(old.keys() & new.keys()):
        original, xyz_a, faces_a = old[component]
        trial, xyz_b, faces_b = new[component]
        points_a, points_b = (m["pts_cad_sample"] for m in (original, trial))
        metrics = []
        for samples in (points_a, points_b):
            distances = tree.query(samples, workers=1)[0]
            metrics.append({"p50_m": float(np.median(distances)), "p90_m": float(np.quantile(distances, .9))})
        worse = any(metrics[1][key] > value for key, value in metrics[0].items())
        if worse:
            regressed.append(component)
        named = photo_names.get(component)
        photo_gap = None
        if named in photos:
            photo = photos[named]
            camera = cameras[photo["camera_id"]]
            before, after = [score_view(mesh, camera, photo) for mesh in (xyz_a, xyz_b)]
            if len(before) and before.shape == after.shape:
                photo_gap = float(np.linalg.norm(before - after, axis=1).max())
        if photo_gap is None:
            unavailable_photos.append(component)
        results.append({
            "id": component, "source_elev": original["source_elev"],
            "same_geometry": bool(np.array_equal(xyz_a, xyz_b) and np.array_equal(faces_a, faces_b)),
            "same_sample_points": bool(np.array_equal(points_a, points_b)),
            "anchor_cad_m": [original["anchor_cad_m"], trial["anchor_cad_m"]],
            "raw_sfm_reference_and_trial": metrics,
            "reference_photo": named, "max_projected_vertex_change_px": photo_gap,
        })
    sections = json.loads((ROOT / "stage2_assembly/section_constraints/section_constraints.json").read_text())
    section_planes = {section["section"]: section["section_plane_m"] for section in sections["sections"]}
    cases["mounting_comparison"] = {
        "phase": "Current Stage 2 mounting with identical Stage 1 meshes and raw SfM input",
        "original_count": len(old), "trial_count": len(new),
        "missing_trial": sorted(old.keys() - new.keys()), "extra_trial": sorted(new.keys() - old.keys()),
        "components_with_changed_mesh": [r["id"] for r in results if not r["same_geometry"]],
        "components_with_higher_sfm_p50_or_p90": regressed,
        "projected_components": len(results) - len(unavailable_photos),
        "components_without_reference_photo_projection": unavailable_photos,
        "photo_check_scope": "Reprojected Stage 2 meshes into available v10/v10.1 reference cameras; Stage 3 photo refinement was not rerun.",
        "cases": results,
    }
    cases["section_plane_m"] = section_planes
    facade = ROOT / "stage3_refinement/stage3_facade_refined.obj"
    cases["canonical_facade_obj_sha256"] = hashlib.sha256(facade.read_bytes()).hexdigest()
    result_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Stage 2 mounting original {len(old)}, trial {len(new)}; SfM regressions {len(regressed)}; "
          f"photo projections {len(results) - len(unavailable_photos)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sfm-dir", type=Path, required=True)
    parser.add_argument("--trial-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    run(args.sfm_dir, args.trial_dir, args.report)
