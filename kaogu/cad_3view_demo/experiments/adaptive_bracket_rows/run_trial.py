#!/usr/bin/env python3
"""Replay the original matcher against image-driven eave rows in a new directory."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "cad_3view_demo"))
import run_generalized_hd_matching as original
from row_search import choose_noncompeting_rows, propose_rows


def elevation_calibration(name, gray):
    source = original.ELEVS[name]
    low = cv2.imread(source["file"], cv2.IMREAD_GRAYSCALE)
    sx, sy = gray.shape[1] / low.shape[1], gray.shape[0] / low.shape[0]
    return {"u0": source["u0"] * sx, "v0": source["v0"] * sy,
            "sh": source["sh"] * sx, "sv": source["sv"] * sy,
            "u_rng": tuple(int(value * sx) for value in source["u_rng"])}


def prepare(net, gray, calibration):
    return {"gray": gray, "ink": (255. - gray.astype(np.float32)) / 255.,
            "W": gray.shape[1], "H": gray.shape[0], "cfg": calibration,
            "feat": original.extract_vgg_feat(net, gray)}


def load_templates():
    templates = {}
    for cid, _, _, scale, _, band, _, _ in original.COMPONENTS:
        if cid in original.BRACKET_IDS:
            gray = cv2.imread(f"cad_3view_demo/templates/{cid}.png", cv2.IMREAD_GRAYSCALE)
            pixels_per_meter = 1000. / scale * original.PX_PER_SHEET_MM_150
            templates[cid] = {"gray": gray, "w_m": gray.shape[1] / pixels_per_meter,
                              "h_m": gray.shape[0] / pixels_per_meter, "zband": band}
    return templates


@torch.no_grad()
def all_height_scores(net, elevation, template, device):
    cfg = elevation["cfg"]
    w = max(8, round(template["w_m"] * cfg["sh"]))
    h = max(8, round(template["h_m"] * cfg["sv"]))
    src = template["gray"]
    if src.shape[1] / w > 6:
        src = cv2.erode(src, np.ones((3, 3), np.uint8))
    gray = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
    cut = elevation["feat"][:, :, :, cfg["u_rng"][0] // 4:cfg["u_rng"][1] // 4].to(device)
    probe = original.extract_vgg_feat(net, gray).to(device)
    if cut.shape[-2] < probe.shape[-2] or cut.shape[-1] < probe.shape[-1]:
        return np.empty((0, 0)), w, h
    energy = F.conv2d(cut.square().sum(1, keepdim=True), torch.ones_like(probe[:, :1]))
    numerator = F.conv2d(cut, probe)
    normalized = numerator / (torch.linalg.vector_norm(probe) * torch.sqrt(energy + 1.e-6) + 1.e-6)
    return normalized[0, 0].cpu().numpy(), w, h


def adaptive_rows(net, elevation, templates, groups, device):
    """Find eave rows for the supplied template families and calibrated elevation."""
    cfg = elevation["cfg"]
    rows = []
    for name, group in groups.items():
        scores, w, h = all_height_scores(net, elevation, templates[group["zhutou"]], device)
        for peak in propose_rows(scores, w / 4, h / 4):
            center_z = (cfg["v0"] - 4 * peak.index - .5 * h) / cfg["sv"]
            # The original sweep already expands the input interval by 0.5 m.
            pad = max(0., (.5 * h + 6.) / cfg["sv"] - .5)
            detections = original.match_bracket_row_with_topology(
                net, elevation, templates, group, (center_z - pad, center_z + pad),
            )
            rows.append({"group": name, **asdict(peak), "center_z_m": center_z, "detections": detections})
    kept = choose_noncompeting_rows(rows)
    for row in rows:
        row["retained"] = row in kept
    # Keep the original overlap suppression. Its cap is the number of candidates,
    # so a taller building can supply any number of independently supported rows.
    boxes = [item for row in kept for item in row["detections"]]
    return original.iou_nms(boxes, iou_thresh=.35, max_k=len(boxes)), rows


def legacy_detections(net, elevation, templates):
    boxes = []
    for group in original.BRACKET_GROUPS.values():
        band = templates[group["zhutou"]]["zband"]
        boxes.extend(original.match_bracket_row_with_topology(net, elevation, templates, group, band))
    return original.iou_nms(boxes, iou_thresh=.35, max_k=40)


def signature(item, shift=0):
    x0, y0, x1, y1 = item["bbox"]
    return item["cid"], x0, y0 + shift, x1, y1 + shift, item["flip"]


def replay(net, templates, device, output):
    production = json.loads((ROOT / "stage1_components/elevation_matches/final_generalized_report.json").read_text())
    results, replacement = {}, {}
    for facade, filename in original.HD_FILES.items():
        gray = cv2.imread(filename, cv2.IMREAD_GRAYSCALE)
        cfg = elevation_calibration(facade, gray)
        elevation = prepare(net, gray, cfg)
        old = legacy_detections(net, elevation, templates)
        new, rows = adaptive_rows(net, elevation, templates, original.BRACKET_GROUPS, device)
        stored = [item for item in production[facade] if item["cid"] in original.BRACKET_IDS]
        unchanged = [item for item in production[facade] if item["cid"] not in original.BRACKET_IDS]
        replacement[facade] = unchanged + new
        results[facade] = {"stored_baseline_reproduced": old == stored,
                           "baseline": old, "trial": new, "rows": rows}
        print(f"{facade}    original {len(old)}    trial {len(new)}    same {old == new}", flush=True)
    (output / "trial_elevation_matches.json").write_text(json.dumps(replacement, indent=2) + "\n")

    # Reuse actual pixels from the long east row. The reference coordinates for
    # this test come from the known copy offsets, not from the trial detections.
    east = cv2.imread(original.HD_FILES["east"], cv2.IMREAD_GRAYSCALE)
    reference = results["east"]["baseline"]
    cfg = elevation_calibration("east", east)
    top = min(item["bbox"][1] for item in reference) - 36
    # Preserve the full column-support strip that the classifier inspects.
    bottom = max(item["bbox"][3] for item in reference) + round(2.0 * cfg["sv"]) + 16
    shift = -7 * 48
    composite = np.full_like(east, 255)
    composite[top:bottom] = east[top:bottom]
    composite[top + shift:bottom + shift] = east[top:bottom]
    fixture = prepare(net, composite, cfg)
    legacy = legacy_detections(net, fixture, templates)
    trial, rows = adaptive_rows(net, fixture, templates, original.BRACKET_GROUPS, device)
    expected = {signature(item, offset) for item in reference for offset in (0, shift)}
    cv2.imwrite(str(output / "double_eave_fixture.png"), composite)
    return {"facades": results, "double_eave_fixture": {
        "kind": "synthetic double eave composed of two copies of the same surveyed linework",
        "vertical_copy_shift_px": shift, "expected_boxes": sorted(expected),
        "baseline": legacy, "trial": trial, "rows": rows,
        "missing_baseline": sorted(expected - {signature(item) for item in legacy}),
        "missing_trial": sorted(expected - {signature(item) for item in trial}),
        "extra_trial": sorted({signature(item) for item in trial} - expected),
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True)
    os.chdir(ROOT)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = original.models.vgg16(weights=original.models.VGG16_Weights.IMAGENET1K_V1)
    net = model.features[:16].eval()
    del model
    result = replay(net, load_templates(), device, output)
    (output / "row_replay.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
