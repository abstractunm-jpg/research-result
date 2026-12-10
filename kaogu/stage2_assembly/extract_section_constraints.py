#!/usr/bin/env python3
"""Measure axis spacing and visible support flanks in calibrated section drawings."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "line_enhanced_sfm/v2_structured"))
from s2_auto_fenestration import calibrated_scan, read_image


def spans(values):
    padded = np.pad(np.asarray(values, dtype=np.int8), 1)
    changes = np.diff(padded)
    return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1) - 1)


def find_axis_markers(image, calibration):
    height = image.shape[0]
    start = round(calibration["v0"] + 0.4 * calibration["scale_v"])
    if start >= height - 4:
        return []
    body = cv2.GaussianBlur(image[max(0, start):height-4], (3, 3), 0.75)
    candidates = cv2.HoughCircles(
        body, cv2.HOUGH_GRADIENT, dp=1, minDist=max(12, 0.025 * height),
        param1=100, param2=17, minRadius=max(4, round(0.010 * height)),
        maxRadius=max(7, round(0.021 * height)),
    )
    if candidates is None:
        return []
    rings = candidates[0].copy()
    rings[:, 1] += max(0, start)
    tolerance = max(2, 0.007 * height)
    bands = [rings[np.abs(rings[:, 1] - row) <= tolerance] for row in rings[:, 1]]
    band = max(bands, key=lambda ring_set: (len(ring_set), np.median(ring_set[:, 1])))
    return sorted(band, key=lambda ring: ring[0]) if len(band) >= 2 else []


def support_flanks(image, axes_x, calibration):
    sx, sy = calibration["scale_h"], calibration["scale_v"]
    datum = round(calibration["v0"])
    ink = (image < 185).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((1, 3), np.uint8))
    for operation, length in ((cv2.MORPH_CLOSE, 0.11), (cv2.MORPH_OPEN, 1.40)):
        length_px = max(3, round(length * sy)) | 1
        ink = cv2.morphologyEx(ink, operation, np.ones((length_px, 1), np.uint8))

    lower = max(0, datum - round(1.95 * sy))
    upper = min(image.shape[0], datum - round(0.50 * sy))
    if lower >= upper:
        return [None] * len(axes_x)
    column_support = ink[lower:upper].mean(axis=0) >= 0.74

    results = []
    for x in axes_x:
        left = max(0, round(x - 0.53 * sx))
        right = min(image.shape[1], round(x + 0.53 * sx) + 1)
        flanks = []
        for group_left, group_right in spans(column_support[left:right]):
            flank_x = left + (group_left + group_right) // 2
            line = ink[:min(image.shape[0], datum+round(0.2*sy)), flank_x]
            for top, base in spans(line):
                if top < lower and base >= datum - 0.60 * sy:
                    flanks.append((flank_x, top, base))
        pairs = []
        for a, b in combinations(flanks, 2):
            ax, ay, _ = a
            bx, by, _ = b
            width = (bx-ax) / sx
            centering = abs((ax+bx)/2-x) / sx
            top_gap = abs(ay-by) / sy
            if (ax <= x - 0.075*sx and bx >= x + 0.075*sx
                    and 0.16 <= width <= 0.55 and centering <= 0.12 and top_gap <= 0.55):
                pairs.append((centering+top_gap, a, b))
        results.append(min(pairs)[1:] if pairs else None)
    return results


def compare_supports(axes):
    """Compare only observed supports. Section-side similarity is evidence, not a transfer decision."""
    present = [axis for axis in axes if axis["support"] is not None]
    pairs = []
    for a, b in combinations(present, 2):
        first, second = a["support"], b["support"]
        lo_a, hi_a = first["upper_edge_z_m"]
        lo_b, hi_b = second["upper_edge_z_m"]
        gap = max(lo_a-hi_b, lo_b-hi_a, 0.0)
        pairs.append({
            "axis_ids": [a["id"], b["id"]],
            "separation_in_section_m": round(abs(first["h_m"]-second["h_m"]), 3),
            "level_relation": "compatible" if gap <= 0.12 else "different",
            "vertical_interval_gap_m": round(gap, 3),
            "validates_transfer": False,
        })
    return pairs


def analyze_section(reference, scan, base, metric):
    markers = find_axis_markers(reference, base)
    ratio_x = metric["scale_h"] / base["scale_h"]
    ratio_y = metric["scale_v"] / base["scale_v"]
    scan_markers = [
        (metric["u0"]+(x-base["u0"])*ratio_x, metric["v0"]+(y-base["v0"])*ratio_y, r*ratio_x)
        for x, y, r in markers
    ]
    supported = support_flanks(scan, [a[0] for a in scan_markers], metric)
    canvas = cv2.cvtColor(scan, cv2.COLOR_GRAY2BGR)
    axes = []
    sx, sy = metric["scale_h"], metric["scale_v"]
    u0, v0 = metric["u0"], metric["v0"]
    sign = metric["sign_h"]
    for i, ((x, y, r), pair) in enumerate(zip(scan_markers, supported), 1):
        label = f"A{i}"
        h = sign * (x-u0) / sx
        color = (139, 120, 17)
        support = None
        if pair:
            a, b = pair
            low, high = sorted((v0-p[1])/sy for p in pair)
            center = sign*((a[0]+b[0])/2-u0)/sx
            support = {
                "h_m": round(center, 3),
                "width_m": round((b[0]-a[0])/sx, 3),
                "upper_edge_z_m": [round(low, 3), round(high, 3)],
                "flanks_px": [[int(value) for value in p] for p in pair],
            }
            color = (50, 128, 14)
            for col, top, base_y in pair:
                cv2.line(canvas, (col, top), (col, base_y), color, 2, cv2.LINE_AA)
            top_y = min(a[1], b[1])
            cv2.putText(canvas, f"{label} z={low:.2f}..{high:.2f} m",
                        (max(0, round(x)-72), top_y-14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (34, 84, 11), 2, cv2.LINE_AA)
        cv2.circle(canvas, (round(x), round(y)), round(r)+4, color, 2, cv2.LINE_AA)
        label_position = (max(0, round(x)-36), round(y)-round(r)-9)
        cv2.putText(canvas, f"{label}  {h:.2f} m", label_position,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
        axes.append({"id": label, "axis_h_m": round(h, 3),
                     "marker_px": [round(x, 1), round(y, 1)], "support": support})
    return axes, canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "cad_to_3d_paradigm/scene_config.json")
    parser.add_argument("--scan", nargs=2, metavar=("SECTION_KEY", "IMAGE"), action="append", required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "stage2_assembly/section_constraints")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    sources = Path(config["paths"]["drawings_dir"])
    args.out.mkdir(parents=True, exist_ok=True)
    reports = []
    for key, image in args.scan:
        spec = config["drawings"][key]
        reference = sources / spec["file"]
        source_gray, scan_gray = read_image(reference), read_image(image)
        metric, ncc = calibrated_scan(scan_gray, source_gray, spec)
        if metric is None:
            raise ValueError(f"{key}: could not register scan (NCC={ncc:.3f})")
        axes, preview = analyze_section(source_gray, scan_gray, spec, metric)
        reports.append({
            "section": key, "source": str(Path(image).resolve()),
            "scan_registration_ncc": round(float(ncc), 4),
            "section_horizontal_axis": spec["axis"], "section_plane_m": spec.get("section_plane_m"),
            "axes": axes, "support_pairs": compare_supports(axes),
        })
        if not cv2.imwrite(str(args.out / f"{key}_constraints.png"), preview):
            raise OSError(f"could not write preview for {key}")
        print(f"{key}: {len(axes)} grid markers, {sum(a['support'] is not None for a in axes)} paired supports")
    (args.out / "section_constraints.json").write_text(
        json.dumps({"sections": reports}, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
