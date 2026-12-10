"""Discover separated eave rows on a detail-template response map."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks


@dataclass(frozen=True)
class RowPeak:
    index: int
    strength: float
    repeats: int


def propose_rows(score, template_width_cells, template_height_cells):
    """Rank vertically distinct rows with separated, horizontally repeated responses."""
    if score.size == 0:
        return []
    width = score.shape[1]
    strongest = min(6, width)
    strength = np.partition(score, width - strongest, axis=1)[:, -strongest:].mean(axis=1)
    peaks = find_peaks(np.r_[0., strength, 0.], prominence=.012)[0] - 1
    separation = max(1, round(.78 * template_height_cells))
    spacing = max(1, .82 * template_width_cells)
    rows = []
    for row in sorted(peaks, key=lambda row: strength[row], reverse=True):
        if score[row].max() < .46 or any(abs(row - other.index) < separation for other in rows):
            continue
        above = score[row] >= .40
        locations = find_peaks(np.r_[-np.inf, score[row], -np.inf])[0] - 1
        repeats = []
        for x in sorted(locations[above[locations]], key=lambda x: score[row, x], reverse=True):
            if all(abs(x - present) >= spacing for present in repeats):
                repeats.append(x)
        if len(repeats) >= 2:
            rows.append(RowPeak(int(row), float(strength[row]), len(repeats)))
    return rows


def choose_noncompeting_rows(rows):
    """Resolve template families that explain the same run and attachment height."""
    candidates = [row for row in rows if row["detections"]]

    def geometry(detections):
        boxes = np.asarray([detection["bbox"] for detection in detections])
        return boxes[:, 0].min(), boxes[:, 2].max(), np.median(boxes[:, 3]), np.median(boxes[:, 3] - boxes[:, 1])

    def resemblance(detections):
        scores = [item["ncc"] for item in detections if item["ncc"] != 0]
        return float(np.median(scores)) if scores else -1.

    selected = []
    for candidate in sorted(candidates, key=lambda row: resemblance(row["detections"]), reverse=True):
        left, right, bottom, height = geometry(candidate["detections"])
        score = resemblance(candidate["detections"])
        for other in selected:
            if candidate["group"] == other["group"]:
                continue
            lo, hi, base, size = geometry(other["detections"])
            shared = max(0., min(right, hi) - max(left, lo))
            if (shared >= .80 * (right - left) and abs(bottom - base) <= .50 * max(height, size)
                    and resemblance(other["detections"]) - score >= .08):
                break
        else:
            selected.append(candidate)
    return [row for row in candidates if row in selected]
