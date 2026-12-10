"""Depth-tested semantic contours ported from the V3 audit rasterizer."""

from pathlib import Path

import cv2
import numpy as np

from prepare_views import ba

MODELS = Path(ba.DEFAULT_MODELS_DIR)
SAMPLES = 2
COLORS = ((0, 0, 0), (255, 170, 248), (255, 224, 58), (94, 255, 142), (73, 241, 255))
project_pts_pinhole = ba.project_pts_pinhole


def part_label(name):
    key = name.removesuffix('_perp')
    if key == 'ctx_column_stub':
        return 1
    if key in {'ctx_pingbanfang', 'ctx_efang'}:
        return 2
    if key in {'ctx_yanlin', 'ctx_dianban', 'ctx_fang_beam', 'ctx_corner_beam_45'}:
        return 4
    if key.startswith('ctx_'):
        raise ValueError(f'Undefined context part {name}')
    return 3


def template_face_labels(cid):
    face_indices, labels = [], []
    label = 3
    path = MODELS / cid / f'{cid}.obj'
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.startswith('g '):
                label = part_label(line.split()[1])
            elif line.startswith('f '):
                indices = [int(v.split('/')[0]) - 1 for v in line.split()[1:]]
                for i in range(1, len(indices) - 1):
                    face_indices.append((indices[0], indices[i], indices[i + 1]))
                    labels.append(label)
    _, inverse = np.unique(face_indices, return_inverse=True)
    return inverse.reshape(-1, 3), np.asarray(labels, dtype=np.uint8)


def view_samples(camera, box, size, samples):
    """Map subpixel centers in the distorted original photo to normalized camera rays."""
    x0, y0, x1, y1 = box
    width, height = size[0] * samples, size[1] * samples
    scale = np.array([width / (x1 - x0), height / (y1 - y0)])
    ux = x0 + (np.arange(width) + 0.5) / scale[0] - 0.5
    vy = y0 + (np.arange(height) + 0.5) / scale[1] - 0.5
    xd, yd = np.meshgrid((ux - camera['cx']) / camera['fx'], (vy - camera['cy']) / camera['fy'])
    rd2 = xd * xd + yd * yd
    k1 = camera['k1']
    inverse = np.ones_like(rd2)
    for _ in range(16):
        inverse = 1.0 / (1.0 + k1 * np.minimum(rd2 * inverse * inverse, 2.5))
    rad = 1.0 + k1 * np.minimum(rd2 * inverse * inverse, 2.5)
    if np.max(np.abs(inverse * rad - 1.0)) > 1e-9:
        raise RuntimeError('Could not invert SIMPLE_RADIAL within the audit crop')
    return xd * inverse, yd * inverse, scale


def projected_bounds(triangles, camera, box, scale):
    """Conservatively enclose the curved projection of each triangle in the sampled photo."""
    lower = triangles.min(axis=1)
    upper = triangles.max(axis=1)
    nearest = np.maximum(0.0, np.maximum(lower, -upper))
    farthest = np.maximum(np.abs(lower), np.abs(upper))
    k1 = camera['k1']
    rad_min = (1.0 + k1 * np.minimum((farthest * farthest).sum(axis=1), 2.5))[:, None]
    rad_max = (1.0 + k1 * np.minimum((nearest * nearest).sum(axis=1), 2.5))[:, None]
    factors = np.stack([lower * rad_min, lower * rad_max, upper * rad_min, upper * rad_max], axis=1)
    uv = factors * [camera['fx'], camera['fy']] + [camera['cx'], camera['cy']]
    xy = (uv - np.asarray(box[:2]) + 0.5) * scale - 0.5
    return np.floor(xy.min(axis=1)).astype(int), np.ceil(xy.max(axis=1)).astype(int) + 1


def visible_labels(mesh, face_labels, image, box, size, rays, samples):
    vertices = mesh['v']
    faces = mesh['f']
    camera = image['cam']
    ray_x, ray_y, scale = rays
    height, width = ray_x.shape
    pc = vertices @ image['R'].T + image['t']
    _, _, z = project_pts_pinhole(vertices, image)
    np.testing.assert_allclose(z, pc[:, 2])
    if np.any(z <= 0.3):
        raise ValueError(f"Mesh intersects the camera plane in {image['name']}")
    inv_depth = 1.0 / z
    triangles = (pc[:, :2] * inv_depth[:, None])[faces]
    lower, upper = projected_bounds(triangles, camera, box, scale)
    lower = np.maximum(lower, 0)
    upper = np.minimum(upper, [width, height])
    z_buffer = np.zeros((height, width), dtype=np.float64)
    labels = np.zeros((height, width), dtype=np.uint8)
    for i, (x0, y0) in enumerate(lower):
        x1, y1 = upper[i]
        if x1 <= x0 or y1 <= y0:
            continue
        (ax, ay), (bx, by), (cx, cy) = triangles[i]
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-16:
            continue
        tile = np.s_[y0:y1, x0:x1]
        rx, ry = ray_x[tile] - cx, ray_y[tile] - cy
        a = ((by - cy) * rx + (cx - bx) * ry) / den
        b = ((cy - ay) * rx + (ax - cx) * ry) / den
        c = 1.0 - a - b
        ia, ib, ic = inv_depth[faces[i]]
        depth = a * ia + b * ib + c * ic
        nearest = z_buffer[tile]
        active = (a >= -1e-10) & (b >= -1e-10) & (c >= -1e-10) & (depth > nearest)
        nearest[active] = depth[active]
        labels[tile][active] = face_labels[i]
    return labels


def draw_visible_contours(crop, labels):
    out = crop.astype(np.float32)
    h, w = crop.shape[:2]
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SAMPLES + 1, 2 * SAMPLES + 1))
    # Rasterize ~2 px contours from the supersampled semantic masks. Paint the column last.
    for part in (2, 3, 4, 1):
        mask = (labels == part).astype(np.uint8)
        external, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not external:
            continue
        filled = cv2.drawContours(np.zeros_like(mask), external, -1, 1, cv2.FILLED)
        line = cv2.dilate(filled, brush) - cv2.erode(filled, brush)
        alpha = line.reshape(h, SAMPLES, w, SAMPLES).mean(axis=(1, 3))[..., None]
        out = out * (1.0 - alpha) + alpha * COLORS[part]
    return np.round(out).astype(np.uint8)


