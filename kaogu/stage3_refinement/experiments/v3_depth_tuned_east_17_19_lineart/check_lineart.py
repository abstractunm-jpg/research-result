"""Check a constrained rigid placement against the two East eave photo pairs."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import minimize

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / 'v3_depth_tuned_east_right'
REVIEW = OUT.parent / 'v3_depth_tuned_four_review'
sys.path.insert(0, str(REVIEW))
from four_support import BODY, CTX, ba, ct, font, load_baseline, physical_keys, read_json, recover_pose
from export_four import TREE

VIEWS = {'SJ-31_east_17': ('0171', '0170'), 'SJ-31_east_19': ('0170', '0171')}
COLORS = ((0, 0, 0), (62, 185, 255), (248, 180, 32), (255, 88, 111))

# The first two traces follow the paint-to-wood transitions in the original photo,
# snapped to the center of the corresponding fine Lineart stroke. The lower trace
# ends at the fascia edge, above the pendant. The third rectangle bounds the
# visible bracket body including the rolled head, shuatou and zuodou.
TRACES = {
    'SJ-31_east_17/0171': ([[145,233],[180,252],[210,266],[245,283]],
                           [[145,272],[180,288],[210,303],[245,320]], [145,110,334,251]),
    'SJ-31_east_17/0170': ([[120,228],[150,247],[180,264]],
                           [[120,268],[150,285],[180,303]], [124,125,270,257]),
    'SJ-31_east_19/0170': ([[148,238],[180,258],[210,276],[245,299],[280,322]],
                           [[148,279],[180,297],[210,315],[245,336],[280,356]], [160,130,326,273]),
    'SJ-31_east_19/0171': ([[160,237],[190,253],[220,268],[255,287],[290,304]],
                           [[160,277],[190,292],[220,306],[255,323],[290,340]], [173,117,345,264]),
}

def prepare(root):
    import torch

    torch.set_num_threads(6)
    windows = read_json(REVIEW / 'photo_windows.json')
    keys = [f'{g}/{frame}' for g, frames in VIEWS.items() for frame in frames]
    runner = ba.LineartBatchRunner(str(OUT.parent / 'lineart_weights'), det_res=512,
                                   out_sz=512, cache_dir=str(root), batch_sz=1)
    input_rgb = []
    for key in keys:
        rec = windows[key]
        source = cv2.imread(str(Path(ba.DEFAULT_IMG_DIR) / rec['photo']))
        x0, y0, x1, y1 = rec['raw_crop_xyxy_px']
        input_rgb.append(cv2.cvtColor(source[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
    lines = runner.run_batch([key.replace('/', '_') for key in keys],
                             [cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
                              for rgb in input_rgb], [False] * len(keys))
    for key, rgb, (fine, _) in zip(keys, input_rgb, lines):
        name = key.replace('/', '_')
        size = tuple(windows[key]['crop_wh_px'])
        photo = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        line = cv2.resize(fine, size, interpolation=cv2.INTER_AREA)
        np.savez_compressed(root / f'{name}.npz', photo=photo, line=line)


def project(points, view):
    u, v, depth = ba.project_pts_pinhole(points.reshape(-1, 3), view['image'])
    xy = (np.column_stack((u, v)) - view['box'][:2] + 0.5) * view['scale'] - 0.5
    return xy.reshape(*points.shape[:-1], 2), depth.reshape(points.shape[:-1])


def z_buffer(mesh, view):
    """Rasterize inverse depth on the original radial camera rays at 2× resolution."""
    image, box = view['image'], view['box']
    rx, ry, scale = view['rays']
    zbuf = np.zeros_like(rx)
    pc = mesh['v'] @ image['R'].T + image['t']
    inv_z = 1.0 / pc[:, 2]
    triangles = (pc[:, :2] * inv_z[:, None])[mesh['f']]
    low, high = ct.projected_bounds(triangles, image['cam'], box, scale)
    low, high = np.maximum(low, 0), np.minimum(high, rx.shape[::-1])
    for triangle, depths, (x0, y0), (x1, y1) in zip(triangles, inv_z[mesh['f']], low, high):
        if x0 >= x1 or y0 >= y1:
            continue
        (ax, ay), (bx, by), (cx, cy) = triangle
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-16:
            continue
        tile = np.s_[y0:y1, x0:x1]
        x, y = rx[tile] - cx, ry[tile] - cy
        a = ((by - cy) * x + (cx - bx) * y) / den
        b = ((cy - ay) * x + (ax - cx) * y) / den
        c = 1.0 - a - b
        inv_depth = a * depths[0] + b * depths[1] + c * depths[2]
        np.maximum(zbuf[tile], np.where((a >= 0) & (b >= 0) & (c >= 0), inv_depth, 0), out=zbuf[tile])
    return zbuf


def crease_mesh(template, mesh, group):
    pivot, scale, rotation = recover_pose({'gid': group, 'v_loc': template['v'], 'f': template['f']}, mesh)
    segs = np.asarray([(a, b) for a, b, _ in template['vis_segs']])
    context = np.asarray([ctx for _, _, ctx in template['vis_segs']])
    low = (segs[:, :, 2].max(axis=1) < 0.001) & context
    kinds = np.where(low, 2, np.where(context, 1, 3))
    segs[:, :, :2] = segs[:, :, :2] @ rotation
    local = np.asarray([(a, b) for a, b, _ in template['vis_segs']])
    return segs * scale + pivot, kinds, local


def visible_creases(segments, mesh, view):
    """Keep the visible spans of each original 3D crease, avoiding back edges at crossings."""
    os = 2
    zbuf = z_buffer(mesh, view)
    # One supersampled pixel at rims avoids false self-occlusion due to rounding.
    rim = cv2.erode(zbuf, np.ones((3, 3), np.uint8))
    ends, _ = project(segments, view)
    counts = np.ceil(4 * np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)).astype(int) + 2
    idx = np.repeat(np.arange(len(segments)), counts)
    steps = np.arange(len(idx)) - np.repeat(np.cumsum(counts) - counts, counts)
    alpha = steps / (counts[idx] - 1)
    xyz = segments[idx, 0] * (1 - alpha[:, None]) + segments[idx, 1] * alpha[:, None]
    xy, z = project(xyz, view)
    pixels = np.rint((xy + 0.5) * os - 0.5).astype(int)
    x, y = np.clip(pixels, (0, 0), np.asarray(zbuf.shape[::-1]) - 1).T
    px, py = x // os, y // os
    active = (pixels == np.c_[x, y]).all(axis=1) & (1 / (z - 0.004) >= rim[y, x])
    active &= ~view['occluded'][py, px]
    return idx, xyz, xy, active


def draw_creases(background, samples, kinds):
    idx, _, xy, active = samples
    continued = np.flatnonzero(active[1:] & active[:-1] & (idx[1:] == idx[:-1]))
    out = background.copy()
    for kind in (1, 2, 3):
        use = continued[kinds[idx[continued]] == kind]
        lines = np.rint(np.stack((xy[use], xy[use + 1]), axis=1) * 16).astype(np.int32)
        cv2.polylines(out, lines, False, COLORS[kind], 1, cv2.LINE_8, shift=4)
    return out


def load_views(root, cameras):
    windows = read_json(REVIEW / 'photo_windows.json')
    views = {}
    for group, frames in VIEWS.items():
        for frame in frames:
            key = f'{group}/{frame}'
            rec = windows[key]
            box = np.asarray(rec['raw_crop_xyxy_px'])
            size = tuple(rec['crop_wh_px'])
            image = cameras[rec['photo']]
            mask = np.zeros(size[::-1], np.uint8)
            if key in TREE:
                cv2.fillPoly(mask, [np.asarray(TREE[key], np.int32)], 1)
            with np.load(root / f"{key.replace('/', '_')}.npz") as art:
                views[key] = dict(image=image, box=box, size=size, scale=np.array(size) / (box[2:] - box[:2]),
                                  photo=art['photo'], line=art['line'], occluded=mask.astype(bool),
                                  rays=ct.view_samples(image['cam'], box, size, 2))
    return views


def line_image(line):
    return np.repeat(np.uint8(247 - 218 * np.clip(line * 1.65, 0, 1))[:, :, None], 3, axis=2)


def probe(root, views, meshes, template):
    for key, view in views.items():
        g, frame = key.split('/')
        segments, kinds, _ = crease_mesh(template, meshes[g], g)
        samples = visible_creases(segments, meshes[g], view)
        photo, line = Image.fromarray(view['photo']), line_image(view['line'])
        img = Image.new('RGB', (view['size'][0] * 3, view['size'][1]), (248, 248, 248))
        img.paste(photo, (0, 0))
        img.paste(Image.fromarray(draw_creases(line, samples, kinds)), (photo.width, 0))
        img.paste(Image.fromarray(line), (2 * photo.width, 0))
        d = ImageDraw.Draw(img)
        for col in range(3):
            off = photo.width * col
            for x in range(25, photo.width, 25):
                d.text((off + x + 1, 2), str(x), fill='white' if col == 0 else '#112132', font=font(10))
                for y in range(25, photo.height, 25):
                    d.ellipse((off + x - 1, y - 1, off + x + 1, y + 1), fill='#fe6363')
            for y in range(25, photo.height, 25):
                d.text((off + 2, y - 6), str(y), fill='white' if col == 0 else '#112132', font=font(10))
        pts = physical_keys(g, meshes[g], {'SJ-31': template})
        xy, _ = project(np.asarray(list(pts.values())), view)
        print(key, {k: p.round(2).tolist() for k, p in zip(pts, xy)}, flush=True)
        for name, (x, y) in zip(pts, xy):
            d.ellipse((photo.width+x-2, y-2, photo.width+x+2, y+2), fill='#11ac6e')
            d.text((photo.width+x+3, y-9), name, fill='#007442', font=font(10))
        img.save(root / f'{g}_{frame}_probe.png')


def trace_distance(line, path, visible):
    """Build a distance field around the named physical edge only."""
    guide = np.zeros(line.shape, np.uint8)
    cv2.polylines(guide, [np.asarray(path, np.int32)], False, 1, 7)
    peak = line >= np.maximum.reduce((np.roll(line, 1, axis=0), np.roll(line, -1, axis=0),
                                    np.full_like(line, .14)))
    hits = visible & (guide > 0) & peak
    assert hits.sum() > 35
    return cv2.distanceTransform((~hits).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE), hits


def fit_view(key, view, creases, kinds, local, mesh):
    upper, lower, rect = TRACES[key]
    idx, xyz, xy, active = visible_creases(creases, mesh, view)
    x, y = xy.T
    x0, y0, x1, y1 = rect
    bracket_mask = np.zeros(view['line'].shape, bool)
    bracket_mask[y0:y1, x0:x1] = True
    visible = ~view['occluded']
    dt = ba._lineart_to_4ori_raw_dt(view['line'], bracket_mask & visible)
    # Keep the same 3D support before and after. 0.25 px sampling is useful for
    # rasterization, but about 1 px spacing is sufficient for the fit.
    keep = active & (kinds[idx] == 3) & (x >= x0 + 3) & (x < x1 - 13) & (y >= y0 + 10) & (y < y1 - 4)
    body = np.flatnonzero(keep)[::4]
    direction = creases[idx[body], 1] - creases[idx[body], 0]
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    delta = project(xyz[body] + .015 * direction, view)[0] - xy[body]
    angle = np.arctan2(delta[:, 1], delta[:, 0])
    bins = np.rint(angle / (np.pi / 4)).astype(int) % 4
    groups = [(xyz[body], dt, bins)]
    for path, height in ((upper, -.09), (lower, -.26)):
        target, _ = trace_distance(view['line'], path, visible)
        long = np.abs(local[:, 1, 0] - local[:, 0, 0]) > .5
        near = np.isclose(local[:, :, 1], .055).all(axis=1)
        level = np.isclose(local[:, :, 2], height).all(axis=1)
        edge = active & (long & near & level)[idx] & (x > path[0][0] + 4) & (x < path[-1][0] - 15)
        edge_points = xyz[np.flatnonzero(edge)[::6]]
        assert len(edge_points) > 16, (key, height, len(edge_points))
        groups.append((edge_points, target[None, :, :], np.zeros(len(edge_points), int)))
    return groups


def distances(view, targets, move):
    result = []
    for pts, fields, bins in targets:
        xy, _ = project(pts + move, view)
        x, y = xy.T
        errors = np.empty(len(x))
        for i in np.unique(bins):
            active = bins == i
            errors[active] = ba.bilinear_sample(fields[i], x[active], y[active])
        result.append(float(np.mean(errors)))
    return np.asarray(result)


def fit_group(group, meshes, views, template, tangent):
    segments, kinds, local = crease_mesh(template, meshes[group], group)
    cases = {}
    for frame in VIEWS[group]:
        key = f'{group}/{frame}'
        cases[key] = fit_view(key, views[key], segments, kinds, local, meshes[group])

    def motion(params_cm):
        return (params_cm[0] * tangent + np.array([0, 0, params_cm[1]])) / 100

    def view_scores(params_cm):
        results = [distances(views[key], target, motion(params_cm)) for key, target in cases.items()]
        return np.array(results) @ [.55, .20, .25]

    base_scores = view_scores([0., 0.])

    def objective(params_cm):
        return view_scores(params_cm).mean()

    tip = physical_keys(group, meshes[group], {'SJ-31': template})['U']
    base_uv = {key: project(tip, views[key])[0] for key in cases}

    def right_and_up(params_cm):
        deltas = [project(tip + motion(params_cm), views[key])[0] - uv for key, uv in base_uv.items()]
        return (np.asarray(deltas) * [1, -1] - .5).ravel()

    def valid_fit(params_cm):
        return np.r_[right_and_up(params_cm), base_scores - view_scores(params_cm) - .02]

    bounds = ((.5, 12.), (.1, 12.))
    steps = np.r_[np.arange(.5, 2., .1), np.arange(2., 12., .5)]
    starts = sorted((objective((t, z)), (t, z)) for t in steps for z in steps if min(valid_fit((t, z))) >= 0)
    refined = [minimize(objective, start, method='SLSQP', bounds=bounds,
                        constraints=[{'type': 'ineq', 'fun': valid_fit}],
                        options={'eps': .001, 'ftol': .00001}) for _, start in starts[:5]]
    available = starts[:1] + [(r.fun, r.x.tolist()) for r in refined if min(valid_fit(r.x)) >= -.0001]
    _, params = min(available, key=lambda p: p[0])
    params = np.asarray(params)
    print(group, 'grid:', starts[0], 'fit:', params.round(3).tolist(), 'loss:', round(objective(params), 4))
    for key, target in cases.items():
        print(key, [distances(views[key], target, motion(p)).round(3).tolist() for p in ([0,0],params)])
    return params, motion(params), cases


def export_models(moves):
    output = {}
    for name in (BODY, CTX):
        old = ba.load_obj_by_group(BASE / name)
        updated = {g: (m['v'] + moves[g] if g in moves else m['v'], m['f']) for g, m in old.items()}
        ba.write_grouped_obj(str(OUT / name), updated)
        output[name] = ba.load_obj_by_group(OUT / name)
        assert len(old) == 131 and set(output[name]) == set(old)
        unchanged = 0
        for g, mesh in output[name].items():
            np.testing.assert_array_equal(mesh['f'], old[g]['f'])
            if g in moves:
                np.testing.assert_allclose(mesh['v'], updated[g][0], atol=.0000051, rtol=0)
            else:
                np.testing.assert_array_equal(mesh['v'], old[g]['v'])
                unchanged += 1
        assert unchanged == 129
    return output[CTX]


def contiguous_front_fascia(local, kinds):
    """Show exposed longitudinal face edges. Exclude cut ends and concealed rear edges."""
    y = local[:, :, 1]
    span = abs(local[:, 0, 0] - local[:, 1, 0])
    at_front = np.isclose(y, .055).all(axis=1) | np.isclose(y, .155).all(axis=1)
    return (kinds == 2) & (span > .5) & at_front


def silhouette(background, semantic, view):
    """Draw the depth-tested external 1 px bracket silhouette over its creases."""
    filled = np.uint8(np.isin(semantic, (3, 4)))
    h, w = view['photo'].shape[:2]
    covered = np.uint8(filled.reshape(h, 2, w, 2).max(axis=(1, 3)))
    edge = (covered - cv2.erode(covered, np.ones((3, 3), np.uint8))).astype(bool)
    background[edge & ~view['occluded']] = COLORS[1]
    return background


def review_row(group, key, view, prior, final, template, params_cm, delta, errors):
    w, h = view['size']
    line = line_image(view['line'])
    panels = [view['photo']]
    face_tags = ct.template_face_labels('SJ-31')[1]
    for mesh in (prior, final):
        segments, kinds, local = crease_mesh(template, mesh, group)
        fascia = contiguous_front_fascia(local, kinds)
        use = (kinds != 2) | fascia
        samples = visible_creases(segments[use], mesh, view)
        labels = ct.visible_labels(mesh, face_tags, view['image'], view['box'], view['size'], view['rays'], 2)
        panels.append(silhouette(draw_creases(line, samples, kinds[use]), labels, view))
    # The continuous beam is a clipped template. Draw its visible front face
    # edges over the photo in yellow, with the bracket/purlin contours in color.
    labels[labels == 2] = 0
    over = ct.draw_visible_contours(view['photo'], labels)
    over = draw_creases(over, samples, np.where(kinds[use] == 2, 2, 0))
    over[view['occluded']] = view['photo'][view['occluded']]
    panels.append(over)
    row = Image.new('RGB', (1562, 503), '#112334')
    d = ImageDraw.Draw(row)
    d.text((15, 4), f'{group}  ·  {key.split("/")[1]}_V', font=font(24, True), fill='#f1f6fb')
    detail = (f'沿檐向北 {params_cm[0]:+.2f} cm   高度 {params_cm[1]:+.2f} cm   '
              f'出头 Δu {delta[0]:+.1f} px   Δv {delta[1]:+.1f} px（向下为正）')
    d.text((405, 9), detail, font=font(18), fill='#bad4e5')
    report = '   '.join(f'{name} {a:.2f} → {b:.2f} px' for name, a, b in zip(
        ('斗栱细线', '梁身上边', '梁身下边'), *errors))
    d.text((15, 36), report, font=font(18), fill='#d3e3ed')
    for i, (label, arr) in enumerate(zip(('原片', '线稿 ＋ 上一版细线', '线稿 ＋ 本轮细线', '原片 ＋ 本轮轮廓'), panels)):
        left = 12 + 387 * i
        d.text((left, 60), label, font=font(18, True), fill='#8ce6de' if i > 1 else '#eff8ff')
        row.paste(Image.fromarray(arr), (left+(370-w)//2, 85+(415-h)//2))
    return row


def deliver(data, meshes, views, template):
    calibration = read_json(REVIEW / 'fit_candidates.json')
    fits, moves = {}, {}
    for g in VIEWS:
        tangent = np.r_[calibration[g]['tangent_xy'], 0.]
        params, vec, targets = fit_group(g, meshes, views, template, tangent)
        fits[g] = params, targets
        np.testing.assert_allclose(np.dot(vec[:2], calibration[g]['normal_xy']), 0, atol=1e-9)
        moves[g] = vec

    final = export_models(moves)
    output = {'baseline': str(BASE), 'detector': 'ControlNet Lineart Realistic sk_model.pth at 512 px',
              'line_distances': 'Common visible 3D support, mean crop pixels. Oriented DT for bracket; separate Lineart fascia traces for upper and lower face edges.',
              'match_weights_body_top_bottom': [.55, .20, .25], 'samples': {},
              'groups_per_obj': 131, 'identical_groups_per_obj': 129, 'changed': {}}
    rows = []
    for g, (params, targets) in fits.items():
        before = physical_keys(g, meshes[g], {'SJ-31': template})
        after = physical_keys(g, final[g], {'SJ-31': template})
        real_move = after['U'] - before['U']
        np.testing.assert_allclose(real_move, moves[g], atol=.000006, rtol=0)
        measured_depth = float(real_move[:2] @ calibration[g]['normal_xy'])
        assert abs(measured_depth) < .000006
        output['changed'][g] = {'along_eave_north_cm': float(params[0]), 'height_cm': float(params[1]),
                                'measured_depth_mm': measured_depth * 1000}
        for key, target in targets.items():
            view = views[key]
            before_after = [distances(view, target, v) for v in (np.zeros(3), real_move)]
            assert (before_after[1] - before_after[0]) @ [.55, .20, .25] < 0, (key, before_after)
            delta = project(after['U'], view)[0] - project(before['U'], view)[0]
            assert delta[0] > 0 and delta[1] < 0, (key, delta)
            points = dict(zip(('bracket', 'fascia_top', 'fascia_bottom'),
                              (np.round(x, 3).tolist() for x in np.array(before_after).T)))
            output['samples'][key] = {'photo': view['image']['name'], 'crop_xyxy_px': view['box'].tolist(),
                                      'tip_delta_uv_px': delta.round(3).tolist(),
                                      'before_after_line_distance_px': points,
                                      'visible_samples': [len(p) for p, _, _ in target],
                                      'fascia_trace_upper_lower_px': TRACES[key][:2]}
            rows.append(review_row(g, key, view, meshes[g], final[g], template, params, delta, before_after))

    inv = data[7]
    ordered = sorted((g for g in inv if (inv[g]['facade'], inv[g]['zone']) == ('east', 'baoxia')),
                     key=lambda g: inv[g]['cad_xyz_m'][1])
    t = np.r_[calibration[next(iter(VIEWS))]['tangent_xy'], 0.]
    min_spacing = np.diff([final[g]['v'].mean(axis=0) @ t for g in ordered]).min()
    assert min_spacing > .25
    for g, _, name, _ in data[3]:
        if g in moves:
            vector = data[6][name]['C'] - final[g]['v'].mean(0)
            assert np.degrees(np.arcsin(vector[2]/np.linalg.norm(vector))) <= -1. + 1e-6
    output['row_min_spacing_cm'] = float(min_spacing * 100)
    output['roof_angle_leaks'] = 0

    width, height = rows[0].size
    sheet = Image.new('RGB', (width+20, 63+(height+10)*len(rows)), '#dce6ee')
    d = ImageDraw.Draw(sheet)
    d.text((10, 2), '抱厦东 17／19 · 双视角线稿检验', font=font(31, True), fill='#112334')
    d.text((12, 39), 'Z-buffer 消隐 · 1 px 细线 · 黄色标梁身正面边 · 下边取彩画梁下沿',
           font=font(16), fill='#26485e')
    for i, row in enumerate(rows):
        sheet.paste(row, (10, 63+i*(height+10)))
    path = OUT / 'east_17_19_lineart_check.png'
    sheet.save(path, compress_level=5)
    with Image.open(path) as picture:
        picture.verify()
    (OUT / 'east_17_19_lineart_report.json').write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    root, cache = map(Path, sys.argv[1:3])
    if not (root / 'SJ-31_east_19_0171.npz').exists():
        prepare(root)
    data = load_baseline(cache)
    views = load_views(root, data[6])
    meshes = ba.load_obj_by_group(BASE / CTX)
    template = ba.load_grouped_dougong_template(ba.DEFAULT_MODELS_DIR, 'SJ-31')
    if '--probe' in sys.argv:
        probe(root, views, meshes, template)
    else:
        deliver(data, meshes, views, template)
