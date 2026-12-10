#!/usr/bin/env python3
"""
Bounded Shared-Type Scale & Column Diameter Refiner (+ Wrap-Around Eave Ring Consensus).

Designed to be imported directly into Stage 3 v10.1 / v10.2 AND tested standalone on CPU:
  1. Shared-type uniform scale s in [0.90, 1.10]: pools evidence across all visible instances
     of the same CAD type (SJ-xx), with quadratic prior reg_lambda * (s - 1)^2 and strict
     majority non-regression gate (keeps s = 1.000 if improvement is marginal or noisy).
  2. Column cross-section diameter scaling s_r in [0.88, 1.12] (+/-12%): estimates real exterior
     surface radius/half-width from red-lacquer 3D SfM shell points (and optional 2D edge score),
     preserving bottom plinth contact z_min and top eave height z_max, with per-zone pooling.
  3. Wrap-around continuous eave-ring Z_row consensus: prevents low-vote backlit side eaves
     (e.g. ('north','baoxia') with 2 votes jumping +30cm) from detaching from their connected
     perpendicular main eave of the same roof tier.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ScaleResult:
    scale: float
    accepted: bool
    reason: str
    score_at_1: float
    score_at_best: float
    sfm_med_at_1_m: float
    sfm_med_at_best_m: float
    n_instances: int
    frac_non_regressing: float


def compute_contact_pivot(verts: np.ndarray, cid: str, outward_normal_xy=None) -> np.ndarray:
    """
    Choose a structurally invariant scaling pivot so scaling NEVER breaks physical contact:
      - Dougong (SJ-30..35): bottom Zuodou center (sits on column capital / beam top).
      - Columns: shaft XY center at bottom plinth z_min.
      - Canopy (SJ-39): back wall attachment face at vertical center (stays flush on brick wall).
      - Doors / Windows / Balustrades (SJ-21..28): XY center at bottom sill/threshold z_min.
    """
    v = np.asarray(verts, dtype=np.float64)
    zmin = float(v[:, 2].min())
    zmax = float(v[:, 2].max())
    if cid in ("SJ-30", "SJ-31", "SJ-32", "SJ-33", "SJ-34", "SJ-35"):
        bot = v[v[:, 2] <= zmin + 0.12]
        if len(bot) < 4:
            bot = v[v[:, 2] <= zmin + 0.22]
        xy = 0.5 * (bot[:, :2].min(axis=0) + bot[:, :2].max(axis=0)) if len(bot) else v[:, :2].mean(axis=0)
        return np.array([xy[0], xy[1], zmin], dtype=np.float64)
    if cid == "SJ-39" and outward_normal_xy is not None:
        n2 = np.asarray(outward_normal_xy, dtype=np.float64)
        n2 = n2 / max(1e-9, float(np.linalg.norm(n2)))
        proj = v[:, :2] @ n2
        back_val = float(proj.min())
        c_xy = v[:, :2].mean(axis=0)
        c_xy = c_xy + (back_val - float(c_xy @ n2)) * n2
        return np.array([c_xy[0], c_xy[1], 0.5 * (zmin + zmax)], dtype=np.float64)
    c_xy = 0.5 * (v[:, :2].min(axis=0) + v[:, :2].max(axis=0))
    return np.array([c_xy[0], c_xy[1], zmin], dtype=np.float64)


def scale_mesh_around_pivot(verts: np.ndarray, pivot: np.ndarray, s_xy: float, s_z: float | None = None) -> np.ndarray:
    """Scale vertices around an exact contact pivot. If s_z is None, applies uniform 3D scale s_xy."""
    v = np.asarray(verts, dtype=np.float64)
    p = np.asarray(pivot, dtype=np.float64).reshape(1, 3)
    sz = float(s_xy if s_z is None else s_z)
    scales = np.array([[float(s_xy), float(s_xy), sz]], dtype=np.float64)
    return p + (v - p) * scales


def fit_shared_type_scale(
    eval_fn,
    instance_ids,
    s_bounds=(0.90, 1.10),
    n_steps=11,
    reg_lambda=0.35,
    min_gain=0.008,
    max_sfm_regress_m=0.015,
    min_non_regress_frac=0.60,
    weights=None,
) -> ScaleResult:
    """
    Pool a single bounded uniform scale s in s_bounds across all visible instances of one CAD type.

    eval_fn(gid, s) -> (quality_score: float, sfm_med_m: float)
      Higher quality_score is better (e.g., line-art score or -trimmed_sfm_dist).
    """
    gids = list(instance_ids)
    if not gids:
        return ScaleResult(1.0, False, "no_instances", 0.0, 0.0, 0.0, 0.0, 0, 1.0)
    lo, hi = float(s_bounds[0]), float(s_bounds[1])
    grid = np.unique(np.concatenate([np.linspace(lo, hi, int(n_steps)), [1.0]]))
    grid = np.clip(grid, lo, hi)

    w = np.ones(len(gids), dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64), 1e-6)
    w = w / w.sum()

    records = {}
    for s in grid:
        scs, sfms = [], []
        for g in gids:
            q, d = eval_fn(g, float(s))
            scs.append(float(q))
            sfms.append(float(d))
        scs_a = np.asarray(scs, dtype=np.float64)
        sfms_a = np.asarray(sfms, dtype=np.float64)
        obj = float((w * scs_a).sum() - reg_lambda * (float(s) - 1.0) ** 2)
        records[float(s)] = (obj, scs_a, sfms_a)

    obj1, scs1, sfms1 = records[1.0]
    sfm_med_1 = float(np.median(sfms1))
    best_s = max(records.keys(), key=lambda s: records[s][0])
    obj_b, scs_b, sfms_b = records[best_s]
    sfm_med_b = float(np.median(sfms_b))

    if abs(best_s - 1.0) < 1e-4:
        return ScaleResult(1.0, False, "cad_scale_optimal", round(obj1, 5), round(obj_b, 5),
                           round(sfm_med_1, 4), round(sfm_med_b, 4), len(gids), 1.0)

    non_reg = (sfms_b <= sfms1 + max_sfm_regress_m)
    frac_nr = float(non_reg.mean())

    if (obj_b - obj1) < min_gain:
        return ScaleResult(1.0, False, "gain_below_threshold", round(obj1, 5), round(obj_b, 5),
                           round(sfm_med_1, 4), round(sfm_med_b, 4), len(gids), round(frac_nr, 3))
    if sfm_med_b > sfm_med_1 + max_sfm_regress_m:
        return ScaleResult(1.0, False, "pooled_sfm_regressed", round(obj1, 5), round(obj_b, 5),
                           round(sfm_med_1, 4), round(sfm_med_b, 4), len(gids), round(frac_nr, 3))
    if frac_nr < min_non_regress_frac:
        return ScaleResult(1.0, False, "majority_non_regress_failed", round(obj1, 5), round(obj_b, 5),
                           round(sfm_med_1, 4), round(sfm_med_b, 4), len(gids), round(frac_nr, 3))

    return ScaleResult(round(best_s, 4), True, "accepted", round(obj1, 5), round(obj_b, 5),
                       round(sfm_med_1, 4), round(sfm_med_b, 4), len(gids), round(frac_nr, 3))


def estimate_column_radius_sfm(
    col_xy: np.ndarray,
    z_range: tuple[float, float],
    sfm_pts: np.ndarray,
    r_cad: float,
    shape: str = "round",
    s_bounds=(0.88, 1.12),
    min_pts: int = 20,
    yaw_rad: float = 0.0,
) -> dict:
    """
    Estimate real exterior column radius (round) or half-width (square) from 3D SfM shell points,
    strictly clamped to s_bounds (+/-12% of r_cad).
    For square columns, evaluates L-infinity surface distance in column-local rotated XY frame;
    for round columns, evaluates L2 radial distance from shaft axis.
    """
    pts = np.asarray(sfm_pts, dtype=np.float64)
    cxy = np.asarray(col_xy, dtype=np.float64).reshape(1, 2)
    z0, z1 = float(z_range[0]), float(z_range[1])
    in_z = (pts[:, 2] >= z0 + 0.35) & (pts[:, 2] <= z1 - 0.35)
    sub = pts[in_z, :2] - cxy
    if len(sub) == 0:
        return {"r_est": r_cad, "scale": 1.0, "n_shell": 0, "valid": False}

    if shape == "square":
        c, s = np.cos(-yaw_rad), np.sin(-yaw_rad)
        lx = sub[:, 0] * c - sub[:, 1] * s
        ly = sub[:, 0] * s + sub[:, 1] * c
        radial = np.maximum(np.abs(lx), np.abs(ly))
    else:
        radial = np.linalg.norm(sub, axis=1)

    # Select points forming the exterior surface shell (reject inner core noise & far background wall!)
    shell = radial[(radial >= 0.50 * r_cad) & (radial <= 1.40 * r_cad)]
    if len(shell) < min_pts:
        return {"r_est": r_cad, "scale": 1.0, "n_shell": int(len(shell)), "valid": False}

    r_raw = float(np.median(shell))
    s_raw = r_raw / max(1e-6, float(r_cad))
    s_clamp = float(np.clip(s_raw, s_bounds[0], s_bounds[1]))
    # Residual improvement check (L1 distance of shell points to fitted cylinder/box face)
    err_1 = float(np.median(np.abs(shell - r_cad)))
    err_s = float(np.median(np.abs(shell - r_cad * s_clamp)))
    return {
        "r_raw": round(r_raw, 4),
        "r_est": round(r_cad * s_clamp, 4),
        "scale_raw": round(s_raw, 4),
        "scale": round(s_clamp, 4),
        "err_at_1_m": round(err_1, 4),
        "err_at_est_m": round(err_s, 4),
        "n_shell": int(len(shell)),
        "valid": True,
    }


def pool_zone_column_scale(col_estimates: list[dict], s_bounds=(0.88, 1.12), min_valid_cols=2, min_err_gain_m=0.005) -> dict:
    """Pool a single shared column diameter scale across identical columns in the same facade zone."""
    valids = [e for e in col_estimates if e.get("valid")]
    if len(valids) < min_valid_cols:
        return {"scale": 1.0, "accepted": False, "n_valid": len(valids), "reason": "insufficient_columns"}
    ws = np.array([float(e["n_shell"]) for e in valids], dtype=np.float64)
    rs = np.array([float(e["scale_raw"]) for e in valids], dtype=np.float64)
    # Weighted median
    idx = np.argsort(rs)
    rs, ws = rs[idx], ws[idx]
    s_med = float(rs[np.searchsorted(np.cumsum(ws) / ws.sum(), 0.5)])
    s_clamped = float(np.clip(s_med, s_bounds[0], s_bounds[1]))

    mean_e1 = float(np.mean([e["err_at_1_m"] for e in valids]))
    mean_es = float(np.mean([e["err_at_est_m"] for e in valids]))
    accepted = (mean_e1 - mean_es >= min_err_gain_m) and (abs(s_clamped - 1.0) >= 0.01)
    return {
        "scale": round(s_clamped if accepted else 1.0, 4),
        "scale_raw_med": round(s_med, 4),
        "accepted": bool(accepted),
        "n_valid": len(valids),
        "mean_err_1_m": round(mean_e1, 4),
        "mean_err_est_m": round(mean_es, 4),
        "reason": "accepted" if accepted else "gain_below_threshold",
    }


def weighted_median(values, weights) -> float:
    v = np.asarray(values, dtype=np.float64)
    w = np.maximum(np.asarray(weights, dtype=np.float64), 1e-6)
    idx = np.argsort(v)
    v, w = v[idx], w[idx]
    return float(v[np.searchsorted(np.cumsum(w) / w.sum(), 0.5)])


def compute_ring_eave_consensus(
    row_votes: dict,
    row_init_z: dict,
    ring_groups: list[list],
    min_independent_votes: int = 4,
    max_ring_dev_m: float = 0.14,
) -> dict:
    """
    Compute row Z_row with wrap-around eave-ring consistency:
      - Rows with >= min_independent_votes and consistent with their ring keep their own vote.
      - Low-vote side-eave rows (e.g. ('north','baoxia') with 2 backlit votes deviating +30cm
        from connected ('east','baoxia') + ('south','baoxia')) pool weighted votes across the
        connected wrap-around roof-tier ring!
    row_votes[rkey] = list of (z_bot, dn_rel, weight, gid)
    Returns dict rkey -> (z_row, dn_row, mode_str)
    """
    # Map each row to its ring
    ring_of = {}
    for grp in ring_groups:
        for rk in grp:
            ring_of[rk] = grp

    out = {}
    for rk, z_init in row_init_z.items():
        votes = row_votes.get(rk, [])
        grp = ring_of.get(rk, [rk])
        ring_v = [v for r in grp for v in row_votes.get(r, [])]
        z_ring = weighted_median([v[0] for v in ring_v], [v[2] for v in ring_v]) if len(ring_v) >= 2 else z_init

        if len(votes) >= min_independent_votes:
            z_own = weighted_median([v[0] for v in votes], [v[2] for v in votes])
            dn_own = weighted_median([v[1] for v in votes], [v[2] for v in votes])
            if len(grp) > 1 and len(ring_v) >= len(votes) + 3 and abs(z_own - z_ring) > max_ring_dev_m:
                out[rk] = (z_ring, float(np.clip(dn_own, -0.08, 0.08)), "ring_clamped")
            else:
                out[rk] = (z_own, dn_own, "independent")
        elif len(votes) >= 1 and len(grp) > 1 and len(ring_v) >= 4:
            # Low-vote connected side eave: anchor Z to ring consensus & keep dN conservative near wall peak!
            dn_own = weighted_median([v[1] for v in votes], [v[2] for v in votes])
            out[rk] = (z_ring, float(np.clip(dn_own, -0.08, 0.08)), "ring_pooled")
        elif len(votes) >= 2:
            out[rk] = (weighted_median([v[0] for v in votes], [v[2] for v in votes]),
                       weighted_median([v[1] for v in votes], [v[2] for v in votes]), "low_vote_own")
        elif len(votes) == 1:
            out[rk] = (votes[0][0], float(np.clip(votes[0][1], -0.08, 0.08)), "single_vote")
        else:
            out[rk] = (z_ring if len(ring_v) >= 2 else z_init, 0.0, "fallback")
    return out
