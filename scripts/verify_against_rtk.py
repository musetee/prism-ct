"""Compare prism-ct analytical 3D cone-beam projectors against independent C++ RTK (itk-rtk float64).

Repo-portable cross-verification driver. Reads precomputed RTK float64 projections
(``rtk_outputs.npz`` and ``rtk_meta.json``) from ``--rtk-dir``, evaluates the prism-ct
analytical projectors on the exact same 3D cone-beam rays, performs outlier forensics
against brute-force 479-primitive CSG tracing, and writes a JSON verification report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


def discover_repo_root(explicit_root: str | Path | None = None) -> Path:
    """Locate the prism-ct repository root containing ``src/research``."""
    if explicit_root is not None:
        root = Path(explicit_root).expanduser().resolve()
        if (root / "src" / "research").is_dir():
            return root
        raise FileNotFoundError(f"Repository root {root} does not contain src/research")

    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents, Path.cwd().resolve()):
        if (candidate / "src" / "research").is_dir():
            return candidate
    raise FileNotFoundError(
        "Could not locate prism-ct repository root containing src/research; pass --repo-root"
    )


def compute_metrics(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    """Compute comprehensive pixel-by-pixel error metrics."""
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        p = p[m]
        r = r[m]
    diff = p - r
    adiff = np.abs(diff)
    n = int(adiff.size)
    rmse = float(np.sqrt(np.mean(diff ** 2))) if n > 0 else 0.0
    ref_rms = float(np.sqrt(np.mean(r ** 2))) if n > 0 else 0.0
    rel_rmse = float(rmse / ref_rms) if ref_rms > 0.0 else 0.0
    return {
        "n_rays": n,
        "nonzero_ref_rays": int(np.sum(np.abs(r) > 0.0)),
        "ref_min": float(np.min(r)) if n > 0 else 0.0,
        "ref_max": float(np.max(r)) if n > 0 else 0.0,
        "ref_rms": ref_rms,
        "rmse": rmse,
        "rel_rmse": rel_rmse,
        "mae": float(np.mean(adiff)) if n > 0 else 0.0,
        "mean_signed_diff": float(np.mean(diff)) if n > 0 else 0.0,
        "p99": float(np.percentile(adiff, 99.0)) if n > 0 else 0.0,
        "p99_9": float(np.percentile(adiff, 99.9)) if n > 0 else 0.0,
        "p99_99": float(np.percentile(adiff, 99.99)) if n > 0 else 0.0,
        "max_abs_err": float(np.max(adiff)) if n > 0 else 0.0,
        "frac_lt_1e_6": float(np.mean(adiff < 1e-6)) if n > 0 else 1.0,
        "frac_lt_1e_4": float(np.mean(adiff < 1e-4)) if n > 0 else 1.0,
        "frac_lt_1e_3": float(np.mean(adiff < 1e-3)) if n > 0 else 1.0,
        "n_gt_1e_4": int(np.sum(adiff > 1e-4)),
        "n_gt_1e_3": int(np.sum(adiff > 1e-3)),
        "n_gt_1e_2": int(np.sum(adiff > 1e-2)),
    }


def inspect_forbild_outliers(
    F3D: Any,
    pred: np.ndarray,
    ref: np.ndarray,
    p_src: np.ndarray,
    u_dir: np.ndarray,
    model: Any,
    *,
    thresh: float = 1e-3,
    max_report: int = 25,
) -> dict[str, Any]:
    """Forensic inspection of every ray with |pred - ref| > thresh (plus top-10 overall)."""
    adiff = np.abs(pred - ref)
    n_over = int(np.sum(adiff > thresh))
    flat_idx = np.argsort(adiff.ravel())[::-1]
    top_k = flat_idx[: max(min(n_over, max_report), 10)]

    shape = pred.shape
    rows: list[dict[str, Any]] = []
    # Also run brute-force 479-primitive CSG on these specific rays to separate fast-vs-bf from prism-vs-rtk
    coords = [np.unravel_index(int(idx), shape) for idx in top_k]
    ps_sel = np.array([p_src[c] for c in coords], dtype=np.float64)
    ud_sel = np.array([u_dir[c] for c in coords], dtype=np.float64)
    lw_bf, lb_bf = F3D.trace_forbild_bruteforce_cpu(ps_sel, ud_sel, model)
    bf_vals = lw_bf + F3D.FORBILD_BONE_RHO * lb_bf

    ps_t = torch.tensor(ps_sel, dtype=torch.float64)
    ud_t = torch.tensor(ud_sel, dtype=torch.float64)

    # Check grazing / hit intervals for each of the 18 macro primitives on these rays
    macro_chords = np.zeros((len(coords), len(model.macro_primitives)), dtype=np.float64)
    for mi, mp in enumerate(model.macro_primitives):
        t0, t1 = F3D.ray_primitive_interval_torch(ps_t, ud_t, mp)
        macro_chords[:, mi] = (t1 - t0).numpy()

    for k, (_idx, c) in enumerate(zip(top_k, coords)):
        pv = float(pred[c])
        rv = float(ref[c])
        bv = float(bf_vals[k])
        pos_chords = [
            (mi, model.macro_primitives[mi].name, float(macro_chords[k, mi]))
            for mi in range(len(model.macro_primitives))
            if macro_chords[k, mi] > 0.0
        ]
        min_pos_chord = min((ch for _, _, ch in pos_chords), default=0.0)
        # Check if ray passes near x=91.0..91.1 mm clip plane inside temporal bone y/z bounds
        near_x91 = False
        if abs(ud_sel[k, 0]) > 1e-9:
            t_91 = (91.0 - ps_sel[k, 0]) / ud_sel[k, 0]
            y_91 = ps_sel[k, 1] + t_91 * ud_sel[k, 1]
            z_91 = ps_sel[k, 2] + t_91 * ud_sel[k, 2]
            if (y_91 / 18.0) ** 2 + (z_91 / 18.0) ** 2 <= 1.05:
                near_x91 = True
        rows.append(
            {
                "view_row_col": [int(c[0]), int(c[1]), int(c[2])],
                "prism_fast": pv,
                "prism_bruteforce": bv,
                "rtk_ref": rv,
                "diff_fast_minus_rtk": pv - rv,
                "diff_fast_minus_bf": pv - bv,
                "abs_err": abs(pv - rv),
                "min_positive_macro_chord_mm": min_pos_chord,
                "near_temporal_x91_clip": near_x91,
                "hit_macros": [f"#{mi}({nm}):{ch:.4f}" for mi, nm, ch in pos_chords],
            }
        )
    return {
        "threshold": thresh,
        "n_above_threshold": n_over,
        "top_cases": rows,
    }


def query_git_status_short(repo_root: Path) -> str:
    """Return `git status --short` for repo_root if available, else empty string."""
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--short"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Cross-verify prism-ct analytical 3D cone-beam projectors against "
            "precomputed C++ RTK (itk-rtk float64) reference projections."
        )
    )
    parser.add_argument(
        "--rtk-dir",
        type=Path,
        default=Path(os.environ.get("RTK_CROSS_VERIFY_DIR", "rtk_cross_verify")),
        help="Directory containing rtk_outputs.npz and rtk_meta.json (or set RTK_CROSS_VERIFY_DIR).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for rtk_cross_verification.json when --output-json is omitted (default: <rtk-dir>).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Path to write the verification JSON report (default: <out-dir>/rtk_cross_verification.json).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to prism-ct repository root (auto-discovered by default).",
    )
    parser.add_argument(
        "--pha-path",
        type=Path,
        default=None,
        help="Path to HeadPhantom.pha (default: <repo-root>/configs/phantoms/forbild/HeadPhantom.pha).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    repo_root = discover_repo_root(args.repo_root)
    for _path in (str(repo_root / "src"), str(repo_root / "src" / "external" / "katnet")):
        if _path not in sys.path:
            sys.path.insert(0, _path)

    import research.forbild_head_3d as F3D
    import research.head_cb_closeout as C
    import research.head_cone_beam as H

    rtk_dir = args.rtk_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve() if args.out_dir is not None else rtk_dir
    out_json = (
        args.output_json.expanduser().resolve()
        if args.output_json is not None
        else out_dir / "rtk_cross_verification.json"
    )
    pha_path = (
        args.pha_path.expanduser().resolve()
        if args.pha_path is not None
        else repo_root / "configs" / "phantoms" / "forbild" / "HeadPhantom.pha"
    )

    npz = np.load(rtk_dir / "rtk_outputs.npz")
    meta = json.loads((rtk_dir / "rtk_meta.json").read_text(encoding="utf-8"))

    p_src = npz["p_src_head"]  # (8, 256, 256, 3)
    p_det = npz["p_det_head"]  # (8, 256, 256, 3)
    u_dir = npz["u_dir_head"]  # (8, 256, 256, 3)
    n_views, ny, nx, _ = p_src.shape
    n_rays = n_views * ny * nx
    p_src_flat = torch.tensor(p_src.reshape(-1, 3), dtype=torch.float64)
    p_det_flat = torch.tensor(p_det.reshape(-1, 3), dtype=torch.float64)
    u_dir_flat = torch.tensor(u_dir.reshape(-1, 3), dtype=torch.float64)

    # -------------------------------------------------------------------------
    # Sanity Check 0: Single Sphere
    # -------------------------------------------------------------------------
    sphere_metrics = compute_metrics(npz["ana_sphere"], npz["rtk_sphere"])
    print(
        f"=== Sanity 0 (Single Sphere) === "
        f"max_abs_err={sphere_metrics['max_abs_err']:.3e}, rmse={sphere_metrics['rmse']:.3e}"
    )

    # -------------------------------------------------------------------------
    # Test 1: 479-primitive 3D FORBILD head
    # -------------------------------------------------------------------------
    sha256_actual = hashlib.sha256(pha_path.read_bytes()).hexdigest()
    assert sha256_actual == F3D.EXPECTED_PHA_SHA256
    model = F3D.load_forbild_head_model(pha_path, verify_sha256=True)

    # Evaluate prism-ct fast evaluator in chunks of 65536 rays (1 view at a time)
    lw_all = np.empty((n_views, ny, nx), dtype=np.float64)
    lb_all = np.empty((n_views, ny, nx), dtype=np.float64)
    for v in range(n_views):
        ps_v = torch.tensor(p_src[v].reshape(-1, 3), dtype=torch.float64)
        ud_v = torch.tensor(u_dir[v].reshape(-1, 3), dtype=torch.float64)
        lw_v, lb_v = F3D.eval_forbild_rays_fast_torch(ps_v, ud_v, model)
        lw_all[v] = lw_v.numpy().reshape(ny, nx)
        lb_all[v] = lb_v.numpy().reshape(ny, nx)

    prism_forbild_mode1 = lw_all + F3D.FORBILD_BONE_RHO * lb_all

    # Compare vs Test 1b (exact 17-digit RTK Head) and Test 1a (RTKConsortium/Forbild copy)
    rtk_exact17 = npz["rtk_forbild_exact17"]
    rtk_official = npz["rtk_forbild_official"]

    m_exact17_all = compute_metrics(prism_forbild_mode1, rtk_exact17)
    m_official_all = compute_metrics(prism_forbild_mode1, rtk_official)
    m_rtk_off_vs_17 = compute_metrics(rtk_official, rtk_exact17)

    # Independent parser audit: account for Simon Rit's documented x<9.11 (-0.75 slab at 91.0<=x<=91.1 mm)
    c_tb = np.array([91.0, 0.0, 0.0])
    inv_a = np.array([1.0 / 42.0, 1.0 / 18.0, 1.0 / 18.0])
    os_tb = (p_src - c_tb) * inv_a
    us_tb = u_dir * inv_a
    A_tb = np.sum(us_tb * us_tb, axis=-1)
    B_tb = 2.0 * np.sum(os_tb * us_tb, axis=-1)
    Cq_tb = np.sum(os_tb * os_tb, axis=-1) - 1.0
    d_tb = B_tb * B_tb - 4.0 * A_tb * Cq_tb
    hit_tb = d_tb > 0.0
    sd_tb = np.sqrt(np.maximum(d_tb, 0.0))
    t0_tb = np.where(hit_tb, (-B_tb - sd_tb) / (2.0 * A_tb), 0.0)
    t1_tb = np.where(hit_tb, (-B_tb + sd_tb) / (2.0 * A_tb), 0.0)
    ux_tb = u_dir[..., 0]
    ox_tb = p_src[..., 0]
    par_tb = np.abs(ux_tb) < 1e-12
    safe_ux_tb = np.where(par_tb, 1.0, ux_tb)
    ta_tb = (91.0 - ox_tb) / safe_ux_tb
    tb_tb = (91.1 - ox_tb) / safe_ux_tb
    s0_tb = np.minimum(ta_tb, tb_tb)
    s1_tb = np.maximum(ta_tb, tb_tb)
    t0_s = np.where(par_tb, np.where((ox_tb >= 91.0) & (ox_tb <= 91.1), t0_tb, 0.0), np.maximum(t0_tb, s0_tb))
    t1_s = np.where(par_tb, np.where((ox_tb >= 91.0) & (ox_tb <= 91.1), t1_tb, 0.0), np.minimum(t1_tb, s1_tb))
    slab_chord_mm = np.where(hit_tb & (t1_s > t0_s), t1_s - t0_s, 0.0)
    rtk_official_slab_corrected = rtk_official + 0.75 * slab_chord_mm
    m_official_slab_corrected = compute_metrics(prism_forbild_mode1, rtk_official_slab_corrected)

    # Inner-ear subsets (rays piercing any of the 317 right-ear spheres or 144 left-ear ellipsoids)
    rtk_re = npz["rtk_right_ear"]
    rtk_le = npz["rtk_left_ear"]
    re_mask = rtk_re > 0.0
    le_mask = rtk_le > 0.0

    m_exact17_re = compute_metrics(prism_forbild_mode1, rtk_exact17, mask=re_mask)
    m_exact17_le = compute_metrics(prism_forbild_mode1, rtk_exact17, mask=le_mask)
    m_official_re = compute_metrics(prism_forbild_mode1, rtk_official, mask=re_mask)
    m_official_le = compute_metrics(prism_forbild_mode1, rtk_official, mask=le_mask)

    print(
        f"\n=== Test 1b (FORBILD 479-prim vs RTK exact17 float64, {n_rays} rays) ===\n"
        f"  FULL: rmse={m_exact17_all['rmse']:.3e}, rel_rmse={m_exact17_all['rel_rmse']:.3e}, "
        f"mae={m_exact17_all['mae']:.3e}, p99.9={m_exact17_all['p99_9']:.3e}, "
        f"p99.99={m_exact17_all['p99_99']:.3e}, max={m_exact17_all['max_abs_err']:.3e}, "
        f"<1e-4={m_exact17_all['frac_lt_1e_4']*100:.4f}%, <1e-3={m_exact17_all['frac_lt_1e_3']*100:.4f}%, "
        f"n>1e-3={m_exact17_all['n_gt_1e_3']}\n"
        f"  RIGHT-EAR ({m_exact17_re['n_rays']} rays): rmse={m_exact17_re['rmse']:.3e}, "
        f"max={m_exact17_re['max_abs_err']:.3e}, n>1e-3={m_exact17_re['n_gt_1e_3']}\n"
        f"  LEFT-EAR  ({m_exact17_le['n_rays']} rays): rmse={m_exact17_le['rmse']:.3e}, "
        f"max={m_exact17_le['max_abs_err']:.3e}, n>1e-3={m_exact17_le['n_gt_1e_3']}"
    )
    print(
        f"\n=== Test 1a (FORBILD 479-prim vs Official RTKConsortium/Forbild/Head, {n_rays} rays) ===\n"
        f"  RAW : rmse={m_official_all['rmse']:.3e}, rel_rmse={m_official_all['rel_rmse']:.3e}, "
        f"max={m_official_all['max_abs_err']:.3e}, n>1e-3={m_official_all['n_gt_1e_3']}\n"
        f"  SLAB: rmse={m_official_slab_corrected['rmse']:.3e}, "
        f"rel_rmse={m_official_slab_corrected['rel_rmse']:.3e}, "
        f"max={m_official_slab_corrected['max_abs_err']:.3e}, "
        f"n>1e-3={m_official_slab_corrected['n_gt_1e_3']}"
    )

    # Test 1c: Isolated 18 macro primitives + isolated right-ear 317 + isolated left-ear 144
    rtk_macros = npz["rtk_macros"]  # (18, 8, 256, 256)
    macro_results: list[dict[str, Any]] = []
    print("\n=== Test 1c (Isolated 18 Macro Primitives + Micro Clusters vs RTK float64) ===")
    for mi, mp in enumerate(model.macro_primitives):
        t0, t1 = F3D.ray_primitive_interval_torch(p_src_flat, u_dir_flat, mp)
        t0 = torch.clamp(t0, min=0.0)
        t1 = torch.clamp(t1, min=0.0)
        chord = torch.clamp(t1 - t0, min=0.0).numpy().reshape(n_views, ny, nx)
        mm = compute_metrics(chord, rtk_macros[mi])
        macro_results.append(
            {
                "index": mp.index,
                "name": mp.name,
                "kind": mp.kind,
                "rho": mp.rho,
                "metrics": mm,
            }
        )
        print(
            f"  Macro #{mi:2d} ({mp.name:6s}, {mp.kind:14s}): "
            f"nonzero={mm['nonzero_ref_rays']:6d}, rmse={mm['rmse']:.3e}, "
            f"max={mm['max_abs_err']:.3e}, n>1e-3={mm['n_gt_1e_3']}"
        )

    # Isolated right-ear 317 spheres chord sum
    re_t = torch.tensor(model.right_ear_spheres, dtype=torch.float64)
    prism_re_isolated = np.zeros((n_views, ny, nx), dtype=np.float64)
    for v in range(n_views):
        ps_v = torch.tensor(p_src[v].reshape(-1, 3), dtype=torch.float64)
        ud_v = torch.tensor(u_dir[v].reshape(-1, 3), dtype=torch.float64)
        dl = torch.zeros((ps_v.shape[0],), dtype=torch.float64)
        for s0 in range(0, re_t.shape[0], 64):
            blk = re_t[s0 : s0 + 64]
            oc = ps_v[:, None, :] - blk[None, :, :3]
            b_dot = torch.sum(oc * ud_v[:, None, :], dim=-1)
            c_q = torch.sum(oc * oc, dim=-1) - blk[None, :, 3] ** 2
            disc = b_dot * b_dot - c_q
            dl = dl + torch.sum(2.0 * torch.sqrt(torch.clamp(disc, min=0.0)), dim=-1)
        prism_re_isolated[v] = dl.numpy().reshape(ny, nx)
    m_re_iso = compute_metrics(prism_re_isolated, rtk_re)
    print(
        f"  Isolated Right-Ear 317 spheres: nonzero={m_re_iso['nonzero_ref_rays']:6d}, "
        f"rmse={m_re_iso['rmse']:.3e}, max={m_re_iso['max_abs_err']:.3e}, n>1e-3={m_re_iso['n_gt_1e_3']}"
    )

    # Isolated left-ear 144 ellipsoids chord sum
    le_t = torch.tensor(model.left_ear_ellipsoids, dtype=torch.float64)
    prism_le_isolated = np.zeros((n_views, ny, nx), dtype=np.float64)
    for v in range(n_views):
        ps_v = torch.tensor(p_src[v].reshape(-1, 3), dtype=torch.float64)
        ud_v = torch.tensor(u_dir[v].reshape(-1, 3), dtype=torch.float64)
        dl = torch.zeros((ps_v.shape[0],), dtype=torch.float64)
        for s0 in range(0, le_t.shape[0], 64):
            blk = le_t[s0 : s0 + 64]
            inv_axes = 1.0 / blk[None, :, 3:6]
            os_ = (ps_v[:, None, :] - blk[None, :, :3]) * inv_axes
            us_ = ud_v[:, None, :] * inv_axes
            A = torch.sum(us_ * us_, dim=-1)
            B = 2.0 * torch.sum(os_ * us_, dim=-1)
            C_q = torch.sum(os_ * os_, dim=-1) - 1.0
            disc = B * B - 4.0 * A * C_q
            dl = dl + torch.sum(torch.sqrt(torch.clamp(disc, min=0.0)) / torch.clamp(A, min=1e-15), dim=-1)
        prism_le_isolated[v] = dl.numpy().reshape(ny, nx)
    m_le_iso = compute_metrics(prism_le_isolated, rtk_le)
    print(
        f"  Isolated Left-Ear 144 ellipsoids: nonzero={m_le_iso['nonzero_ref_rays']:6d}, "
        f"rmse={m_le_iso['rmse']:.3e}, max={m_le_iso['max_abs_err']:.3e}, n>1e-3={m_le_iso['n_gt_1e_3']}"
    )

    # Forensic outlier inspection on Test 1b and Test 1a
    outliers_1b = inspect_forbild_outliers(
        F3D, prism_forbild_mode1, rtk_exact17, p_src, u_dir, model, thresh=1e-3
    )
    outliers_1a = inspect_forbild_outliers(
        F3D, prism_forbild_mode1, rtk_official, p_src, u_dir, model, thresh=1e-3
    )
    print(f"\nOutliers > 1e-3 in Test 1b (exact17): {outliers_1b['n_above_threshold']}")
    for row in outliers_1b["top_cases"][:10]:
        print(
            f"  1b {row['view_row_col']}: fast={row['prism_fast']:.6f}, "
            f"bf={row['prism_bruteforce']:.6f}, rtk={row['rtk_ref']:.6f}, "
            f"diff={row['diff_fast_minus_rtk']:+.3e}, min_ch={row['min_positive_macro_chord_mm']:.3e}, "
            f"near_x91={row['near_temporal_x91_clip']}"
        )
    print(f"\nOutliers > 1e-3 in Test 1a (official RTK Head): {outliers_1a['n_above_threshold']}")
    for row in outliers_1a["top_cases"][:10]:
        print(
            f"  1a {row['view_row_col']}: fast={row['prism_fast']:.6f}, "
            f"bf={row['prism_bruteforce']:.6f}, rtk={row['rtk_ref']:.6f}, "
            f"diff={row['diff_fast_minus_rtk']:+.3e}, min_ch={row['min_positive_macro_chord_mm']:.3e}, "
            f"near_x91={row['near_temporal_x91_clip']}"
        )

    # -------------------------------------------------------------------------
    # Test 2: 9-Component Closed-Dome Adult Neurocranium (head_cb_closeout.py)
    # -------------------------------------------------------------------------
    comps = C.build_spherical_head_phantom()
    pm = H.build_physics_model()
    mu_w70 = float(pm.mu_water_70)
    mu_b70 = float(pm.mu_bone_70)
    k_b = mu_b70 / mu_w70

    lw_cd = torch.zeros((n_rays,), dtype=torch.float64)
    lb_cd = torch.zeros((n_rays,), dtype=torch.float64)
    for comp in comps:
        ch = H.ellipsoid_chord_torch(p_src_flat, p_det_flat, comp)
        if comp.delta_water_frac != 0.0:
            lw_cd = lw_cd + comp.delta_water_frac * ch
        if comp.delta_bone_frac != 0.0:
            lb_cd = lb_cd + comp.delta_bone_frac * ch
    lw_cd_np = torch.clamp(lw_cd, min=0.0).numpy().reshape(n_views, ny, nx)
    lb_cd_np = torch.clamp(lb_cd, min=0.0).numpy().reshape(n_views, ny, nx)
    eq70_cd_np = lw_cd_np + k_b * lb_cd_np
    mu70_cd_np = mu_w70 * lw_cd_np + mu_b70 * lb_cd_np

    m_cd_eq70 = compute_metrics(eq70_cd_np, npz["rtk_cd_eq70"])
    m_cd_mu70 = compute_metrics(mu70_cd_np, npz["rtk_cd_mu70"])
    m_cd_water = compute_metrics(lw_cd_np, npz["rtk_cd_water"])
    m_cd_bone = compute_metrics(lb_cd_np, npz["rtk_cd_bone"])

    print(
        f"\n=== Test 2 (Closed-Dome 9-Ellipsoid Neurocranium, {n_rays} rays) ===\n"
        f"  eq70 (mm): rmse={m_cd_eq70['rmse']:.3e}, rel_rmse={m_cd_eq70['rel_rmse']:.3e}, "
        f"mae={m_cd_eq70['mae']:.3e}, p99.9={m_cd_eq70['p99_9']:.3e}, "
        f"p99.99={m_cd_eq70['p99_99']:.3e}, max={m_cd_eq70['max_abs_err']:.3e}, "
        f"n>1e-3={m_cd_eq70['n_gt_1e_3']}\n"
        f"  mu70     : rmse={m_cd_mu70['rmse']:.3e}, rel_rmse={m_cd_mu70['rel_rmse']:.3e}, "
        f"max={m_cd_mu70['max_abs_err']:.3e}, n>1e-3={m_cd_mu70['n_gt_1e_3']}\n"
        f"  water mm : rmse={m_cd_water['rmse']:.3e}, rel_rmse={m_cd_water['rel_rmse']:.3e}, "
        f"max={m_cd_water['max_abs_err']:.3e}, n>1e-3={m_cd_water['n_gt_1e_3']}\n"
        f"  bone  mm : rmse={m_cd_bone['rmse']:.3e}, rel_rmse={m_cd_bone['rel_rmse']:.3e}, "
        f"max={m_cd_bone['max_abs_err']:.3e}, n>1e-3={m_cd_bone['n_gt_1e_3']}"
    )

    # Check top-10 differences on Closed-Dome eq70
    cd_adiff = np.abs(eq70_cd_np - npz["rtk_cd_eq70"])
    cd_top_idx = np.argsort(cd_adiff.ravel())[::-1][:10]
    cd_top_cases = []
    for idx in cd_top_idx:
        c = np.unravel_index(int(idx), eq70_cd_np.shape)
        cd_top_cases.append(
            {
                "view_row_col": [int(c[0]), int(c[1]), int(c[2])],
                "prism_eq70": float(eq70_cd_np[c]),
                "rtk_eq70": float(npz["rtk_cd_eq70"][c]),
                "abs_err": float(cd_adiff[c]),
            }
        )

    git_status = query_git_status_short(repo_root)

    report = {
        "rtk_environment": {
            "itk_version": meta["itk_version"],
            "itk_rtk_version": meta.get("itk_rtk_version", "3.0.0"),
            "dtype": meta["rtk_dtype"],
            "geometry": {
                "gantry_angles_deg": meta["gantry_angles_deg"],
                "sid_mm": meta["sid_mm"],
                "sdd_mm": meta["sdd_mm"],
                "detector_size": meta["detector_size"],
                "detector_spacing_mm": meta["detector_spacing_mm"],
                "n_rays_total": meta["n_rays_total"],
                "half_cone_deg": meta["half_cone_deg"],
                "rotation_matrix": npz["rot_matrix"].tolist(),
            },
        },
        "prism_ct_git_status_short": git_status,
        "head_phantom_pha_sha256": sha256_actual,
        "sanity_0_single_sphere": sphere_metrics,
        "test_1_forbild_479_head": {
            "note_on_rtk_forbild_reader": (
                "RTK's rtkForbildPhantomFileReader.cxx only parses numeric literals (no C preprocessor #define "
                "or trigonometric expressions) and implements additive ray-convex projection with center-point "
                "density subtraction + explicit union=-k inclusion-exclusion (RTKConsortium/Forbild). "
                "We verified against BOTH: (1a) the RTKConsortium/Forbild copy of the head file (which uses "
                "6-decimal %+f rounding and a x<9.11 0.1 mm clip-plane workaround) AND (1b) full 17-digit "
                "float64 equivalent derived directly from prism-ct/configs/phantoms/forbild/HeadPhantom.pha "
                "(with x<9.1+1e-11 cm), PLUS (1c) all 18 macro primitives and both inner-ear clusters in isolation."
            ),
            "test_1b_vs_rtk_exact17_full": m_exact17_all,
            "test_1b_vs_rtk_exact17_right_ear_317_rays": m_exact17_re,
            "test_1b_vs_rtk_exact17_left_ear_144_rays": m_exact17_le,
            "test_1a_vs_rtk_official_head_full": m_official_all,
            "test_1a_vs_rtk_official_head_slab_corrected": m_official_slab_corrected,
            "test_1a_vs_rtk_official_head_right_ear_317_rays": m_official_re,
            "test_1a_vs_rtk_official_head_left_ear_144_rays": m_official_le,
            "rtk_official_vs_rtk_exact17_diff": m_rtk_off_vs_17,
            "test_1c_isolated_18_macro_primitives": macro_results,
            "test_1c_isolated_right_ear_317_spheres": m_re_iso,
            "test_1c_isolated_left_ear_144_ellipsoids": m_le_iso,
            "outliers_1b": outliers_1b,
            "outliers_1a": outliers_1a,
        },
        "test_2_closed_dome_9_ellipsoids": {
            "eq70_mm": m_cd_eq70,
            "mu70_line_integral": m_cd_mu70,
            "water_mm": m_cd_water,
            "bone_eq_mm": m_cd_bone,
            "top_10_cases_eq70": cd_top_cases,
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved complete JSON report to {out_json} (git status='{git_status}')")


if __name__ == "__main__":
    main()
