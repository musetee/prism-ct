"""PRISM-CT P0 Audit Fixes & P1 Peer-Review Supplement Runner.

Runs targeted, checkpoint-resumable GPU experiments to close every methodological
and statistical audit item without redundantly recomputing unchanged analytical
baselines:

  * --task p0_pwls_mono70:
      Re-run 70 keV noiseless PWLS-Huber with unified transmission weights
      W = diag(exp(-max(y, 0))) across all 12 Stage-I cells (FORBILD &
      Closed-Dome C1..C6) and both Stage-II 320-row phantoms (Gentle & Clinical
      with 1..50 convergence curves + slice snapshots), plus a C5 Closed-Dome
      uniform-vs-transmission diagnostic ablation proving the root cause of the
      former 9.24 vs 3.39 HU discrepancy.
  * --task p0_cgls_oracle:
      Trace FORBILD 320-row 120 kVp Est.-BHC vs Oracle-BHC CGLS k=1..100 curves
      (Whole-Brain RMSE, PF RMSE, Right-Ear RMSE & Pearson r) to document
      continuous-vs-discrete semi-convergence, and evaluate FORBILD Mode-2
      (NIST +1593.5 HU cortical bone) 70 keV VMI across all 6 methods.
  * --task p1_mtf_nps:
      Measure AAPM TG-233 style contrast-dependent spatial resolution (high-
      contrast +1000 HU edge MTF50 vs low-contrast +20 HU task transfer
      function TTF50 under 320-row noise, n=8 mean edge) and 2D radial NPS /
      nNPS (f_peak, f_centroid, noise SD) on Closed-Dome 320-row 120 kVp BHC
      pure-noise residuals (n=8 seeds) across all 6 methods (incl. PWLS Gentle
      & Clinical), plus spherical radial 10-90% edge width on the +20 HU
      posterior-fossa and vertex-dome hemorrhages.
  * --task p1_equal_dose:
      Run 320-row equal-dose (fixed effective mAs, I0 proportional to pitch p)
      noisy 120 kVp BHC controls at p=0.55 (I0 = 1.65e5) and p=1.35 (I0 = 4.05e5)
      matching the p=1.00 reference dose (I0 = 3.00e5) on both phantoms (n=8).
  * --task p1_stage3_50iter:
      Run Stage III full-head 200x512x512 RTX A6000 timing including directly
      measured CGLS k=50 (matching Stage II median k*=50) and PWLS-Huber 25 &
      50 iterations (eliminating linear extrapolation).
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2]
for _dir in (str(CODE / "src"), str(CODE / "src" / "external" / "katnet")):
    if _dir not in sys.path:
        sys.path.insert(0, _dir)

from evaluation.mtf import compute_edge_mtf  # noqa: E402
from evaluation.nps import compute_nps  # noqa: E402
import research.forbild_head_3d as F3D  # noqa: E402
import research.head_cb_closeout as C  # noqa: E402
import research.head_cone_beam as H  # noqa: E402
from scripts.run_head_ct_benchmark import (  # noqa: E402
    SCANNER_CONFIG,
    PhantomBundle,
    _cleanup_gpu,
    _deterministic_seed,
    _extract_vis_slices,
    _summarize_seed_metrics,
    _write_json,
    build_cell_spec,
    build_circ320_spec,
    compute_statistical_weights,
    run_stage3,
)
from solvers.cgls_baseline import reconstruct_cgls_diffct  # noqa: E402
from solvers.fs_hybrid import fuse_frequency_split_2d  # noqa: E402
from solvers.pwls_huber import reconstruct_pwls_huber_diffct  # noqa: E402

logger = logging.getLogger("prism_supplements")


# ---------------------------------------------------------------------------
# Pure helper functions (CPU-testable in unit tests)
# ---------------------------------------------------------------------------
def compute_equal_dose_i0(pitch: float, ref_i0: float = 3.0e5, ref_pitch: float = 1.0) -> float:
    """Scale per-view incident fluence proportionally to pitch to hold effective mAs (CTDIvol) constant."""
    if pitch <= 0.0 or ref_pitch <= 0.0 or ref_i0 <= 0.0:
        raise ValueError("pitch, ref_pitch, and ref_i0 must be positive.")
    return float(ref_i0) * (float(pitch) / float(ref_pitch))


def compute_radial_edge_width_10_90(
    vol_hu: np.ndarray,
    z_coord: np.ndarray,
    y_coord: np.ndarray,
    x_coord: np.ndarray,
    center_xyz_mm: tuple[float, float, float],
    radius_mm: float = 7.0,
    inner_core_mm: float = 3.5,
    outer_bg_mm: tuple[float, float] = (10.0, 14.0),
    bin_width_mm: float = 0.25,
) -> dict[str, float]:
    """Measure spherical radial ESF 10-90% transition width (mm) and contrast recovery for a lesion."""
    cx, cy, cz = map(float, center_xyz_mm)
    r_max = float(outer_bg_mm[1]) + 1.0
    zi = np.where(np.abs(z_coord - cz) <= r_max)[0]
    yi = np.where(np.abs(y_coord - cy) <= r_max)[0]
    xi = np.where(np.abs(x_coord - cx) <= r_max)[0]
    sub = np.asarray(vol_hu[np.ix_(zi, yi, xi)], dtype=np.float64)
    zz, yy, xx = np.meshgrid(z_coord[zi] - cz, y_coord[yi] - cy, x_coord[xi] - cx, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy + zz * zz)

    core_val = float(np.mean(sub[rr <= inner_core_mm]))
    bg_mask = (rr >= outer_bg_mm[0]) & (rr <= outer_bg_mm[1])
    bg_val = float(np.mean(sub[bg_mask]))
    contrast = core_val - bg_val

    edges = np.arange(0.0, outer_bg_mm[1] + bin_width_mm, bin_width_mm)
    centers = 0.5 * (edges[:-1] + edges[1:])
    prof = np.full(centers.shape, np.nan, dtype=np.float64)
    idx = np.digitize(rr.ravel(), edges) - 1
    flat = sub.ravel()
    for b in range(centers.size):
        vals = flat[idx == b]
        if vals.size:
            prof[b] = float(np.mean(vals))
    valid = np.isfinite(prof)
    if np.count_nonzero(valid) < 8 or abs(contrast) < 1e-3:
        return {
            "core_hu": core_val,
            "bg_hu": bg_val,
            "contrast_hu": contrast,
            "width_10_90_mm": float("nan"),
        }
    prof = np.interp(centers, centers[valid], prof[valid])
    norm = (prof - bg_val) / contrast  # ~1 inside core, ~0 outside
    # Restrict search around nominal sphere boundary [radius - 4, radius + 5]
    win = (centers >= max(0.0, radius_mm - 4.0)) & (centers <= radius_mm + 5.0)
    r_win = centers[win]
    n_win = norm[win]

    def _crossing(level: float) -> float:
        below = np.flatnonzero(n_win <= level)
        if not below.size or below[0] == 0:
            return float("nan")
        hi = int(below[0])
        lo = hi - 1
        y_lo, y_hi = float(n_win[lo]), float(n_win[hi])
        if abs(y_lo - y_hi) < 1e-12:
            return float(r_win[hi])
        return float(r_win[lo] + (r_win[hi] - r_win[lo]) * (y_lo - level) / (y_lo - y_hi))

    r90 = _crossing(0.90)
    r10 = _crossing(0.10)
    width = float(r10 - r90) if (math.isfinite(r10) and math.isfinite(r90) and r10 > r90) else float("nan")
    return {
        "core_hu": core_val,
        "bg_hu": bg_val,
        "contrast_hu": contrast,
        "r90_mm": r90,
        "r10_mm": r10,
        "width_10_90_mm": width,
    }


def compute_circular_radial_ttf(
    image_2d: np.ndarray,
    x_coord: np.ndarray,
    y_coord: np.ndarray,
    *,
    center_xy_mm: tuple[float, float] = (0.0, 0.0),
    radius_mm: float = 30.0,
    half_window_mm: float = 10.0,
    oversampling: int = 4,
) -> dict[str, Any]:
    """AAPM TG-233 circular-insert radial oversampled ESF -> LSF -> TTF (cycles/mm).

    Uses exact known insert center for 360-deg radial binning (immune to low-contrast
    gradient-angle fitting noise).
    """
    from evaluation.mtf import find_mtf_crossing

    img = np.asarray(image_2d, dtype=np.float64)
    dx = float(abs(x_coord[1] - x_coord[0]))
    dy = float(abs(y_coord[1] - y_coord[0]))
    cx, cy = map(float, center_xy_mm)
    yy, xx = np.meshgrid(y_coord - cy, x_coord - cx, indexing="ij")
    rr = np.hypot(xx, yy)

    r_min = max(0.0, float(radius_mm) - float(half_window_mm))
    r_max = float(radius_mm) + float(half_window_mm)
    bin_w = min(dx, dy) / float(oversampling)
    edges = np.arange(r_min, r_max + bin_w, bin_w)
    pos = 0.5 * (edges[:-1] + edges[1:])
    idx = np.digitize(rr.ravel(), edges) - 1
    flat = img.ravel()
    esf = np.full(pos.shape, np.nan, dtype=np.float64)
    for b in range(pos.size):
        vals = flat[idx == b]
        if vals.size:
            esf[b] = float(np.mean(vals))
    valid = np.isfinite(esf)
    if np.count_nonzero(valid) < 12:
        raise ValueError("Too few valid radial ESF bins")
    esf = np.interp(pos, pos[valid], esf[valid])

    # Measure 10-90% edge width from tail averages
    n_tail = max(4, pos.size // 8)
    inner_val = float(np.mean(esf[:n_tail]))
    outer_val = float(np.mean(esf[-n_tail:]))
    contrast = inner_val - outer_val
    width_10_90 = float("nan")
    if abs(contrast) > 1e-3:
        norm = (esf - outer_val) / contrast
        def _cross(lvl: float) -> float:
            b = np.flatnonzero(norm <= lvl)
            if not b.size or b[0] == 0:
                return float("nan")
            hi = int(b[0])
            lo = hi - 1
            return float(pos[lo] + (pos[hi] - pos[lo]) * (norm[lo] - lvl) / max(norm[lo] - norm[hi], 1e-12))
        r90, r10 = _cross(0.90), _cross(0.10)
        if math.isfinite(r90) and math.isfinite(r10) and r10 > r90:
            width_10_90 = float(r10 - r90)

    # Differentiate ESF -> LSF; enforce positive DC peak
    lsf = -np.gradient(esf, pos) if contrast > 0 else np.gradient(esf, pos)
    # Taper with Hann window centered on the edge to suppress tail noise
    win = np.hanning(lsf.size)
    lsf_w = lsf * win
    spec = np.abs(np.fft.rfft(lsf_w, n=max(512, lsf_w.size * 4)))
    if spec[0] <= 0.0:
        raise ValueError("Zero DC response in radial TTF")
    ttf = spec / spec[0]
    freq = np.fft.rfftfreq(max(512, lsf_w.size * 4), d=bin_w)
    return {
        "frequency": freq,
        "ttf": ttf,
        "ttf50": find_mtf_crossing(freq, ttf, 0.50),
        "ttf10": find_mtf_crossing(freq, ttf, 0.10),
        "contrast_hu": contrast,
        "width_10_90_mm": width_10_90,
    }


def build_low_contrast_ttf_phantom(contrast_hu: float = 20.0) -> list[H.CylinderComponent]:
    """Head-equivalent water cylinder (r=80 mm, +35 HU) with a central +contrast_hu cylindrical insert (r=30 mm)."""
    delta_w = float(contrast_hu) / 1000.0
    return [
        H.CylinderComponent("bg_head_cyl", (0.0, 0.0, 0.0), radius_mm=80.0, half_height_mm=42.0, delta_water_frac=1.035),
        H.CylinderComponent("lc_insert_cyl", (0.0, 0.0, 0.0), radius_mm=30.0, half_height_mm=36.0, delta_water_frac=delta_w),
    ]


# ---------------------------------------------------------------------------
# Task 1: P0 PWLS-Huber 70 keV Unified Transmission Weight Re-run
# ---------------------------------------------------------------------------
def run_p0_pwls_mono70(
    *,
    device: torch.device,
    out_dir: Path,
    smoke: bool = False,
    overwrite: bool = False,
) -> Path:
    out_json = out_dir / "p0_pwls_mono70_transmission.json"
    out_slices = out_dir / "p0_pwls_mono70_slices.npz"
    if out_json.is_file() and out_slices.is_file() and not overwrite:
        logger.info("[P0 PWLS mono70] Exists -> %s (skipping)", out_json)
        return out_json

    t0 = time.perf_counter()
    physics = H.build_physics_model()
    delta_mm_inv = float(SCANNER_CONFIG["huber_delta_hu"]) * float(physics.mu_water_70) / 1000.0
    pwls_max = 8 if smoke else int(SCANNER_CONFIG["pwls_max_iters"])
    pwls_tol = float(SCANNER_CONFIG["pwls_rel_obj_tol"])
    beta_gen = float(SCANNER_CONFIG["beta_rel_gentle"])
    beta_clin = float(SCANNER_CONFIG["beta_rel_clinical"])
    cells = ("C5",) if smoke else ("C1", "C2", "C3", "C4", "C5", "C6")

    stage1_out: dict[str, dict[str, Any]] = {"forbild": {}, "closed_dome": {}}
    stage2_out: dict[str, dict[str, Any]] = {}
    slice_pack: dict[str, np.ndarray] = {}
    diag_ablation: dict[str, Any] = {}

    for pname in ("forbild", "closed_dome"):
        bundle = PhantomBundle(pname, physics, smoke=smoke)
        for cid in cells:
            logger.info("[P0 PWLS mono70] %s %s (mode=transmission)...", pname, cid)
            spec = build_cell_spec(cid, pname, smoke=smoke)
            geom, parser = H.build_scan_geometry(spec, volume_shape=bundle.vol_shape, voxel_spacing_zyx=bundle.voxel_zyx)
            lw, lb = bundle.project(geom, device=device, sub_rays=1 if smoke else 2)
            p_mono = bundle.mono70_sinogram(lw, lb)
            mu_wfbp = H.reconstruct_stierstorfer_wfbp(p_mono, geom, device=device)[0]
            w_tx = compute_statistical_weights(p_mono, mode="transmission")

            cb_pf = bundle.rmse_callback(mode="mono70", roi_key=bundle.primary_pf_key)
            cb_wb = bundle.rmse_callback(mode="mono70", roi_key=bundle.primary_wb_key)

            mu_pc, info_pc = reconstruct_pwls_huber_diffct(
                p_mono, geom, parser, weights=w_tx, device=str(device), iterations=pwls_max,
                beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
                x0_target_grid=mu_wfbp, rel_obj_tol=pwls_tol, min_iters=5,
                iter_callback=cb_wb if cid == "C5" else cb_pf,
            )
            vol_pc = physics.mu_to_hu(mu_pc).astype(np.float32)
            sc_pc = bundle.score(vol_pc, mode="mono70")
            stage1_out[pname][cid] = {
                "pwls_huber_clinical": {
                    **sc_pc,
                    "iterations_completed": info_pc["iterations_completed"],
                    "converged_by_tol": info_pc["converged_by_tol"],
                    "final_rel_obj_change": info_pc["rel_obj_change_history"][-1] if info_pc["rel_obj_change_history"] else None,
                    "wall_sec": info_pc["wall_sec"],
                }
            }
            logger.info("  -> %s %s PWLS Clinical (tx): WB=%.2f HU, PF=%.2f HU (iters=%d)",
                        pname, cid, sc_pc["wb_rmse"], sc_pc["pf_rmse"], info_pc["iterations_completed"])

            if cid == "C5":
                mu_pg, info_pg = reconstruct_pwls_huber_diffct(
                    p_mono, geom, parser, weights=w_tx, device=str(device), iterations=pwls_max,
                    beta_rel=beta_gen, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
                    x0_target_grid=mu_wfbp, rel_obj_tol=pwls_tol, min_iters=5,
                    iter_callback=cb_wb,
                )
                vol_pg = physics.mu_to_hu(mu_pg).astype(np.float32)
                sc_pg = bundle.score(vol_pg, mode="mono70")
                stage2_out[pname] = {
                    "pwls_huber_gentle": {
                        **sc_pg,
                        "iterations_completed": info_pg["iterations_completed"],
                        "converged_by_tol": info_pg["converged_by_tol"],
                        "wall_sec": info_pg["wall_sec"],
                        "callback_wb_rmse": info_pg["callback_history"],
                        "objective_history": info_pg["objective_history"],
                    },
                    "pwls_huber_clinical": {
                        **sc_pc,
                        "iterations_completed": info_pc["iterations_completed"],
                        "converged_by_tol": info_pc["converged_by_tol"],
                        "wall_sec": info_pc["wall_sec"],
                        "callback_wb_rmse": info_pc["callback_history"],
                        "objective_history": info_pc["objective_history"],
                    },
                }
                for tag, vol in (("pwls_gentle", vol_pg), ("pwls_clinical", vol_pc)):
                    for k, arr in _extract_vis_slices(vol, pname).items():
                        slice_pack[f"{pname}__mono70__{tag}__{k}"] = arr

                if pname == "closed_dome":
                    # Diagnostic check: compare transmission vs uniform on exact same C5 70 keV sinogram
                    w_unif = compute_statistical_weights(p_mono, mode="uniform")
                    mu_u, info_u = reconstruct_pwls_huber_diffct(
                        p_mono, geom, parser, weights=w_unif, device=str(device), iterations=pwls_max,
                        beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
                        x0_target_grid=mu_wfbp, rel_obj_tol=pwls_tol, min_iters=5, iter_callback=cb_wb,
                    )
                    vol_u = physics.mu_to_hu(mu_u).astype(np.float32)
                    diag_ablation["closed_dome_c5_mono70_uniform_vs_transmission"] = {
                        "uniform": {
                            **bundle.score(vol_u, mode="mono70"),
                            "callback_wb_rmse": info_u["callback_history"],
                            "median_diag_data": info_u["median_diag_data"],
                            "beta": info_u["beta"],
                        },
                        "transmission": {
                            **sc_pc,
                            "callback_wb_rmse": info_pc["callback_history"],
                            "median_diag_data": info_pc["median_diag_data"],
                            "beta": info_pc["beta"],
                        },
                    }
                    del w_unif, mu_u, vol_u
                del mu_pg, vol_pg

            del lw, lb, p_mono, mu_wfbp, w_tx, mu_pc, vol_pc
            _cleanup_gpu()

    np.savez_compressed(out_slices, **slice_pack)
    res = {
        "task": "p0_pwls_mono70",
        "smoke": smoke,
        "weighting_mode": "transmission",
        "stage1": stage1_out,
        "stage2": stage2_out,
        "diagnostic_ablation": diag_ablation,
        "wall_sec": float(time.perf_counter() - t0),
    }
    _write_json(out_json, res)
    logger.info("[P0 PWLS mono70] Saved -> %s (%.1f s)", out_json, res["wall_sec"])
    return out_json


# ---------------------------------------------------------------------------
# Task 2: P0 FORBILD Oracle vs Est-BHC CGLS Semi-Convergence + Mode-2 70 keV
# ---------------------------------------------------------------------------
def run_p0_cgls_oracle(
    *,
    device: torch.device,
    out_dir: Path,
    smoke: bool = False,
    overwrite: bool = False,
) -> Path:
    out_json = out_dir / "p0_forbild_cgls_oracle_and_mode2.json"
    if out_json.is_file() and not overwrite:
        logger.info("[P0 CGLS Oracle] Exists -> %s (skipping)", out_json)
        return out_json

    t0 = time.perf_counter()
    physics = H.build_physics_model()
    bundle = PhantomBundle("forbild", physics, smoke=smoke)
    spec = build_cell_spec("C5", "forbild", smoke=smoke)
    circ_spec = build_circ320_spec("forbild", smoke=smoke)
    hel_geom, hel_parser = H.build_scan_geometry(spec, volume_shape=bundle.vol_shape, voxel_spacing_zyx=bundle.voxel_zyx)
    circ_geom, _ = C.build_circular_geometry(circ_spec, volume_shape=bundle.vol_shape, voxel_spacing_zyx=bundle.voxel_zyx)

    cgls_iters = 10 if smoke else int(SCANNER_CONFIG["cgls_nl_iters"])
    log_iters = None if smoke else set(range(1, 21)) | {25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100}
    sigma_wfbp = float(SCANNER_CONFIG["kat_wfbp_sigma_px"])
    dx_mm = float(bundle.voxel_zyx[2])

    lw_h, lb_h = bundle.project(hel_geom, device=device, sub_rays=1 if smoke else 2)
    lw_c, lb_c = bundle.project(circ_geom, device=device, sub_rays=1 if smoke else 2)
    p_wpc_h = physics.forward_polychromatic(lw_h, lb_h, apply_water_precorrection=True)
    p_ora_h, _ = C.apply_oracle_bhc_sinogram(p_wpc_h, lw_h, lb_h, physics)

    # Capture Exact 1-PI 2-Pass BHC sinogram
    cap: dict[str, np.ndarray] = {}

    def _kat_mu(s: np.ndarray, g: Any) -> np.ndarray:
        return C.reconstruct_katsevich_variant(s, g, variant="bicubic_centered", device=device)

    def _cap_kat(s: np.ndarray, g: Any) -> np.ndarray:
        if g is hel_geom:
            cap["g_corr"] = np.array(s, dtype=np.float32, copy=True)
        return _kat_mu(s, g)

    C.reconstruct_two_pass_bhc_with_diag(
        p_wpc_h, spec, hel_geom, hel_parser, physics, recon_fn=_cap_kat, is_circular=False,
        l_bone_true=lb_h, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
        pass1_z_half_mm=spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
    )
    sino_est_bhc = cap["g_corr"]

    def _trace_cgls(sino: np.ndarray, tag: str) -> dict[str, Any]:
        traj: dict[str, dict[str, float]] = {}

        def _cb(it: int, mu_vol: np.ndarray) -> float:
            hu = physics.mu_to_hu(mu_vol).astype(np.float32)
            sc = bundle.score(hu, mode="poly120")
            traj[str(it)] = {
                "wb_rmse": float(sc["wb_rmse"]),
                "pf_rmse": float(sc["pf_rmse"]),
                "ear_rmse": float(sc["RightEar_rmse"]),
                "ear_r": float(sc["RightEar_pearson_r"]),
            }
            return float(sc["wb_rmse"])

        mu_out, info = reconstruct_cgls_diffct(
            sino, hel_geom, hel_parser, device=str(device), iterations=cgls_iters,
            pad_z_half_mm=bundle.pad_z_half_mm, iter_callback=_cb, callback_iters=log_iters,
        )
        hu_final = physics.mu_to_hu(mu_out).astype(np.float32)
        sc_final = bundle.score(hu_final, mode="poly120")
        best_it = min(traj.keys(), key=lambda k: traj[k]["wb_rmse"]) if traj else None
        logger.info("  [CGLS %s] best_it=%s (WB=%.2f HU) -> k=%d (WB=%.2f HU, Ear_r=%.4f)",
                    tag, best_it, traj[best_it]["wb_rmse"] if best_it else -1.0,
                    cgls_iters, sc_final["wb_rmse"], sc_final["RightEar_pearson_r"])
        return {
            "trajectory": traj,
            "best_iter": int(best_it) if best_it else None,
            "best_wb_rmse": traj[best_it]["wb_rmse"] if best_it else None,
            "final_score": sc_final,
            "wall_sec": info["wall_sec"],
        }

    est_trace = _trace_cgls(sino_est_bhc, "est_bhc")
    ora_trace = _trace_cgls(p_ora_h, "oracle_bhc")

    # Mode-2 (NIST +1593.5 HU cortical bone) 70 keV VMI exact anchor across all 6 methods
    p_m2_h = (physics.mu_water_70 * lw_h + physics.mu_bone_70 * lb_h).astype(np.float32)
    p_m2_c = (physics.mu_water_70 * lw_c + physics.mu_bone_70 * lb_c).astype(np.float32)
    delta_mm_inv = float(SCANNER_CONFIG["huber_delta_hu"]) * float(physics.mu_water_70) / 1000.0
    pwls_max = 8 if smoke else int(SCANNER_CONFIG["pwls_max_iters"])
    pwls_tol = float(SCANNER_CONFIG["pwls_rel_obj_tol"])

    vol_fdk_m2 = physics.mu_to_hu(C.reconstruct_circular_fdk(p_m2_c, circ_geom, device=device)[0]).astype(np.float32)
    mu_w_m2 = H.reconstruct_stierstorfer_wfbp(p_m2_h, hel_geom, device=device)[0]
    vol_w_m2 = physics.mu_to_hu(mu_w_m2).astype(np.float32)
    vol_kf_m2 = physics.mu_to_hu(_kat_mu(p_m2_h, hel_geom)).astype(np.float32)
    vol_kw_m2 = H.apply_inplane_gaussian(vol_kf_m2, sigma_wfbp).astype(np.float32)
    vol_h_m2 = fuse_frequency_split_2d(vol_kw_m2, vol_w_m2, dx_mm)
    w_m2 = compute_statistical_weights(p_m2_h, mode="transmission")
    mu_pc_m2, _ = reconstruct_pwls_huber_diffct(
        p_m2_h, hel_geom, hel_parser, weights=w_m2, device=str(device), iterations=pwls_max,
        beta_rel=float(SCANNER_CONFIG["beta_rel_clinical"]), delta_mm_inv=delta_mm_inv,
        pad_z_half_mm=bundle.pad_z_half_mm, x0_target_grid=mu_w_m2, rel_obj_tol=pwls_tol, min_iters=5,
    )
    vol_pc_m2 = physics.mu_to_hu(mu_pc_m2).astype(np.float32)

    mode2_vmi = {
        "max_abs_diff_vs_oracle_sinogram": float(np.max(np.abs(p_m2_h.astype(np.float64) - p_ora_h.astype(np.float64)))),
        "circ_fdk": bundle.score(vol_fdk_m2, mode="poly120"),
        "helical_wfbp": bundle.score(vol_w_m2, mode="poly120"),
        "exact_1pi_fdk_matched": bundle.score(vol_kf_m2, mode="poly120"),
        "exact_1pi_wfbp_matched": bundle.score(vol_kw_m2, mode="poly120"),
        "fs_hybrid": bundle.score(vol_h_m2, mode="poly120"),
        "pwls_huber_clinical": bundle.score(vol_pc_m2, mode="poly120"),
    }

    res = {
        "task": "p0_cgls_oracle",
        "smoke": smoke,
        "cgls_est_bhc_1to100": est_trace,
        "cgls_oracle_bhc_1to100": ora_trace,
        "forbild_mode2_70kev_vmi": mode2_vmi,
        "wall_sec": float(time.perf_counter() - t0),
    }
    _write_json(out_json, res)
    logger.info("[P0 CGLS Oracle] Saved -> %s (%.1f s)", out_json, res["wall_sec"])
    return out_json


# ---------------------------------------------------------------------------
# Task 3: P1 Contrast-Dependent Resolution (MTF/TTF) & 2D Radial NPS
# ---------------------------------------------------------------------------
def run_p1_mtf_nps(
    *,
    device: torch.device,
    out_dir: Path,
    smoke: bool = False,
    overwrite: bool = False,
) -> Path:
    out_json = out_dir / "p1_mtf_ttf_and_nps.json"
    if out_json.is_file() and not overwrite:
        logger.info("[P1 MTF/NPS] Exists -> %s (skipping)", out_json)
        return out_json

    t0 = time.perf_counter()
    physics = H.build_physics_model()
    sigma_wfbp = float(SCANNER_CONFIG["kat_wfbp_sigma_px"])
    delta_mm_inv = float(SCANNER_CONFIG["huber_delta_hu"]) * float(physics.mu_water_70) / 1000.0
    pwls_max = 8 if smoke else int(SCANNER_CONFIG["pwls_max_iters"])
    pwls_tol = float(SCANNER_CONFIG["pwls_rel_obj_tol"])
    beta_gen = float(SCANNER_CONFIG["beta_rel_gentle"])
    beta_clin = float(SCANNER_CONFIG["beta_rel_clinical"])
    cgls_nl_iters = 8 if smoke else int(SCANNER_CONFIG["cgls_nl_iters"])
    cgls_noisy_iters = 6 if smoke else 50  # Stage II median k* = 50
    n_seeds = 2 if smoke else int(SCANNER_CONFIG["n_seeds"])
    i0 = float(SCANNER_CONFIG["i0_photons"])

    # ---- Part A: High-Contrast (+1000 HU) & Low-Contrast (+20 HU noisy TTF) Edge MTF50 ----
    logger.info("[P1 MTF/NPS] Part A: High-contrast (+1000 HU) & low-contrast (+20 HU) TTF50 across all 6 methods...")
    mtf_shape = (32, 160, 160) if smoke else (64, 288, 288)
    mtf_vox = (1.5, 0.75, 0.75) if smoke else (0.75, 0.75, 0.75)
    hel_spec = build_cell_spec("C5", "forbild", smoke=smoke)
    circ_spec = build_circ320_spec("forbild", smoke=smoke)
    g_h, p_h = H.build_scan_geometry(hel_spec, volume_shape=mtf_shape, voxel_spacing_zyx=mtf_vox)
    g_c, _ = C.build_circular_geometry(circ_spec, volume_shape=mtf_shape, voxel_spacing_zyx=mtf_vox)
    dx_mm = float(mtf_vox[2])
    pad_z_cyl = 36.0 if smoke else 60.0

    def _reconstruct_all_6(
        sino_c: np.ndarray,
        sino_h: np.ndarray,
        *,
        is_noisy: bool,
    ) -> dict[str, np.ndarray]:
        fov_r = 55.0 if smoke else 85.0
        fov_z = 12.0 if smoke else 20.0
        vol_fdk = physics.mu_to_hu(
            C.reconstruct_circular_fdk(sino_c, g_c, device=device, fov_check_radius_mm=fov_r, fov_check_z_half_mm=fov_z)[0]
        ).astype(np.float32)
        mu_w = H.reconstruct_stierstorfer_wfbp(
            sino_h, g_h, device=device, fov_check_radius_mm=fov_r, fov_check_z_half_mm=fov_z
        )[0]
        vol_w = physics.mu_to_hu(mu_w).astype(np.float32)
        vol_kf = physics.mu_to_hu(C.reconstruct_katsevich_variant(sino_h, g_h, variant="bicubic_centered", device=device)).astype(np.float32)
        vol_kw = H.apply_inplane_gaussian(vol_kf, sigma_wfbp).astype(np.float32)
        vol_fsh = fuse_frequency_split_2d(vol_kw, vol_w, dx_mm)
        mu_cgls, _ = reconstruct_cgls_diffct(
            sino_h, g_h, p_h, device=str(device),
            iterations=cgls_noisy_iters if is_noisy else cgls_nl_iters,
            pad_z_half_mm=pad_z_cyl,
        )
        vol_cgls = physics.mu_to_hu(mu_cgls).astype(np.float32)
        w_h = compute_statistical_weights(sino_h, mode="transmission")
        mu_pg, _ = reconstruct_pwls_huber_diffct(
            sino_h, g_h, p_h, weights=w_h, device=str(device), iterations=pwls_max,
            beta_rel=beta_gen, delta_mm_inv=delta_mm_inv, pad_z_half_mm=pad_z_cyl,
            x0_target_grid=mu_w, rel_obj_tol=pwls_tol, min_iters=5,
        )
        mu_pc, _ = reconstruct_pwls_huber_diffct(
            sino_h, g_h, p_h, weights=w_h, device=str(device), iterations=pwls_max,
            beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=pad_z_cyl,
            x0_target_grid=mu_w, rel_obj_tol=pwls_tol, min_iters=5,
        )
        return {
            "circ_fdk": vol_fdk,
            "helical_wfbp": vol_w,
            "exact_1pi_fdk_matched": vol_kf,
            "exact_1pi_wfbp_matched": vol_kw,
            "fs_hybrid": vol_fsh,
            "cgls": vol_cgls,
            "pwls_huber_gentle": physics.mu_to_hu(mu_pg).astype(np.float32),
            "pwls_huber_clinical": physics.mu_to_hu(mu_pc).astype(np.float32),
        }

    # A1: High-contrast water-air cylinder (+1000 HU, r=50 mm, noiseless; unbiased 360-deg radial ESF -> TTF)
    hc_cyl = H.build_mtf_cylinder_phantom()
    lw_hc_h, lb_hc_h = H.project_analytic_sinograms(hc_cyl, g_h, sub_rays=2, device=device, view_chunk=64)
    lw_hc_c, lb_hc_c = H.project_analytic_sinograms(hc_cyl, g_c, sub_rays=2, device=device, view_chunk=64)
    s_hc_h = (physics.mu_water_70 * lw_hc_h + physics.mu_bone_70 * lb_hc_h).astype(np.float32)
    s_hc_c = (physics.mu_water_70 * lw_hc_c + physics.mu_bone_70 * lb_hc_c).astype(np.float32)
    vols_hc = _reconstruct_all_6(s_hc_c, s_hc_h, is_noisy=False)
    nyquist_cyc_mm = float(1.0 / (2.0 * dx_mm))
    hc_ttf_radial: dict[str, dict[str, Any]] = {}
    hc_mtf: dict[str, dict[str, float]] = {}
    for mkey, vol in vols_hc.items():
        zc = vol.shape[0] // 2
        sl_avg = np.mean(vol[max(0, zc - 4):min(vol.shape[0], zc + 5)], axis=0, dtype=np.float64)
        mres = compute_circular_radial_ttf(sl_avg, g_h.x_coord, g_h.y_coord, radius_mm=50.0, half_window_mm=10.0)
        hc_ttf_radial[mkey] = {
            "ttf50_cyc_mm": float(mres["ttf50"]),
            "ttf10_cyc_mm": float(mres["ttf10"]),
            "width_10_90_mm": float(mres["width_10_90_mm"]),
            "contrast_hu": float(mres["contrast_hu"]),
            "nyquist_cyc_mm": round(nyquist_cyc_mm, 3),
            "below_nyquist": bool(float(mres["ttf50"]) <= nyquist_cyc_mm),
            "freqs_cyc_mm": [round(float(x), 5) for x in mres["frequency"] if float(x) <= 1.001],
            "ttf_vals": [
                round(float(v), 5)
                for x, v in zip(mres["frequency"], mres["ttf"])
                if float(x) <= 1.001
            ],
        }
        hc_mtf[mkey] = {
            "mtf50_cyc_mm": float(mres["ttf50"]),
            "mtf10_cyc_mm": float(mres["ttf10"]),
        }
        logger.info(
            "  [HC Radial TTF +1000 HU] %-22s TTF50=%.4f (<=Nyq:%s), 10-90%%=%.3f mm",
            mkey, mres["ttf50"], hc_ttf_radial[mkey]["below_nyquist"], mres["width_10_90_mm"],
        )
    del lw_hc_h, lb_hc_h, lw_hc_c, lb_hc_c, s_hc_h, s_hc_c, vols_hc
    _cleanup_gpu()

    # A2: Low-contrast +20 HU insert inside head-equivalent water cylinder (r=30 mm, noisy n=8 averaged per TG-233)
    lc_cyl = build_low_contrast_ttf_phantom(contrast_hu=20.0)
    lw_lc_h, lb_lc_h = H.project_analytic_sinograms(lc_cyl, g_h, sub_rays=2, device=device, view_chunk=64)
    lw_lc_c, lb_lc_c = H.project_analytic_sinograms(lc_cyl, g_c, sub_rays=2, device=device, view_chunk=64)
    s_lc_h_nl = (physics.mu_water_70 * lw_lc_h).astype(np.float32)
    s_lc_c_nl = (physics.mu_water_70 * lw_lc_c).astype(np.float32)

    # Noiseless +20 HU TTF (AAPM TG-233 360-deg radial ESF -> TTF)
    vols_lc_nl = _reconstruct_all_6(s_lc_c_nl, s_lc_h_nl, is_noisy=False)
    lc_ttf_nl: dict[str, dict[str, float]] = {}
    for mkey, vol in vols_lc_nl.items():
        zc = vol.shape[0] // 2
        sl_avg = np.mean(vol[max(0, zc - 4):min(vol.shape[0], zc + 5)], axis=0, dtype=np.float64)
        mres = compute_circular_radial_ttf(sl_avg, g_h.x_coord, g_h.y_coord, radius_mm=30.0, half_window_mm=10.0)
        lc_ttf_nl[mkey] = {
            "ttf50_cyc_mm": float(mres["ttf50"]),
            "ttf10_cyc_mm": float(mres["ttf10"]),
            "width_10_90_mm": float(mres["width_10_90_mm"]),
            "contrast_hu": float(mres["contrast_hu"]),
        }
    del vols_lc_nl
    _cleanup_gpu()

    # Noisy +20 HU TTF (average over n_seeds realizations x 9 central slices = 72 independent slices!)
    accum_lc: dict[str, np.ndarray] = {}
    for s_idx in range(n_seeds):
        s_h_n = H.add_poisson_noise_mono(s_lc_h_nl, i0=i0, seed=9100 + s_idx)
        s_c_n = H.add_poisson_noise_mono(s_lc_c_nl, i0=i0, seed=9200 + s_idx)
        vols_n = _reconstruct_all_6(s_c_n, s_h_n, is_noisy=True)
        for mkey, vol in vols_n.items():
            zc = vol.shape[0] // 2
            sl_avg = np.mean(vol[max(0, zc - 4):min(vol.shape[0], zc + 5)], axis=0, dtype=np.float64)
            accum_lc[mkey] = sl_avg if mkey not in accum_lc else (accum_lc[mkey] + sl_avg)
        del s_h_n, s_c_n, vols_n
        _cleanup_gpu()

    lc_ttf_noisy: dict[str, dict[str, Any]] = {}
    f_grid = np.linspace(0.0, 0.65, 66)
    for mkey, sl_sum in accum_lc.items():
        sl_mean = sl_sum / float(n_seeds)
        mres = compute_circular_radial_ttf(sl_mean, g_h.x_coord, g_h.y_coord, radius_mm=30.0, half_window_mm=10.0)
        curve_interp = np.interp(f_grid, mres["frequency"], mres["ttf"], left=1.0, right=0.0)
        lc_ttf_noisy[mkey] = {
            "ttf50_cyc_mm": float(mres["ttf50"]),
            "ttf10_cyc_mm": float(mres["ttf10"]),
            "width_10_90_mm": float(mres["width_10_90_mm"]),
            "contrast_hu": float(mres["contrast_hu"]),
            "ratio_vs_hc_mtf50": float(mres["ttf50"] / max(hc_mtf[mkey]["mtf50_cyc_mm"], 1e-6)),
            "frequency_cyc_mm": [round(float(x), 4) for x in f_grid],
            "ttf_curve": [round(float(x), 4) for x in curve_interp],
        }
        logger.info("  [LC TTF +20 HU noisy]  %-22s TTF50=%.4f (%.2fx HC), 10-90%%=%.2f mm, TTF10=%.4f cyc/mm",
                    mkey, mres["ttf50"], lc_ttf_noisy[mkey]["ratio_vs_hc_mtf50"], mres["width_10_90_mm"], mres["ttf10"])
    del lw_lc_h, lb_lc_h, lw_lc_c, lb_lc_c, s_lc_h_nl, s_lc_c_nl, accum_lc
    _cleanup_gpu()

    # ---- Part B: Closed-Dome 320-Row 120 kVp BHC 2D Radial NPS & Hemorrhage Radial Edge Width ----
    logger.info("[P1 MTF/NPS] Part B: Closed-Dome 320-row 120 kVp BHC 2D radial NPS + lesion edge width (n=%d)...", n_seeds)
    bundle = PhantomBundle("closed_dome", physics, smoke=smoke)
    hel_cd_spec = build_cell_spec("C5", "closed_dome", smoke=smoke)
    circ_cd_spec = build_circ320_spec("closed_dome", smoke=smoke)
    hel_geom, hel_parser = H.build_scan_geometry(hel_cd_spec, volume_shape=bundle.vol_shape, voxel_spacing_zyx=bundle.voxel_zyx)
    circ_geom, circ_parser = C.build_circular_geometry(circ_cd_spec, volume_shape=bundle.vol_shape, voxel_spacing_zyx=bundle.voxel_zyx)
    cd_dx = float(bundle.voxel_zyx[2])

    lw_h, lb_h = bundle.project(hel_geom, device=device, sub_rays=1 if smoke else 2)
    lw_c, lb_c = bundle.project(circ_geom, device=device, sub_rays=1 if smoke else 2)
    p_wpc_c = physics.forward_polychromatic(lw_c, lb_c, apply_water_precorrection=True)
    p_wpc_h = physics.forward_polychromatic(lw_h, lb_h, apply_water_precorrection=True)

    def _wfbp_mu(s: np.ndarray, g: Any) -> np.ndarray:
        return H.reconstruct_stierstorfer_wfbp(s, g, device=device)[0]

    def _kat_mu(s: np.ndarray, g: Any) -> np.ndarray:
        return C.reconstruct_katsevich_variant(s, g, variant="bicubic_centered", device=device)

    def _fdk_mu(s: np.ndarray, g: Any) -> np.ndarray:
        return C.reconstruct_circular_fdk(s, g, device=device)[0]

    def _run_cd_bhc_all6(s_c_in: np.ndarray, s_h_in: np.ndarray, *, is_noisy: bool) -> dict[str, np.ndarray]:
        mu_fdk, _ = C.reconstruct_two_pass_bhc_with_diag(
            s_c_in, circ_cd_spec, circ_geom, circ_parser, physics, recon_fn=_fdk_mu, is_circular=True,
            l_bone_true=lb_c, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
            pass1_z_half_mm=circ_cd_spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
        )
        mu_w, _ = C.reconstruct_two_pass_bhc_with_diag(
            s_h_in, hel_cd_spec, hel_geom, hel_parser, physics, recon_fn=_wfbp_mu, is_circular=False,
            l_bone_true=lb_h, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
            pass1_z_half_mm=hel_cd_spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
        )
        cap: dict[str, np.ndarray] = {}

        def _cap_k(s: np.ndarray, g: Any) -> np.ndarray:
            if g is hel_geom:
                cap["g_corr"] = np.array(s, dtype=np.float32, copy=True)
            return _kat_mu(s, g)

        mu_k, _ = C.reconstruct_two_pass_bhc_with_diag(
            s_h_in, hel_cd_spec, hel_geom, hel_parser, physics, recon_fn=_cap_k, is_circular=False,
            l_bone_true=lb_h, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
            pass1_z_half_mm=hel_cd_spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
        )
        vol_fdk = physics.mu_to_hu(mu_fdk).astype(np.float32)
        vol_w = physics.mu_to_hu(mu_w).astype(np.float32)
        vol_kf = physics.mu_to_hu(mu_k).astype(np.float32)
        vol_kw = H.apply_inplane_gaussian(vol_kf, sigma_wfbp).astype(np.float32)
        vol_fsh = fuse_frequency_split_2d(vol_kw, vol_w, cd_dx)

        sino_bhc = cap["g_corr"]
        w_s = compute_statistical_weights(sino_bhc, mode="transmission")
        mu_cgls, _ = reconstruct_cgls_diffct(
            sino_bhc, hel_geom, hel_parser, device=str(device),
            iterations=cgls_noisy_iters if is_noisy else cgls_nl_iters,
            pad_z_half_mm=bundle.pad_z_half_mm,
        )
        mu_pg, _ = reconstruct_pwls_huber_diffct(
            sino_bhc, hel_geom, hel_parser, weights=w_s, device=str(device), iterations=pwls_max,
            beta_rel=beta_gen, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
            x0_target_grid=mu_w, rel_obj_tol=pwls_tol, min_iters=5,
        )
        mu_pc, _ = reconstruct_pwls_huber_diffct(
            sino_bhc, hel_geom, hel_parser, weights=w_s, device=str(device), iterations=pwls_max,
            beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
            x0_target_grid=mu_w, rel_obj_tol=pwls_tol, min_iters=5,
        )
        return {
            "circ_fdk": vol_fdk,
            "helical_wfbp": vol_w,
            "exact_1pi_fdk_matched": vol_kf,
            "exact_1pi_wfbp_matched": vol_kw,
            "fs_hybrid": vol_fsh,
            "cgls": physics.mu_to_hu(mu_cgls).astype(np.float32),
            "pwls_huber_gentle": physics.mu_to_hu(mu_pg).astype(np.float32),
            "pwls_huber_clinical": physics.mu_to_hu(mu_pc).astype(np.float32),
        }

    nl_vols = _run_cd_bhc_all6(p_wpc_c, p_wpc_h, is_noisy=False)

    # Select strictly uniform central supratentorial brain slices z in [+10, +28] mm
    # (away from petrous z~-12, clivus z~-16, sphenoid z~-20, frontal sinus y=+66, dome bleed z=+46)
    z_sel = np.where((hel_geom.z_coord >= 10.0) & (hel_geom.z_coord <= 28.0))[0]
    if z_sel.size == 0:
        z_sel = np.array([hel_geom.z_coord.size // 2])
    # Central 64x64 ROI (48x48 mm at 0.75 mm, strictly inside |x|<=24, |y|<=24 mm brain cavity)
    ny, nx = bundle.vol_shape[1], bundle.vol_shape[2]
    roi_w = 32 if smoke else 64
    nps_roi = (nx // 2 - roi_w // 2, ny // 2 - roi_w // 2, roi_w, roi_w)

    resid_stacks: dict[str, list[np.ndarray]] = {k: [] for k in nl_vols}
    mean_noisy_vols: dict[str, np.ndarray] = {k: np.zeros_like(v, dtype=np.float64) for k, v in nl_vols.items()}

    for s_idx in range(n_seeds):
        seed_c = _deterministic_seed("closed_dome", 10, s_idx, circular=True)
        seed_h = _deterministic_seed("closed_dome", 5, s_idx, circular=False)
        p_n_c = H.add_poisson_noise_poly_120kvp(lw_c, lb_c, physics, i0=i0, seed=seed_c)
        p_n_h = H.add_poisson_noise_poly_120kvp(lw_h, lb_h, physics, i0=i0, seed=seed_h)
        n_vols = _run_cd_bhc_all6(p_n_c, p_n_h, is_noisy=True)
        for mkey, v_n in n_vols.items():
            mean_noisy_vols[mkey] += v_n.astype(np.float64) / float(n_seeds)
            diff_sl = (v_n[z_sel].astype(np.float64) - nl_vols[mkey][z_sel].astype(np.float64))
            resid_stacks[mkey].append(diff_sl)
        del p_n_c, p_n_h, n_vols
        _cleanup_gpu()

    nps_summary: dict[str, dict[str, Any]] = {}
    lesion_edge_summary: dict[str, dict[str, Any]] = {}
    for mkey in nl_vols:
        stack = np.concatenate(resid_stacks[mkey], axis=0)  # (n_seeds * n_slices, H, W)
        nps_res = compute_nps(stack, (float(bundle.voxel_zyx[1]), float(bundle.voxel_zyx[2])), nps_roi, detrend="mean", window="hann")
        finite = np.isfinite(nps_res["nps"])
        f_arr = nps_res["frequency"][finite]
        p_arr = nps_res["nps"][finite]
        nn_arr = nps_res["nnps"][finite]
        nps_summary[mkey] = {
            "n_frames": int(stack.shape[0]),
            "roi_xywh": list(nps_roi),
            "noise_std_hu": float(nps_res["noise_std"]),
            "nps_area_hu2_mm": float(nps_res["nps_area"]),
            "nps_peak_freq_cyc_mm": float(nps_res["nps_peak_frequency"]),
            "nps_centroid_freq_cyc_mm": float(nps_res["nps_centroid_frequency"]),
            "frequency_cyc_mm": [round(float(x), 4) for x in f_arr],
            "nps_hu2_mm2": [round(float(x), 4) for x in p_arr],
            "nnps_mm": [round(float(x), 4) for x in nn_arr],
        }
        pf_edge = compute_radial_edge_width_10_90(
            mean_noisy_vols[mkey], hel_geom.z_coord, hel_geom.y_coord, hel_geom.x_coord,
            center_xyz_mm=(0.0, -34.0, -10.0), radius_mm=7.0,
        )
        dome_edge = compute_radial_edge_width_10_90(
            mean_noisy_vols[mkey], hel_geom.z_coord, hel_geom.y_coord, hel_geom.x_coord,
            center_xyz_mm=(+18.0, -12.0, +46.0), radius_mm=7.0,
        )
        lesion_edge_summary[mkey] = {"pf_hemorrhage_20hu": pf_edge, "dome_hemorrhage_20hu": dome_edge}
        logger.info(
            "  [NPS+Lesion] %-22s SD=%.2f HU | f_peak=%.3f | f_cent=%.3f cyc/mm | PF 10-90%%=%.2f mm | Dome 10-90%%=%.2f mm",
            mkey, nps_res["noise_std"], nps_res["nps_peak_frequency"], nps_res["nps_centroid_frequency"],
            pf_edge["width_10_90_mm"], dome_edge["width_10_90_mm"],
        )

    res = {
        "task": "p1_mtf_nps",
        "smoke": smoke,
        "n_seeds": n_seeds,
        "high_contrast_mtf_1000hu": hc_mtf,
        "high_contrast_ttf_1000hu_radial": hc_ttf_radial,
        "low_contrast_ttf_20hu_noiseless": lc_ttf_nl,
        "low_contrast_ttf_20hu_noisy": lc_ttf_noisy,
        "closed_dome_120kvp_bhc_nps": nps_summary,
        "closed_dome_lesion_radial_edges": lesion_edge_summary,
        "wall_sec": float(time.perf_counter() - t0),
    }
    _write_json(out_json, res)
    logger.info("[P1 MTF/NPS] Saved -> %s (%.1f s)", out_json, res["wall_sec"])
    return out_json


# ---------------------------------------------------------------------------
# Task 4: P1 320-Row Equal-Dose (Fixed Effective mAs, I0 proportional to p)
# ---------------------------------------------------------------------------
def run_p1_equal_dose(
    *,
    device: torch.device,
    out_dir: Path,
    smoke: bool = False,
    overwrite: bool = False,
) -> Path:
    out_json = out_dir / "p1_equal_dose_320row.json"
    if out_json.is_file() and not overwrite:
        logger.info("[P1 Equal-Dose] Exists -> %s (skipping)", out_json)
        return out_json

    t0 = time.perf_counter()
    physics = H.build_physics_model()
    sigma_wfbp = float(SCANNER_CONFIG["kat_wfbp_sigma_px"])
    delta_mm_inv = float(SCANNER_CONFIG["huber_delta_hu"]) * float(physics.mu_water_70) / 1000.0
    n_seeds = 2 if smoke else int(SCANNER_CONFIG["n_seeds"])
    cgls_nl_iters = 8 if smoke else int(SCANNER_CONFIG["cgls_nl_iters"])
    cgls_noisy_max = 10 if smoke else int(SCANNER_CONFIG["cgls_noisy_max_iters"])
    pwls_max = 8 if smoke else int(SCANNER_CONFIG["pwls_max_iters"])
    pwls_tol = float(SCANNER_CONFIG["pwls_rel_obj_tol"])
    beta_clin = float(SCANNER_CONFIG["beta_rel_clinical"])
    ref_i0 = float(SCANNER_CONFIG["i0_photons"])

    # C5 (p=1.00, I0=3.0e5) is already equal-dose reference; run C4 (p=0.55) & C6 (p=1.35)
    cells_ed = ("C4", "C6")
    out_by_phantom: dict[str, dict[str, Any]] = {}

    for pname in ("forbild", "closed_dome"):
        bundle = PhantomBundle(pname, physics, smoke=smoke)
        dx_mm = float(bundle.voxel_zyx[2])
        out_by_phantom[pname] = {}
        for cid in cells_ed:
            spec = build_cell_spec(cid, pname, smoke=smoke)
            eq_i0 = compute_equal_dose_i0(spec.pitch_factor, ref_i0=ref_i0, ref_pitch=1.0)
            logger.info("[P1 Equal-Dose] %s %s (V=%d, p=%.2f, equal-dose I0=%.0f)...",
                        pname, cid, spec.detector_rows, spec.pitch_factor, eq_i0)
            geom, parser = H.build_scan_geometry(spec, volume_shape=bundle.vol_shape, voxel_spacing_zyx=bundle.voxel_zyx)
            lw, lb = bundle.project(geom, device=device, sub_rays=1 if smoke else 2)
            p_wpc = physics.forward_polychromatic(lw, lb, apply_water_precorrection=True)

            def _wfbp_mu(s: np.ndarray, g: Any) -> np.ndarray:
                return H.reconstruct_stierstorfer_wfbp(s, g, device=device)[0]

            def _kat_mu(s: np.ndarray, g: Any) -> np.ndarray:
                return C.reconstruct_katsevich_variant(s, g, variant="bicubic_centered", device=device)

            # Noiseless BHC references for noise-only SD
            cap_nl: dict[str, np.ndarray] = {}

            def _cap_k_nl(s: np.ndarray, g: Any) -> np.ndarray:
                if g is geom:
                    cap_nl["g_corr"] = np.array(s, dtype=np.float32, copy=True)
                return _kat_mu(s, g)

            mu_w_nl, _ = C.reconstruct_two_pass_bhc_with_diag(
                p_wpc, spec, geom, parser, physics, recon_fn=_wfbp_mu, is_circular=False,
                l_bone_true=lb, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
                pass1_z_half_mm=spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
            )
            mu_k_nl, _ = C.reconstruct_two_pass_bhc_with_diag(
                p_wpc, spec, geom, parser, physics, recon_fn=_cap_k_nl, is_circular=False,
                l_bone_true=lb, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
                pass1_z_half_mm=spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
            )
            vol_w_nl = physics.mu_to_hu(mu_w_nl).astype(np.float32)
            vol_k_nl = H.apply_inplane_gaussian(physics.mu_to_hu(mu_k_nl), sigma_wfbp).astype(np.float32)
            vol_h_nl = fuse_frequency_split_2d(vol_k_nl, vol_w_nl, dx_mm)
            sino_nl = cap_nl["g_corr"]
            w_nl = compute_statistical_weights(sino_nl, mode="transmission")
            vol_c_nl = physics.mu_to_hu(reconstruct_cgls_diffct(
                sino_nl, geom, parser, device=str(device), iterations=cgls_nl_iters, pad_z_half_mm=bundle.pad_z_half_mm
            )[0]).astype(np.float32)
            vol_p_nl = physics.mu_to_hu(reconstruct_pwls_huber_diffct(
                sino_nl, geom, parser, weights=w_nl, device=str(device), iterations=pwls_max,
                beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
                x0_target_grid=mu_w_nl, rel_obj_tol=pwls_tol, min_iters=5,
            )[0]).astype(np.float32)
            del mu_w_nl, mu_k_nl, cap_nl, sino_nl, w_nl
            _cleanup_gpu()

            noisy_lists: dict[str, list[dict[str, float]]] = {
                "helical_wfbp": [],
                "exact_1pi_wfbp_matched": [],
                "fs_hybrid": [],
                "cgls_optimal_k": [],
                "pwls_huber_clinical": [],
            }
            cgls_k_stars: list[int] = []
            cb_pf = bundle.rmse_callback(mode="poly120", roi_key=bundle.primary_pf_key)
            cell_idx = int(cid[1:])

            for s_idx in range(n_seeds):
                seed = _deterministic_seed(pname, cell_idx, s_idx, circular=False)
                p_n = H.add_poisson_noise_poly_120kvp(lw, lb, physics, i0=eq_i0, seed=seed)
                mu_w_n, _ = C.reconstruct_two_pass_bhc_with_diag(
                    p_n, spec, geom, parser, physics, recon_fn=_wfbp_mu, is_circular=False,
                    l_bone_true=lb, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
                    pass1_z_half_mm=spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
                )
                cap_n: dict[str, np.ndarray] = {}

                def _cap_k_n(s: np.ndarray, g: Any) -> np.ndarray:
                    if g is geom:
                        cap_n["g_corr"] = np.array(s, dtype=np.float32, copy=True)
                    return _kat_mu(s, g)

                mu_k_n, _ = C.reconstruct_two_pass_bhc_with_diag(
                    p_n, spec, geom, parser, physics, recon_fn=_cap_k_n, is_circular=False,
                    l_bone_true=lb, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
                    pass1_z_half_mm=spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
                )
                vol_w_n = physics.mu_to_hu(mu_w_n).astype(np.float32)
                vol_k_n = H.apply_inplane_gaussian(physics.mu_to_hu(mu_k_n), sigma_wfbp).astype(np.float32)
                vol_h_n = fuse_frequency_split_2d(vol_k_n, vol_w_n, dx_mm)

                sino_n = cap_n["g_corr"]
                w_n = compute_statistical_weights(sino_n, mode="transmission")
                mu_c_n, info_c_n = reconstruct_cgls_diffct(
                    sino_n, geom, parser, device=str(device), iterations=cgls_noisy_max,
                    pad_z_half_mm=bundle.pad_z_half_mm, iter_callback=cb_pf,
                    select_best_callback=True, early_stop_patience=None,
                )
                vol_c_n = physics.mu_to_hu(mu_c_n).astype(np.float32)
                cgls_k_stars.append(int(info_c_n["best_iter"] or info_c_n["iterations_completed"]))

                mu_p_n, _ = reconstruct_pwls_huber_diffct(
                    sino_n, geom, parser, weights=w_n, device=str(device), iterations=pwls_max,
                    beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
                    x0_target_grid=mu_w_n, rel_obj_tol=pwls_tol, min_iters=5,
                )
                vol_p_n = physics.mu_to_hu(mu_p_n).astype(np.float32)

                noisy_lists["helical_wfbp"].append(bundle.score(vol_w_n, mode="poly120", noiseless_hu=vol_w_nl))
                noisy_lists["exact_1pi_wfbp_matched"].append(bundle.score(vol_k_n, mode="poly120", noiseless_hu=vol_k_nl))
                noisy_lists["fs_hybrid"].append(bundle.score(vol_h_n, mode="poly120", noiseless_hu=vol_h_nl))
                noisy_lists["cgls_optimal_k"].append(bundle.score(vol_c_n, mode="poly120", noiseless_hu=vol_c_nl))
                noisy_lists["pwls_huber_clinical"].append(bundle.score(vol_p_n, mode="poly120", noiseless_hu=vol_p_nl))

                del p_n, mu_w_n, mu_k_n, cap_n, sino_n, w_n, vol_w_n, vol_k_n, vol_h_n, mu_c_n, vol_c_n, mu_p_n, vol_p_n
                _cleanup_gpu()

            summary = {k: _summarize_seed_metrics(v) for k, v in noisy_lists.items()}
            w_sd_pf = np.asarray([r["pf_noise_sd"] for r in noisy_lists["helical_wfbp"]])
            k_sd_pf = np.asarray([r["pf_noise_sd"] for r in noisy_lists["exact_1pi_wfbp_matched"]])
            h_sd_pf = np.asarray([r["pf_noise_sd"] for r in noisy_lists["fs_hybrid"]])
            out_by_phantom[pname][cid] = {
                "rows": spec.detector_rows,
                "pitch": spec.pitch_factor,
                "equal_dose_i0": eq_i0,
                "ref_i0_at_p1": ref_i0,
                "n_seeds": n_seeds,
                "cgls_k_stars": cgls_k_stars,
                "noise_sd_ratio_vs_wfbp": {
                    "exact_1pi_pf_ratio_mean": float(np.mean(k_sd_pf / np.maximum(w_sd_pf, 1e-6))),
                    "fs_hybrid_pf_ratio_mean": float(np.mean(h_sd_pf / np.maximum(w_sd_pf, 1e-6))),
                },
                "noisy_summary": summary,
            }
            logger.info(
                "  -> %s %s equal-dose PF RMSE: WFBP=%.2f | 1-PI=%.2f (%.2fx) | FSH=%.2f (%.2fx) | CGLS=%.2f | PWLS=%.2f",
                pname, cid,
                summary["helical_wfbp"]["pf_rmse"]["mean"],
                summary["exact_1pi_wfbp_matched"]["pf_rmse"]["mean"],
                out_by_phantom[pname][cid]["noise_sd_ratio_vs_wfbp"]["exact_1pi_pf_ratio_mean"],
                summary["fs_hybrid"]["pf_rmse"]["mean"],
                out_by_phantom[pname][cid]["noise_sd_ratio_vs_wfbp"]["fs_hybrid_pf_ratio_mean"],
                summary["cgls_optimal_k"]["pf_rmse"]["mean"],
                summary["pwls_huber_clinical"]["pf_rmse"]["mean"],
            )
            del lw, lb, p_wpc, vol_w_nl, vol_k_nl, vol_h_nl, vol_c_nl, vol_p_nl
            _cleanup_gpu()

    res = {
        "task": "p1_equal_dose",
        "smoke": smoke,
        "ref_i0_at_p1": ref_i0,
        "phantoms": out_by_phantom,
        "wall_sec": float(time.perf_counter() - t0),
    }
    _write_json(out_json, res)
    logger.info("[P1 Equal-Dose] Saved -> %s (%.1f s)", out_json, res["wall_sec"])
    return out_json


def run_b4_hc_radial_ttf(
    *,
    device: torch.device,
    out_dir: Path,
    smoke: bool = False,
    overwrite: bool = False,
) -> Path:
    """Standalone unbiased 360-deg radial-ESF +1000 HU cylinder TTF benchmark (320-row C5)."""
    import importlib.util

    out_json = out_dir / "b4_hc_radial_ttf.json"
    if out_json.is_file() and not overwrite:
        logger.info("[B4 HC Radial TTF] Exists -> %s (skipping)", out_json)
        return out_json

    t0 = time.perf_counter()
    physics = H.build_physics_model()
    hel_spec = build_cell_spec("C5", "forbild", smoke=smoke)
    circ_spec = build_circ320_spec("forbild", smoke=smoke)
    cyl_shape = (16, 128, 128) if smoke else (64, 288, 288)
    cyl_vox = (1.5, 1.5, 1.5) if smoke else (0.75, 0.75, 0.75)
    dx_mm = float(cyl_vox[2])
    nyquist_cyc_mm = float(1.0 / (2.0 * dx_mm))
    sigma_wfbp = float(SCANNER_CONFIG["kat_wfbp_sigma_px"])
    fov_r = 55.0 if smoke else 85.0
    fov_z = 12.0 if smoke else 20.0

    g_h, p_h = H.build_scan_geometry(hel_spec, volume_shape=cyl_shape, voxel_spacing_zyx=cyl_vox)
    g_c, _ = C.build_circular_geometry(circ_spec, volume_shape=cyl_shape, voxel_spacing_zyx=cyl_vox)
    hc_cyl = H.build_mtf_cylinder_phantom()
    lw_h, lb_h = H.project_analytic_sinograms(hc_cyl, g_h, sub_rays=1 if smoke else 2, device=device, view_chunk=64)
    lw_c, lb_c = H.project_analytic_sinograms(hc_cyl, g_c, sub_rays=1 if smoke else 2, device=device, view_chunk=64)
    s_h = (physics.mu_water_70 * lw_h + physics.mu_bone_70 * lb_h).astype(np.float32)
    s_c = (physics.mu_water_70 * lw_c + physics.mu_bone_70 * lb_c).astype(np.float32)

    vols: dict[str, np.ndarray] = {}
    vols["circ_fdk"] = physics.mu_to_hu(
        C.reconstruct_circular_fdk(s_c, g_c, device=device, fov_check_radius_mm=fov_r, fov_check_z_half_mm=fov_z)[0]
    ).astype(np.float32)
    mu_w = H.reconstruct_stierstorfer_wfbp(
        s_h, g_h, device=device, fov_check_radius_mm=fov_r, fov_check_z_half_mm=fov_z
    )[0]
    vols["helical_wfbp"] = physics.mu_to_hu(mu_w).astype(np.float32)
    vol_kf = physics.mu_to_hu(
        C.reconstruct_katsevich_variant(s_h, g_h, variant="bicubic_centered", device=device)
    ).astype(np.float32)
    vol_kw = H.apply_inplane_gaussian(vol_kf, sigma_wfbp).astype(np.float32)
    vols["exact_1pi_fdk_matched"] = vol_kf
    vols["exact_1pi_wfbp_matched"] = vol_kw
    vols["fs_hybrid"] = fuse_frequency_split_2d(vol_kw, vols["helical_wfbp"], dx_mm)

    has_diffct = importlib.util.find_spec("diffct") is not None
    if has_diffct:
        pad_z_cyl = 16.0 if smoke else 36.0
        delta_mm_inv = float(SCANNER_CONFIG["huber_delta_hu"]) * float(physics.mu_water_70) / 1000.0
        mu_cgls, _ = reconstruct_cgls_diffct(
            s_h, g_h, p_h, device=str(device), iterations=5 if smoke else 50, pad_z_half_mm=pad_z_cyl
        )
        vols["cgls"] = physics.mu_to_hu(mu_cgls).astype(np.float32)
        w_h = compute_statistical_weights(s_h, mode="transmission")
        for key, beta_rel in (
            ("pwls_huber_gentle", float(SCANNER_CONFIG["beta_rel_gentle"])),
            ("pwls_huber_clinical", float(SCANNER_CONFIG["beta_rel_clinical"])),
        ):
            mu_p, _ = reconstruct_pwls_huber_diffct(
                s_h, g_h, p_h, weights=w_h, device=str(device),
                iterations=6 if smoke else int(SCANNER_CONFIG["pwls_max_iters"]),
                beta_rel=beta_rel, delta_mm_inv=delta_mm_inv, pad_z_half_mm=pad_z_cyl,
                x0_target_grid=mu_w, rel_obj_tol=float(SCANNER_CONFIG["pwls_rel_obj_tol"]), min_iters=5,
            )
            vols[key] = physics.mu_to_hu(mu_p).astype(np.float32)

    methods: dict[str, dict[str, Any]] = {}
    for mkey, vol in vols.items():
        zc = vol.shape[0] // 2
        sl_avg = np.mean(vol[max(0, zc - 4):min(vol.shape[0], zc + 5)], axis=0, dtype=np.float64)
        mres = compute_circular_radial_ttf(sl_avg, g_h.x_coord, g_h.y_coord, radius_mm=50.0, half_window_mm=10.0)
        methods[mkey] = {
            "ttf50_cyc_mm": float(mres["ttf50"]),
            "ttf10_cyc_mm": float(mres["ttf10"]),
            "width_10_90_mm": float(mres["width_10_90_mm"]),
            "measured_contrast_hu": float(mres["contrast_hu"]),
            "nyquist_cyc_mm": round(nyquist_cyc_mm, 3),
            "below_nyquist": bool(float(mres["ttf50"]) <= nyquist_cyc_mm),
            "freqs_cyc_mm": [round(float(x), 5) for x in mres["frequency"] if float(x) <= 1.001],
            "ttf_vals": [
                round(float(v), 5)
                for x, v in zip(mres["frequency"], mres["ttf"])
                if float(x) <= 1.001
            ],
        }

    res = {
        "task": "b4_hc_radial_ttf",
        "smoke": smoke,
        "estimator": "compute_circular_radial_ttf (AAPM TG-233 360-deg radial oversampled ESF->LSF->TTF)",
        "diffct_available": has_diffct,
        "methods": methods,
        "wall_sec": float(time.perf_counter() - t0),
    }
    _write_json(out_json, res)
    logger.info("[B4 HC Radial TTF] Saved -> %s (%.1f s)", out_json, res["wall_sec"])
    return out_json


def main() -> int:
    ap = argparse.ArgumentParser(description="PRISM-CT Supplement & Task-Based Image Quality Runner")
    ap.add_argument(
        "--task",
        choices=("p0_pwls_mono70", "p0_cgls_oracle", "p1_mtf_nps", "p1_equal_dose", "p1_stage3_50iter", "b4_hc_radial_ttf", "all"),
        required=True,
    )
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    logger.info("Host=%s Device=%s Task=%s Smoke=%s", platform.node(), device, args.task, args.smoke)

    tasks = (
        ("p0_pwls_mono70", "p0_cgls_oracle", "p1_mtf_nps", "p1_equal_dose", "p1_stage3_50iter", "b4_hc_radial_ttf")
        if args.task == "all"
        else (args.task,)
    )
    for t in tasks:
        if t == "p0_pwls_mono70":
            run_p0_pwls_mono70(device=device, out_dir=args.out_dir, smoke=args.smoke, overwrite=args.overwrite)
        elif t == "p0_cgls_oracle":
            run_p0_cgls_oracle(device=device, out_dir=args.out_dir, smoke=args.smoke, overwrite=args.overwrite)
        elif t == "p1_mtf_nps":
            run_p1_mtf_nps(device=device, out_dir=args.out_dir, smoke=args.smoke, overwrite=args.overwrite)
        elif t == "p1_equal_dose":
            run_p1_equal_dose(device=device, out_dir=args.out_dir, smoke=args.smoke, overwrite=args.overwrite)
        elif t == "p1_stage3_50iter":
            run_stage3(device=device, gpu_id=args.gpu, out_dir=args.out_dir, smoke=args.smoke, overwrite=args.overwrite)
        elif t == "b4_hc_radial_ttf":
            run_b4_hc_radial_ttf(device=device, out_dir=args.out_dir, smoke=args.smoke, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
