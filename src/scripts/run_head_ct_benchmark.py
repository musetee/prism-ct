"""Unified Config-Driven Head CT Benchmark Runner (2 Phantoms x 6 Methods x 3 Stages).

Replaces ad-hoc per-batch benchmark scripts with one modular, checkpoint-resumable,
multi-GPU-shardable runner for the earlier geometry benchmark (docs/geometry-benchmark.md):
  * Stage I  (--task stage1): 6 helical protocols (C1..C6) x 5 helical methods
    (WFBP, Exact 1-PI, FS-Hybrid [Shechter 2004], CGLS, PWLS-Huber MBIR) on BOTH
    3D FORBILD and Closed-Dome Adult Neurocranium (70 keV + 120 kVp WPC/BHC/Oracle + n=8 noisy).
  * Stage II (--task stage2): Symmetric 320-row 6-method comparison (all 5 helical methods
    + 360-deg Curved Circular FDK, with PWLS-Huber Gentle & Clinical) on BOTH phantoms,
    logging full iterative convergence curves (CGLS 1..100 noiseless, CGLS 1..50 noisy U-curve,
    PWLS-Huber 1..50 objective/RMSE) and 2D qualitative slices for publication figures.
  * Stage III (--task stage3): Full-head clinical 200x512x512 GPU throughput & peak VRAM
    benchmark across all 6 methods on one RTX A6000 workstation GPU.
  * Axial SSP (--task ssp): Local axial SSP FWHM at z=0 & z=+45 mm across WFBP, Exact 1-PI
    (pre-center bilinear, centered bilinear, centered bicubic), FS-Hybrid, and 360-deg CircFDK,
    plus raw vs. axially matched 320-row FORBILD RMSE.

Usage (zero PYTHONPATH required):
  python src/scripts/run_head_ct_benchmark.py --task stage1 --phantom forbild --cells C1,C2,C3 --gpu 1 --out-dir DIR
  python src/scripts/run_head_ct_benchmark.py --task stage2 --phantom forbild --gpu 0 --out-dir DIR
  python src/scripts/run_head_ct_benchmark.py --task stage3 --gpu 0 --out-dir DIR
  python src/scripts/run_head_ct_benchmark.py --task ssp --gpu 2 --out-dir DIR
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import platform
import subprocess
import sys
import threading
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

import research.forbild_head_3d as F3D  # noqa: E402
import research.head_cb_closeout as C  # noqa: E402
import research.head_cone_beam as H  # noqa: E402
# Poisson inverse-variance weights: the canonical copy lives in katnet-ct.
from KatNet.baseline.recon_pwls_huber import compute_statistical_weights  # noqa: E402
from solvers.cgls_baseline import reconstruct_cgls_diffct  # noqa: E402
from solvers.fs_hybrid import fuse_frequency_split_2d  # noqa: E402
from solvers.pwls_huber import reconstruct_pwls_huber_diffct  # noqa: E402

logger = logging.getLogger("head_ct_bench")

# ---------------------------------------------------------------------------
# Single-Source-of-Truth Benchmark Configuration (shared by all stages)
# ---------------------------------------------------------------------------
SCANNER_CONFIG: dict[str, Any] = {
    "sod_mm": 595.0,
    "sdd_mm": 1085.6,
    "detector_cols": 512,
    "du_iso_mm": 0.55,
    "dv_iso_mm": 0.60,
    "views_per_turn": 1152,
    "i0_photons": 3.0e5,
    "n_seeds": 8,
    "kat_wfbp_sigma_px": 0.50,
    "huber_delta_hu": 15.0,
    "beta_rel_gentle": 2.0e-4,
    "beta_rel_clinical": 1.0e-3,
    "pwls_max_iters": 50,
    "pwls_rel_obj_tol": 1.0e-4,
    "cgls_nl_iters": 100,
    "cgls_noisy_max_iters": 50,
    "fs_hybrid_fc_cyc_mm": 0.15,
    "fs_hybrid_f_lo_cyc_mm": 0.10,
    "fs_hybrid_f_hi_cyc_mm": 0.20,
}

PHANTOM_SPECS: dict[str, dict[str, Any]] = {
    "forbild": {
        "label": "Standard 3D FORBILD Head Phantom",
        "vol_shape": (128, 352, 352),
        "voxel_zyx": (0.75, 0.75, 0.75),
        "pad_z_half_mm": 115.0,
        "pass1_z_half_mm": 114.0,
        "pass1_xy_shape": (176, 176),
        "n_turns": {"C1": 7.0, "C2": 4.5, "C3": 3.5, "C4": 3.5, "C5": 2.0, "C6": 2.0},
    },
    "closed_dome": {
        "label": "Closed-Dome Adult Neurocranium",
        "vol_shape": (224, 320, 320),
        "voxel_zyx": (0.75, 0.75, 0.75),
        "pad_z_half_mm": 84.0,
        "pass1_z_half_mm": 84.0,
        "pass1_xy_shape": (160, 160),
        "n_turns": {"C1": 10.0, "C2": 4.5, "C3": 3.5, "C4": 3.5, "C5": 2.5, "C6": 2.0},
    },
}

CELL_META: dict[str, tuple[int, int, float, bool]] = {
    # cell_id: (cell_idx, detector_rows, pitch_factor, hypothetical_design_point)
    "C1": (1, 64, 0.55, False),
    "C2": (2, 192, 0.55, False),
    "C3": (3, 192, 1.00, True),
    "C4": (4, 320, 0.55, False),
    "C5": (5, 320, 1.00, True),
    "C6": (6, 320, 1.35, True),
}

CGLS_CURVE_LOG_ITERS: set[int] = {
    1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100
}


def build_cell_spec(cell_id: str, phantom: str, *, smoke: bool = False) -> H.CellSpec:
    """Build exact CellSpec for (cell_id, phantom) from single-source config."""
    idx, rows, pitch, hypo = CELL_META[cell_id]
    p_cfg = PHANTOM_SPECS[phantom]
    if smoke:
        return H.CellSpec(
            cell_id=f"{cell_id}_SMOKE",
            cell_idx=idx,
            detector_rows=max(16, rows // 8),
            pitch_factor=pitch,
            n_turns=4.0 if cell_id == "C1" else 2.5,
            hypothetical_design_point=hypo,
            pass1_z_half_mm=84.0,
            detector_cols=128,
            views_per_turn=144,
            sod_mm=SCANNER_CONFIG["sod_mm"],
            sdd_mm=SCANNER_CONFIG["sdd_mm"],
            du_iso_mm=SCANNER_CONFIG["du_iso_mm"] * 4.0,
            dv_iso_mm=SCANNER_CONFIG["dv_iso_mm"] * 8.0,
        )
    n_turns = float(p_cfg["n_turns"][cell_id])
    pitch_mm = float(pitch) * float(rows) * float(SCANNER_CONFIG["dv_iso_mm"])
    z_travel_half = 0.5 * n_turns * pitch_mm
    # Keep Pass-1 BHC z-half strictly inside Katsevich 1-PI view support (prevents empty view range on narrow-cone C1)
    safe_p1_z = min(float(p_cfg["pass1_z_half_mm"]), max(48.0, z_travel_half - 0.85 * pitch_mm))
    if cell_id == "C5" and phantom == "forbild":
        safe_p1_z = 114.0  # Full cranial pass-1 z-coverage
    return H.CellSpec(
        cell_id=cell_id,
        cell_idx=idx,
        detector_rows=rows,
        pitch_factor=pitch,
        n_turns=n_turns,
        hypothetical_design_point=hypo,
        pass1_z_half_mm=safe_p1_z,
        detector_cols=int(SCANNER_CONFIG["detector_cols"]),
        views_per_turn=int(SCANNER_CONFIG["views_per_turn"]),
        sod_mm=float(SCANNER_CONFIG["sod_mm"]),
        sdd_mm=float(SCANNER_CONFIG["sdd_mm"]),
        du_iso_mm=float(SCANNER_CONFIG["du_iso_mm"]),
        dv_iso_mm=float(SCANNER_CONFIG["dv_iso_mm"]),
    )


def build_circ320_spec(phantom: str, *, smoke: bool = False) -> H.CellSpec:
    p_cfg = PHANTOM_SPECS[phantom]
    if smoke:
        return H.CellSpec(
            cell_id="CIRC320_SMOKE",
            cell_idx=10,
            detector_rows=40,
            pitch_factor=0.0,
            n_turns=1.0,
            hypothetical_design_point=False,
            pass1_z_half_mm=36.0,
            detector_cols=128,
            views_per_turn=144,
            sod_mm=SCANNER_CONFIG["sod_mm"],
            sdd_mm=SCANNER_CONFIG["sdd_mm"],
            du_iso_mm=SCANNER_CONFIG["du_iso_mm"] * 4.0,
            dv_iso_mm=SCANNER_CONFIG["dv_iso_mm"] * 8.0,
        )
    return H.CellSpec(
        cell_id="CIRC320",
        cell_idx=10,
        detector_rows=320,
        pitch_factor=0.0,
        n_turns=1.0,
        hypothetical_design_point=False,
        pass1_z_half_mm=float(p_cfg["pass1_z_half_mm"]),
        detector_cols=int(SCANNER_CONFIG["detector_cols"]),
        views_per_turn=int(SCANNER_CONFIG["views_per_turn"]),
        sod_mm=float(SCANNER_CONFIG["sod_mm"]),
        sdd_mm=float(SCANNER_CONFIG["sdd_mm"]),
        du_iso_mm=float(SCANNER_CONFIG["du_iso_mm"]),
        dv_iso_mm=float(SCANNER_CONFIG["dv_iso_mm"]),
    )


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False), encoding="utf-8")
    tmp.replace(path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _nvml_used_gb(gpu_id: int) -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(gpu_id)],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0]) / 1024.0
    except Exception:
        return float("nan")


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _start_watchdog(max_s: float) -> threading.Timer:
    def _boom() -> None:
        logger.error("WATCHDOG EXCEEDED %.1f s; terminating cleanly", max_s)
        os._exit(124)

    t = threading.Timer(max_s, _boom)
    t.daemon = True
    t.start()
    return t


# ---------------------------------------------------------------------------
# Unified Phantom Bundle (FORBILD & Closed-Dome)
# ---------------------------------------------------------------------------
class PhantomBundle:
    """Encapsulates phantom model, ground truths, ROI masks, projection, and scoring."""

    def __init__(self, name: str, physics: H.PhysicsModel, *, smoke: bool = False) -> None:
        self.name = name
        self.physics = physics
        self.smoke = smoke
        cfg = PHANTOM_SPECS[name]
        if smoke:
            self.vol_shape = (64, 176, 176) if name == "forbild" else (112, 160, 160)
            self.voxel_zyx = (1.5, 1.5, 1.5)
            self.pad_z_half_mm = 72.0 if name == "forbild" else 84.0
            self.pass1_xy_shape = (88, 88) if name == "forbild" else (80, 80)
            self.pass1_voxel_mm = 3.0
            sub_gt = 2
        else:
            self.vol_shape = tuple(cfg["vol_shape"])
            self.voxel_zyx = tuple(cfg["voxel_zyx"])
            self.pad_z_half_mm = float(cfg["pad_z_half_mm"])
            self.pass1_xy_shape = tuple(cfg["pass1_xy_shape"])
            self.pass1_voxel_mm = 1.5
            sub_gt = 4

        if name == "forbild":
            self.model = F3D.load_forbild_head_model()
            gt_m1_hu, gt_m2_hu = F3D.eval_forbild_ground_truth(
                self.model, physics, volume_shape=self.vol_shape, voxel_spacing_zyx=self.voxel_zyx,
                sub=sub_gt, z_chunk=16,
            )
            self.gt_mono_hu = gt_m1_hu.astype(np.float32)
            self.gt_poly_hu = gt_m2_hu.astype(np.float32)
            self.rois, self.roi_manifest = F3D.build_forbild_roi_masks(
                self.gt_mono_hu, self.model, voxel_spacing_zyx=self.voxel_zyx,
                erode_iters=1 if smoke else 3,
            )
            self.primary_pf_key = "Brain_PF_Base"
            self.primary_wb_key = "Brain_All"
        elif name == "closed_dome":
            self.model = C.build_spherical_head_phantom()
            D, Hy, Wx = self.vol_shape
            dz, dy, dx = self.voxel_zyx
            z_coord = dz * (np.arange(D, dtype=np.float64) - 0.5 * (D - 1))
            y_coord = dy * (np.arange(Hy, dtype=np.float64) - 0.5 * (Hy - 1))
            x_coord = dx * (np.arange(Wx, dtype=np.float64) - 0.5 * (Wx - 1))
            _, gt_hu, _ = H.eval_phantom_ground_truth(
                self.model, z_coord, y_coord, x_coord, physics, voxel_spacing_zyx=self.voxel_zyx, sub=sub_gt,
            )
            self.gt_mono_hu = gt_hu.astype(np.float32)
            self.gt_poly_hu = gt_hu.astype(np.float32)
            self.rois, self.roi_manifest = C.build_spherical_head_roi_masks(
                self.gt_mono_hu, z_coord, y_coord, x_coord,
                erosion_mm=1.5 if smoke else 2.25,
            )
            self.primary_pf_key = "PF"
            self.primary_wb_key = "WholeBrain"
        else:
            raise ValueError(f"Unknown phantom: {name!r}")

    def project(self, geometry: Any, *, device: torch.device, sub_rays: int = 2) -> tuple[np.ndarray, np.ndarray]:
        vram_gb = (
            float(torch.cuda.get_device_properties(device).total_memory) / (1024.0 ** 3)
            if device.type == "cuda"
            else 64.0
        )
        if self.name == "forbild":
            vc = 4 if vram_gb < 20.0 else (8 if vram_gb < 32.0 else 16)
            return F3D.project_forbild_sinograms(
                self.model, geometry, sub_rays=sub_rays, device=device, view_chunk=vc,
            )
        vc = 16 if vram_gb < 20.0 else 32
        return H.project_analytic_sinograms(
            self.model, geometry, sub_rays=sub_rays, device=device, view_chunk=vc,
        )

    def mono70_sinogram(self, lw: np.ndarray, lb: np.ndarray) -> np.ndarray:
        if self.name == "forbild":
            # Canonical Mode-1 FORBILD: bone mu = 1.800 * mu_water_70
            return (self.physics.mu_water_70 * (lw + F3D.FORBILD_BONE_RHO * lb)).astype(np.float32)
        return (self.physics.mu_water_70 * lw + self.physics.mu_bone_70 * lb).astype(np.float32)

    def score(self, vol_hu: np.ndarray, *, mode: str, noiseless_hu: np.ndarray | None = None) -> dict[str, float]:
        gt = self.gt_mono_hu if mode == "mono70" else self.gt_poly_hu
        if self.name == "forbild":
            sc = F3D.score_forbild_volume(vol_hu, gt, self.rois)
            # Unified canonical aliases + noise-only SD & CNR
            sc["wb_rmse"] = sc["Brain_All_rmse"]
            sc["pf_rmse"] = sc["Brain_PF_Base_rmse"]
            sc["offmid_rmse"] = sc["Brain_OffMid_rmse"]
            sc["offmid_bias"] = sc["Brain_OffMid_bias"]
            if noiseless_hu is not None:
                noise_only = vol_hu.astype(np.float64) - noiseless_hu.astype(np.float64)
                sc["wb_noise_sd"] = float(np.std(noise_only[self.rois["Brain_All"]], ddof=1))
                sc["pf_noise_sd"] = float(np.std(noise_only[self.rois["Brain_PF_Base"]], ddof=1))
                bg_sd = float(np.std(noise_only[self.rois["Subdural_13_BG"]], ddof=1))
                sc["subdural_bg_noise_sd"] = bg_sd
                sc["subdural_noise_cnr"] = float(abs(sc["Subdural13_contrast_hu"]) / max(bg_sd, 1e-12))
            return sc
        sc = C.score_phantom_b(vol_hu, gt, self.rois, noiseless_hu=noiseless_hu)
        sc["wb_rmse"] = sc["whole_brain_rmse"]
        sc["pf_rmse"] = sc["pf_rmse"]
        sc["offmid_rmse"] = sc["dome_rmse"]
        sc["offmid_bias"] = sc["dome_bias"]
        if noiseless_hu is not None:
            sc["wb_noise_sd"] = sc["whole_brain_sd"]
            sc["pf_noise_sd"] = sc["pf_sd"]
        return sc

    def rmse_callback(self, *, mode: str, roi_key: str) -> Any:
        gt = self.gt_mono_hu if mode == "mono70" else self.gt_poly_hu
        mask = self.rois[roi_key]
        gt_m = gt[mask].astype(np.float64)
        mu_w = float(self.physics.mu_water_70)

        def _cb(_it: int, vol_mu: np.ndarray) -> float:
            vol_hu_m = 1000.0 * (vol_mu[mask].astype(np.float64) - mu_w) / mu_w
            err = vol_hu_m - gt_m
            return float(math.sqrt(float(np.mean(err * err))))

        return _cb


def _summarize_seed_metrics(records: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    if not records:
        return {}
    keys = sorted(records[0].keys())
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([r[k] for r in records if k in r and math.isfinite(r[k])], dtype=np.float64)
        if vals.size == 0:
            continue
        out[k] = {
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "values": [float(v) for v in vals],
        }
    return out


def _deterministic_seed(phantom: str, cell_idx: int, seed_idx: int, *, circular: bool = False) -> int:
    if phantom == "forbild" and cell_idx == 5 and not circular:
        return F3D.forbild_helical_poly_seed(seed_idx)
    if phantom == "forbild" and circular:
        return F3D.forbild_circular_mono_seed(seed_idx) + 1000
    base = 70000 if phantom == "forbild" else 90000
    traj_off = 5000 if circular else 0
    return base + traj_off + 100 * int(cell_idx) + int(seed_idx)


# ---------------------------------------------------------------------------
# Stage I: 6 Helical Protocols (C1..C6) x 5 Helical Methods on Both Phantoms
# ---------------------------------------------------------------------------
def run_stage1_cell(
    bundle: PhantomBundle,
    cell_id: str,
    *,
    device: torch.device,
    gpu_id: int,
    out_dir: Path,
    smoke: bool = False,
    overwrite: bool = False,
) -> Path:
    out_json = out_dir / f"stage1_{bundle.name}_{cell_id}.json"
    if out_json.is_file() and not overwrite:
        logger.info("[Stage1 %s %s] Checkpoint exists -> %s (skipping)", bundle.name, cell_id, out_json)
        return out_json

    t_cell0 = time.perf_counter()
    physics = bundle.physics
    spec = build_cell_spec(cell_id, bundle.name, smoke=smoke)
    geom, parser = H.build_scan_geometry(spec, volume_shape=bundle.vol_shape, voxel_spacing_zyx=bundle.voxel_zyx)
    dx_mm = float(bundle.voxel_zyx[2])
    sigma_wfbp = float(SCANNER_CONFIG["kat_wfbp_sigma_px"])
    delta_mm_inv = float(SCANNER_CONFIG["huber_delta_hu"]) * float(physics.mu_water_70) / 1000.0
    n_seeds = 2 if smoke else int(SCANNER_CONFIG["n_seeds"])
    cgls_nl_iters = 8 if smoke else int(SCANNER_CONFIG["cgls_nl_iters"])
    cgls_noisy_max = 10 if smoke else int(SCANNER_CONFIG["cgls_noisy_max_iters"])
    pwls_max = 8 if smoke else int(SCANNER_CONFIG["pwls_max_iters"])
    pwls_tol = float(SCANNER_CONFIG["pwls_rel_obj_tol"])
    beta_clin = float(SCANNER_CONFIG["beta_rel_clinical"])
    # On C5, log full 1..50 U-curve without early stop; on C1..C4/C6 use patience=6 after U-valley
    cgls_patience = None if (cell_id == "C5" or smoke) else 6

    logger.info(
        "[Stage1 %s %s] Projecting analytic CSG sinograms (V=%d, p=%.2f, views=%d, shape=%s)...",
        bundle.name, cell_id, spec.detector_rows, spec.pitch_factor, geom.total_projs, bundle.vol_shape,
    )
    lw, lb = bundle.project(geom, device=device, sub_rays=1 if smoke else 2)

    def _wfbp_mu(s: np.ndarray, g: Any) -> np.ndarray:
        return H.reconstruct_stierstorfer_wfbp(s, g, device=device)[0]

    def _kat_mu(s: np.ndarray, g: Any) -> np.ndarray:
        return C.reconstruct_katsevich_variant(s, g, variant="bicubic_centered", device=device)

    # ---- A. 70 keV Noiseless (All 5 Helical Methods) ----
    logger.info("[Stage1 %s %s] 70 keV Noiseless across 5 helical methods...", bundle.name, cell_id)
    p_mono = bundle.mono70_sinogram(lw, lb)
    mu_wfbp_m1 = _wfbp_mu(p_mono, geom)
    vol_wfbp_m1 = physics.mu_to_hu(mu_wfbp_m1).astype(np.float32)

    mu_kat_m1 = _kat_mu(p_mono, geom)
    vol_kat_raw_m1 = physics.mu_to_hu(mu_kat_m1).astype(np.float32)
    vol_kat_wmat_m1 = H.apply_inplane_gaussian(vol_kat_raw_m1, sigma_wfbp).astype(np.float32)
    vol_fsh_m1 = fuse_frequency_split_2d(vol_kat_wmat_m1, vol_wfbp_m1, dx_mm)

    cb_m1_pf = bundle.rmse_callback(mode="mono70", roi_key=bundle.primary_pf_key)
    mu_cgls_m1, info_cgls_m1 = reconstruct_cgls_diffct(
        p_mono, geom, parser, device=str(device), iterations=cgls_nl_iters,
        pad_z_half_mm=bundle.pad_z_half_mm,
        iter_callback=cb_m1_pf, callback_iters=CGLS_CURVE_LOG_ITERS if not smoke else None,
    )
    vol_cgls_m1 = physics.mu_to_hu(mu_cgls_m1).astype(np.float32)

    w_m1 = compute_statistical_weights(p_mono, mode="transmission")
    mu_pwls_m1, info_pwls_m1 = reconstruct_pwls_huber_diffct(
        p_mono, geom, parser, weights=w_m1, device=str(device), iterations=pwls_max,
        beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
        x0_target_grid=mu_wfbp_m1, rel_obj_tol=pwls_tol, min_iters=5,
        iter_callback=cb_m1_pf,
    )
    vol_pwls_m1 = physics.mu_to_hu(mu_pwls_m1).astype(np.float32)

    mono70_nl = {
        "helical_wfbp": bundle.score(vol_wfbp_m1, mode="mono70"),
        "exact_1pi_fdk_matched": bundle.score(vol_kat_raw_m1, mode="mono70"),
        "exact_1pi_wfbp_matched": bundle.score(vol_kat_wmat_m1, mode="mono70"),
        "fs_hybrid": bundle.score(vol_fsh_m1, mode="mono70"),
        "cgls_converged": {
            **bundle.score(vol_cgls_m1, mode="mono70"),
            "iterations_completed": info_cgls_m1["iterations_completed"],
            "wall_sec": info_cgls_m1["wall_sec"],
            "callback_pf_rmse": info_cgls_m1["callback_history"],
        },
        "pwls_huber_clinical": {
            **bundle.score(vol_pwls_m1, mode="mono70"),
            "iterations_completed": info_pwls_m1["iterations_completed"],
            "converged_by_tol": info_pwls_m1["converged_by_tol"],
            "wall_sec": info_pwls_m1["wall_sec"],
            "callback_pf_rmse": info_pwls_m1["callback_history"],
        },
    }
    del p_mono, mu_wfbp_m1, vol_wfbp_m1, mu_kat_m1, vol_kat_raw_m1, vol_kat_wmat_m1, vol_fsh_m1
    del mu_cgls_m1, vol_cgls_m1, w_m1, mu_pwls_m1, vol_pwls_m1
    _cleanup_gpu()

    # ---- B. 120 kVp WPC (Pre-BHC), 2-Pass BHC, & Analytic-Oracle BHC (Noiseless) ----
    logger.info("[Stage1 %s %s] 120 kVp Noiseless WPC / 2-Pass BHC / Oracle BHC...", bundle.name, cell_id)
    p_wpc = physics.forward_polychromatic(lw, lb, apply_water_precorrection=True)
    # WPC (pre-BHC)
    mu_w_wpc = _wfbp_mu(p_wpc, geom)
    vol_w_wpc = physics.mu_to_hu(mu_w_wpc).astype(np.float32)
    vol_k_wpc = H.apply_inplane_gaussian(physics.mu_to_hu(_kat_mu(p_wpc, geom)), sigma_wfbp).astype(np.float32)
    vol_h_wpc = fuse_frequency_split_2d(vol_k_wpc, vol_w_wpc, dx_mm)
    mu_c_wpc, _ = reconstruct_cgls_diffct(
        p_wpc, geom, parser, device=str(device), iterations=min(cgls_nl_iters, 40),
        pad_z_half_mm=bundle.pad_z_half_mm,
    )
    w_wpc = compute_statistical_weights(p_wpc, mode="transmission")
    mu_p_wpc, _ = reconstruct_pwls_huber_diffct(
        p_wpc, geom, parser, weights=w_wpc, device=str(device), iterations=pwls_max,
        beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
        x0_target_grid=mu_w_wpc, rel_obj_tol=pwls_tol, min_iters=5,
    )
    poly120_wpc_nl = {
        "helical_wfbp": bundle.score(vol_w_wpc, mode="poly120"),
        "exact_1pi_wfbp_matched": bundle.score(vol_k_wpc, mode="poly120"),
        "fs_hybrid": bundle.score(vol_h_wpc, mode="poly120"),
        "cgls_converged": bundle.score(physics.mu_to_hu(mu_c_wpc).astype(np.float32), mode="poly120"),
        "pwls_huber_clinical": bundle.score(physics.mu_to_hu(mu_p_wpc).astype(np.float32), mode="poly120"),
    }
    del mu_w_wpc, vol_w_wpc, vol_k_wpc, vol_h_wpc, mu_c_wpc, w_wpc, mu_p_wpc
    _cleanup_gpu()

    # 2-Pass BHC (noiseless) — keep noiseless HU volumes for noise-only SD computation!
    captured_nl: dict[str, np.ndarray] = {}

    def _cap_kat_nl(s: np.ndarray, g: Any) -> np.ndarray:
        if g is geom:
            captured_nl["g_corr"] = np.array(s, dtype=np.float32, copy=True)
        return _kat_mu(s, g)

    mu_w_bhc_nl, diag_w_bhc = C.reconstruct_two_pass_bhc_with_diag(
        p_wpc, spec, geom, parser, physics, recon_fn=_wfbp_mu, is_circular=False,
        l_bone_true=lb, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
        pass1_z_half_mm=spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
    )
    mu_k_bhc_nl, diag_k_bhc = C.reconstruct_two_pass_bhc_with_diag(
        p_wpc, spec, geom, parser, physics, recon_fn=_cap_kat_nl, is_circular=False,
        l_bone_true=lb, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
        pass1_z_half_mm=spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
    )
    vol_w_bhc_nl = physics.mu_to_hu(mu_w_bhc_nl).astype(np.float32)
    vol_k_bhc_raw_nl = physics.mu_to_hu(mu_k_bhc_nl).astype(np.float32)
    vol_k_bhc_nl = H.apply_inplane_gaussian(vol_k_bhc_raw_nl, sigma_wfbp).astype(np.float32)
    vol_h_bhc_nl = fuse_frequency_split_2d(vol_k_bhc_nl, vol_w_bhc_nl, dx_mm)

    sino_bhc_nl = captured_nl["g_corr"]
    w_bhc_nl = compute_statistical_weights(sino_bhc_nl, mode="transmission")
    mu_c_bhc_nl, info_c_bhc_nl = reconstruct_cgls_diffct(
        sino_bhc_nl, geom, parser, device=str(device), iterations=cgls_nl_iters,
        pad_z_half_mm=bundle.pad_z_half_mm,
    )
    vol_c_bhc_nl = physics.mu_to_hu(mu_c_bhc_nl).astype(np.float32)
    mu_p_bhc_nl, info_p_bhc_nl = reconstruct_pwls_huber_diffct(
        sino_bhc_nl, geom, parser, weights=w_bhc_nl, device=str(device), iterations=pwls_max,
        beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
        x0_target_grid=mu_w_bhc_nl, rel_obj_tol=pwls_tol, min_iters=5,
    )
    vol_p_bhc_nl = physics.mu_to_hu(mu_p_bhc_nl).astype(np.float32)

    poly120_bhc_nl = {
        "helical_wfbp": bundle.score(vol_w_bhc_nl, mode="poly120"),
        "exact_1pi_fdk_matched": bundle.score(vol_k_bhc_raw_nl, mode="poly120"),
        "exact_1pi_wfbp_matched": bundle.score(vol_k_bhc_nl, mode="poly120"),
        "fs_hybrid": bundle.score(vol_h_bhc_nl, mode="poly120"),
        "cgls_converged": {
            **bundle.score(vol_c_bhc_nl, mode="poly120"),
            "iterations_completed": info_c_bhc_nl["iterations_completed"],
        },
        "pwls_huber_clinical": {
            **bundle.score(vol_p_bhc_nl, mode="poly120"),
            "iterations_completed": info_p_bhc_nl["iterations_completed"],
            "converged_by_tol": info_p_bhc_nl["converged_by_tol"],
        },
        "bhc_diag_wfbp": diag_w_bhc,
        "bhc_diag_kat": diag_k_bhc,
    }

    # Analytic-Oracle BHC (noiseless) on C3 & C5 (the wide-cone decoupling anchors in Fig 2B)
    poly120_oracle_nl: dict[str, Any] = {}
    if cell_id in ("C3", "C5"):
        p_ora, _ = C.apply_oracle_bhc_sinogram(p_wpc, lw, lb, physics)
        mu_wo = _wfbp_mu(p_ora, geom)
        vol_wo = physics.mu_to_hu(mu_wo).astype(np.float32)
        vol_ko = H.apply_inplane_gaussian(physics.mu_to_hu(_kat_mu(p_ora, geom)), sigma_wfbp).astype(np.float32)
        vol_ho = fuse_frequency_split_2d(vol_ko, vol_wo, dx_mm)
        mu_co, _ = reconstruct_cgls_diffct(
            p_ora, geom, parser, device=str(device), iterations=cgls_nl_iters, pad_z_half_mm=bundle.pad_z_half_mm,
        )
        w_ora = compute_statistical_weights(p_ora, mode="transmission")
        mu_po, _ = reconstruct_pwls_huber_diffct(
            p_ora, geom, parser, weights=w_ora, device=str(device), iterations=pwls_max,
            beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
            x0_target_grid=mu_wo, rel_obj_tol=pwls_tol, min_iters=5,
        )
        poly120_oracle_nl = {
            "helical_wfbp": bundle.score(vol_wo, mode="poly120"),
            "exact_1pi_wfbp_matched": bundle.score(vol_ko, mode="poly120"),
            "fs_hybrid": bundle.score(vol_ho, mode="poly120"),
            "cgls_converged": bundle.score(physics.mu_to_hu(mu_co).astype(np.float32), mode="poly120"),
            "pwls_huber_clinical": bundle.score(physics.mu_to_hu(mu_po).astype(np.float32), mode="poly120"),
        }
        del p_ora, mu_wo, vol_wo, vol_ko, vol_ho, mu_co, w_ora, mu_po

    del p_wpc, captured_nl, sino_bhc_nl, w_bhc_nl, mu_w_bhc_nl, mu_k_bhc_nl, mu_c_bhc_nl, mu_p_bhc_nl
    _cleanup_gpu()

    # ---- C. 120 kVp 2-Pass BHC Noisy (n_seeds paired seeds, all 5 helical methods) ----
    logger.info("[Stage1 %s %s] 120 kVp BHC Noisy (n=%d seeds) across 5 helical methods...", bundle.name, cell_id, n_seeds)
    partial_json = out_json.with_suffix(".partial.json")
    noisy_lists: dict[str, list[dict[str, float]]] = {
        "helical_wfbp": [],
        "exact_1pi_wfbp_matched": [],
        "fs_hybrid": [],
        "cgls_optimal_k": [],
        "pwls_huber_clinical": [],
    }
    cgls_k_stars: list[int] = []
    cgls_curves_noisy: list[dict[int, float]] = []
    pwls_iters_used: list[int] = []
    start_s_idx = 0
    if partial_json.is_file() and not smoke:
        try:
            pdata = json.loads(partial_json.read_text(encoding="utf-8"))
            if pdata.get("phantom") == bundle.name and pdata.get("cell_id") == cell_id:
                noisy_lists = pdata["noisy_lists"]
                cgls_k_stars = list(pdata["cgls_k_stars"])
                cgls_curves_noisy = [{int(k): float(v) for k, v in d.items()} for d in pdata["cgls_curves_noisy"]]
                pwls_iters_used = list(pdata["pwls_iters_used"])
                start_s_idx = len(noisy_lists["helical_wfbp"])
                logger.info("[Stage1 %s %s] Resuming noisy seeds from %d/%d (%s)", bundle.name, cell_id, start_s_idx, n_seeds, partial_json)
        except Exception as exc:
            logger.warning("[Stage1 %s %s] Ignoring unreadable partial checkpoint %s: %s", bundle.name, cell_id, partial_json, exc)
    cb_p2_pf = bundle.rmse_callback(mode="poly120", roi_key=bundle.primary_pf_key)

    for s_idx in range(start_s_idx, n_seeds):
        seed = _deterministic_seed(bundle.name, spec.cell_idx, s_idx, circular=False)
        p_noisy_wpc = H.add_poisson_noise_poly_120kvp(
            lw, lb, physics, i0=float(SCANNER_CONFIG["i0_photons"]), seed=seed,
        )
        mu_w_n, _ = C.reconstruct_two_pass_bhc_with_diag(
            p_noisy_wpc, spec, geom, parser, physics, recon_fn=_wfbp_mu, is_circular=False,
            l_bone_true=lb, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
            pass1_z_half_mm=spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
        )
        cap_n: dict[str, np.ndarray] = {}

        def _cap_kat_n(s: np.ndarray, g: Any) -> np.ndarray:
            if g is geom:
                cap_n["g_corr"] = np.array(s, dtype=np.float32, copy=True)
            return _kat_mu(s, g)

        mu_k_n, _ = C.reconstruct_two_pass_bhc_with_diag(
            p_noisy_wpc, spec, geom, parser, physics, recon_fn=_cap_kat_n, is_circular=False,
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
            pad_z_half_mm=bundle.pad_z_half_mm,
            iter_callback=cb_p2_pf, select_best_callback=True,
            early_stop_patience=None, min_iters=4,
        )
        vol_c_n = physics.mu_to_hu(mu_c_n).astype(np.float32)
        cgls_k_stars.append(int(info_c_n["best_iter"] or info_c_n["iterations_completed"]))
        cgls_curves_noisy.append(info_c_n["callback_history"])

        mu_p_n, info_p_n = reconstruct_pwls_huber_diffct(
            sino_n, geom, parser, weights=w_n, device=str(device), iterations=pwls_max,
            beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
            x0_target_grid=mu_w_n, rel_obj_tol=pwls_tol, min_iters=5,
        )
        vol_p_n = physics.mu_to_hu(mu_p_n).astype(np.float32)
        pwls_iters_used.append(int(info_p_n["iterations_completed"]))

        noisy_lists["helical_wfbp"].append(bundle.score(vol_w_n, mode="poly120", noiseless_hu=vol_w_bhc_nl))
        noisy_lists["exact_1pi_wfbp_matched"].append(bundle.score(vol_k_n, mode="poly120", noiseless_hu=vol_k_bhc_nl))
        noisy_lists["fs_hybrid"].append(bundle.score(vol_h_n, mode="poly120", noiseless_hu=vol_h_bhc_nl))
        noisy_lists["cgls_optimal_k"].append(bundle.score(vol_c_n, mode="poly120", noiseless_hu=vol_c_bhc_nl))
        noisy_lists["pwls_huber_clinical"].append(bundle.score(vol_p_n, mode="poly120", noiseless_hu=vol_p_bhc_nl))

        logger.info(
            "  [seed %d/%d] PF RMSE: WFBP=%.2f | Kat=%.2f | FSH=%.2f | CGLS(k*=%d)=%.2f | PWLS(%d)=%.2f",
            s_idx + 1, n_seeds,
            noisy_lists["helical_wfbp"][-1]["pf_rmse"],
            noisy_lists["exact_1pi_wfbp_matched"][-1]["pf_rmse"],
            noisy_lists["fs_hybrid"][-1]["pf_rmse"],
            cgls_k_stars[-1], noisy_lists["cgls_optimal_k"][-1]["pf_rmse"],
            pwls_iters_used[-1], noisy_lists["pwls_huber_clinical"][-1]["pf_rmse"],
        )
        del p_noisy_wpc, mu_w_n, mu_k_n, cap_n, sino_n, w_n, vol_w_n, vol_k_n, vol_h_n, mu_c_n, vol_c_n, mu_p_n, vol_p_n
        _cleanup_gpu()
        if not smoke:
            _write_json(partial_json, {
                "phantom": bundle.name,
                "cell_id": cell_id,
                "noisy_lists": noisy_lists,
                "cgls_k_stars": cgls_k_stars,
                "cgls_curves_noisy": cgls_curves_noisy,
                "pwls_iters_used": pwls_iters_used,
            })

    # Noise SD ratios relative to WFBP (for Fig 2C)
    wfbp_sd_arr = np.array([r["pf_noise_sd"] for r in noisy_lists["helical_wfbp"]], dtype=np.float64)
    kat_sd_arr = np.array([r["pf_noise_sd"] for r in noisy_lists["exact_1pi_wfbp_matched"]], dtype=np.float64)
    fsh_sd_arr = np.array([r["pf_noise_sd"] for r in noisy_lists["fs_hybrid"]], dtype=np.float64)

    result = {
        "task": "stage1",
        "phantom": bundle.name,
        "cell_id": cell_id,
        "detector_rows": spec.detector_rows,
        "pitch_factor": spec.pitch_factor,
        "half_cone_deg": spec.half_cone_deg,
        "n_turns": spec.n_turns,
        "total_views": int(geom.total_projs),
        "smoke": smoke,
        "config": SCANNER_CONFIG,
        "mono70_noiseless": mono70_nl,
        "poly120_wpc_noiseless": poly120_wpc_nl,
        "poly120_bhc_noiseless": poly120_bhc_nl,
        "poly120_oracle_noiseless": poly120_oracle_nl,
        "poly120_bhc_noisy_summary": {k: _summarize_seed_metrics(v) for k, v in noisy_lists.items()},
        "noise_sd_ratio_vs_wfbp": {
            "exact_1pi_pf_ratio_mean": float(np.mean(kat_sd_arr / np.maximum(wfbp_sd_arr, 1e-12))),
            "fs_hybrid_pf_ratio_mean": float(np.mean(fsh_sd_arr / np.maximum(wfbp_sd_arr, 1e-12))),
            "exact_1pi_wb_ratio_mean": float(
                np.mean(
                    np.array([r["wb_noise_sd"] for r in noisy_lists["exact_1pi_wfbp_matched"]])
                    / np.maximum(np.array([r["wb_noise_sd"] for r in noisy_lists["helical_wfbp"]]), 1e-12)
                )
            ),
            "fs_hybrid_wb_ratio_mean": float(
                np.mean(
                    np.array([r["wb_noise_sd"] for r in noisy_lists["fs_hybrid"]])
                    / np.maximum(np.array([r["wb_noise_sd"] for r in noisy_lists["helical_wfbp"]]), 1e-12)
                )
            ),
        },
        "cgls_noisy_k_stars": cgls_k_stars,
        "cgls_noisy_k_star_median": int(np.median(cgls_k_stars)),
        "cgls_noisy_curves_pf_rmse": cgls_curves_noisy,
        "pwls_noisy_iters_used": pwls_iters_used,
        "paired_cis_pf_rmse": {
            "wfbp_minus_exact1pi": H.paired_t_and_bootstrap_ci(
                np.asarray([r["pf_rmse"] for r in noisy_lists["helical_wfbp"]])
                - np.asarray([r["pf_rmse"] for r in noisy_lists["exact_1pi_wfbp_matched"]]),
                bootstrap_seed=101,
            ),
            "wfbp_minus_fshybrid": H.paired_t_and_bootstrap_ci(
                np.asarray([r["pf_rmse"] for r in noisy_lists["helical_wfbp"]])
                - np.asarray([r["pf_rmse"] for r in noisy_lists["fs_hybrid"]]),
                bootstrap_seed=102,
            ),
            "exact1pi_minus_pwls_clinical": H.paired_t_and_bootstrap_ci(
                np.asarray([r["pf_rmse"] for r in noisy_lists["exact_1pi_wfbp_matched"]])
                - np.asarray([r["pf_rmse"] for r in noisy_lists["pwls_huber_clinical"]]),
                bootstrap_seed=103,
            ),
        },
        "wall_sec": float(time.perf_counter() - t_cell0),
    }
    _write_json(out_json, result)
    if partial_json.is_file():
        partial_json.unlink()
    logger.info("[Stage1 %s %s] Done in %.1f s -> %s", bundle.name, cell_id, result["wall_sec"], out_json)
    return out_json


# ---------------------------------------------------------------------------
# Stage II: Symmetric 320-Row 6-Method Comparison + Convergence Curves + Visuals
# ---------------------------------------------------------------------------
def _extract_vis_slices(vol: np.ndarray, phantom: str) -> dict[str, np.ndarray]:
    nz, ny, nx = vol.shape
    z0 = nz // 2
    y0 = ny // 2
    x0 = nx // 2
    if phantom == "forbild":
        z_off = min(nz - 1, int(round(nz // 2 + 36.0 / (0.75 if nz > 64 else 1.5))))
        return {
            "ax_z0": vol[z0].astype(np.float32),
            "ax_zoff": vol[z_off].astype(np.float32),
            "cor_y0": vol[:, y0, :].astype(np.float32),
            "sag_x0": vol[:, :, x0].astype(np.float32),
        }
    dz = 0.75 if nz > 64 else 1.5
    z_m10 = max(0, int(round(nz // 2 - 10.0 / dz)))
    z_p46 = min(nz - 1, int(round(nz // 2 + 46.0 / dz)))
    return {
        "ax_zm10": vol[z_m10].astype(np.float32),
        "ax_z0": vol[z0].astype(np.float32),
        "ax_zp46": vol[z_p46].astype(np.float32),
        "cor_y0": vol[:, y0, :].astype(np.float32),
        "sag_x0": vol[:, :, x0].astype(np.float32),
    }


def run_stage2(
    bundle: PhantomBundle,
    *,
    device: torch.device,
    gpu_id: int,
    out_dir: Path,
    smoke: bool = False,
    overwrite: bool = False,
) -> Path:
    out_json = out_dir / f"stage2_{bundle.name}.json"
    out_slices = out_dir / f"stage2_{bundle.name}_slices.npz"
    if out_json.is_file() and out_slices.is_file() and not overwrite:
        logger.info("[Stage2 %s] Checkpoint exists -> %s (skipping)", bundle.name, out_json)
        return out_json

    t0_all = time.perf_counter()
    physics = bundle.physics
    hel_spec = build_cell_spec("C5", bundle.name, smoke=smoke)
    circ_spec = build_circ320_spec(bundle.name, smoke=smoke)
    hel_geom, hel_parser = H.build_scan_geometry(hel_spec, volume_shape=bundle.vol_shape, voxel_spacing_zyx=bundle.voxel_zyx)
    circ_geom, circ_parser = C.build_circular_geometry(circ_spec, volume_shape=bundle.vol_shape, voxel_spacing_zyx=bundle.voxel_zyx)

    dx_mm = float(bundle.voxel_zyx[2])
    sigma_wfbp = float(SCANNER_CONFIG["kat_wfbp_sigma_px"])
    delta_mm_inv = float(SCANNER_CONFIG["huber_delta_hu"]) * float(physics.mu_water_70) / 1000.0
    n_seeds = 2 if smoke else int(SCANNER_CONFIG["n_seeds"])
    cgls_nl_iters = 8 if smoke else int(SCANNER_CONFIG["cgls_nl_iters"])
    cgls_noisy_max = 10 if smoke else int(SCANNER_CONFIG["cgls_noisy_max_iters"])
    pwls_max = 8 if smoke else int(SCANNER_CONFIG["pwls_max_iters"])
    pwls_tol = float(SCANNER_CONFIG["pwls_rel_obj_tol"])
    beta_gen = float(SCANNER_CONFIG["beta_rel_gentle"])
    beta_clin = float(SCANNER_CONFIG["beta_rel_clinical"])

    logger.info("[Stage2 %s] Projecting Helical C5 (%d views) & Circular 360 (%d views)...",
                bundle.name, hel_geom.total_projs, circ_geom.total_projs)
    lw_h, lb_h = bundle.project(hel_geom, device=device, sub_rays=1 if smoke else 2)
    lw_c, lb_c = bundle.project(circ_geom, device=device, sub_rays=1 if smoke else 2)

    def _wfbp_mu(s: np.ndarray, g: Any) -> np.ndarray:
        return H.reconstruct_stierstorfer_wfbp(s, g, device=device)[0]

    def _kat_mu(s: np.ndarray, g: Any) -> np.ndarray:
        return C.reconstruct_katsevich_variant(s, g, variant="bicubic_centered", device=device)

    def _fdk_mu(s: np.ndarray, g: Any) -> np.ndarray:
        return C.reconstruct_circular_fdk(s, g, device=device)[0]

    slice_pack: dict[str, np.ndarray] = {}
    for k, arr in _extract_vis_slices(bundle.gt_mono_hu, bundle.name).items():
        slice_pack[f"gt_mono70__{k}"] = arr
    for k, arr in _extract_vis_slices(bundle.gt_poly_hu, bundle.name).items():
        slice_pack[f"gt_poly120__{k}"] = arr

    # ---- 1. 70 keV Noiseless (All 6 Methods + Convergence Curves) ----
    logger.info("[Stage2 %s] 70 keV Noiseless across all 6 methods...", bundle.name)
    p_m1_c = bundle.mono70_sinogram(lw_c, lb_c)
    p_m1_h = bundle.mono70_sinogram(lw_h, lb_h)

    vol_fdk_m1 = physics.mu_to_hu(_fdk_mu(p_m1_c, circ_geom)).astype(np.float32)
    mu_wfbp_m1 = _wfbp_mu(p_m1_h, hel_geom)
    vol_wfbp_m1 = physics.mu_to_hu(mu_wfbp_m1).astype(np.float32)
    vol_kat_fdk_m1 = physics.mu_to_hu(_kat_mu(p_m1_h, hel_geom)).astype(np.float32)
    vol_kat_wmat_m1 = H.apply_inplane_gaussian(vol_kat_fdk_m1, sigma_wfbp).astype(np.float32)
    vol_fsh_m1 = fuse_frequency_split_2d(vol_kat_wmat_m1, vol_wfbp_m1, dx_mm)

    cb_m1_wb = bundle.rmse_callback(mode="mono70", roi_key=bundle.primary_wb_key)
    mu_cgls_m1, info_cgls_m1 = reconstruct_cgls_diffct(
        p_m1_h, hel_geom, hel_parser, device=str(device), iterations=cgls_nl_iters,
        pad_z_half_mm=bundle.pad_z_half_mm,
        iter_callback=cb_m1_wb, callback_iters=CGLS_CURVE_LOG_ITERS if not smoke else None,
    )
    vol_cgls_m1 = physics.mu_to_hu(mu_cgls_m1).astype(np.float32)

    w_m1 = compute_statistical_weights(p_m1_h, mode="transmission")
    mu_pg_m1, info_pg_m1 = reconstruct_pwls_huber_diffct(
        p_m1_h, hel_geom, hel_parser, weights=w_m1, device=str(device), iterations=pwls_max,
        beta_rel=beta_gen, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
        x0_target_grid=mu_wfbp_m1, rel_obj_tol=pwls_tol, min_iters=5, iter_callback=cb_m1_wb,
    )
    vol_pg_m1 = physics.mu_to_hu(mu_pg_m1).astype(np.float32)

    mu_pc_m1, info_pc_m1 = reconstruct_pwls_huber_diffct(
        p_m1_h, hel_geom, hel_parser, weights=w_m1, device=str(device), iterations=pwls_max,
        beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
        x0_target_grid=mu_wfbp_m1, rel_obj_tol=pwls_tol, min_iters=5, iter_callback=cb_m1_wb,
    )
    vol_pc_m1 = physics.mu_to_hu(mu_pc_m1).astype(np.float32)

    for tag, vol in (
        ("circ_fdk", vol_fdk_m1),
        ("helical_wfbp", vol_wfbp_m1),
        ("exact_1pi_fdk_mat", vol_kat_fdk_m1),
        ("exact_1pi_wfbp_mat", vol_kat_wmat_m1),
        ("fs_hybrid", vol_fsh_m1),
        ("cgls_100", vol_cgls_m1),
        ("pwls_gentle", vol_pg_m1),
        ("pwls_clinical", vol_pc_m1),
    ):
        for k, arr in _extract_vis_slices(vol, bundle.name).items():
            slice_pack[f"mono70__{tag}__{k}"] = arr

    mono70_nl = {
        "circ_fdk": bundle.score(vol_fdk_m1, mode="mono70"),
        "helical_wfbp": bundle.score(vol_wfbp_m1, mode="mono70"),
        "exact_1pi_fdk_matched": bundle.score(vol_kat_fdk_m1, mode="mono70"),
        "exact_1pi_wfbp_matched": bundle.score(vol_kat_wmat_m1, mode="mono70"),
        "fs_hybrid": bundle.score(vol_fsh_m1, mode="mono70"),
        "cgls_converged": {
            **bundle.score(vol_cgls_m1, mode="mono70"),
            "iterations_completed": info_cgls_m1["iterations_completed"],
            "wall_sec": info_cgls_m1["wall_sec"],
        },
        "pwls_huber_gentle": {
            **bundle.score(vol_pg_m1, mode="mono70"),
            "iterations_completed": info_pg_m1["iterations_completed"],
            "converged_by_tol": info_pg_m1["converged_by_tol"],
            "wall_sec": info_pg_m1["wall_sec"],
        },
        "pwls_huber_clinical": {
            **bundle.score(vol_pc_m1, mode="mono70"),
            "iterations_completed": info_pc_m1["iterations_completed"],
            "converged_by_tol": info_pc_m1["converged_by_tol"],
            "wall_sec": info_pc_m1["wall_sec"],
        },
    }
    convergence_curves: dict[str, Any] = {
        "mono70_cgls_wb_rmse": info_cgls_m1["callback_history"],
        "mono70_cgls_rel_res": info_cgls_m1["relative_residual_history"],
        "mono70_pwls_gentle_wb_rmse": info_pg_m1["callback_history"],
        "mono70_pwls_gentle_obj": info_pg_m1["objective_history"],
        "mono70_pwls_clinical_wb_rmse": info_pc_m1["callback_history"],
        "mono70_pwls_clinical_obj": info_pc_m1["objective_history"],
    }
    del p_m1_c, p_m1_h, vol_fdk_m1, mu_wfbp_m1, vol_wfbp_m1, vol_kat_fdk_m1, vol_kat_wmat_m1, vol_fsh_m1
    del mu_cgls_m1, vol_cgls_m1, w_m1, mu_pg_m1, vol_pg_m1, mu_pc_m1, vol_pc_m1
    _cleanup_gpu()

    # ---- 2. 120 kVp Noiseless Est. BHC & Oracle BHC (All 6 Methods) ----
    logger.info("[Stage2 %s] 120 kVp Noiseless Est. BHC & Oracle BHC across all 6 methods...", bundle.name)
    p_wpc_c = physics.forward_polychromatic(lw_c, lb_c, apply_water_precorrection=True)
    p_wpc_h = physics.forward_polychromatic(lw_h, lb_h, apply_water_precorrection=True)

    # Circular 360 FDK (Est. BHC & Oracle BHC)
    mu_fdk_bhc_nl, diag_fdk_bhc = C.reconstruct_two_pass_bhc_with_diag(
        p_wpc_c, circ_spec, circ_geom, circ_parser, physics, recon_fn=_fdk_mu, is_circular=True,
        l_bone_true=lb_c, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
        pass1_z_half_mm=circ_spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
    )
    vol_fdk_bhc_nl = physics.mu_to_hu(mu_fdk_bhc_nl).astype(np.float32)

    p_ora_c, _ = C.apply_oracle_bhc_sinogram(p_wpc_c, lw_c, lb_c, physics)
    vol_fdk_ora_nl = physics.mu_to_hu(_fdk_mu(p_ora_c, circ_geom)).astype(np.float32)
    del p_ora_c

    # Helical 5 methods (Est. BHC)
    cap_nl: dict[str, np.ndarray] = {}

    def _cap_kat_nl(s: np.ndarray, g: Any) -> np.ndarray:
        if g is hel_geom:
            cap_nl["g_corr"] = np.array(s, dtype=np.float32, copy=True)
        return _kat_mu(s, g)

    mu_w_bhc_nl, _ = C.reconstruct_two_pass_bhc_with_diag(
        p_wpc_h, hel_spec, hel_geom, hel_parser, physics, recon_fn=_wfbp_mu, is_circular=False,
        l_bone_true=lb_h, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
        pass1_z_half_mm=hel_spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
    )
    mu_k_bhc_nl, _ = C.reconstruct_two_pass_bhc_with_diag(
        p_wpc_h, hel_spec, hel_geom, hel_parser, physics, recon_fn=_cap_kat_nl, is_circular=False,
        l_bone_true=lb_h, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
        pass1_z_half_mm=hel_spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
    )
    vol_w_bhc_nl = physics.mu_to_hu(mu_w_bhc_nl).astype(np.float32)
    vol_k_fdk_bhc_nl = physics.mu_to_hu(mu_k_bhc_nl).astype(np.float32)
    vol_k_wmat_bhc_nl = H.apply_inplane_gaussian(vol_k_fdk_bhc_nl, sigma_wfbp).astype(np.float32)
    vol_h_bhc_nl = fuse_frequency_split_2d(vol_k_wmat_bhc_nl, vol_w_bhc_nl, dx_mm)

    sino_bhc_nl = cap_nl["g_corr"]
    w_bhc_nl = compute_statistical_weights(sino_bhc_nl, mode="transmission")
    mu_c_bhc_nl, _ = reconstruct_cgls_diffct(
        sino_bhc_nl, hel_geom, hel_parser, device=str(device), iterations=cgls_nl_iters,
        pad_z_half_mm=bundle.pad_z_half_mm,
    )
    vol_c_bhc_nl = physics.mu_to_hu(mu_c_bhc_nl).astype(np.float32)

    mu_pg_bhc_nl, _ = reconstruct_pwls_huber_diffct(
        sino_bhc_nl, hel_geom, hel_parser, weights=w_bhc_nl, device=str(device), iterations=pwls_max,
        beta_rel=beta_gen, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
        x0_target_grid=mu_w_bhc_nl, rel_obj_tol=pwls_tol, min_iters=5,
    )
    vol_pg_bhc_nl = physics.mu_to_hu(mu_pg_bhc_nl).astype(np.float32)

    mu_pc_bhc_nl, _ = reconstruct_pwls_huber_diffct(
        sino_bhc_nl, hel_geom, hel_parser, weights=w_bhc_nl, device=str(device), iterations=pwls_max,
        beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
        x0_target_grid=mu_w_bhc_nl, rel_obj_tol=pwls_tol, min_iters=5,
    )
    vol_pc_bhc_nl = physics.mu_to_hu(mu_pc_bhc_nl).astype(np.float32)

    # Helical 5 methods (Oracle BHC)
    p_ora_h, _ = C.apply_oracle_bhc_sinogram(p_wpc_h, lw_h, lb_h, physics)
    mu_wo = _wfbp_mu(p_ora_h, hel_geom)
    vol_wo = physics.mu_to_hu(mu_wo).astype(np.float32)
    vol_ko_fdk = physics.mu_to_hu(_kat_mu(p_ora_h, hel_geom)).astype(np.float32)
    vol_ko_wmat = H.apply_inplane_gaussian(vol_ko_fdk, sigma_wfbp).astype(np.float32)
    vol_ho = fuse_frequency_split_2d(vol_ko_wmat, vol_wo, dx_mm)
    mu_co, _ = reconstruct_cgls_diffct(
        p_ora_h, hel_geom, hel_parser, device=str(device), iterations=cgls_nl_iters, pad_z_half_mm=bundle.pad_z_half_mm,
    )
    w_ora_h = compute_statistical_weights(p_ora_h, mode="transmission")
    mu_pgo, _ = reconstruct_pwls_huber_diffct(
        p_ora_h, hel_geom, hel_parser, weights=w_ora_h, device=str(device), iterations=pwls_max,
        beta_rel=beta_gen, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
        x0_target_grid=mu_wo, rel_obj_tol=pwls_tol, min_iters=5,
    )
    mu_pco, _ = reconstruct_pwls_huber_diffct(
        p_ora_h, hel_geom, hel_parser, weights=w_ora_h, device=str(device), iterations=pwls_max,
        beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
        x0_target_grid=mu_wo, rel_obj_tol=pwls_tol, min_iters=5,
    )

    poly120_bhc_nl = {
        "circ_fdk": bundle.score(vol_fdk_bhc_nl, mode="poly120"),
        "helical_wfbp": bundle.score(vol_w_bhc_nl, mode="poly120"),
        "exact_1pi_fdk_matched": bundle.score(vol_k_fdk_bhc_nl, mode="poly120"),
        "exact_1pi_wfbp_matched": bundle.score(vol_k_wmat_bhc_nl, mode="poly120"),
        "fs_hybrid": bundle.score(vol_h_bhc_nl, mode="poly120"),
        "cgls_converged": bundle.score(vol_c_bhc_nl, mode="poly120"),
        "pwls_huber_gentle": bundle.score(vol_pg_bhc_nl, mode="poly120"),
        "pwls_huber_clinical": bundle.score(vol_pc_bhc_nl, mode="poly120"),
        "circ_fdk_bhc_diag": diag_fdk_bhc,
    }
    poly120_oracle_nl = {
        "circ_fdk": bundle.score(vol_fdk_ora_nl, mode="poly120"),
        "helical_wfbp": bundle.score(vol_wo, mode="poly120"),
        "exact_1pi_fdk_matched": bundle.score(vol_ko_fdk, mode="poly120"),
        "exact_1pi_wfbp_matched": bundle.score(vol_ko_wmat, mode="poly120"),
        "fs_hybrid": bundle.score(vol_ho, mode="poly120"),
        "cgls_converged": bundle.score(physics.mu_to_hu(mu_co).astype(np.float32), mode="poly120"),
        "pwls_huber_gentle": bundle.score(physics.mu_to_hu(mu_pgo).astype(np.float32), mode="poly120"),
        "pwls_huber_clinical": bundle.score(physics.mu_to_hu(mu_pco).astype(np.float32), mode="poly120"),
    }
    del p_wpc_c, p_wpc_h, mu_fdk_bhc_nl, vol_fdk_ora_nl, cap_nl, mu_w_bhc_nl, mu_k_bhc_nl
    del sino_bhc_nl, w_bhc_nl, mu_c_bhc_nl, mu_pg_bhc_nl, mu_pc_bhc_nl
    del p_ora_h, mu_wo, vol_wo, vol_ko_fdk, vol_ko_wmat, vol_ho, mu_co, w_ora_h, mu_pgo, mu_pco
    _cleanup_gpu()

    # ---- 3. 120 kVp BHC Noisy (n_seeds): All 6 Methods + Full Convergence U-Curves ----
    logger.info("[Stage2 %s] 120 kVp BHC Noisy (n=%d seeds) across all 6 methods...", bundle.name, n_seeds)
    noisy_lists: dict[str, list[dict[str, float]]] = {
        "circ_fdk": [],
        "helical_wfbp": [],
        "exact_1pi_fdk_matched": [],
        "exact_1pi_wfbp_matched": [],
        "fs_hybrid": [],
        "cgls_optimal_k": [],
        "pwls_huber_gentle": [],
        "pwls_huber_clinical": [],
    }
    cgls_noisy_curves_wb: list[dict[int, float]] = []
    cgls_k_stars: list[int] = []
    pwls_g_seed0_curve: dict[str, Any] = {}
    pwls_c_seed0_curve: dict[str, Any] = {}
    cb_p2_wb = bundle.rmse_callback(mode="poly120", roi_key=bundle.primary_wb_key)

    for s_idx in range(n_seeds):
        seed_c = _deterministic_seed(bundle.name, 10, s_idx, circular=True)
        seed_h = _deterministic_seed(bundle.name, 5, s_idx, circular=False)

        # Independent circular 360 FDK noisy draw
        p_n_c = H.add_poisson_noise_poly_120kvp(lw_c, lb_c, physics, i0=float(SCANNER_CONFIG["i0_photons"]), seed=seed_c)
        mu_fdk_n, _ = C.reconstruct_two_pass_bhc_with_diag(
            p_n_c, circ_spec, circ_geom, circ_parser, physics, recon_fn=_fdk_mu, is_circular=True,
            l_bone_true=lb_c, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
            pass1_z_half_mm=circ_spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
        )
        vol_fdk_n = physics.mu_to_hu(mu_fdk_n).astype(np.float32)
        noisy_lists["circ_fdk"].append(bundle.score(vol_fdk_n, mode="poly120", noiseless_hu=vol_fdk_bhc_nl))
        del p_n_c, mu_fdk_n

        # Paired helical noisy draw
        p_n_h = H.add_poisson_noise_poly_120kvp(lw_h, lb_h, physics, i0=float(SCANNER_CONFIG["i0_photons"]), seed=seed_h)
        mu_w_n, _ = C.reconstruct_two_pass_bhc_with_diag(
            p_n_h, hel_spec, hel_geom, hel_parser, physics, recon_fn=_wfbp_mu, is_circular=False,
            l_bone_true=lb_h, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
            pass1_z_half_mm=hel_spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
        )
        cap_n: dict[str, np.ndarray] = {}

        def _cap_kat_n(s: np.ndarray, g: Any) -> np.ndarray:
            if g is hel_geom:
                cap_n["g_corr"] = np.array(s, dtype=np.float32, copy=True)
            return _kat_mu(s, g)

        mu_k_n, _ = C.reconstruct_two_pass_bhc_with_diag(
            p_n_h, hel_spec, hel_geom, hel_parser, physics, recon_fn=_cap_kat_n, is_circular=False,
            l_bone_true=lb_h, device=device, pass1_voxel_mm=bundle.pass1_voxel_mm,
            pass1_z_half_mm=hel_spec.pass1_z_half_mm, pass1_xy_shape=bundle.pass1_xy_shape,
        )
        vol_w_n = physics.mu_to_hu(mu_w_n).astype(np.float32)
        vol_k_fdk_n = physics.mu_to_hu(mu_k_n).astype(np.float32)
        vol_k_wmat_n = H.apply_inplane_gaussian(vol_k_fdk_n, sigma_wfbp).astype(np.float32)
        vol_h_n = fuse_frequency_split_2d(vol_k_wmat_n, vol_w_n, dx_mm)

        sino_n = cap_n["g_corr"]
        w_n = compute_statistical_weights(sino_n, mode="transmission")

        # Full 1..50 noisy CGLS U-curve (no early stop so Appendix Fig A1 has complete n=8 mean +/- SD U-curve!)
        mu_c_n, info_c_n = reconstruct_cgls_diffct(
            sino_n, hel_geom, hel_parser, device=str(device), iterations=cgls_noisy_max,
            pad_z_half_mm=bundle.pad_z_half_mm,
            iter_callback=cb_p2_wb, select_best_callback=True,
        )
        vol_c_n = physics.mu_to_hu(mu_c_n).astype(np.float32)
        cgls_k_stars.append(int(info_c_n["best_iter"] or info_c_n["iterations_completed"]))
        cgls_noisy_curves_wb.append(info_c_n["callback_history"])

        # PWLS-Huber Gentle & Clinical (on seed 0, log full 1..50 RMSE & objective trajectory for Appendix Fig A1!)
        mu_pg_n, info_pg_n = reconstruct_pwls_huber_diffct(
            sino_n, hel_geom, hel_parser, weights=w_n, device=str(device), iterations=pwls_max,
            beta_rel=beta_gen, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
            x0_target_grid=mu_w_n, rel_obj_tol=None if s_idx == 0 else pwls_tol, min_iters=5,
            iter_callback=cb_p2_wb if s_idx == 0 else None,
        )
        vol_pg_n = physics.mu_to_hu(mu_pg_n).astype(np.float32)

        mu_pc_n, info_pc_n = reconstruct_pwls_huber_diffct(
            sino_n, hel_geom, hel_parser, weights=w_n, device=str(device), iterations=pwls_max,
            beta_rel=beta_clin, delta_mm_inv=delta_mm_inv, pad_z_half_mm=bundle.pad_z_half_mm,
            x0_target_grid=mu_w_n, rel_obj_tol=None if s_idx == 0 else pwls_tol, min_iters=5,
            iter_callback=cb_p2_wb if s_idx == 0 else None,
        )
        vol_pc_n = physics.mu_to_hu(mu_pc_n).astype(np.float32)

        if s_idx == 0:
            pwls_g_seed0_curve = {
                "wb_rmse": info_pg_n["callback_history"],
                "objective": info_pg_n["objective_history"],
                "rel_obj_change": info_pg_n["rel_obj_change_history"],
                "monotonic_steps": info_pg_n["monotonic_steps"],
                "iterations_completed": info_pg_n["iterations_completed"],
            }
            pwls_c_seed0_curve = {
                "wb_rmse": info_pc_n["callback_history"],
                "objective": info_pc_n["objective_history"],
                "rel_obj_change": info_pc_n["rel_obj_change_history"],
                "monotonic_steps": info_pc_n["monotonic_steps"],
                "iterations_completed": info_pc_n["iterations_completed"],
            }
            for tag, vol in (
                ("circ_fdk", vol_fdk_n),
                ("helical_wfbp", vol_w_n),
                ("exact_1pi_fdk_mat", vol_k_fdk_n),
                ("exact_1pi_wfbp_mat", vol_k_wmat_n),
                ("fs_hybrid", vol_h_n),
                ("cgls_kstar", vol_c_n),
                ("pwls_gentle", vol_pg_n),
                ("pwls_clinical", vol_pc_n),
            ):
                for k, arr in _extract_vis_slices(vol, bundle.name).items():
                    slice_pack[f"poly120_noisy_s0__{tag}__{k}"] = arr

        noisy_lists["helical_wfbp"].append(bundle.score(vol_w_n, mode="poly120", noiseless_hu=vol_w_bhc_nl))
        noisy_lists["exact_1pi_fdk_matched"].append(bundle.score(vol_k_fdk_n, mode="poly120", noiseless_hu=vol_k_fdk_bhc_nl))
        noisy_lists["exact_1pi_wfbp_matched"].append(bundle.score(vol_k_wmat_n, mode="poly120", noiseless_hu=vol_k_wmat_bhc_nl))
        noisy_lists["fs_hybrid"].append(bundle.score(vol_h_n, mode="poly120", noiseless_hu=vol_h_bhc_nl))
        noisy_lists["cgls_optimal_k"].append(bundle.score(vol_c_n, mode="poly120", noiseless_hu=vol_c_bhc_nl))
        noisy_lists["pwls_huber_gentle"].append(bundle.score(vol_pg_n, mode="poly120", noiseless_hu=vol_pg_bhc_nl))
        noisy_lists["pwls_huber_clinical"].append(bundle.score(vol_pc_n, mode="poly120", noiseless_hu=vol_pc_bhc_nl))

        logger.info(
            "  [Stage2 %s s=%d/%d] WB RMSE: CircFDK=%.2f | WFBP=%.2f | Kat(w)=%.2f | FSH=%.2f | CGLS(k*=%d)=%.2f | PG=%.2f | PC=%.2f",
            bundle.name, s_idx + 1, n_seeds,
            noisy_lists["circ_fdk"][-1]["wb_rmse"],
            noisy_lists["helical_wfbp"][-1]["wb_rmse"],
            noisy_lists["exact_1pi_wfbp_matched"][-1]["wb_rmse"],
            noisy_lists["fs_hybrid"][-1]["wb_rmse"],
            cgls_k_stars[-1], noisy_lists["cgls_optimal_k"][-1]["wb_rmse"],
            noisy_lists["pwls_huber_gentle"][-1]["wb_rmse"],
            noisy_lists["pwls_huber_clinical"][-1]["wb_rmse"],
        )
        del vol_fdk_n, p_n_h, mu_w_n, mu_k_n, cap_n, sino_n, w_n
        del vol_w_n, vol_k_fdk_n, vol_k_wmat_n, vol_h_n, mu_c_n, vol_c_n, mu_pg_n, vol_pg_n, mu_pc_n, vol_pc_n
        _cleanup_gpu()

    convergence_curves["poly120_noisy_cgls_wb_rmse_by_seed"] = cgls_noisy_curves_wb
    convergence_curves["poly120_noisy_cgls_k_stars"] = cgls_k_stars
    convergence_curves["poly120_noisy_pwls_gentle_seed0"] = pwls_g_seed0_curve
    convergence_curves["poly120_noisy_pwls_clinical_seed0"] = pwls_c_seed0_curve

    # Save compressed qualitative slices
    out_slices.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_slices, **slice_pack)

    result = {
        "task": "stage2",
        "phantom": bundle.name,
        "smoke": smoke,
        "config": SCANNER_CONFIG,
        "roi_manifest": bundle.roi_manifest,
        "mono70_noiseless": mono70_nl,
        "poly120_bhc_noiseless": poly120_bhc_nl,
        "poly120_oracle_noiseless": poly120_oracle_nl,
        "poly120_bhc_noisy_summary": {k: _summarize_seed_metrics(v) for k, v in noisy_lists.items()},
        "cgls_noisy_k_stars": cgls_k_stars,
        "cgls_noisy_k_star_median": int(np.median(cgls_k_stars)),
        "convergence_curves": convergence_curves,
        "statistical_cis_wb_rmse": {
            "paired_wfbp_minus_exact1pi": H.paired_t_and_bootstrap_ci(
                np.asarray([r["wb_rmse"] for r in noisy_lists["helical_wfbp"]])
                - np.asarray([r["wb_rmse"] for r in noisy_lists["exact_1pi_wfbp_matched"]]),
                bootstrap_seed=201,
            ),
            "paired_exact1pi_minus_pwls_clinical": H.paired_t_and_bootstrap_ci(
                np.asarray([r["wb_rmse"] for r in noisy_lists["exact_1pi_wfbp_matched"]])
                - np.asarray([r["wb_rmse"] for r in noisy_lists["pwls_huber_clinical"]]),
                bootstrap_seed=202,
            ),
            "paired_exact1pi_minus_pwls_gentle": H.paired_t_and_bootstrap_ci(
                np.asarray([r["wb_rmse"] for r in noisy_lists["exact_1pi_wfbp_matched"]])
                - np.asarray([r["wb_rmse"] for r in noisy_lists["pwls_huber_gentle"]]),
                bootstrap_seed=203,
            ),
            "welch_circfdk_minus_exact1pi_fdkmat": C.welch_and_unpaired_bootstrap_ci(
                [r["wb_rmse"] for r in noisy_lists["circ_fdk"]],
                [r["wb_rmse"] for r in noisy_lists["exact_1pi_fdk_matched"]],
                bootstrap_seed=204,
            ),
            "welch_circfdk_minus_pwls_clinical": C.welch_and_unpaired_bootstrap_ci(
                [r["wb_rmse"] for r in noisy_lists["circ_fdk"]],
                [r["wb_rmse"] for r in noisy_lists["pwls_huber_clinical"]],
                bootstrap_seed=205,
            ),
        },
        "slices_npz": out_slices.name,
        "slices_sha256": _sha256_file(out_slices),
        "wall_sec": float(time.perf_counter() - t0_all),
    }
    _write_json(out_json, result)
    logger.info("[Stage2 %s] Done in %.1f s -> %s", bundle.name, result["wall_sec"], out_json)
    return out_json


# ---------------------------------------------------------------------------
# Stage III: Clinical Full-Head 200x512x512 GPU Throughput & Peak VRAM (All 6 Methods)
# ---------------------------------------------------------------------------
def run_stage3(
    *,
    device: torch.device,
    gpu_id: int,
    out_dir: Path,
    smoke: bool = False,
    overwrite: bool = False,
) -> Path:
    out_json = out_dir / "stage3_throughput.json"
    if out_json.is_file() and not overwrite:
        logger.info("[Stage3] Checkpoint exists -> %s (skipping)", out_json)
        return out_json

    vol_shape = (32, 128, 128) if smoke else (200, 512, 512)
    voxel_zyx = (1.5, 1.0, 1.0) if smoke else (0.75, 0.50, 0.50)
    n_repeats_ana = 2 if smoke else 3
    cgls_iters_conv = 5 if smoke else 100
    cgls_iters_kstar = 3 if smoke else 15
    cgls_iters_med = 4 if smoke else 50
    pwls_iters_25 = 4 if smoke else 25
    pwls_iters_50 = 6 if smoke else 50
    physics = H.build_physics_model()
    delta_mm_inv = float(SCANNER_CONFIG["huber_delta_hu"]) * float(physics.mu_water_70) / 1000.0

    hel_spec = build_cell_spec("C5", "forbild", smoke=smoke)
    circ_spec = build_circ320_spec("forbild", smoke=smoke)
    hel_geom, hel_parser = H.build_scan_geometry(hel_spec, volume_shape=vol_shape, voxel_spacing_zyx=voxel_zyx)
    circ_geom, _ = C.build_circular_geometry(circ_spec, volume_shape=vol_shape, voxel_spacing_zyx=voxel_zyx)

    # Synthetic realistic non-zero head sinograms (exact same memory footprint as real 320-row scan)
    rng = np.random.default_rng(20261204)
    sino_hel = rng.uniform(0.1, 3.0, size=(hel_geom.total_projs, hel_geom.detector_rows, hel_geom.detector_cols)).astype(np.float32)
    sino_circ = rng.uniform(0.1, 3.0, size=(circ_geom.total_projs, circ_geom.detector_rows, circ_geom.detector_cols)).astype(np.float32)

    def _bench(name: str, fn: Any, repeats: int) -> dict[str, Any]:
        import threading
        times: list[float] = []
        peak_torch = 0.0
        peak_nvml = 0.0
        iters_completed: int | None = None
        for r in range(repeats):
            _cleanup_gpu()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            stop_evt = threading.Event()
            sampled_nvml = [0.0]

            def _poll_nvml() -> None:
                while not stop_evt.is_set():
                    sampled_nvml[0] = max(sampled_nvml[0], _nvml_used_gb(gpu_id))
                    stop_evt.wait(0.05)

            poller = threading.Thread(target=_poll_nvml, daemon=True) if device.type == "cuda" else None
            if poller is not None:
                poller.start()
            t0 = time.perf_counter()
            try:
                out = fn()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            finally:
                stop_evt.set()
                if poller is not None:
                    poller.join(timeout=1.0)
            dt = time.perf_counter() - t0
            times.append(dt)
            if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict) and "iterations_completed" in out[1]:
                iters_completed = int(out[1]["iterations_completed"])
            if device.type == "cuda":
                peak_torch = max(peak_torch, float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3))
                peak_nvml = max(peak_nvml, sampled_nvml[0], _nvml_used_gb(gpu_id))
            del out
            _cleanup_gpu()
        med = float(np.median(times))
        rec: dict[str, Any] = {
            "method": name,
            "volume_shape": list(vol_shape),
            "voxel_zyx_mm": list(voxel_zyx),
            "repeats": repeats,
            "wall_times_sec": [float(t) for t in times],
            "median_wall_sec": med,
            "sec_per_slice": med / float(vol_shape[0]),
            "peak_torch_vram_gb": peak_torch,
            "peak_nvml_vram_gb": peak_nvml,
        }
        if iters_completed is not None:
            rec["iterations_completed"] = iters_completed
        logger.info("[Stage3 %s] median=%.2fs (%.3fs/slice) | torch=%.2f GiB | nvml=%.2f GiB",
                    name, med, rec["sec_per_slice"], peak_torch, peak_nvml)
        return rec

    # Warm-up CUDA kernels
    _ = C.reconstruct_circular_fdk(sino_circ, circ_geom, device=device)[0]
    _ = H.reconstruct_stierstorfer_wfbp(sino_hel, hel_geom, device=device)[0]
    _ = C.reconstruct_katsevich_variant(sino_hel, hel_geom, variant="bicubic_centered", device=device)
    _cleanup_gpu()

    records: dict[str, Any] = {}
    records["circ_fdk"] = _bench(
        "360-deg Circular FDK (320-row)",
        lambda: C.reconstruct_circular_fdk(sino_circ, circ_geom, device=device)[0],
        n_repeats_ana,
    )
    records["helical_wfbp"] = _bench(
        "Helical WFBP (320-row, p=1.00)",
        lambda: H.reconstruct_stierstorfer_wfbp(sino_hel, hel_geom, device=device)[0],
        n_repeats_ana,
    )
    records["exact_1pi"] = _bench(
        "Exact 1-PI Katsevich (320-row, p=1.00)",
        lambda: C.reconstruct_katsevich_variant(sino_hel, hel_geom, variant="bicubic_centered", device=device),
        n_repeats_ana,
    )

    def _run_fsh() -> np.ndarray:
        v_w = H.reconstruct_stierstorfer_wfbp(sino_hel, hel_geom, device=device)[0]
        v_k = C.reconstruct_katsevich_variant(sino_hel, hel_geom, variant="bicubic_centered", device=device)
        return fuse_frequency_split_2d(v_k, v_w, float(voxel_zyx[2]))

    records["fs_hybrid"] = _bench("FS-Hybrid (WFBP + Exact 1-PI + 2D FFT)", _run_fsh, n_repeats_ana)

    # Iterative methods (use step_scale=1.5 for 0.75 mm isotropic solver grid if 0.50 mm exceeds 48 GiB, or test 0.75 mm directly)
    iter_step_scale = 1.0 if smoke else 1.5  # 0.50 * 1.5 = 0.75 mm isotropic cubic solver grid (matches clinical 0.75 mm slice!)
    pad_z = 36.0 if smoke else 85.0

    records["cgls_kstar"] = _bench(
        f"CGLS (k={cgls_iters_kstar}, 320-row)",
        lambda: reconstruct_cgls_diffct(
            sino_hel, hel_geom, hel_parser, device=str(device), iterations=cgls_iters_kstar,
            pad_z_half_mm=pad_z, step_scale=iter_step_scale,
        ),
        1,
    )
    records["cgls_50"] = _bench(
        f"CGLS (k={cgls_iters_med}, 320-row)",
        lambda: reconstruct_cgls_diffct(
            sino_hel, hel_geom, hel_parser, device=str(device), iterations=cgls_iters_med,
            pad_z_half_mm=pad_z, step_scale=iter_step_scale,
        ),
        1,
    )
    records["cgls_100"] = _bench(
        f"CGLS (k={cgls_iters_conv}, 320-row)",
        lambda: reconstruct_cgls_diffct(
            sino_hel, hel_geom, hel_parser, device=str(device), iterations=cgls_iters_conv,
            pad_z_half_mm=pad_z, step_scale=iter_step_scale,
        ),
        1,
    )
    w_hel = compute_statistical_weights(sino_hel, mode="transmission")
    records["pwls_huber"] = _bench(
        f"PWLS-Huber MBIR ({pwls_iters_25} iters, 320-row)",
        lambda: reconstruct_pwls_huber_diffct(
            sino_hel, hel_geom, hel_parser, weights=w_hel, device=str(device), iterations=pwls_iters_25,
            beta_rel=float(SCANNER_CONFIG["beta_rel_clinical"]), delta_mm_inv=delta_mm_inv,
            pad_z_half_mm=pad_z, step_scale=iter_step_scale,
            rel_obj_tol=float(SCANNER_CONFIG["pwls_rel_obj_tol"]), min_iters=5,
        ),
        1,
    )
    records["pwls_huber_50"] = _bench(
        f"PWLS-Huber MBIR ({pwls_iters_50} iters, 320-row)",
        lambda: reconstruct_pwls_huber_diffct(
            sino_hel, hel_geom, hel_parser, weights=w_hel, device=str(device), iterations=pwls_iters_50,
            beta_rel=float(SCANNER_CONFIG["beta_rel_clinical"]), delta_mm_inv=delta_mm_inv,
            pad_z_half_mm=pad_z, step_scale=iter_step_scale,
            rel_obj_tol=float(SCANNER_CONFIG["pwls_rel_obj_tol"]), min_iters=5,
        ),
        1,
    )

    out = {
        "task": "stage3",
        "smoke": smoke,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "volume_shape": list(vol_shape),
        "voxel_zyx_mm": list(voxel_zyx),
        "iter_solver_step_mm": float(voxel_zyx[2]) * iter_step_scale,
        "records": records,
    }
    _write_json(out_json, out)
    logger.info("[Stage3] Saved -> %s", out_json)
    return out_json


# ---------------------------------------------------------------------------
# Axial SSP Ablation (z=0 & z=+45 mm + Raw vs Axially Matched FORBILD RMSE)
# ---------------------------------------------------------------------------
def run_ssp_ablation(
    *,
    device: torch.device,
    out_dir: Path,
    smoke: bool = False,
    overwrite: bool = False,
) -> Path:
    out_json = out_dir / "stage1_ssp_ablation.json"
    if out_json.is_file() and not overwrite:
        logger.info("[SSP] Checkpoint exists -> %s (skipping)", out_json)
        return out_json

    physics = H.build_physics_model()
    hel_spec = build_cell_spec("C5", "forbild", smoke=smoke)
    circ_spec = build_circ320_spec("forbild", smoke=smoke)
    ssp_shape = (48, 48, 48) if smoke else (96, 64, 64)
    ssp_vox = (0.50, 0.75, 0.75) if smoke else (0.125, 0.75, 0.75)
    sub_rays = 8

    ssp_results: dict[str, dict[str, float]] = {}
    for z_mm in (0.0, 45.0):
        disc = C.build_ssp_disc_phantom_at_z(z_mm, half_height_mm=1.5 if smoke else 0.125)
        g_h, _ = H.build_scan_geometry(hel_spec, volume_shape=ssp_shape, voxel_spacing_zyx=ssp_vox, z_center_mm=z_mm)
        g_c, _ = C.build_circular_geometry(circ_spec, volume_shape=ssp_shape, voxel_spacing_zyx=ssp_vox, z_center_mm=z_mm)
        lw_h, lb_h = H.project_analytic_sinograms(disc, g_h, sub_rays=sub_rays, device=device, view_chunk=32)
        lw_c, lb_c = H.project_analytic_sinograms(disc, g_c, sub_rays=sub_rays, device=device, view_chunk=32)
        p_h = (physics.mu_water_70 * lw_h + physics.mu_bone_70 * lb_h).astype(np.float32)
        p_c = (physics.mu_water_70 * lw_c + physics.mu_bone_70 * lb_c).astype(np.float32)

        vol_w = H.reconstruct_stierstorfer_wfbp(
            p_h, g_h, device=device, fov_check_radius_mm=15.0, fov_check_z_half_mm=abs(z_mm) + 4.0,
        )[0]
        vol_f = C.reconstruct_circular_fdk(
            p_c, g_c, device=device, fov_check_radius_mm=15.0, fov_check_z_half_mm=abs(z_mm) + 4.0,
        )[0]
        z_key = f"z_{int(z_mm)}mm"
        ssp_results[z_key] = {
            "helical_wfbp_fwhm_mm": float(H.measure_ssp_fwhm_mm(vol_w, g_h.z_coord, g_h.x_coord, g_h.y_coord)),
            "circ_fdk_fwhm_mm": float(H.measure_ssp_fwhm_mm(vol_f, g_c.z_coord, g_c.x_coord, g_c.y_coord)),
        }
        for variant in C.KATSEVICH_VARIANTS:
            vk = C.reconstruct_katsevich_variant(p_h, g_h, variant=variant, device=device)
            ssp_results[z_key][f"kat_{variant}_fwhm_mm"] = float(H.measure_ssp_fwhm_mm(vk, g_h.z_coord, g_h.x_coord, g_h.y_coord))
            if variant == "bicubic_centered":
                vh = fuse_frequency_split_2d(vk, vol_w, float(ssp_vox[2]))
                ssp_results[z_key]["fs_hybrid_fwhm_mm"] = float(H.measure_ssp_fwhm_mm(vh, g_h.z_coord, g_h.x_coord, g_h.y_coord))
        del lw_h, lb_h, lw_c, lb_c, p_h, p_c, vol_w, vol_f
        _cleanup_gpu()

    # Raw vs Axially-Matched 320-row FORBILD 70 keV across the 3 Katsevich variants
    bundle = PhantomBundle("forbild", physics, smoke=smoke)
    hel_geom, _ = H.build_scan_geometry(hel_spec, volume_shape=bundle.vol_shape, voxel_spacing_zyx=bundle.voxel_zyx)
    lw, lb = bundle.project(hel_geom, device=device, sub_rays=1 if smoke else 2)
    p_m1 = bundle.mono70_sinogram(lw, lb)
    vol_wfbp = physics.mu_to_hu(H.reconstruct_stierstorfer_wfbp(p_m1, hel_geom, device=device)[0]).astype(np.float32)
    wfbp_fwhm = ssp_results["z_0mm"]["helical_wfbp_fwhm_mm"]
    variant_scores: dict[str, Any] = {
        "helical_wfbp_raw": bundle.score(vol_wfbp, mode="mono70"),
    }
    for variant in C.KATSEVICH_VARIANTS:
        sigma_xy = 0.50 if "bicubic" in variant else 0.375
        vk_raw = H.apply_inplane_gaussian(
            physics.mu_to_hu(C.reconstruct_katsevich_variant(p_m1, hel_geom, variant=variant, device=device)),
            sigma_xy,
        ).astype(np.float32)
        variant_fwhm = ssp_results["z_0mm"][f"kat_{variant}_fwhm_mm"]
        extra_fwhm_sq = max(0.0, variant_fwhm ** 2 - wfbp_fwhm ** 2)
        sigma_z_mm = math.sqrt(extra_fwhm_sq) / 2.354820045
        vol_wfbp_zmat = H.apply_axial_gaussian(vol_wfbp, sigma_z_mm, float(bundle.voxel_zyx[0])).astype(np.float32) if sigma_z_mm > 1e-3 else vol_wfbp
        variant_scores[variant] = {
            "sigma_xy_px": sigma_xy,
            "sigma_z_match_mm": sigma_z_mm,
            "kat_raw": bundle.score(vk_raw, mode="mono70"),
            "wfbp_axially_matched": bundle.score(vol_wfbp_zmat, mode="mono70"),
        }

    out = {
        "task": "ssp",
        "smoke": smoke,
        "ssp_fwhm_mm": ssp_results,
        "forbild_320row_rebinning_ablation": variant_scores,
    }
    _write_json(out_json, out)
    logger.info("[SSP] Saved -> %s", out_json)
    return out_json


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified 2-Phantom x 6-Method Head CT Benchmark Runner")
    ap.add_argument("--task", choices=("stage1", "stage2", "stage3", "ssp"), required=True)
    ap.add_argument("--phantom", choices=("forbild", "closed_dome"), default="forbild")
    ap.add_argument("--cells", default="C1,C2,C3,C4,C5,C6", help="Comma-separated Stage I cells")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--watchdog-hours", type=float, default=6.0)
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    wd = _start_watchdog(float(args.watchdog_hours) * 3600.0)
    try:
        device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
        logger.info("Host=%s Device=%s Task=%s Phantom=%s Smoke=%s",
                    platform.node(), device, args.task, args.phantom, args.smoke)
        physics = H.build_physics_model()
        if args.task == "stage1":
            bundle = PhantomBundle(args.phantom, physics, smoke=args.smoke)
            cells = [c.strip() for c in args.cells.split(",") if c.strip()]
            for cid in cells:
                run_stage1_cell(bundle, cid, device=device, gpu_id=args.gpu, out_dir=args.out_dir,
                                smoke=args.smoke, overwrite=args.overwrite)
        elif args.task == "stage2":
            bundle = PhantomBundle(args.phantom, physics, smoke=args.smoke)
            run_stage2(bundle, device=device, gpu_id=args.gpu, out_dir=args.out_dir,
                       smoke=args.smoke, overwrite=args.overwrite)
        elif args.task == "stage3":
            run_stage3(device=device, gpu_id=args.gpu, out_dir=args.out_dir,
                       smoke=args.smoke, overwrite=args.overwrite)
        elif args.task == "ssp":
            run_ssp_ablation(device=device, out_dir=args.out_dir, smoke=args.smoke, overwrite=args.overwrite)
    finally:
        wd.cancel()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
