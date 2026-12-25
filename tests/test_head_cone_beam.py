"""Known-answer CPU unit tests for wide-cone head CT physics decoupling.

Covers forward physics, WFBP/Katsevich reconstruction accuracy, BHC consistency,
asymmetric 3D wide-cone sign alignment, and hypothesis verdict precedence.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter

import research.head_cone_beam as H

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_scaled_specs() -> dict[str, H.CellSpec]:
    """Tiny scaled 6-cell geometry preserving full collimation, half-cone angles, and pitches."""
    return {
        "C1": H.CellSpec("C1", 1, detector_rows=16, pitch_factor=0.55, n_turns=7.0, hypothetical_design_point=False, pass1_z_half_mm=54.0, detector_cols=96, views_per_turn=96, du_iso_mm=2.9333, dv_iso_mm=2.4),
        "C2": H.CellSpec("C2", 2, detector_rows=48, pitch_factor=0.55, n_turns=3.0, hypothetical_design_point=False, pass1_z_half_mm=114.0, detector_cols=96, views_per_turn=96, du_iso_mm=2.9333, dv_iso_mm=2.4),
        "C3": H.CellSpec("C3", 3, detector_rows=48, pitch_factor=1.00, n_turns=4.0, hypothetical_design_point=True, pass1_z_half_mm=114.0, detector_cols=96, views_per_turn=96, du_iso_mm=2.9333, dv_iso_mm=2.4),
        "C4": H.CellSpec("C4", 4, detector_rows=80, pitch_factor=0.55, n_turns=3.0, hypothetical_design_point=False, pass1_z_half_mm=114.0, detector_cols=96, views_per_turn=96, du_iso_mm=2.9333, dv_iso_mm=2.4),
        "C5": H.CellSpec("C5", 5, detector_rows=80, pitch_factor=1.00, n_turns=3.0, hypothetical_design_point=True, pass1_z_half_mm=114.0, detector_cols=96, views_per_turn=96, du_iso_mm=2.9333, dv_iso_mm=2.4),
        "C6": H.CellSpec("C6", 6, detector_rows=80, pitch_factor=1.35, n_turns=3.0, hypothetical_design_point=True, pass1_z_half_mm=114.0, detector_cols=96, views_per_turn=96, du_iso_mm=2.9333, dv_iso_mm=2.4),
    }


def test_01_wfbp_zero_missing_views_all_6_cells() -> None:
    """Test 1: Stierstorfer WFBP (Q=0.6) has missing_frac == 0.0 across all 6 cells C1..C6."""
    specs = _tiny_scaled_specs()
    for cid, spec in specs.items():
        geom, _ = H.build_scan_geometry(spec, volume_shape=(9, 48, 48), voxel_spacing_zyx=(6.0, 4.5, 4.5))
        sino = np.zeros((geom.total_projs, geom.detector_rows, geom.detector_cols), dtype=np.float32)
        vol, mfrac = H.reconstruct_stierstorfer_wfbp(
            sino, geom, q_param=0.6, z_chunk_size=9, theta_chunk_size=48, fov_check_radius_mm=90.0, fov_check_z_half_mm=24.0
        )
        assert vol.shape == (9, 48, 48)
        assert np.all(np.isfinite(vol))
        assert mfrac == 0.0, f"Cell {cid} had missing_frac={mfrac}"


def test_02_wfbp_near_zero_cone_known_answer_accuracy() -> None:
    """Test 2: Near-zero-cone (theta_half=0.12 deg, p=0.55) WFBP & Katsevich BOTH match GT <= 2 HU RMSE, |bias| <= 1 HU, and each other <= 2 HU."""
    pm = H.build_physics_model()
    comps = [
        H.EllipsoidComponent("brain_ell", (0.0, 0.0, 0.0), (65.0, 75.0, 80.0), np.eye(3), 1.035, 0.0),
        H.EllipsoidComponent("lesion", (0.0, -20.0, 0.0), (15.0, 15.0, 40.0), np.eye(3), 0.020, 0.0),
    ]

    # Part A: Exact V=4 (theta_half = 0.1156 deg, p = 0.55) WFBP near-zero-cone check
    spec_v4 = H.CellSpec(
        "FLAT_V4", 0, detector_rows=4, pitch_factor=0.55, n_turns=6.0, hypothetical_design_point=False,
        pass1_z_half_mm=10.0, detector_cols=256, views_per_turn=384, du_iso_mm=1.1, dv_iso_mm=0.60,
    )
    assert abs(spec_v4.half_cone_deg - 0.1156) < 0.02
    geom_v4, _ = H.build_scan_geometry(spec_v4, volume_shape=(2, 96, 96), voxel_spacing_zyx=(1.0, 2.0, 2.0))
    lw4, lb4 = H.project_analytic_sinograms(comps, geom_v4, sub_rays=2)
    p4 = pm.forward_polychromatic(lw4, lb4, single_70kev=True).astype(np.float32)
    _, gt4, _ = H.eval_phantom_ground_truth(comps, geom_v4.z_coord, geom_v4.y_coord, geom_v4.x_coord, pm, sub=4)
    w4, mf4 = H.reconstruct_stierstorfer_wfbp(p4, geom_v4, q_param=0.6, z_chunk_size=2)
    assert mf4 == 0.0
    yy4, xx4 = np.meshgrid(geom_v4.y_coord, geom_v4.x_coord, indexing="ij")
    core4 = np.broadcast_to(((xx4 ** 2 / 55.0 ** 2 + yy4 ** 2 / 65.0 ** 2) <= 1.0)[None], gt4.shape) & (np.abs(gt4 - 35.0) < 0.1)
    w4_hu = pm.mu_to_hu(w4)
    assert float(np.sqrt(np.mean((w4_hu[core4] - gt4[core4]) ** 2))) <= 2.0
    assert abs(float(np.mean(w4_hu[core4] - gt4[core4]))) <= 1.0

    # Part B: Identical near-zero cone angle (theta_half = 0.1156 deg, p = 0.55) with clinical 64-row CF5 sampling:
    # BOTH WFBP and Katsevich match GT <= 2.0 HU RMSE, |bias| <= 1.0 HU, and directly agree <= 2.0 HU!
    spec_v64 = H.CellSpec(
        "FLAT_V64", 0, detector_rows=64, pitch_factor=0.55, n_turns=6.0, hypothetical_design_point=False,
        pass1_z_half_mm=10.0, detector_cols=256, views_per_turn=384, du_iso_mm=1.1, dv_iso_mm=0.0375,
    )
    assert abs(spec_v64.half_cone_deg - 0.1156) < 0.02
    geom64, _ = H.build_scan_geometry(spec_v64, volume_shape=(2, 96, 96), voxel_spacing_zyx=(1.0, 2.0, 2.0))
    lw64, lb64 = H.project_analytic_sinograms(comps, geom64, sub_rays=2)
    p64 = pm.forward_polychromatic(lw64, lb64, single_70kev=True).astype(np.float32)
    w64, mf64 = H.reconstruct_stierstorfer_wfbp(p64, geom64, q_param=0.6, z_chunk_size=2)
    k64 = H.reconstruct_katsevich(p64, geom64, z_chunk_size=2, cf_batch_size=128)
    assert mf64 == 0.0
    w64_hu = pm.mu_to_hu(w64)
    k64_hu = pm.mu_to_hu(k64)
    for name, hu in (("WFBP", w64_hu), ("Katsevich", k64_hu)):
        rmse = float(np.sqrt(np.mean((hu[core4] - gt4[core4]) ** 2)))
        bias = float(np.mean(hu[core4] - gt4[core4]))
        assert rmse <= 2.0, f"{name} Soft_RMSE={rmse:.3f} HU > 2.0 HU"
        assert abs(bias) <= 1.0, f"{name} |bias|={abs(bias):.3f} HU > 1.0 HU"
    direct_diff = float(np.sqrt(np.mean((w64_hu[core4] - k64_hu[core4]) ** 2)))
    assert direct_diff <= 2.0, f"Direct WFBP-vs-Katsevich RMS={direct_diff:.3f} HU > 2.0 HU"


def test_03_c6_geometric_non_clipping_bounds() -> None:
    """Test 3: C6 (V=320, p=1.35) Tam-Danielsson, WFBP Q=0.6, and Parker bounds satisfy non-clipping."""
    cov = H.verify_c6_geometric_coverage(H.CELL_SPECS["C6"], fov_radius_mm=95.0)
    assert cov["half_collimation_iso_mm"] == pytest.approx(96.0, abs=1e-6)
    assert cov["td_ok"] and cov["td_max_iso_mm"] < 96.0
    assert cov["wfbp_ok"] and cov["wfbp_opp_span_iso_mm"] > 129.6
    assert cov["parker_ok"] and cov["parker_max_iso_mm"] < 96.0


def test_04_rotated_ellipsoid_and_cylinder_chords_vs_quadrature() -> None:
    """Test 4: Analytic rotated-ellipsoid AND finite-z cylinder chords match dense numerical quadrature with verified hits."""
    comps = [c for c in H.build_head_phantom() if c.name in ("petrous_left", "petrous_right", "clivus")]
    rng = np.random.default_rng(42)
    t_quad = (np.arange(8000, dtype=np.float64) + 0.5) / 8000.0

    # Aim rays deterministically through each component's center + random jitter so hits are guaranteed
    for comp in comps:
        cx, cy, cz = comp.center_mm
        n_rays = 24
        az = rng.uniform(0.0, 2.0 * math.pi, size=n_rays)
        dz_tilt = rng.uniform(-30.0, 30.0, size=n_rays)
        jitter = rng.uniform(-5.0, 5.0, size=(n_rays, 3))
        mid = np.array([cx, cy, cz]) + jitter
        d_vec = np.stack([200.0 * np.cos(az), 200.0 * np.sin(az), dz_tilt], axis=-1)
        p_src = mid - d_vec
        p_dst = mid + d_vec
        analytic = H.ellipsoid_chord_torch(
            torch.as_tensor(p_src, dtype=torch.float64),
            torch.as_tensor(p_dst, dtype=torch.float64),
            comp,
        ).numpy()
        assert int(np.sum(analytic > 1.0)) >= 12, f"Too few hitting rays on {comp.name}"
        pts = p_src[:, None, :] + t_quad[None, :, None] * (p_dst - p_src)[:, None, :]
        local = (pts - np.asarray(comp.center_mm)) @ comp.rot_world_to_local.T / np.asarray(comp.radii_mm)
        numeric = np.mean(np.sum(local * local, axis=-1) <= 1.0, axis=-1) * np.linalg.norm(p_dst - p_src, axis=-1)
        assert np.max(np.abs(analytic - numeric)) < 0.15, f"Mismatch on {comp.name}"

    # Also verify cylinder_chord_torch on the MTF water cylinder against numerical quadrature
    cyl = H.build_mtf_cylinder_phantom()[0]
    az = rng.uniform(0.0, 2.0 * math.pi, size=24)
    p_src = np.stack([200.0 * np.cos(az), 200.0 * np.sin(az), rng.uniform(-25.0, 25.0, size=24)], axis=-1)
    p_dst = np.stack([-200.0 * np.cos(az) + rng.uniform(-30, 30, 24), -200.0 * np.sin(az) + rng.uniform(-30, 30, 24), rng.uniform(-25.0, 25.0, size=24)], axis=-1)
    an_cyl = H.cylinder_chord_torch(torch.as_tensor(p_src, dtype=torch.float64), torch.as_tensor(p_dst, dtype=torch.float64), cyl).numpy()
    assert int(np.sum(an_cyl > 5.0)) >= 12
    pts_c = p_src[:, None, :] + t_quad[None, :, None] * (p_dst - p_src)[:, None, :]
    in_cyl = ((pts_c[..., 0] ** 2 + pts_c[..., 1] ** 2) <= cyl.radius_mm ** 2) & (np.abs(pts_c[..., 2]) <= cyl.half_height_mm)
    num_cyl = np.mean(in_cyl, axis=-1) * np.linalg.norm(p_dst - p_src, axis=-1)
    assert np.max(np.abs(an_cyl - num_cyl)) < 0.15


def test_05_single_table_nist_poly_equals_mono_70kev() -> None:
    """Test 5: Single-source NIST SRD 126 polychromatic model restricted to 70 keV reproduces mono to < 1e-6."""
    pm = H.build_physics_model()
    idx70 = int(np.argmin(np.abs(pm.energies_kev - 70.0)))
    assert pm.energies_kev[idx70] == 70.0
    ew_single = np.zeros_like(pm.energy_weights)
    ew_single[idx70] = 1.0
    pm_single = H.PhysicsModel(
        energies_kev=pm.energies_kev,
        photon_weights=ew_single,
        energy_weights=ew_single,
        mu_water_e=pm.mu_water_e,
        mu_bone_e=pm.mu_bone_e,
        mu_water_70=pm.mu_water_70,
        mu_bone_70=pm.mu_bone_70,
        hvl_al_mm=pm.hvl_al_mm,
        e_eff_kev=pm.e_eff_kev,
        e_mean_kev=70.0,
        e_mean_energy_kev=70.0,
        e_eff_al_hvl_kev=pm.e_eff_al_hvl_kev,
        water_wpc_spline=pm.water_wpc_spline,
        water_wpc_max_err_hu=pm.water_wpc_max_err_hu,
        bhc_l_water_grid=pm.bhc_l_water_grid,
        bhc_l_bone_grid=pm.bhc_l_bone_grid,
        bhc_delta_p_lut=pm.bhc_delta_p_lut,
    )
    rng = np.random.default_rng(7)
    lw = rng.uniform(0.0, 220.0, size=(32, 32))
    lb = rng.uniform(0.0, 90.0, size=(32, 32))
    p_mono = pm.forward_polychromatic(lw, lb, single_70kev=True)
    p_poly_70 = pm_single.forward_polychromatic(lw, lb, single_70kev=False, apply_water_precorrection=False)
    assert np.max(np.abs(p_poly_70 - p_mono)) < 1e-6


def test_06_roi_gt_sd_zero_both_grids() -> None:
    """Test 6: GT_SD == 0.00 HU purity (4x4x4 subvoxel) on both 0.75 mm (H1-H3) and 0.50x0.50x0.75 mm (H4) grids."""
    pm = H.build_physics_model()
    comps = H.build_head_phantom()

    # Grid A: exact H1-H3 0.75 mm isotropic coordinates (64 x 320 x 320), sub=4
    geom_a, _ = H.build_scan_geometry(H.CELL_SPECS["C1"], volume_shape=(64, 320, 320), voxel_spacing_zyx=(0.75, 0.75, 0.75))
    xa = geom_a.x_coord[np.abs(geom_a.x_coord) <= 96.0]
    ya = geom_a.y_coord[np.abs(geom_a.y_coord) <= 96.0]
    _, gt_hu_a, _ = H.eval_phantom_ground_truth(comps, geom_a.z_coord, ya, xa, pm, sub=4)
    masks_a = H.build_head_roi_masks(gt_hu_a, geom_a.z_coord, ya, xa, erosion_mm=2.25)
    for name in ("PF", "Soft", "Bleed", "Bleed_BG"):
        assert int(masks_a[name].sum()) > 50
        assert float(np.std(gt_hu_a[masks_a[name]].astype(np.float64))) == 0.0

    # Grid B: exact H4 0.50 x 0.50 x 0.75 mm coordinates (200 x 512 x 512, ROI slab |z| <= 22 mm), sub=4
    geom_b, _ = H.build_scan_geometry(H.CELL_SPECS["C3"], volume_shape=(200, 512, 512), voxel_spacing_zyx=(0.75, 0.50, 0.50))
    zb = geom_b.z_coord[np.abs(geom_b.z_coord) <= 22.0]
    xb = geom_b.x_coord[np.abs(geom_b.x_coord) <= 90.0]
    yb = geom_b.y_coord[np.abs(geom_b.y_coord) <= 95.0]
    _, gt_hu_b, _ = H.eval_phantom_ground_truth(comps, zb, yb, xb, pm, sub=4)
    masks_b = H.build_head_roi_masks(gt_hu_b, zb, yb, xb, erosion_mm=2.25)
    for name in ("PF", "Soft", "Bleed", "Bleed_BG"):
        assert int(masks_b[name].sum()) > 100
        assert float(np.std(gt_hu_b[masks_b[name]].astype(np.float64))) == 0.0


def test_07_tasmip_spectrum_hvl_eeff_and_water_lut() -> None:
    """Test 7: 22-bin 120 kVp tungsten spectrum asserts HVL in [7,8] mm Al, E_eff in [65,72] keV, midpoint water LUT < 0.05 HU."""
    pm = H.build_physics_model()
    assert pm.energies_kev.size == 22
    assert 7.0 <= pm.hvl_al_mm <= 8.0, f"HVL={pm.hvl_al_mm:.3f} mm Al outside [7.0, 8.0]"
    assert 65.0 <= pm.e_eff_kev <= 72.0, f"E_eff={pm.e_eff_kev:.2f} keV outside [65.0, 72.0]"
    assert 0.0 < pm.water_wpc_max_err_hu < 0.05, f"water LUT midpoint residual={pm.water_wpc_max_err_hu:.5g} HU"
    assert abs(float(np.sum(pm.photon_weights)) - 1.0) < 1e-12
    assert abs(float(np.sum(pm.energy_weights)) - 1.0) < 1e-12


def test_08_two_pass_water_displacement_bhc_and_pass1_bone_chords() -> None:
    """Test 8: Wide-cone z-padded Pass-1 L_bone_hat agrees with analytic WD chords (<=5% GT_seg, <=10% coarse P1 vs >50% unpadded) AND 2-pass BHC removes bone bar <= 2 HU."""
    pytest.importorskip("diffct")
    pm = H.build_physics_model()
    eye = np.eye(3, dtype=np.float64)
    f_vault = 1.65 / 1.92
    f_pet = 1.92 / 1.92
    f_brain = 1.035

    # Part A: Wide-cone (4.6 deg, V=64, dv=2.0 mm, p=1.00) z-padded Pass-1 volume vs unpadded truncation
    wd_vault = (pm.mu_bone_70 * f_vault - pm.mu_water_70) / (pm.mu_bone_70 - pm.mu_water_70)
    comps_a = [
        H.EllipsoidComponent("vault", (0.0, 0.0, 0.0), (72.0, 82.0, 60.0), eye, 0.0, +f_vault),
        H.EllipsoidComponent("brain", (0.0, 0.0, 0.0), (54.0, 64.0, 42.0), eye, +f_brain, -f_vault),
        H.EllipsoidComponent("pet_l", (-28.0, -8.0, +5.0), (16.0, 12.0, 14.0), H._rot_xyz(+25.0, +15.0), -f_brain, +f_pet),
        H.EllipsoidComponent("pet_r", (+28.0, -8.0, -5.0), (16.0, 12.0, 14.0), H._rot_xyz(-25.0, -15.0), -f_brain, +f_pet),
    ]
    comps_a_wd = [
        H.EllipsoidComponent("vault", (0.0, 0.0, 0.0), (72.0, 82.0, 60.0), eye, 0.0, +wd_vault),
        H.EllipsoidComponent("brain", (0.0, 0.0, 0.0), (54.0, 64.0, 42.0), eye, 0.0, -wd_vault),
        H.EllipsoidComponent("pet_l", (-28.0, -8.0, +5.0), (16.0, 12.0, 14.0), H._rot_xyz(+25.0, +15.0), 0.0, +1.0),
        H.EllipsoidComponent("pet_r", (+28.0, -8.0, -5.0), (16.0, 12.0, 14.0), H._rot_xyz(-25.0, -15.0), 0.0, +1.0),
    ]
    spec_wc = H.CellSpec(
        "WC_P1", 5, detector_rows=64, pitch_factor=1.00, n_turns=3.0, hypothetical_design_point=True,
        pass1_z_half_mm=66.0, detector_cols=128, views_per_turn=96, du_iso_mm=2.2, dv_iso_mm=2.0,
    )
    geom_p1, parser_wc = H.build_scan_geometry(spec_wc, volume_shape=(67, 96, 96), voxel_spacing_zyx=(2.0, 2.0, 2.0))
    lw_a, lb_a = H.project_analytic_sinograms(comps_a, geom_p1, sub_rays=2)
    _, lb_wd_true = H.project_analytic_sinograms(comps_a_wd, geom_p1, sub_rays=2)
    p_mono_a = pm.forward_polychromatic(lw_a, lb_a, single_70kev=True).astype(np.float32)

    # Slice geometry/parser to scoring-slab views (|z_s| <= 18 mm) for fast CPU diffct projection
    slab_idx = np.flatnonzero(np.abs(np.asarray(geom_p1.gantry_movements, dtype=np.float64)) <= 18.0)
    assert slab_idx.size >= 16
    from types import SimpleNamespace

    geom_slab = SimpleNamespace(**vars(geom_p1))
    geom_slab.source_pos = geom_p1.source_pos[slab_idx]
    geom_slab.gantry_movements = geom_p1.gantry_movements[slab_idx]
    geom_slab.total_projs = int(slab_idx.size)
    parser_slab = SimpleNamespace(
        du=parser_wc.du, dv=parser_wc.dv,
        dangles=parser_wc.dangles[slab_idx], dz=parser_wc.dz[slab_idx], drho=parser_wc.drho[slab_idx],
    )
    lb_wd_slab = lb_wd_true[slab_idx]

    # 1) Exact segmented ground truth on z-padded grid <= 5% rel L2
    gt_mu_a, _, _ = H.eval_phantom_ground_truth(comps_a, geom_p1.z_coord, geom_p1.y_coord, geom_p1.x_coord, pm, sub=2)
    fb_gt = H.segment_water_displacement_bone_fraction(gt_mu_a, pm)
    lb_gt_hat = H.project_diffct_bone_fraction(fb_gt, geom_slab, parser_slab, 2.0)
    rel_l2_gt = float(np.linalg.norm(lb_gt_hat - lb_wd_slab) / max(np.linalg.norm(lb_wd_slab), 1e-12))
    assert rel_l2_gt <= 0.05, f"z-padded WD GT_seg rel L2 = {rel_l2_gt:.4f} > 0.05"

    # 2) Reconstructed Pass-1 volume on z-padded grid vs unpadded (|z| <= 24 mm) truncation
    mu_p1, mf_p1 = H.reconstruct_stierstorfer_wfbp(p_mono_a, geom_p1, q_param=0.6, z_chunk_size=16, fov_check_z_half_mm=66.0)
    assert mf_p1 == 0.0
    fb_p1 = H.segment_water_displacement_bone_fraction(mu_p1, pm)
    lb_p1_hat = H.project_diffct_bone_fraction(fb_p1, geom_slab, parser_slab, 2.0)
    rel_l2_p1 = float(np.linalg.norm(lb_p1_hat - lb_wd_slab) / max(np.linalg.norm(lb_wd_slab), 1e-12))
    fb_unpad = fb_p1.copy()
    fb_unpad[np.abs(geom_p1.z_coord) > 24.0] = 0.0
    lb_unpad = H.project_diffct_bone_fraction(fb_unpad, geom_slab, parser_slab, 2.0)
    rel_l2_unpad = float(np.linalg.norm(lb_unpad - lb_wd_slab) / max(np.linalg.norm(lb_wd_slab), 1e-12))
    assert rel_l2_p1 <= 0.10, f"Coarse reconstructed Pass-1 z-padded rel L2 = {rel_l2_p1:.4f} > 0.10"
    assert rel_l2_unpad > 0.50 and rel_l2_p1 < 0.2 * rel_l2_unpad

    # Part B: 2-pass water-displacement bone BHC removes Hounsfield dark bar on a 2-bone-density (1.65 + 1.92) skull fixture
    comps_b = [
        H.EllipsoidComponent("vault", (0.0, 0.0, 0.0), (80.0, 95.0, 60.0), eye, 0.0, +f_vault),
        H.EllipsoidComponent("brain", (0.0, 0.0, 0.0), (73.0, 88.0, 53.0), eye, +f_brain, -f_vault),
        H.EllipsoidComponent("pet_l", (-34.0, 0.0, 0.0), (10.0, 6.0, 18.0), eye, -f_brain, +f_pet),
        H.EllipsoidComponent("pet_r", (+34.0, 0.0, 0.0), (10.0, 6.0, 18.0), eye, -f_brain, +f_pet),
    ]
    spec_b = H.CellSpec(
        "BHC_2D", 0, detector_rows=4, pitch_factor=0.55, n_turns=4.0, hypothetical_design_point=False,
        pass1_z_half_mm=10.0, detector_cols=128, views_per_turn=128, du_iso_mm=2.2, dv_iso_mm=0.60,
    )
    geom_b, parser_b = H.build_scan_geometry(spec_b, volume_shape=(2, 112, 112), voxel_spacing_zyx=(1.75, 1.75, 1.75))
    lw_b, lb_b = H.project_analytic_sinograms(comps_b, geom_b, sub_rays=2)
    p_wpc_b = pm.forward_polychromatic(lw_b, lb_b, single_70kev=False, apply_water_precorrection=True).astype(np.float32)
    _, gt_hu_b, _ = H.eval_phantom_ground_truth(comps_b, geom_b.z_coord, geom_b.y_coord, geom_b.x_coord, pm, sub=4)

    def _wfbp_b(sino_in: np.ndarray, g_in: object) -> np.ndarray:
        v, _ = H.reconstruct_stierstorfer_wfbp(sino_in, g_in, q_param=0.6, z_chunk_size=16)
        return v

    p_mono_b = pm.forward_polychromatic(lw_b, lb_b, single_70kev=True).astype(np.float32)
    w_mono = _wfbp_b(p_mono_b, geom_b)
    w_wpc = _wfbp_b(p_wpc_b, geom_b)
    w_oracle = _wfbp_b(p_wpc_b + pm.lookup_bhc_delta_p(lw_b, lb_b).astype(np.float32), geom_b)
    w_bhc, _ = H.reconstruct_two_pass_bhc(
        p_wpc_b, spec_b, geom_b, parser_b, pm, _wfbp_b, pass1_voxel_mm=1.5, pass1_z_half_mm=10.0, pass1_xy_shape=(144, 144)
    )
    yy_b, xx_b = np.meshgrid(geom_b.y_coord, geom_b.x_coord, indexing="ij")
    bar_roi = np.broadcast_to(((np.abs(xx_b) <= 14.0) & (np.abs(yy_b) <= 5.0))[None], gt_hu_b.shape) & (np.abs(gt_hu_b - 35.0) < 0.1)
    bias_mono = float(np.mean(pm.mu_to_hu(w_mono)[bar_roi] - gt_hu_b[bar_roi]))
    bias_wpc = float(np.mean(pm.mu_to_hu(w_wpc)[bar_roi] - gt_hu_b[bar_roi]))
    bias_oracle = float(np.mean(pm.mu_to_hu(w_oracle)[bar_roi] - gt_hu_b[bar_roi]))
    bias_bhc = float(np.mean(pm.mu_to_hu(w_bhc)[bar_roi] - gt_hu_b[bar_roi]))
    bh_only_wpc = bias_wpc - bias_mono
    bh_only_bhc = bias_bhc - bias_mono
    assert bh_only_wpc < -5.0, f"Expected dark Hounsfield bar < -5 HU before BHC, got {bh_only_wpc:+.2f} HU"
    assert abs(bias_oracle - bias_mono) <= 0.15, f"Oracle LUT residual vs mono = {abs(bias_oracle - bias_mono):.3f} HU > 0.15 HU"
    assert abs(bh_only_bhc) <= 2.0, f"Residual BH bone-bar |bias| after 2-pass BHC = {abs(bh_only_bhc):.2f} HU > 2.0 HU (was {bh_only_wpc:+.2f} HU)"


def test_09_split_2d_mask_partition_and_identity() -> None:
    """Test 9: Split-2D masks sum to 1.0 (1e-7), identity when Kat == WFBP, preserves low-freq Kat & high-freq WFBP."""
    H_sz, W_sz = 64, 64
    dx = dy = 0.75
    fy = np.fft.fftfreq(H_sz, d=dy)
    fx = np.fft.fftfreq(W_sz, d=dx)
    rho = np.hypot(fy[:, None], fx[None, :])
    f_low, f_high = 0.10, 0.20
    h_low = np.ones((H_sz, W_sz), dtype=np.float64)
    trans = (rho > f_low) & (rho < f_high)
    h_low[trans] = 0.5 * (1.0 + np.cos(np.pi * (rho[trans] - f_low) / (f_high - f_low)))
    h_low[rho >= f_high] = 0.0
    h_high = 1.0 - h_low
    assert np.max(np.abs((h_low + h_high) - 1.0)) < 1e-7

    rng = np.random.default_rng(99)
    a = rng.normal(0.02, 0.002, size=(4, H_sz, W_sz)).astype(np.float32)
    ident = H.fuse_split_2d(a, a, dx, dy)
    assert np.max(np.abs(ident - a)) < 1e-6

    yy, xx = np.meshgrid(np.arange(H_sz), np.arange(W_sz), indexing="ij")
    checker = (((xx + yy) % 2) * 2.0 - 1.0).astype(np.float32)[None] * 0.01
    dc = np.full((1, H_sz, W_sz), 0.005, dtype=np.float32)
    wfbp = np.zeros((1, H_sz, W_sz), dtype=np.float32)
    fused = H.fuse_split_2d(dc + checker, wfbp, dx, dy)
    assert np.max(np.abs(fused - dc)) < 1e-6


def test_10_mtf50_gaussian_bisection_parity() -> None:
    """Test 10: MTF50 20-step Gaussian bisection converges to <= 3% parity on a synthetic edge cylinder."""
    dx = dy = 0.75
    x = dx * (np.arange(256, dtype=np.float64) - 127.5)
    y = dy * (np.arange(256, dtype=np.float64) - 127.5)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    cyl = ((xx ** 2 + yy ** 2) <= 50.0 ** 2).astype(np.float32) * 0.02
    sharp = gaussian_filter(cyl, sigma=0.75)[None].repeat(3, axis=0)
    blurry = gaussian_filter(cyl, sigma=1.45)[None].repeat(3, axis=0)

    cal = H.calibrate_mtf50_gaussian_match(sharp, blurry, x, y, radius_mm=50.0, roi_width_mm=24.0)
    assert cal["applied_to"] == "kat"
    assert cal["raw_rel_diff"] > 0.25
    assert cal["matched_rel_diff"] <= 0.03, f"matched_rel_diff={cal['matched_rel_diff']:.4f} > 0.03"


def test_11_poisson_seed_bitwise_reproducibility() -> None:
    """Test 11: Deterministic Poisson noise (mono 70 keV & compound 120 kVp) is bitwise reproducible."""
    pm = H.build_physics_model()
    rng = np.random.default_rng(11)
    lw = rng.uniform(50.0, 180.0, size=(300, 16, 32)).astype(np.float32)
    lb = rng.uniform(0.0, 40.0, size=(300, 16, 32)).astype(np.float32)
    p_mono = pm.forward_polychromatic(lw, lb, single_70kev=True).astype(np.float32)
    seed = H.noise_seed(3, 5)

    m1 = H.add_poisson_noise_mono(p_mono, i0=3.0e5, seed=seed, max_workers=1)
    m2 = H.add_poisson_noise_mono(p_mono, i0=3.0e5, seed=seed, max_workers=4)
    assert np.array_equal(m1, m2)

    p1 = H.add_poisson_noise_poly_120kvp(lw, lb, pm, i0=3.0e5, seed=seed, max_workers=1)
    p2 = H.add_poisson_noise_poly_120kvp(lw, lb, pm, i0=3.0e5, seed=seed, max_workers=4)
    assert np.array_equal(p1, p2)


def test_12_unified_cli_entrypoint() -> None:
    """Test 12: Unified PRISM-CT benchmark CLI entrypoint resolves cleanly with zero PYTHONPATH."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    unified_cli = Path(__file__).resolve().parents[1] / "src" / "scripts" / "run_head_ct_benchmark.py"
    res = subprocess.run(
        [sys.executable, str(unified_cli), "--help"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--phantom" in res.stdout and "closed_dome" in res.stdout


def test_13_verdict_evaluator_refutation_precedence() -> None:
    """Test 13: H4 > 25 HU refutation overrides <= 1.05x CGLS-30 support."""
    fake_metrics = {
        "H4": {
            "V64": {"median_s_per_slice": 0.10, "peak_vram_gib": 4.0, "median_wall_s": 20.0},
            "V192": {"median_s_per_slice": 0.15, "peak_vram_gib": 5.0, "median_wall_s": 30.0},
            "V320": {"median_s_per_slice": 0.20, "peak_vram_gib": 6.0, "median_wall_s": 40.0},
            "V192_kat_pf_rmse": 28.0,
            "V192_cgls30_pf_rmse": 30.0,
            "V192_cgls30_wall_s": 600.0,
        }
    }
    v = H.evaluate_decoupling_verdicts(fake_metrics)
    assert v["H4"]["verdict"] == "not supported"
    assert v["H4"]["acc_ref"] is True and v["H4"]["acc_sup"] is False


def test_14_asymmetric_3d_wide_cone_sign_alignment() -> None:
    """Test 14: Asymmetric 3D off-center rotated phantom on scaled C5 (9.17 deg, p=1.00) proves zero sign flips across all 4 operators."""
    pm = H.build_physics_model()
    spec = H.CellSpec(
        "C5_ASYM", 5, detector_rows=32, pitch_factor=1.00, n_turns=3.0, hypothetical_design_point=True,
        pass1_z_half_mm=60.0, detector_cols=96, views_per_turn=96, du_iso_mm=2.9333, dv_iso_mm=6.0,
    )
    geom, parser = H.build_scan_geometry(spec, volume_shape=(16, 64, 64), voxel_spacing_zyx=(3.0, 3.0, 3.0))
    comps = [
        H.EllipsoidComponent("bg", (+6.0, -8.0, +4.0), (55.0, 62.0, 48.0), H._rot_xyz(12.0, 8.0, -5.0), 1.035, 0.0),
        H.EllipsoidComponent("asym_bone", (+22.0, +18.0, +10.0), (16.0, 12.0, 14.0), H._rot_xyz(35.0, -22.0, 15.0), -1.035, 1.0),
        H.EllipsoidComponent("asym_air", (-18.0, -24.0, -9.0), (14.0, 10.0, 11.0), H._rot_xyz(-20.0, 17.0, 9.0), -1.035, 0.0),
    ]
    lw, lb = H.project_analytic_sinograms(comps, geom, sub_rays=2)
    p_mono = pm.forward_polychromatic(lw, lb, single_70kev=True).astype(np.float32)
    gt_mu, _, _ = H.eval_phantom_ground_truth(comps, geom.z_coord, geom.y_coord, geom.x_coord, pm, sub=2)

    kat_mu = H.reconstruct_katsevich(p_mono, geom, z_chunk_size=16, cf_batch_size=128)
    wfbp_mu, mfrac = H.reconstruct_stierstorfer_wfbp(p_mono, geom, q_param=0.6, z_chunk_size=16)
    assert mfrac == 0.0

    # Assert high true correlation AND strict separation from every axis flip (x, y, z)
    for name, vol in (("Kat", kat_mu), ("WFBP", wfbp_mu)):
        c_true = float(np.corrcoef(vol.ravel(), gt_mu.ravel())[0, 1])
        c_fz = float(np.corrcoef(vol.ravel(), gt_mu[::-1].ravel())[0, 1])
        c_fy = float(np.corrcoef(vol.ravel(), gt_mu[:, ::-1].ravel())[0, 1])
        c_fx = float(np.corrcoef(vol.ravel(), gt_mu[:, :, ::-1].ravel())[0, 1])
        assert c_true > 0.98, f"{name} correlation vs GT = {c_true:.4f} <= 0.98"
        assert c_true - max(c_fz, c_fy, c_fx) > 0.05, f"{name} axis-flip ambiguity: true={c_true:.4f}, flips=({c_fz:.4f},{c_fy:.4f},{c_fx:.4f})"

    # Optional diffct forward projector vs analytic sinogram on asymmetric 3D phantom (<= 5% rel L2)
    if importlib.util.find_spec("diffct") is not None:
        geom_full, _ = H.build_scan_geometry(spec, volume_shape=(41, 80, 80), voxel_spacing_zyx=(3.0, 3.0, 3.0))
        gt_full, _, _ = H.eval_phantom_ground_truth(comps, geom_full.z_coord, geom_full.y_coord, geom_full.x_coord, pm, sub=2)
        p_diffct = H.project_diffct_bone_fraction(gt_full, geom_full, parser, 3.0)
        mid = slice(len(p_mono) // 3, 2 * len(p_mono) // 3)
        rel_l2 = float(np.linalg.norm(p_diffct[mid] - p_mono[mid]) / max(np.linalg.norm(p_mono[mid]), 1e-12))
        assert rel_l2 <= 0.05, f"diffct vs analytic asymmetric rel L2 = {rel_l2:.4f} > 0.05"


def test_15_ssp_gaussian_match_calibration() -> None:
    """Test 15: Symmetric 1D axial SSP-FWHM matching matches FWHM <= 3% in physical mm and leaves passing pairs untouched."""
    z = np.arange(-4.0, 4.01, 0.25, dtype=np.float64)
    xy = np.arange(-12.0, 12.01, 0.75, dtype=np.float64)
    zz, yy, xx = np.meshgrid(z, xy, xy, indexing="ij")
    in_disc = (xx * xx + yy * yy) <= 10.0 ** 2
    # Sharp WFBP-like SSP (FWHM ~ 0.85 mm -> sigma ~ 0.36 mm) vs broader Kat-like SSP (FWHM ~ 1.27 mm -> sigma ~ 0.54 mm)
    vol_wfbp = (np.exp(-0.5 * (zz / 0.36) ** 2) * in_disc).astype(np.float32) * 1000.0
    vol_kat = (np.exp(-0.5 * (zz / 0.54) ** 2) * in_disc).astype(np.float32) * 1000.0
    res = H.calibrate_ssp_gaussian_match(vol_kat, vol_wfbp, z, xy, xy)
    assert res["ssp_applied_to"] == "wfbp"
    assert res["raw_ssp_rel_diff"] > 0.40
    assert res["matched_ssp_rel_diff"] <= 0.03, f"matched SSP rel diff {res['matched_ssp_rel_diff']:.4f} > 0.03"
    # Expected physical sigma_z_mm ~ sqrt(0.54^2 - 0.36^2) = 0.402 mm
    assert 0.35 <= res["sigma_z_mm"] <= 0.46, f"unexpected sigma_z_mm={res['sigma_z_mm']:.4f}"
    # Already-matched pair (<= 10%) must remain strictly untouched (sigma_z_mm == 0.0)
    res_pass = H.calibrate_ssp_gaussian_match(vol_wfbp, vol_wfbp, z, xy, xy)
    assert res_pass["ssp_applied_to"] == "none" and res_pass["sigma_z_mm"] == 0.0
