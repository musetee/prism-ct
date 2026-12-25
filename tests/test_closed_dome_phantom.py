"""Pre-flight CPU physics, geometry, statistics, and CLI smoke tests for Closed-Dome Neurocranium."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import ttest_ind

import research.head_cone_beam as H
import research.head_cb_closeout as P

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_01_circular_fdk_midplane_water_cylinder_accuracy() -> None:
    """Mid-plane (|z| <= 1.5 mm) 360-deg Circular FDK reproduces r=50 mm water cylinder RMSE <= 2.0 HU, |bias| <= 1.5 HU."""
    pm = H.build_physics_model()
    spec = H.CellSpec(
        "CIRC_TEST", 10, detector_rows=32, pitch_factor=0.0, n_turns=1.0,
        hypothetical_design_point=False, pass1_z_half_mm=50.0,
        detector_cols=256, views_per_turn=384, du_iso_mm=1.1, dv_iso_mm=2.0,
    )
    geom, _ = P.build_circular_geometry(spec, volume_shape=(3, 96, 96), voxel_spacing_zyx=(1.0, 2.0, 2.0))
    cyl = H.build_mtf_cylinder_phantom()
    lw, lb = H.project_analytic_sinograms(cyl, geom, sub_rays=2)
    p = pm.forward_polychromatic(lw, lb, single_70kev=True).astype(np.float32)
    _, gt_hu, _ = H.eval_phantom_ground_truth(cyl, geom.z_coord, geom.y_coord, geom.x_coord, pm, sub=4)
    vol, mfrac = P.reconstruct_circular_fdk(p, geom, z_chunk_size=3, fov_check_radius_mm=60.0, fov_check_z_half_mm=1.5)
    assert mfrac == 0.0
    vol_hu = pm.mu_to_hu(vol)
    yy, xx = np.meshgrid(geom.y_coord, geom.x_coord, indexing="ij")
    core = ((xx ** 2 + yy ** 2) <= (40.0 ** 2))[None] & (np.abs(geom.z_coord)[:, None, None] <= 1.5)
    err = vol_hu[core].astype(np.float64) - gt_hu[core].astype(np.float64)
    rmse = float(np.sqrt(np.mean(err * err)))
    bias = float(np.mean(err))
    assert rmse <= 2.0, f"Circular FDK mid-plane RMSE={rmse:.3f} HU > 2.0 HU"
    assert abs(bias) <= 1.5, f"Circular FDK mid-plane |bias|={abs(bias):.3f} HU > 1.5 HU"


def test_02_circular_fdk_asymmetric_sphere_centroid() -> None:
    """Asymmetric off-axis/off-midplane sphere (+32, -21, +18) mm validates Circular FDK U/V/z signs <= 0.50 mm/axis."""
    pm = H.build_physics_model()
    spec = H.CellSpec(
        "CIRC_SIGN", 10, detector_rows=96, pitch_factor=0.0, n_turns=1.0,
        hypothetical_design_point=False, pass1_z_half_mm=50.0,
        detector_cols=192, views_per_turn=192, du_iso_mm=1.45, dv_iso_mm=1.5,
    )
    target = (32.0, -21.0, 18.0)
    sph = [H.EllipsoidComponent("asym_sphere", target, (10.0, 10.0, 10.0), np.eye(3, dtype=np.float64), 1.5, 0.0)]
    geom, _ = P.build_circular_geometry(spec, volume_shape=(25, 80, 80), voxel_spacing_zyx=(1.5, 1.5, 1.5), z_center_mm=18.0)
    lw, lb = H.project_analytic_sinograms(sph, geom, sub_rays=2)
    p = pm.forward_polychromatic(lw, lb, single_70kev=True).astype(np.float32)
    vol, _ = P.reconstruct_circular_fdk(p, geom, z_chunk_size=16, fov_check_radius_mm=60.0, fov_check_z_half_mm=30.0)
    zz, yy, xx = np.meshgrid(geom.z_coord, geom.y_coord, geom.x_coord, indexing="ij")
    w = np.where(vol >= 0.5 * float(np.max(vol)), vol, 0.0).astype(np.float64)
    w_sum = float(np.sum(w))
    assert w_sum > 0.0
    cx = float(np.sum(w * xx) / w_sum)
    cy = float(np.sum(w * yy) / w_sum)
    cz = float(np.sum(w * zz) / w_sum)
    assert abs(cx - target[0]) <= 0.50, f"cx={cx:.3f} vs {target[0]}"
    assert abs(cy - target[1]) <= 0.50, f"cy={cy:.3f} vs {target[1]}"
    assert abs(cz - target[2]) <= 0.50, f"cz={cz:.3f} vs {target[2]}"


def test_03_phantom_b_pairwise_disjoint_and_inside_cavity() -> None:
    """Phantom B has 0 outside-cavity voxels and 0 pairwise overlapping voxels across all 21 insert pairs."""
    pb = P.build_spherical_head_phantom()
    res = P.verify_phantom_b_disjointness(pb, step_mm=1.0)
    assert res["n_inserts"] == 7
    assert res["n_pairs_checked"] == 21
    assert res["total_outside_cavity_voxels"] == 0, f"Outside cavity: {res['outside_cavity_counts']}"
    assert res["total_overlapping_voxels"] == 0, f"Overlaps: {res['overlapping_pairs']}"
    assert res["passed"] is True


def test_04_phantom_b_circular_object_coverage_and_discrete_rows() -> None:
    """Phantom B fits inside 320-row circular cone with >=22 mm clearance and discrete row support; Phantom A discloses cap truncation."""
    pb = P.build_spherical_head_phantom()
    cov_b = P.verify_circular_object_coverage(pb, P.CIRC320_SPEC)
    assert cov_b["exact_ellipsoid_clearance_mm"] >= 22.0
    assert cov_b["bounding_cyl_margin_mm"] >= 9.0
    assert cov_b["max_abs_w_iso_mm"] <= 94.5
    assert cov_b["zero_object_truncation"] is True
    assert cov_b["discrete_row_support_ok"] is True

    pa = H.build_head_phantom()
    cov_a = P.verify_circular_object_coverage(pa, P.CIRC320_SPEC)
    # Phantom A (r_z = 110 mm) has polar cap truncation above 86.54 mm -> honestly detected
    assert cov_a["exact_ellipsoid_clearance_mm"] < 0.0
    assert cov_a["zero_object_truncation"] is False


def test_05_phantom_b_eight_eroded_rois_and_invariants() -> None:
    """All 8 Phantom B eroded ROIs (2.25 mm 3D erosion) are non-empty, GT_SD==0, and satisfy subset/disjointness invariants."""
    pm = H.build_physics_model()
    pb = P.build_spherical_head_phantom()
    # Evaluate exact clinical spacing (224x320x320 @ 0.75 mm) at sub=1 for fast full-grid ROI check
    geom_b, _ = P.build_circular_geometry(P.CIRC320_SPEC, volume_shape=(224, 320, 320), voxel_spacing_zyx=(0.75, 0.75, 0.75))
    _, gt_hu, _ = H.eval_phantom_ground_truth(pb, geom_b.z_coord, geom_b.y_coord, geom_b.x_coord, pm, sub=1, z_chunk=32)
    masks, manifest = P.build_spherical_head_roi_masks(gt_hu, geom_b.z_coord, geom_b.y_coord, geom_b.x_coord, erosion_mm=2.25)
    assert len(masks) == 8
    assert manifest["all_gt_sd_zero"] is True
    assert manifest["invariants_passed"] is True
    for name in ("WholeBrain", "Dome_ROI", "PF", "PF_bar", "PF_Bleed", "PF_BG", "Dome_Bleed", "Dome_BG"):
        assert manifest["rois"][name]["voxels"] > 0
        assert manifest["rois"][name]["gt_sd_hu"] == 0.0
        assert manifest["rois"][name]["within_abs_z_58"] is True
        assert manifest["rois"][name]["z_min_mm"] >= -58.0 - 1e-6
        assert manifest["rois"][name]["z_max_mm"] <= 58.0 + 1e-6
    inter = manifest["pairwise_intersection_voxels"]
    assert inter["Dome_BG"]["WholeBrain"] == manifest["rois"]["Dome_BG"]["voxels"]
    assert inter["PF_BG"]["WholeBrain"] == manifest["rois"]["PF_BG"]["voxels"]
    # Bleed cores are +55 HU; brain parenchyma ROIs are +35 HU
    assert manifest["rois"]["PF_Bleed"]["gt_mean_hu"] == pytest.approx(55.0, abs=1e-3)
    assert manifest["rois"]["Dome_Bleed"]["gt_mean_hu"] == pytest.approx(55.0, abs=1e-3)
    assert manifest["rois"]["Dome_ROI"]["gt_mean_hu"] == pytest.approx(35.0, abs=1e-3)


def test_06_katsevich_three_arms_bug10_and_bicubic_ssp() -> None:
    """3-variant Katsevich wrapper separates midpoint z-centering from bicubic axial peak sharpening."""
    pm = H.build_physics_model()
    spec = H.CellSpec(
        "C5_DISC", 5, detector_rows=64, pitch_factor=1.0, n_turns=2.0,
        hypothetical_design_point=True, pass1_z_half_mm=50.0,
        detector_cols=64, views_per_turn=128, du_iso_mm=4.4, dv_iso_mm=2.4,
    )
    geom, _ = H.build_scan_geometry(spec, volume_shape=(25, 11, 11), voxel_spacing_zyx=(0.5, 2.0, 2.0))
    disc = P.build_ssp_disc_phantom_at_z(0.0, half_height_mm=0.5, radius_mm=12.0)
    lw, lb = H.project_analytic_sinograms(disc, geom, sub_rays=2)
    p = pm.forward_polychromatic(lw, lb, single_70kev=True).astype(np.float32)

    v_pre = P.reconstruct_katsevich_variant(p, geom, variant="bilinear_precenter", z_chunk_size=25)
    v_lin = P.reconstruct_katsevich_variant(p, geom, variant="bilinear_centered", z_chunk_size=25)
    v_bic = P.reconstruct_katsevich_variant(p, geom, variant="bicubic_centered", z_chunk_size=25)

    z = geom.z_coord
    prof_pre = v_pre[:, 5, 5]
    prof_lin = v_lin[:, 5, 5]
    prof_bic = v_bic[:, 5, 5]
    peak_z_pre = float(z[int(np.argmax(prof_pre))])
    peak_z_lin = float(z[int(np.argmax(prof_lin))])
    # Midpoint centering moves axial peak closer to z=0 than pre-center bilinear
    assert abs(peak_z_lin) <= abs(peak_z_pre) + 1e-6
    assert abs(peak_z_lin) <= 0.55
    # Bicubic preserves a sharper axial peak than bilinear
    assert float(np.max(prof_bic)) > float(np.max(prof_lin))
    with pytest.raises(ValueError, match="Unknown Katsevich variant"):
        P.reconstruct_katsevich_variant(p, geom, variant="invalid_variant")


def test_07_oracle_bhc_recovers_exact_70kev_mono() -> None:
    """Analytic-oracle BHC LUT restores noiseless 120 kVp WPC sinograms to 70 keV mono within < 0.002 line integral."""
    pm = H.build_physics_model()
    lw = np.linspace(0.0, 220.0, 45, dtype=np.float32)[:, None] * np.ones((1, 25), dtype=np.float32)
    lb = np.ones((45, 1), dtype=np.float32) * np.linspace(0.0, 90.0, 25, dtype=np.float32)[None, :]
    p_mono = pm.forward_polychromatic(lw, lb, single_70kev=True).astype(np.float32)
    p_wpc = pm.forward_polychromatic(lw, lb, single_70kev=False, apply_water_precorrection=True).astype(np.float32)
    p_ora, diag = P.apply_oracle_bhc_sinogram(p_wpc, lw, lb, pm)
    assert diag["mode"] == "analytic_oracle_bhc"
    raw_err = float(np.max(np.abs(p_wpc - p_mono)))
    ora_err = float(np.max(np.abs(p_ora - p_mono)))
    assert raw_err > 0.15  # Substantial cranial bone beam hardening before BHC
    assert ora_err < 1e-4, f"Oracle BHC residual {ora_err:.6e} too large"


def test_08_welch_unpaired_ci_and_cnr_formula() -> None:
    """Welch CI matches scipy.stats.ttest_ind(equal_var=False) and CNR uses ddof=1 noise SD."""
    a = np.array([34.2, 35.1, 33.8, 36.0, 34.7, 35.5, 34.9, 35.3])
    b = np.array([15.8, 16.4, 15.2, 17.1, 16.0, 15.9, 16.3, 15.5])
    ci = P.welch_and_unpaired_bootstrap_ci(a, b)
    res_sp = ttest_ind(a, b, equal_var=False)
    sp_ci = res_sp.confidence_interval(confidence_level=0.95)
    assert ci["welch_t_ci95_lo"] == pytest.approx(float(sp_ci.low), abs=1e-9)
    assert ci["welch_t_ci95_hi"] == pytest.approx(float(sp_ci.high), abs=1e-9)
    assert ci["welch_t_ci95_lo"] > 0.0 and ci["boot_ci95_lo"] > 0.0

    # Exact ddof=1 CNR check on synthetic Phantom B masks
    gt = np.full((6, 6, 6), 35.0, dtype=np.float32)
    nl = gt.copy()
    noisy = gt.copy()
    masks = {k: np.zeros((6, 6, 6), dtype=bool) for k in ("WholeBrain", "Dome_ROI", "PF", "PF_bar", "PF_Bleed", "PF_BG", "Dome_Bleed", "Dome_BG")}
    masks["WholeBrain"][:, :, :] = True
    masks["Dome_ROI"][3:, :, :] = True
    masks["PF"][:3, :, :] = True
    masks["PF_bar"][:2, :2, :2] = True
    masks["PF_Bleed"][0, 0, :4] = True
    masks["PF_BG"][0, 1, :4] = True
    masks["Dome_Bleed"][4, 0, :4] = True
    masks["Dome_BG"][4, 1, :4] = True
    noisy[masks["PF_Bleed"]] = 55.0
    bg_noise = np.array([-4.0, -2.0, +2.0, +4.0], dtype=np.float32)
    noisy[masks["PF_BG"]] = 35.0 + bg_noise
    noisy[masks["Dome_Bleed"]] = 55.0
    noisy[masks["Dome_BG"]] = 35.0 + bg_noise
    sc = P.score_phantom_b(noisy, gt, masks, noiseless_hu=nl)
    expected_sd = float(np.std(bg_noise.astype(np.float64), ddof=1))
    assert sc["pf_bg_sd"] == pytest.approx(expected_sd, abs=1e-9)
    assert sc["pf_bleed_cnr"] == pytest.approx(20.0 / expected_sd, abs=1e-9)


def test_09_verdict_logic_and_refutation_precedence() -> None:
    """Verdicts enforce hypothesis thresholds, refutation precedence, and pre-flight invalidation."""
    good = {
        "H1": {
            "mono70_raw_pf_reduction_bilinear_precenter": 0.90,
            "mono70_raw_pf_reduction_bicubic": 0.92,
            "mono70_matched_pf_reduction_bicubic": 0.93,
            "raw_ssp_wfbp_mm": 0.85,
            "raw_ssp_bilinear_precenter_mm": 1.25,
            "raw_ssp_bicubic_mm": 1.05,
            "poly120_bhc_raw_pf_reduction_bicubic": 0.85,
            "poly120_bhc_matched_pf_reduction_bicubic": 0.86,
            "poly120_bhc_noisy_raw_pf_reduction_mean_bicubic": 0.55,
            "poly120_bhc_noisy_matched_pf_reduction_mean_bicubic": 0.56,
            "poly120_bhc_noisy_raw_diff_ci": {"t_ci95_lo": 15.0},
            "poly120_bhc_noisy_matched_diff_ci": {"t_ci95_lo": 15.0},
        },
        "H2": {
            "mono70_pf_reduction_vs_circ": 0.80,
            "mono70_pf_offmid_reduction_vs_circ": 0.85,
            "poly120_bhc_est_pf_reduction_vs_circ": 0.70,
            "poly120_bhc_oracle_pf_reduction_vs_circ": 0.65,
            "poly120_bhc_noisy_pf_reduction_mean_vs_circ": 0.40,
            "poly120_bhc_noisy_diff_ci": {"welch_t_ci95_lo": 8.0, "boot_ci95_lo": 8.2},
        },
        "H3": {
            "mono70_dome_reduction_vs_circ": 0.85,
            "mono70_whole_brain_reduction_vs_circ": 0.80,
            "mono70_dome_reduction_vs_wfbp": 0.82,
            "mono70_whole_brain_reduction_vs_wfbp": 0.78,
            "mono70_kat_dome_rmse": 2.5,
            "mono70_kat_pf_rmse": 3.0,
            "poly120_bhc_pf_reduction_vs_circ": 0.80,
            "poly120_bhc_dome_reduction_vs_circ": 0.80,
            "poly120_bhc_pf_reduction_vs_wfbp": 0.80,
            "poly120_bhc_dome_reduction_vs_wfbp": 0.80,
            "poly120_bhc_pf_bar_abs_bias_reduction_vs_circ": 0.90,
            "poly120_bhc_pf_bar_abs_bias_reduction_vs_wfbp": 0.90,
            "poly120_bhc_kat_pf_bar_bias": -1.2,
            "noisy70_wb_diff_vs_wfbp_ci": {"t_ci95_lo": 10.0},
            "noisy70_dome_diff_vs_wfbp_ci": {"t_ci95_lo": 12.0},
            "noisy70_wb_diff_vs_circ_ci": {"welch_t_ci95_lo": 15.0},
            "noisy70_dome_diff_vs_circ_ci": {"welch_t_ci95_lo": 18.0},
            "noisy70_kat_pf_bleed_cnr_mean": 2.2,
            "noisy70_kat_dome_bleed_cnr_mean": 2.5,
        },
    }
    v_ok = P.evaluate_closeout_verdicts(good, preflight_passed=True)
    assert v_ok["overall"] == "supported"
    assert v_ok["H1"]["verdict"] == "supported"
    assert v_ok["H2"]["verdict"] == "supported"
    assert v_ok["H3"]["verdict"] == "supported"

    # Pre-flight failure invalidates everything immediately
    v_inv = P.evaluate_closeout_verdicts(good, preflight_passed=False)
    assert v_inv["overall"] == "invalid"

    # Refutation precedence on H1 (SSP fails to narrow) -> overall partly supported
    bad_h1 = json.loads(json.dumps(good))
    bad_h1["H1"]["raw_ssp_bicubic_mm"] = 1.26
    v_part = P.evaluate_closeout_verdicts(bad_h1, preflight_passed=True)
    assert v_part["H1"]["verdict"] == "not supported"
    assert v_part["overall"] == "partly supported"


def test_10_unified_cli_help() -> None:
    """Unified PRISM-CT benchmark CLI parses cleanly with zero PYTHONPATH."""
    env = {k: v for k, v in dict(__import__("os").environ).items() if k != "PYTHONPATH"}
    unified_cli = Path(__file__).resolve().parents[1] / "src" / "scripts" / "run_head_ct_benchmark.py"
    r = subprocess.run([sys.executable, str(unified_cli), "--help"], capture_output=True, text=True, env=env, check=False)
    assert r.returncode == 0, f"unified CLI --help failed:\n{r.stdout}\n{r.stderr}"
    assert "--task" in r.stdout and "stage1" in r.stdout
