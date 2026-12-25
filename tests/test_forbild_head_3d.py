"""CPU unit tests for official 3D FORBILD Head Phantom zero-inverse-crime module."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import research.forbild_head_3d as F3D
import research.head_cone_beam as H


@pytest.fixture(scope="module")
def forbild_model() -> F3D.ForbildHeadModel:
    return F3D.load_forbild_head_model(verify_sha256=True)


def test_parse_and_disjoint_assertions(forbild_model: F3D.ForbildHeadModel) -> None:
    assert len(forbild_model.all_primitives) == 479
    assert len(forbild_model.macro_primitives) == 18
    assert forbild_model.right_ear_spheres.shape == (317, 4)
    assert forbild_model.left_ear_ellipsoids.shape == (144, 6)
    chk = forbild_model.disjoint_checks
    assert chk["right_ear_all_inside_temporal_bone"] is True
    assert chk["right_ear_min_gap_mm"] > 0.99
    assert chk["left_ear_pairwise_overlaps"] == 0
    assert chk["left_ear_all_inside_brain_only"] is True
    assert chk["left_ear_other_macro_hits"] == 0


def test_primitive_chords_match_dense_quadrature(forbild_model: F3D.ForbildHeadModel) -> None:
    """Verify Sphere, Ellipsoid, clipped Ellipsoid, Ellipsoid_free, Ellipt_Cyl, and Cone_y."""
    rng = np.random.default_rng(20261203)
    # Representative index of every primitive kind in macro_primitives:
    # 0=Ellipsoid, 4=Sphere, 8=Ellipt_Cyl("14"), 10=Ellipsoid_free("8"), 15=Cone_y("16"), 17=clipped Ellipsoid
    sample_indices = [0, 4, 8, 9, 10, 12, 14, 15, 16, 17]
    for idx in sample_indices:
        prim = forbild_model.macro_primitives[idx]
        c = np.asarray(prim.center_mm, dtype=np.float64)
        # Generate 40 rays aimed near primitive center (including steep & shallow angles)
        n_rays = 40
        dirs = rng.normal(size=(n_rays, 3))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        # Aim near center with small random offset
        target = c[None, :] + rng.uniform(-8.0, 8.0, size=(n_rays, 3))
        p_src = target - 250.0 * dirs
        t0, t1 = F3D.ray_primitive_interval_torch(
            torch.tensor(p_src, dtype=torch.float64),
            torch.tensor(dirs, dtype=torch.float64),
            prim,
        )
        analytic_len = (t1 - t0).numpy()

        # Dense 1D quadrature over t in [100, 400] mm (dt = 0.015 mm -> 20,000 samples)
        ts = np.linspace(100.0, 400.0, 20001, dtype=np.float64)
        dt = ts[1] - ts[0]
        pts = p_src[:, None, :] + ts[None, :, None] * dirs[:, None, :]
        inside = F3D._point_inside_primitive_np(pts, prim)
        num_len = inside.sum(axis=1) * dt
        max_err = float(np.max(np.abs(analytic_len - num_len)))
        assert max_err < 0.05, f"Primitive {idx} ({prim.kind} {prim.name}) max chord error {max_err:.4f} mm"
        assert float(analytic_len.max()) > 0.5, f"Primitive {idx} never hit in test!"


def test_independent_hand_derived_chord_anchors(forbild_model: F3D.ForbildHeadModel) -> None:
    """Must-Fix #3 independent anchor: hand-calculated FORBILD Head chord lengths from published spec.

    1. Ray along +x through (y=0, z=0):
       - Outer skull ("5"): x in [-96, +96] mm (bone)
       - Brain ("6"): x in [-90, +90] mm (rho=1.050)
       - Ventricle ("12"): centered at y=-36, dy=36 -> tangent at y=0 (zero chord)
       - Frontal sinus ("7"): centered at y=+84, dy=30 -> y in [54,114] (missed)
       - Right temporal bone (macro #17): x in [49, 91] mm (x<91 clip, bone)
       - 9 mid-level right-ear air spheres on (y=0, z=0): x=56,60,...,88 mm, r=1.5 mm -> 9 * 3.0 = 27.0 mm air
       - 1 left-ear bone resolution ellipsoid (#127, Element 43) at (x=-67.6, y=0.10, z=0.0), dx=dy=0.125 mm:
         chord = 2 * 0.125 * sqrt(1 - (0.10/0.125)^2) = 0.25 * 0.6 = 0.150000 mm (3-4-5 triangle!)
       Exact hand calculation:
         L_bone = 6.0 (left skull) + 0.15 (left ear #127) + (42.0 - 27.0) (temporal bone - 9 bubbles) + 5.0 (right skull) = 26.150000 mm
         L_water = 1.050 * (139.0 - 0.15) = 145.792500 mm
    2. Ray along +x through (y=0, z=+50 mm) — misses inner ears & skull-base bones, pierces outer skull + brain only:
       - Skull ("5"): dx=96, dz=125 -> x_half = 96 * sqrt(1 - (50/125)^2) = 96 * sqrt(0.84)
       - Brain ("6"): dx=90, dz=119 -> x_half = 90 * sqrt(1 - (50/119)^2)
         L_bone = 2 * (x_skull - x_brain), L_water = 1.050 * 2 * x_brain
    3. Ray along +z through (x=132, y=0) [miss] & (x=50, y=0) [pierces clipped temporal bone x<91].
    """
    import math

    # Anchor 1: x-axis through (y=0, z=0)
    p1 = np.array([[-300.0, 0.0, 0.0]], dtype=np.float64)
    u1 = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    lw1, lb1 = F3D.eval_forbild_rays_fast_torch(torch.tensor(p1), torch.tensor(u1), forbild_model)
    assert float(lb1[0]) == pytest.approx(26.15, abs=1e-6)
    assert float(lw1[0]) == pytest.approx(145.7925, abs=1e-6)

    # Anchor 2: x-axis at (y=0, z=+50 mm) — pure skull + brain
    x_sk = 96.0 * math.sqrt(1.0 - (50.0 / 125.0) ** 2)
    x_br = 90.0 * math.sqrt(1.0 - (50.0 / 119.0) ** 2)
    p2 = np.array([[-300.0, 0.0, 50.0]], dtype=np.float64)
    u2 = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    lw2, lb2 = F3D.eval_forbild_rays_fast_torch(torch.tensor(p2), torch.tensor(u2), forbild_model)
    assert float(lb2[0]) == pytest.approx(2.0 * (x_sk - x_br), abs=1e-6)
    assert float(lw2[0]) == pytest.approx(1.050 * 2.0 * x_br, abs=1e-6)

    # Anchor 3: z-axis at (x=50, y=0) pierces clipped temporal bone x<91 (z_half = 18*sqrt(1-((50-91)/42)^2))
    # whereas z-axis at (x=132, y=0) is outside skull AND x>91 -> must give 0 bone (verifies clip sign x<91!)
    p3 = np.array([[132.0, 0.0, -300.0], [50.0, 0.0, -300.0]], dtype=np.float64)
    u3 = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    lw3, lb3 = F3D.eval_forbild_rays_fast_torch(torch.tensor(p3), torch.tensor(u3), forbild_model)
    assert float(lb3[0]) == pytest.approx(0.0, abs=1e-9)
    assert float(lw3[0]) == pytest.approx(0.0, abs=1e-9)
    # At x=50, y=0: temporal bone z_half = 18*sqrt(1 - (41/42)^2)
    z_sk = 125.0 * math.sqrt(1.0 - (50.0 / 96.0) ** 2)
    z_br = 119.0 * math.sqrt(1.0 - (50.0 / 90.0) ** 2)
    z_tb = 18.0 * math.sqrt(1.0 - (41.0 / 42.0) ** 2)
    assert float(lb3[1]) == pytest.approx(2.0 * (z_sk - z_br) + 2.0 * z_tb, abs=1e-6)
    assert float(lw3[1]) == pytest.approx(1.050 * 2.0 * (z_br - z_tb), abs=1e-6)


def test_fast_decomposed_matches_bruteforce_479_csg(forbild_model: F3D.ForbildHeadModel) -> None:
    """Pre-flight gate: fast GPU/CPU decomposed evaluator == brute-force 479-primitive CSG,
    explicitly piercing EVERY ONE of the 461 micro-primitives + 150 random skull-base rays."""
    rng = np.random.default_rng(20261203)
    # Guaranteed hit on EVERY ONE of the 317 right-ear bubbles and 144 left-ear ellipsoids!
    targets = np.vstack(
        [
            forbild_model.right_ear_spheres[:, :3],  # 317 centers
            forbild_model.left_ear_ellipsoids[:, :3],  # 144 centers
            rng.uniform([-75.0, -115.0, -45.0], [75.0, 100.0, 45.0], size=(150, 3)),  # general skull base
        ]
    )
    n_tot = len(targets)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=(n_tot,))
    zs = rng.uniform(-60.0, 60.0, size=(n_tot,))
    p_src = np.stack([595.0 * np.cos(phi), 595.0 * np.sin(phi), zs], axis=-1)
    u_dir = targets - p_src
    u_dir /= np.linalg.norm(u_dir, axis=-1, keepdims=True)

    lw_ref, lb_ref = F3D.trace_forbild_bruteforce_cpu(p_src, u_dir, forbild_model)
    lw_fast_t, lb_fast_t = F3D.eval_forbild_rays_fast_torch(
        torch.tensor(p_src, dtype=torch.float64),
        torch.tensor(u_dir, dtype=torch.float64),
        forbild_model,
    )
    lw_fast = lw_fast_t.numpy()
    lb_fast = lb_fast_t.numpy()

    err_w = float(np.max(np.abs(lw_fast - lw_ref)))
    err_b = float(np.max(np.abs(lb_fast - lb_ref)))
    assert err_w < 1e-6, f"L_water mismatch vs brute-force 479-primitive CSG: {err_w:.3e} mm"
    assert err_b < 1e-6, f"L_bone mismatch vs brute-force 479-primitive CSG: {err_b:.3e} mm"
    assert float(lb_ref.max()) > 20.0
    assert float(lw_ref.max()) > 100.0


def test_ground_truth_and_roi_manifest_coarse(forbild_model: F3D.ForbildHeadModel) -> None:
    """Verify GT evaluation and strictly zero-SD eroded parenchyma ROIs on a fast coarse grid."""
    physics = H.build_physics_model()
    gt_mono, gt_poly = F3D.eval_forbild_ground_truth(
        forbild_model,
        physics,
        volume_shape=(64, 176, 176),
        voxel_spacing_zyx=(1.5, 1.5, 1.5),
        sub=2,
        z_chunk=16,
    )
    assert gt_mono.shape == (64, 176, 176)
    assert float(gt_mono.min()) == pytest.approx(-1000.0, abs=1.0)
    assert float(gt_mono.max()) == pytest.approx(800.0, abs=1.0)
    assert float(gt_poly.max()) > 1550.0  # NIST cortical bone at 70 keV VMI (~1593.5 HU)

    rois, manifest = F3D.build_forbild_roi_masks(
        gt_mono,
        forbild_model,
        voxel_spacing_zyx=(1.5, 1.5, 1.5),
        erode_iters=2,
    )
    for rname in ("Brain_All", "Brain_Central", "Brain_OffMid", "Brain_PF_Base"):
        assert manifest[rname]["gt_sd_hu"] == pytest.approx(0.0, abs=1e-4)
        assert manifest[rname]["gt_mean_hu"] == pytest.approx(50.0, abs=1e-4)

    # Perfect GT scored against itself gives 0 RMSE and exact lesion contrasts
    scores = F3D.score_forbild_volume(gt_mono, gt_mono, rois)
    assert scores["Brain_All_rmse"] == pytest.approx(0.0, abs=1e-5)
    assert scores["Subdural13_contrast_hu"] == pytest.approx(5.0, abs=0.05)
    assert scores["Sphere3_contrast_hu"] == pytest.approx(2.5, abs=0.05)
    assert scores["Sphere4_contrast_hu"] == pytest.approx(-2.5, abs=0.05)
    assert scores["RightEar_pearson_r"] == pytest.approx(1.0, abs=1e-6)
