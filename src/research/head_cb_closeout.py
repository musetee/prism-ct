"""Head CT Cone-Beam Closeout & Closed-Dome Neurocranium Module.

Modular extension layered on top of ``src/research/head_cone_beam.py``
implementing:
  1. H1: 320-row axial SSP & Katsevich 3-variant isolation (bilinear pre-center,
     bilinear midpoint-centered, bicubic Catmull-Rom rebinning/BP), both raw and
     axially SSP-matched, on identical 320-row helical sinograms.
  2. H2: Simulated clinical 320-row single-rotation 360-deg curved-detector
     Circular Cone-Beam FDK (V=320, 9.17 deg, z_s=0) vs helical exact 1-PI
     Katsevich on Phantom A (70 keV VMI + 120 kVp under both Pass-1 estimated
     2-pass bone BHC and analytic-oracle bone-path BHC).
  3. H3: Pairwise-disjoint Closed-Dome Spherical 3D Head Phantom (Phantom B:
     r_x=80, r_y=90, r_z=72 mm, 224x320x320 @ 0.75 mm, z in [-84, +84] mm,
     0 outside-cavity voxels, 0 pairwise overlaps across all 21 insert pairs,
     22.55 mm exact circular cone clearance) stressing off-midplane dome and
     posterior-fossa Tuy shading across Circular FDK, helical WFBP, and helical
     exact Katsevich.
"""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion
from scipy.stats import t as student_t

import research.head_cone_beam as H

from KatNet.baseline.recon_circular_fdk import _curved_equiangular_ramp_kernel, reconstruct_circular_fdk

# ---------------------------------------------------------------------------
# 1. Scanner Specs & Deterministic Seed Policies
# ---------------------------------------------------------------------------

C5_SPEC: H.CellSpec = H.CELL_SPECS["C5"]

CIRC320_SPEC: H.CellSpec = H.CellSpec(
    cell_id="CIRC320",
    cell_idx=10,
    detector_rows=320,
    pitch_factor=0.0,
    n_turns=1.0,
    hypothetical_design_point=False,
    pass1_z_half_mm=114.0,
    detector_cols=512,
    views_per_turn=1152,
    sod_mm=595.0,
    sdd_mm=1085.6,
    du_iso_mm=0.55,
    dv_iso_mm=0.60,
)

KATSEVICH_VARIANTS: tuple[str, ...] = ("bilinear_precenter", "bilinear_centered", "bicubic_centered")


def h1_helical_seed(seed_idx: int) -> int:
    """Shared deterministic 320-row helical seed across WFBP and all 3 Katsevich variants."""
    return 20261202 + 5000 + 10 * int(seed_idx)


def h2_circular_seed(seed_idx: int) -> int:
    """Independent acquisition seed for H2 360-deg Circular FDK."""
    return 20261203 + 22000 + 10 * int(seed_idx)


def h3_helical_seed(seed_idx: int) -> int:
    """Shared helical sinogram seed for H3 WFBP and Katsevich on Phantom B."""
    return 20261203 + 31000 + 10 * int(seed_idx)


def h3_circular_seed(seed_idx: int) -> int:
    """Independent acquisition seed for H3 360-deg Circular FDK on Phantom B."""
    return 20261203 + 32000 + 10 * int(seed_idx)


# ---------------------------------------------------------------------------
# 2. Curved-Detector Circular Geometry & Katsevich 3-Variant Wrapper
# ---------------------------------------------------------------------------


def build_circular_geometry(
    spec: H.CellSpec,
    *,
    volume_shape: tuple[int, int, int] = (64, 320, 320),
    voxel_spacing_zyx: tuple[float, float, float] = (0.75, 0.75, 0.75),
    z_center_mm: float = 0.0,
) -> tuple[SimpleNamespace, SimpleNamespace]:
    """Build exact 360-deg single-rotation curved-detector circular geometry (z_s == 0)."""
    D, H_ny, W_nx = map(int, volume_shape)
    dz, dy, dx = map(float, voxel_spacing_zyx)
    n_views = int(spec.views_per_turn)
    delta_s = 2.0 * math.pi / float(n_views)
    source_pos = delta_s * (np.arange(n_views, dtype=np.float64) - 0.5 * (n_views - 1))
    gantry_movements = np.zeros(n_views, dtype=np.float64)

    psize_u_rad = spec.du_det_mm / spec.sdd_mm
    psize_w_mm = spec.dv_det_mm
    col_coords = psize_u_rad * (np.arange(spec.detector_cols, dtype=np.float64) - 0.5 * (spec.detector_cols - 1))
    row_coords = psize_w_mm * (np.arange(spec.detector_rows, dtype=np.float64) - 0.5 * (spec.detector_rows - 1))
    cf1_col_coords = col_coords + 0.5 * psize_u_rad

    x_coord = dx * (np.arange(W_nx, dtype=np.float64) - 0.5 * (W_nx - 1))
    y_coord = dy * (np.arange(H_ny, dtype=np.float64) - 0.5 * (H_ny - 1))
    z_coord = z_center_mm + dz * (np.arange(D, dtype=np.float64) - 0.5 * (D - 1))

    geometry = SimpleNamespace(
        detector_mode="curve",
        detector_rows=int(spec.detector_rows),
        detector_cols=int(spec.detector_cols),
        detector_psize_u=np.float32(psize_u_rad),
        detector_psize_w=np.float32(psize_w_mm),
        detector_rows_center=float(0.5 * (spec.detector_rows + 1)),
        col_coords=col_coords.astype(np.float32),
        row_coords=row_coords.astype(np.float32),
        cf1_col_coords=cf1_col_coords.astype(np.float32),
        cf1_row_coords=row_coords.astype(np.float32),
        total_projs=n_views,
        projections_per_2pi=int(spec.views_per_turn),
        sod=np.float32(spec.sod_mm),
        sdd=np.float32(spec.sdd_mm),
        lambda_0=np.float32(0.0),
        delta_s=np.float32(delta_s),
        pitch_per_turn_orig=np.float32(0.0),
        gantry_begin_z=np.float32(0.0),
        gantry_movements=gantry_movements.astype(np.float32),
        source_pos=source_pos.astype(np.float32),
        psi_list=None,
        td_smoothing=np.float32(0.6),
        hu_factor=np.float32(H.nist_mu_mm_inv("water", 70.0)),
        flip_x_direction=False,
        phantom_voxel_size_xy=float(dx),
        phantom_voxel_size_z=float(dz),
        x_coord=x_coord.astype(np.float32),
        y_coord=y_coord.astype(np.float32),
        z_coord=z_coord.astype(np.float32),
        cell_id=spec.cell_id,
        pitch_factor=0.0,
        du_iso_mm=float(spec.du_iso_mm),
        dv_iso_mm=float(spec.dv_iso_mm),
        trajectory="circular_360",
    )
    parser = SimpleNamespace(
        du=float(spec.du_det_mm),
        dv=float(spec.dv_det_mm),
        dangles=np.zeros(n_views, dtype=np.float64),
        dz=np.zeros(n_views, dtype=np.float64),
        drho=np.zeros(n_views, dtype=np.float64),
    )
    return geometry, parser


def reconstruct_katsevich_variant(
    sinogram: np.ndarray | torch.Tensor,
    geometry: SimpleNamespace,
    *,
    variant: str = "bicubic_centered",
    device: torch.device | str = "cpu",
    filter_name: str = "shepp-logan",
    z_chunk_size: int = 16,
    cf_batch_size: int = 256,
    cf5_col_chunk: int = 128,
    backproject_lambda_chunk_size: int = 64,
    stream_filtering: bool = True,
) -> np.ndarray:
    """Run exact 1-PI Katsevich under one of the three interpolation/centering variants.

    - ``bilinear_precenter``: cancels the ``+0.5 * dz_view`` midpoint shift
      with ``interp_mode='bilinear'``.
    - ``bilinear_centered``: midpoint-centered axial sampling with
      ``interp_mode='bilinear'``.
    - ``bicubic_centered``: midpoint-centered axial sampling with
      ``interp_mode='bicubic'`` (Catmull-Rom).
    """
    from KatNet.katnet_main import katsevich_reconstruct_pipeline

    if variant not in KATSEVICH_VARIANTS:
        raise ValueError(f"Unknown Katsevich variant '{variant}'; expected one of {KATSEVICH_VARIANTS}")

    geom_use = geometry
    interp_mode = "bicubic" if variant == "bicubic_centered" else "bilinear"
    if variant == "bilinear_precenter":
        geom_use = copy.copy(geometry)
        half_dz = (float(geometry.pitch_per_turn_orig) / (2.0 * math.pi)) * (0.5 * float(geometry.delta_s))
        geom_use.gantry_movements = (
            np.asarray(geometry.gantry_movements, dtype=np.float64) - half_dz
        ).astype(np.float32)

    dev = torch.device(device)
    sino_t = torch.as_tensor(sinogram, dtype=torch.float32)
    with torch.inference_mode():
        vol = katsevich_reconstruct_pipeline(
            sinogram=sino_t,
            geometry=geom_use,
            recon_num=int(len(geom_use.z_coord)),
            device=dev,
            dtype=torch.float32,
            filter_name=filter_name,
            cf5_col_chunk=int(cf5_col_chunk),
            backproject_lambda_chunk_size=int(backproject_lambda_chunk_size),
            lambda_range_method="pi_line",
            interp_mode=interp_mode,
            hu_calibration=False,
            save_dicom_slices=False,
            dicom_output_folder=None,
            z_chunk_size=int(z_chunk_size),
            cf_batch_size=int(cf_batch_size),
            out_dir=None,
            save_rebin_map=False,
            stream_filtering=bool(stream_filtering),
            save_timing_log=False,
        )
    return vol.detach().cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Exact 360-deg Curved-Detector Circular Cone-Beam FDK (Kak & Slaney / FDK)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 4. Phantom B: Pairwise-Disjoint Closed-Dome Spherical 3D Head Phantom (H3)
# ---------------------------------------------------------------------------


def build_spherical_head_phantom() -> list[H.EllipsoidComponent]:
    """Analytical Phantom B (Closed-Dome Spherical 3D Head, 0 overlaps)."""
    eye = np.eye(3, dtype=np.float64)
    f_vault = 1.65 / 1.92
    f_clivus = 1.72 / 1.92
    f_petrous = 1.92 / 1.92
    f_brain = 1.035
    f_bleed = 1.055

    return [
        # Closed spherical/oblate outer cranial vault & curved skull base (r_z = 72 mm)
        H.EllipsoidComponent("skull_outer", (0.0, 0.0, 0.0), (80.0, 90.0, 72.0), eye, 0.0, +f_vault),
        # Inner cranial cavity (+35 HU brain parenchyma, 7 mm uniform vault wall)
        H.EllipsoidComponent("brain_cavity", (0.0, 0.0, 0.0), (73.0, 83.0, 65.0), eye, +f_brain, -f_vault),
        # Bilateral oblique petrous temporal pyramids (ICRU-44 cortical bone, rho=1.92)
        H.EllipsoidComponent(
            "petrous_left",
            (-36.0, -14.0, -12.0),
            (26.0, 10.5, 11.5),
            H._rot_xyz(yaw_deg=+28.0, pitch_deg=+18.0),
            -f_brain,
            +f_petrous,
        ),
        H.EllipsoidComponent(
            "petrous_right",
            (+36.0, -14.0, -12.0),
            (26.0, 10.5, 11.5),
            H._rot_xyz(yaw_deg=-28.0, pitch_deg=-18.0),
            -f_brain,
            +f_petrous,
        ),
        # Oblique clivus (ICRU-44 bone, rho=1.72) — strictly disjoint from sphenoid sinus
        H.EllipsoidComponent(
            "clivus",
            (0.0, +14.0, -16.0),
            (14.0, 7.0, 13.0),
            H._rot_xyz(yaw_deg=0.0, pitch_deg=+32.0),
            -f_brain,
            +f_clivus,
        ),
        # Sphenoid air sinus (-1000 HU)
        H.EllipsoidComponent("sphenoid_sinus", (0.0, +36.0, -20.0), (12.0, 8.5, 8.5), eye, -f_brain, 0.0),
        # Anterior-superior frontal air sinus (-1000 HU)
        H.EllipsoidComponent(
            "frontal_sinus",
            (0.0, +66.0, +18.0),
            (15.0, 5.0, 9.5),
            H._rot_xyz(yaw_deg=0.0, pitch_deg=-18.0),
            -f_brain,
            0.0,
        ),
        # Acute posterior-fossa hemorrhage (+55 HU, spherical r = 7.0 mm)
        H.EllipsoidComponent(
            "pf_hemorrhage", (0.0, -34.0, -10.0), (7.0, 7.0, 7.0), eye, +(f_bleed - f_brain), 0.0
        ),
        # Off-midplane vertex/dome subdural hemorrhage (+55 HU, spherical r = 7.0 mm)
        H.EllipsoidComponent(
            "dome_subdural_bleed", (+18.0, -12.0, +46.0), (7.0, 7.0, 7.0), eye, +(f_bleed - f_brain), 0.0
        ),
    ]


def verify_phantom_b_disjointness(
    components: list[H.EllipsoidComponent],
    *,
    step_mm: float = 1.0,
) -> dict[str, Any]:
    """Verify every internal insert is strictly inside ``brain_cavity`` and all 21 insert pairs have 0 overlap."""
    by_name = {c.name: c for c in components}
    cavity = by_name["brain_cavity"]
    inserts = [c for c in components if c.name not in ("skull_outer", "brain_cavity")]

    # Build grid covering brain_cavity bounding box
    rx, ry, rz = cavity.radii_mm
    xs = np.arange(-rx - 2.0, rx + 2.0 + 0.5 * step_mm, step_mm, dtype=np.float64)
    ys = np.arange(-ry - 2.0, ry + 2.0 + 0.5 * step_mm, step_mm, dtype=np.float64)
    zs = np.arange(-rz - 2.0, rz + 2.0 + 0.5 * step_mm, step_mm, dtype=np.float64)
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")

    def _inside(comp: H.EllipsoidComponent) -> np.ndarray:
        cx, cy, cz = comp.center_mm
        dx = xx - cx
        dy = yy - cy
        dz = zz - cz
        R = comp.rot_world_to_local
        lx = (R[0, 0] * dx + R[0, 1] * dy + R[0, 2] * dz) / comp.radii_mm[0]
        ly = (R[1, 0] * dx + R[1, 1] * dy + R[1, 2] * dz) / comp.radii_mm[1]
        lz = (R[2, 0] * dx + R[2, 1] * dy + R[2, 2] * dz) / comp.radii_mm[2]
        return (lx * lx + ly * ly + lz * lz) <= 1.0

    in_cavity = _inside(cavity)
    masks = {c.name: _inside(c) for c in inserts}

    outside_counts: dict[str, int] = {}
    for name, m in masks.items():
        outside_counts[name] = int(np.sum(m & (~in_cavity)))

    overlap_pairs: dict[str, int] = {}
    names = [c.name for c in inserts]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            cnt = int(np.sum(masks[names[i]] & masks[names[j]]))
            if cnt > 0:
                overlap_pairs[f"{names[i]}__{names[j]}"] = cnt

    total_outside = int(sum(outside_counts.values()))
    total_overlaps = int(sum(overlap_pairs.values()))
    return {
        "step_mm": float(step_mm),
        "n_inserts": len(inserts),
        "n_pairs_checked": len(inserts) * (len(inserts) - 1) // 2,
        "outside_cavity_counts": outside_counts,
        "total_outside_cavity_voxels": total_outside,
        "overlapping_pairs": overlap_pairs,
        "total_overlapping_voxels": total_overlaps,
        "passed": bool(total_outside == 0 and total_overlaps == 0),
    }


def verify_circular_object_coverage(
    components: list[H.EllipsoidComponent],
    spec: H.CellSpec = CIRC320_SPEC,
    *,
    n_phi: int = 180,
    n_theta: int = 64,
    n_az: int = 64,
    discrete_row_iso_limit_mm: float = 94.5,
) -> dict[str, Any]:
    """Verify exact 3D circular cone-beam object coverage & discrete detector-row support.

    Separates circular *object coverage* from helical *PI completeness*.
    """
    outer = next(c for c in components if c.name == "skull_outer")
    rx, ry, rz = outer.radii_mm
    r_max_xy = max(rx, ry)
    sod = float(spec.sod_mm)
    sdd = float(spec.sdd_mm)
    half_col_iso = 0.5 * float(spec.collimation_mm)
    half_det_w = 0.5 * (int(spec.detector_rows) - 1) * float(spec.dv_det_mm)
    iso_scale = sod / sdd

    # Sample the full outer skull ellipsoid surface densely
    th = np.linspace(0.0, math.pi, n_theta, dtype=np.float64)
    az = np.linspace(0.0, 2.0 * math.pi, n_az, endpoint=False, dtype=np.float64)
    t_g, a_g = np.meshgrid(th, az, indexing="ij")
    sx = outer.center_mm[0] + rx * np.sin(t_g) * np.cos(a_g)
    sy = outer.center_mm[1] + ry * np.sin(t_g) * np.sin(a_g)
    sz = outer.center_mm[2] + rz * np.cos(t_g)
    sx, sy, sz = sx.ravel(), sy.ravel(), sz.ravel()

    phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False, dtype=np.float64)
    min_clearance_iso = float("inf")
    max_abs_w_det = 0.0
    for phi in phis:
        cp, sp = math.cos(phi), math.sin(phi)
        v_star = sod - sx * cp - sy * sp
        u_star = -sx * sp + sy * cp
        l_xy = np.sqrt(v_star * v_star + u_star * u_star)
        # Cone-beam vertical projection on the cylindrical detector at distance SDD from source
        w_det = sdd * np.abs(sz) / l_xy
        max_abs_w_det = max(max_abs_w_det, float(np.max(w_det)))
        # Exact vertical clearance at the point's own horizontal ray distance (projected back to z-axis)
        z_cone_cap = half_col_iso * (l_xy / sod)
        min_clearance_iso = min(min_clearance_iso, float(np.min(z_cone_cap - np.abs(sz))))

    # Also compute exact analytical worst-case radial-cylindrical bound at r_max_xy
    cyl_cap_mm = half_col_iso * (sod - r_max_xy) / sod
    cyl_margin_mm = cyl_cap_mm - rz
    max_w_iso_mm = max_abs_w_det * iso_scale
    det_row_margin_rows = (half_det_w - max_abs_w_det) / float(spec.dv_det_mm)

    return {
        "cell_id": spec.cell_id,
        "skull_radii_mm": [float(rx), float(ry), float(rz)],
        "half_collimation_iso_mm": float(half_col_iso),
        "bounding_cyl_cap_mm": float(cyl_cap_mm),
        "bounding_cyl_margin_mm": float(cyl_margin_mm),
        "exact_ellipsoid_clearance_mm": float(min_clearance_iso),
        "max_abs_w_det_mm": float(max_abs_w_det),
        "half_det_w_mm": float(half_det_w),
        "max_abs_w_iso_mm": float(max_w_iso_mm),
        "discrete_row_iso_limit_mm": float(discrete_row_iso_limit_mm),
        "det_row_margin_rows": float(det_row_margin_rows),
        "zero_object_truncation": bool(min_clearance_iso > 0.0 and det_row_margin_rows > 0.0),
        "discrete_row_support_ok": bool(max_w_iso_mm <= float(discrete_row_iso_limit_mm)),
    }


def build_spherical_head_roi_masks(
    gt_hu: np.ndarray,
    z_coord: np.ndarray,
    y_coord: np.ndarray,
    x_coord: np.ndarray,
    *,
    erosion_mm: float = 2.25,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build 8 eroded ROIs for Phantom B (Closed-Dome Neurocranium) + full ROI audit manifest."""
    z = np.asarray(z_coord, dtype=np.float64)
    y = np.asarray(y_coord, dtype=np.float64)
    x = np.asarray(x_coord, dtype=np.float64)
    dz, dy, dx = H.resolve_voxel_spacing_zyx(z, y, x)
    vox_vol_mm3 = dz * dy * dx

    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    gt64 = np.asarray(gt_hu, dtype=np.float64)

    # Exact 3D Euclidean spherical erosion structuring element of radius >= erosion_mm
    ez = max(1, int(math.ceil(erosion_mm / dz - 1e-9)))
    ey = max(1, int(math.ceil(erosion_mm / dy - 1e-9)))
    ex = max(1, int(math.ceil(erosion_mm / dx - 1e-9)))
    sz = np.arange(-ez, ez + 1) * dz
    sy = np.arange(-ey, ey + 1) * dy
    sx = np.arange(-ex, ex + 1) * dx
    szz, syy, sxx = np.meshgrid(sz, sy, sx, indexing="ij")
    struct = (sxx * sxx + syy * syy + szz * szz) <= (erosion_mm ** 2 + 1e-9)

    is_brain = np.abs(gt64 - 35.0) < 1e-2
    is_bleed = np.abs(gt64 - 55.0) < 1e-2
    pure_brain = binary_erosion(is_brain, structure=struct, border_value=0)
    pure_bleed = binary_erosion(is_bleed, structure=struct, border_value=0)

    r_pf = np.sqrt((xx - 0.0) ** 2 + (yy + 34.0) ** 2 + (zz + 10.0) ** 2)
    r_dome = np.sqrt((xx - 18.0) ** 2 + (yy + 12.0) ** 2 + (zz - 46.0) ** 2)
    not_bleeds = (r_pf >= 9.5) & (r_dome >= 9.5)

    whole_brain = pure_brain & not_bleeds & (np.abs(zz) <= 58.0)
    dome_roi = pure_brain & not_bleeds & (zz >= 32.0) & (zz <= 58.0)
    pf_mask = (
        pure_brain
        & not_bleeds
        & (yy >= -56.0)
        & (yy <= -8.0)
        & (np.abs(xx) <= 40.0)
        & (zz >= -26.0)
        & (zz <= 0.0)
    )
    pf_bar = (
        pure_brain
        & not_bleeds
        & (yy >= -22.0)
        & (yy <= -8.0)
        & (np.abs(xx) <= 18.0)
        & (zz >= -18.0)
        & (zz <= -4.0)
    )
    pf_bleed = pure_bleed & (r_pf <= 4.5) & (np.abs(zz) <= 58.0)
    pf_bg = pure_brain & (r_pf >= 9.5) & (r_pf <= 16.0) & (r_dome >= 9.5) & (np.abs(zz) <= 58.0)
    dome_bleed = pure_bleed & (r_dome <= 4.5) & (np.abs(zz) <= 58.0)
    dome_bg = pure_brain & (r_dome >= 9.5) & (r_dome <= 16.0) & (r_pf >= 9.5) & (np.abs(zz) <= 58.0)

    masks: dict[str, np.ndarray] = {
        "WholeBrain": whole_brain,
        "Dome_ROI": dome_roi,
        "PF": pf_mask,
        "PF_bar": pf_bar,
        "PF_Bleed": pf_bleed,
        "PF_BG": pf_bg,
        "Dome_Bleed": dome_bleed,
        "Dome_BG": dome_bg,
    }

    roi_stats: dict[str, dict[str, float | int | bool]] = {}
    for name, m in masks.items():
        cnt = int(m.sum())
        if cnt == 0:
            raise ValueError(f"Phantom B ROI '{name}' is empty on grid shape {gt_hu.shape}")
        gt_mean = float(np.mean(gt64[m]))
        gt_sd = float(np.std(gt64[m]))
        if gt_sd > 1e-6:
            raise ValueError(f"Phantom B ROI '{name}' is not pure: GT_SD = {gt_sd:.6g} HU")
        z_vals = zz[m]
        z_min = float(np.min(z_vals))
        z_max = float(np.max(z_vals))
        if int(np.sum(m & (np.abs(zz) > 58.0))) != 0:
            raise ValueError(
                f"Invariant failed: Phantom B ROI '{name}' exceeds frozen |z| <= 58 mm boundary "
                f"(z in [{z_min:.3f}, {z_max:.3f}] mm)"
            )
        roi_stats[name] = {
            "voxels": cnt,
            "volume_mm3": round(cnt * vox_vol_mm3, 2),
            "gt_mean_hu": round(gt_mean, 4),
            "gt_sd_hu": round(gt_sd, 8),
            "z_min_mm": round(z_min, 4),
            "z_max_mm": round(z_max, 4),
            "within_abs_z_58": bool(max(abs(z_min), abs(z_max)) <= 58.0 + 1e-9),
        }

    # Explicit structural containment assertions
    if int(np.sum(pf_bar & (~pf_mask))) != 0:
        raise ValueError("Invariant failed: PF_bar must be a subset of PF")
    if int(np.sum(pf_mask & (~whole_brain))) != 0:
        raise ValueError("Invariant failed: PF must be a subset of WholeBrain")
    if int(np.sum(dome_roi & (~whole_brain))) != 0:
        raise ValueError("Invariant failed: Dome_ROI must be a subset of WholeBrain")
    if int(np.sum(pf_bg & (~whole_brain))) != 0:
        raise ValueError("Invariant failed: PF_BG must be a subset of WholeBrain")
    if int(np.sum(dome_bg & (~whole_brain))) != 0:
        raise ValueError("Invariant failed: Dome_BG must be a subset of WholeBrain")
    if int(np.sum(pf_mask & dome_roi)) != 0:
        raise ValueError("Invariant failed: PF and Dome_ROI must be disjoint")
    if int(np.sum(pf_bleed & pf_bg)) != 0 or int(np.sum(dome_bleed & dome_bg)) != 0:
        raise ValueError("Invariant failed: Bleed cores and BG shells must be disjoint")

    names = list(masks.keys())
    inter_matrix: dict[str, dict[str, int]] = {}
    for ni in names:
        inter_matrix[ni] = {nj: int(np.sum(masks[ni] & masks[nj])) for nj in names}

    manifest = {
        "erosion_mm": float(erosion_mm),
        "voxel_spacing_zyx_mm": [dz, dy, dx],
        "rois": roi_stats,
        "pairwise_intersection_voxels": inter_matrix,
        "all_gt_sd_zero": True,
        "invariants_passed": True,
    }
    return masks, manifest


# ---------------------------------------------------------------------------
# 5. Dual BHC Operators: Estimated Pass-1 BHC & Analytic-Oracle Bone-Path BHC
# ---------------------------------------------------------------------------


def apply_oracle_bhc_sinogram(
    g_poly_wpc: np.ndarray,
    l_water_true_mm: np.ndarray,
    l_bone_true_mm: np.ndarray,
    physics: H.PhysicsModel,
    *,
    view_chunk: int = 256,
) -> tuple[np.ndarray, dict[str, float]]:
    """Analytic-oracle bone-path BHC control (decouples Pass-1 estimation / cap truncation)."""
    g_in = np.asarray(g_poly_wpc, dtype=np.float32)
    lw_all = np.asarray(l_water_true_mm, dtype=np.float32)
    lb_all = np.asarray(l_bone_true_mm, dtype=np.float32)
    g_corr = np.empty_like(g_in, dtype=np.float32)
    dp_max = 0.0
    for v0 in range(0, g_in.shape[0], view_chunk):
        v1 = min(v0 + view_chunk, g_in.shape[0])
        dp = physics.lookup_bhc_delta_p(lw_all[v0:v1], lb_all[v0:v1], view_chunk=view_chunk).astype(np.float32)
        if dp.size > 0:
            dp_max = max(dp_max, float(np.max(dp)))
        g_corr[v0:v1] = g_in[v0:v1] + dp
    return g_corr, {
        "mode": "analytic_oracle_bhc",
        "l_bone_true_max_mm": float(np.max(lb_all)),
        "delta_p_max": float(dp_max),
    }


def _summarize_bone_path_error(
    l_bone_est: np.ndarray,
    l_bone_true: np.ndarray | None,
    geometry: SimpleNamespace,
) -> dict[str, float]:
    """Log ray-wise Pass-1 bone-path error (all bone rays & central PF-level detector rows)."""
    if l_bone_true is None:
        return {}
    est = np.asarray(l_bone_est, dtype=np.float64)
    tru = np.asarray(l_bone_true, dtype=np.float64)
    diff = est - tru
    bone_rays = tru > 1.0
    out: dict[str, float] = {
        "delta_lb_all_mae_mm": float(np.mean(np.abs(diff))),
        "delta_lb_bone_mae_mm": float(np.mean(np.abs(diff[bone_rays]))) if np.any(bone_rays) else 0.0,
        "delta_lb_bone_bias_mm": float(np.mean(diff[bone_rays])) if np.any(bone_rays) else 0.0,
        "delta_lb_bone_p95_mm": float(np.percentile(np.abs(diff[bone_rays]), 95)) if np.any(bone_rays) else 0.0,
    }
    # PF-level central rows: |row_iso| <= 26 mm
    row_iso = np.asarray(geometry.row_coords, dtype=np.float64) * (float(geometry.sod) / float(geometry.sdd))
    pf_rows = np.abs(row_iso) <= 26.0
    if np.any(pf_rows):
        d_pf = diff[:, pf_rows, :]
        t_pf = tru[:, pf_rows, :]
        b_pf = t_pf > 1.0
        out["delta_lb_pf_rows_bone_mae_mm"] = float(np.mean(np.abs(d_pf[b_pf]))) if np.any(b_pf) else 0.0
        out["delta_lb_pf_rows_bone_bias_mm"] = float(np.mean(d_pf[b_pf])) if np.any(b_pf) else 0.0
    return out


def reconstruct_two_pass_bhc_with_diag(
    g_poly_wpc: np.ndarray,
    spec: H.CellSpec,
    geometry_scoring: SimpleNamespace,
    parser: SimpleNamespace,
    physics: H.PhysicsModel,
    recon_fn: Callable[[np.ndarray, SimpleNamespace], np.ndarray],
    *,
    is_circular: bool = False,
    l_bone_true: np.ndarray | None = None,
    device: torch.device | str = "cpu",
    pass1_voxel_mm: float = 1.5,
    pass1_z_half_mm: float | None = None,
    pass1_xy_shape: tuple[int, int] = (160, 160),
    bone_threshold_hu: float = 300.0,
    bone_sigmoid_width_hu: float = 50.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Matched 2-pass Joseph-Spital water-displacement bone BHC for helical OR circular scans."""
    z_half = float(spec.pass1_z_half_mm if pass1_z_half_mm is None else pass1_z_half_mm)
    n_z_p1 = int(round(2.0 * z_half / pass1_voxel_mm)) + 1
    if n_z_p1 % 2 == 0:
        n_z_p1 += 1
    p1_shape = (n_z_p1, int(pass1_xy_shape[0]), int(pass1_xy_shape[1]))
    geom_builder = build_circular_geometry if is_circular else H.build_scan_geometry
    geom_p1, _ = geom_builder(
        spec,
        volume_shape=p1_shape,
        voxel_spacing_zyx=(pass1_voxel_mm, pass1_voxel_mm, pass1_voxel_mm),
        z_center_mm=0.0,
    )

    mu_p1 = recon_fn(g_poly_wpc, geom_p1)
    f_bone = H.segment_water_displacement_bone_fraction(
        mu_p1, physics, bone_threshold_hu=bone_threshold_hu, bone_sigmoid_width_hu=bone_sigmoid_width_hu
    )
    del mu_p1

    l_bone_eq = np.clip(
        H.project_diffct_bone_fraction(f_bone.astype(np.float32), geom_p1, parser, pass1_voxel_mm, device=device),
        0.0,
        140.0,
    )
    del f_bone

    lb_err_stats = _summarize_bone_path_error(l_bone_eq, l_bone_true, geometry_scoring)

    g_in = np.asarray(g_poly_wpc, dtype=np.float32)
    g_corr = np.empty_like(g_in, dtype=np.float32)
    delta_p_max = 0.0
    l_bone_max = float(np.max(l_bone_eq))
    v_chunk = 256
    for v0 in range(0, g_in.shape[0], v_chunk):
        v1 = min(v0 + v_chunk, g_in.shape[0])
        lb_blk = l_bone_eq[v0:v1].astype(np.float64)
        g_blk = g_in[v0:v1].astype(np.float64)
        lw_blk = np.clip((g_blk - physics.mu_bone_70 * lb_blk) / physics.mu_water_70, 0.0, 350.0)
        dp_blk = physics.lookup_bhc_delta_p(lw_blk, lb_blk, view_chunk=v_chunk).astype(np.float32)
        if dp_blk.size > 0:
            delta_p_max = max(delta_p_max, float(np.max(dp_blk)))
        g_corr[v0:v1] = g_in[v0:v1] + dp_blk
    del l_bone_eq

    mu_p2 = recon_fn(g_corr, geometry_scoring)
    del g_corr
    diag: dict[str, Any] = {
        "trajectory": "circular_360" if is_circular else "helical",
        "pass1_shape": list(p1_shape),
        "pass1_voxel_mm": float(pass1_voxel_mm),
        "pass1_z_span_mm": [float(geom_p1.z_coord[0]), float(geom_p1.z_coord[-1])],
        "l_bone_eq_max_mm": l_bone_max,
        "delta_p_max": delta_p_max,
        **lb_err_stats,
    }
    return mu_p2, diag


# ---------------------------------------------------------------------------
# 6. Local Axial SSP Disc Helper (z = 0 & z = +45 mm)
# ---------------------------------------------------------------------------


def build_ssp_disc_phantom_at_z(
    z_center_mm: float = 0.0,
    *,
    half_height_mm: float = 0.125,
    radius_mm: float = 10.0,
) -> list[H.CylinderComponent]:
    """Thin high-contrast axial disc centered at arbitrary z_center_mm for local SSP FWHM."""
    return [
        H.CylinderComponent(
            f"ssp_disc_z{int(round(z_center_mm)):+d}",
            (0.0, 0.0, float(z_center_mm)),
            radius_mm=float(radius_mm),
            half_height_mm=float(half_height_mm),
            delta_water_frac=2.0,
        )
    ]


# ---------------------------------------------------------------------------
# 7. Scoring, Reconstructed-Contrast CNR & Cross-Trajectory Statistics
# ---------------------------------------------------------------------------


def score_phantom_a(
    recon_hu: np.ndarray,
    gt_hu: np.ndarray,
    masks: dict[str, np.ndarray],
    z_coord: np.ndarray,
    *,
    noiseless_hu: np.ndarray | None = None,
) -> dict[str, float]:
    """Score Phantom A (7-ellipsoid skull-base phantom) with off-midplane PF_RMSE(|z|>=8 mm) & ddof=1 noise SD."""
    base = H.score_reconstruction_hu(recon_hu, gt_hu, masks, noiseless_hu=noiseless_hu)
    r = np.asarray(recon_hu, dtype=np.float64)
    g = np.asarray(gt_hu, dtype=np.float64)
    z = np.asarray(z_coord, dtype=np.float64)
    offmid_z = (np.abs(z) >= 8.0)[:, None, None]
    mid_z = (np.abs(z) < 8.0)[:, None, None]
    pf_off = masks["PF"] & offmid_z
    pf_mid = masks["PF"] & mid_z
    if int(pf_off.sum()) > 0:
        err_off = r[pf_off] - g[pf_off]
        base["pf_offmid_rmse"] = float(np.sqrt(np.mean(err_off * err_off)))
        base["pf_offmid_bias"] = float(np.mean(err_off))
    if int(pf_mid.sum()) > 0:
        err_mid = r[pf_mid] - g[pf_mid]
        base["pf_mid_rmse"] = float(np.sqrt(np.mean(err_mid * err_mid)))
    if noiseless_hu is not None:
        noise_only = r - np.asarray(noiseless_hu, dtype=np.float64)
        base["brain_sd_ddof1"] = float(np.std(noise_only[masks["Soft"]], ddof=1))
        bg_sd = float(np.std(noise_only[masks["Bleed_BG"]], ddof=1))
        contrast = float(np.mean(r[masks["Bleed"]]) - np.mean(r[masks["Bleed_BG"]]))
        base["bleed_contrast_hu"] = contrast
        base["bleed_cnr"] = float(contrast / max(bg_sd, 1e-12))
    return base


def score_phantom_b(
    recon_hu: np.ndarray,
    gt_hu: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    noiseless_hu: np.ndarray | None = None,
) -> dict[str, float]:
    """Score Phantom B (Closed-Dome Spherical Head) across all 8 eroded ROIs."""
    r = np.asarray(recon_hu, dtype=np.float64)
    g = np.asarray(gt_hu, dtype=np.float64)

    def _rmse_bias(m: np.ndarray) -> tuple[float, float]:
        e = r[m] - g[m]
        return float(np.sqrt(np.mean(e * e))), float(np.mean(e))

    wb_rmse, wb_bias = _rmse_bias(masks["WholeBrain"])
    dome_rmse, dome_bias = _rmse_bias(masks["Dome_ROI"])
    pf_rmse, pf_bias = _rmse_bias(masks["PF"])
    bar_rmse, bar_bias = _rmse_bias(masks["PF_bar"])

    out: dict[str, float] = {
        "whole_brain_rmse": wb_rmse,
        "whole_brain_bias": wb_bias,
        "dome_rmse": dome_rmse,
        "dome_bias": dome_bias,
        "pf_rmse": pf_rmse,
        "pf_bias": pf_bias,
        "pf_bar_rmse": bar_rmse,
        "pf_bar_bias": bar_bias,
        "pf_bleed_contrast_hu": float(np.mean(r[masks["PF_Bleed"]]) - np.mean(r[masks["PF_BG"]])),
        "dome_bleed_contrast_hu": float(np.mean(r[masks["Dome_Bleed"]]) - np.mean(r[masks["Dome_BG"]])),
    }
    if noiseless_hu is not None:
        noise_only = r - np.asarray(noiseless_hu, dtype=np.float64)
        out["whole_brain_sd"] = float(np.std(noise_only[masks["WholeBrain"]], ddof=1))
        out["dome_sd"] = float(np.std(noise_only[masks["Dome_ROI"]], ddof=1))
        out["pf_sd"] = float(np.std(noise_only[masks["PF"]], ddof=1))
        pf_bg_sd = float(np.std(noise_only[masks["PF_BG"]], ddof=1))
        dome_bg_sd = float(np.std(noise_only[masks["Dome_BG"]], ddof=1))
        out["pf_bg_sd"] = pf_bg_sd
        out["dome_bg_sd"] = dome_bg_sd
        out["pf_bleed_cnr"] = float(out["pf_bleed_contrast_hu"] / max(pf_bg_sd, 1e-12))
        out["dome_bleed_cnr"] = float(out["dome_bleed_contrast_hu"] / max(dome_bg_sd, 1e-12))
    return out


def welch_and_unpaired_bootstrap_ci(
    sample_a: np.ndarray | list[float],
    sample_b: np.ndarray | list[float],
    *,
    bootstrap_seed: int = 20261203,
    n_resamples: int = 10000,
) -> dict[str, float]:
    """Cross-trajectory independent-sample Welch 95% t-CI + unpaired percentile bootstrap 95% CI on mean(A) - mean(B)."""
    a = np.asarray(sample_a, dtype=np.float64).ravel()
    b = np.asarray(sample_b, dtype=np.float64).ravel()
    na, nb = int(a.size), int(b.size)
    if na < 2 or nb < 2:
        raise ValueError(f"Need >= 2 samples per group for Welch CI, got na={na}, nb={nb}")

    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    var_a, var_b = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    diff = mean_a - mean_b
    se2 = var_a / na + var_b / nb
    se = math.sqrt(max(se2, 0.0))
    if se2 <= 1e-30:
        df = float(na + nb - 2)
        t_lo = t_hi = diff
    else:
        denom = ((var_a / na) ** 2) / (na - 1) + ((var_b / nb) ** 2) / (nb - 1)
        df = float((se2 * se2) / max(denom, 1e-30))
        t_crit = float(student_t.ppf(0.975, df=df))
        t_lo = diff - t_crit * se
        t_hi = diff + t_crit * se

    rng = np.random.default_rng(int(bootstrap_seed))
    ia = rng.integers(0, na, size=(int(n_resamples), na))
    ib = rng.integers(0, nb, size=(int(n_resamples), nb))
    boot_diffs = np.mean(a[ia], axis=1) - np.mean(b[ib], axis=1)
    b_lo, b_hi = np.percentile(boot_diffs, [2.5, 97.5])

    return {
        "n_a": na,
        "n_b": nb,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "sd_a": math.sqrt(max(var_a, 0.0)),
        "sd_b": math.sqrt(max(var_b, 0.0)),
        "diff_mean": diff,
        "se": se,
        "welch_df": df,
        "welch_t_ci95_lo": float(t_lo),
        "welch_t_ci95_hi": float(t_hi),
        "boot_ci95_lo": float(b_lo),
        "boot_ci95_hi": float(b_hi),
    }


def _rel_reduction(baseline: float, candidate: float) -> float:
    return float((baseline - candidate) / max(abs(baseline), 1e-12))


# ---------------------------------------------------------------------------
# 8. Hypothesis Verdict Evaluator
# ---------------------------------------------------------------------------


def evaluate_closeout_verdicts(
    metrics: dict[str, Any],
    *,
    preflight_passed: bool = True,
) -> dict[str, Any]:
    """Evaluate H1, H2, H3 acceptance criteria.

    Refutation takes strict precedence over support; failed pre-flight gates mark
    the entire run ``invalid`` immediately.
    """
    if not preflight_passed:
        return {
            "H1": {"verdict": "invalid"},
            "H2": {"verdict": "invalid"},
            "H3": {"verdict": "invalid"},
            "overall": "invalid",
        }

    verdicts: dict[str, Any] = {}

    # --- H1: C5 axial SSP & Katsevich 3-variant sensitivity ---
    if metrics.get("H1") is not None:
        h1 = metrics["H1"]
        red_pre_raw = float(h1["mono70_raw_pf_reduction_bilinear_precenter"])
        red_bic_raw = float(h1["mono70_raw_pf_reduction_bicubic"])
        red_bic_mat = float(h1["mono70_matched_pf_reduction_bicubic"])
        ssp_wfbp = float(h1["raw_ssp_wfbp_mm"])
        ssp_pre = float(h1["raw_ssp_bilinear_precenter_mm"])
        ssp_bic = float(h1["raw_ssp_bicubic_mm"])
        excess_pre = max(ssp_pre - ssp_wfbp, 1e-9)
        excess_bic = ssp_bic - ssp_wfbp
        excess_ssp_reduction = 1.0 - (excess_bic / excess_pre)

        bhc_raw_nl = float(h1["poly120_bhc_raw_pf_reduction_bicubic"])
        bhc_mat_nl = float(h1["poly120_bhc_matched_pf_reduction_bicubic"])
        bhc_raw_noisy = float(h1["poly120_bhc_noisy_raw_pf_reduction_mean_bicubic"])
        bhc_mat_noisy = float(h1["poly120_bhc_noisy_matched_pf_reduction_mean_bicubic"])
        bhc_raw_ci_lo = float(h1["poly120_bhc_noisy_raw_diff_ci"]["t_ci95_lo"])
        bhc_mat_ci_lo = float(h1["poly120_bhc_noisy_matched_diff_ci"]["t_ci95_lo"])

        h1_ref = (red_pre_raw < 0.60) or (red_bic_raw < 0.60) or (ssp_bic >= ssp_pre)
        h1_sup = (
            (not h1_ref)
            and (red_pre_raw >= 0.80)
            and (excess_ssp_reduction >= 0.10)
            and (red_bic_raw >= 0.80)
            and (red_bic_mat >= 0.80)
            and (bhc_raw_nl >= 0.75)
            and (bhc_mat_nl >= 0.75)
            and (bhc_raw_noisy >= 0.45)
            and (bhc_mat_noisy >= 0.45)
            and (bhc_raw_ci_lo > 0.0)
            and (bhc_mat_ci_lo > 0.0)
        )
        verdicts["H1"] = {
            "verdict": "not supported" if h1_ref else ("supported" if h1_sup else "inconclusive"),
            "refuted": h1_ref,
            "supported": h1_sup,
            "excess_ssp_reduction": float(excess_ssp_reduction),
        }

    # --- H2: Simulated 320-row 360-deg Circular FDK vs Helical Katsevich ---
    if metrics.get("H2") is not None:
        h2 = metrics["H2"]
        mono_pf_red = float(h2["mono70_pf_reduction_vs_circ"])
        mono_offmid_red = float(h2["mono70_pf_offmid_reduction_vs_circ"])
        bhc_est_red = float(h2["poly120_bhc_est_pf_reduction_vs_circ"])
        bhc_oracle_red = float(h2["poly120_bhc_oracle_pf_reduction_vs_circ"])
        noisy_bhc_red = float(h2["poly120_bhc_noisy_pf_reduction_mean_vs_circ"])
        welch_lo = float(h2["poly120_bhc_noisy_diff_ci"]["welch_t_ci95_lo"])
        boot_lo = float(h2["poly120_bhc_noisy_diff_ci"]["boot_ci95_lo"])

        h2_ref = (mono_pf_red < 0.20) or (mono_offmid_red <= 0.0) or (bhc_oracle_red < 0.20)
        h2_sup = (
            (not h2_ref)
            and (mono_pf_red >= 0.50)
            and (mono_offmid_red >= 0.60)
            and (bhc_est_red >= 0.45)
            and (bhc_oracle_red >= 0.45)
            and (noisy_bhc_red >= 0.25)
            and (welch_lo > 0.0)
            and (boot_lo > 0.0)
        )
        verdicts["H2"] = {
            "verdict": "not supported" if h2_ref else ("supported" if h2_sup else "inconclusive"),
            "refuted": h2_ref,
            "supported": h2_sup,
        }

    # --- H3: Closed-Dome Spherical 3D Head Phantom (Phantom B) ---
    if metrics.get("H3") is not None:
        h3 = metrics["H3"]
        dome_vs_circ = float(h3["mono70_dome_reduction_vs_circ"])
        wb_vs_circ = float(h3["mono70_whole_brain_reduction_vs_circ"])
        dome_vs_wfbp = float(h3["mono70_dome_reduction_vs_wfbp"])
        wb_vs_wfbp = float(h3["mono70_whole_brain_reduction_vs_wfbp"])
        kat_dome_rmse = float(h3["mono70_kat_dome_rmse"])
        kat_pf_rmse = float(h3["mono70_kat_pf_rmse"])

        bhc_pf_vs_circ = float(h3["poly120_bhc_pf_reduction_vs_circ"])
        bhc_dome_vs_circ = float(h3["poly120_bhc_dome_reduction_vs_circ"])
        bhc_pf_vs_wfbp = float(h3["poly120_bhc_pf_reduction_vs_wfbp"])
        bhc_dome_vs_wfbp = float(h3["poly120_bhc_dome_reduction_vs_wfbp"])
        bar_red_vs_circ = float(h3["poly120_bhc_pf_bar_abs_bias_reduction_vs_circ"])
        bar_red_vs_wfbp = float(h3["poly120_bhc_pf_bar_abs_bias_reduction_vs_wfbp"])
        kat_bar_abs_bias = abs(float(h3["poly120_bhc_kat_pf_bar_bias"]))

        noisy_wb_vs_wfbp_lo = float(h3["noisy70_wb_diff_vs_wfbp_ci"]["t_ci95_lo"])
        noisy_dome_vs_wfbp_lo = float(h3["noisy70_dome_diff_vs_wfbp_ci"]["t_ci95_lo"])
        noisy_wb_vs_circ_lo = float(h3["noisy70_wb_diff_vs_circ_ci"]["welch_t_ci95_lo"])
        noisy_dome_vs_circ_lo = float(h3["noisy70_dome_diff_vs_circ_ci"]["welch_t_ci95_lo"])
        pf_bleed_cnr = float(h3["noisy70_kat_pf_bleed_cnr_mean"])
        dome_bleed_cnr = float(h3["noisy70_kat_dome_bleed_cnr_mean"])

        h3_ref = (
            (dome_vs_circ < 0.25)
            or (wb_vs_circ < 0.25)
            or (dome_vs_wfbp < 0.25)
            or (wb_vs_wfbp < 0.25)
            or (kat_dome_rmse > 10.0)
            or (kat_pf_rmse > 10.0)
        )
        h3_sup = (
            (not h3_ref)
            and (dome_vs_circ >= 0.60)
            and (wb_vs_circ >= 0.60)
            and (dome_vs_wfbp >= 0.60)
            and (wb_vs_wfbp >= 0.60)
            and (kat_dome_rmse <= 5.0)
            and (kat_pf_rmse <= 5.0)
            and (bhc_pf_vs_circ >= 0.60)
            and (bhc_dome_vs_circ >= 0.60)
            and (bhc_pf_vs_wfbp >= 0.60)
            and (bhc_dome_vs_wfbp >= 0.60)
            and (bar_red_vs_circ >= 0.75)
            and (bar_red_vs_wfbp >= 0.75)
            and (kat_bar_abs_bias <= 4.0)
            and (noisy_wb_vs_wfbp_lo > 0.0)
            and (noisy_dome_vs_wfbp_lo > 0.0)
            and (noisy_wb_vs_circ_lo > 0.0)
            and (noisy_dome_vs_circ_lo > 0.0)
            and (pf_bleed_cnr >= 1.5)
            and (dome_bleed_cnr >= 1.5)
        )
        verdicts["H3"] = {
            "verdict": "not supported" if h3_ref else ("supported" if h3_sup else "inconclusive"),
            "refuted": h3_ref,
            "supported": h3_sup,
        }

    v_list = [verdicts[k]["verdict"] for k in ("H1", "H2", "H3") if k in verdicts]
    if len(v_list) == 3 and all(v == "supported" for v in v_list):
        overall = "supported"
    elif any(v == "supported" for v in v_list) and any(v in ("not supported", "inconclusive") for v in v_list):
        overall = "partly supported"
    elif any(v == "not supported" for v in v_list):
        overall = "not supported"
    else:
        overall = "inconclusive"
    verdicts["overall"] = overall
    return verdicts


__all__ = [
    "C5_SPEC",
    "CIRC320_SPEC",
    "KATSEVICH_VARIANTS",
    "apply_oracle_bhc_sinogram",
    "build_circular_geometry",
    "build_spherical_head_phantom",
    "build_spherical_head_roi_masks",
    "build_ssp_disc_phantom_at_z",
    "evaluate_closeout_verdicts",
    "h1_helical_seed",
    "h2_circular_seed",
    "h3_circular_seed",
    "h3_helical_seed",
    "reconstruct_circular_fdk",
    "reconstruct_katsevich_variant",
    "reconstruct_two_pass_bhc_with_diag",
    "score_phantom_a",
    "score_phantom_b",
    "verify_circular_object_coverage",
    "verify_phantom_b_disjointness",
    "welch_and_unpaired_bootstrap_ci",
]
