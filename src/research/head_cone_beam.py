"""Clinical-resolution Head CT Cone-Beam, Bone-BH, and 1-PI Noise Decoupling.

Implements the analytical physics, operators, calibration, metrics, and
verdict logic for wide-cone head CT decoupling:
  1. Single-source NIST SRD 126 material table + analytic 22-bin 120 kVp
     tungsten spectrum (2.5 mm Al + 0.9 mm Ti) + cubic-spline water LUT.
  2. Exact analytic 3D rotated-ellipsoid skull-base phantom + 2x2 sub-ray chord
     forward projection (zero inverse crime; single-bin 70 keV poly == mono).
  3. Reconstruction operators on one shared curved-detector helical geometry:
       - Exact 1-PI Katsevich (katnet-ct curved-detector Katsevich pipeline)
       - Primary baseline: full-redundancy Stierstorfer (2004) WFBP (Q = 0.6)
       - Secondary diagnostic: Parker short-scan helical FDK (p >= 1)
       - Radon-split-inspired ``Split-2D = WFBP + LP_2D(Kat - WFBP)``
       - Matched 2-pass Joseph-Spital water-displacement bone BHC on z-padded
         full-skull Pass-1 volumes + 2D NIST water-excluding physics LUT
       - Iterative reference: ``diffct`` 30-iteration CGLS (H4)
  4. Pre-registered MTF50 (20-step Gaussian bisection) & axial SSP-FWHM
     resolution matching, ROI masks (GT_SD == 0.00 HU), paired Student-t +
     bootstrap 95% CIs, and H1-H4 verdict evaluators.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import os
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, gaussian_filter
from scipy.stats import t as student_t

from evaluation.mtf import compute_edge_mtf
from evaluation.nps import compute_nps

# Reconstruction methods and the spectrum/attenuation model live in katnet-ct (one copy).
from KatNet.baseline.fs_hybrid import fuse_frequency_split_2d
from KatNet.baseline.recon_circular_fdk import reconstruct_parker_fdk
from KatNet.baseline.recon_wfbp import _ramp_filter_1d, reconstruct_stierstorfer_wfbp
from KatNet.correction.beam_hardening import (
    NIST_AIR_MU_EN_OVER_RHO_CM2_G,
    NIST_DENSITIES_G_CM3,
    NIST_ENERGIES_KEV,
    NIST_MU_OVER_RHO_CM2_G,
    SPECTRUM_ENERGIES_KEV,
    TASMIP_120KVP_RAW_FLUENCE,
    PhysicsModel,
    build_physics_model,
    nist_mu_mm_inv,
    project_diffct_bone_fraction,
    segment_water_displacement_bone_fraction,
)
from KatNet.correction.beam_hardening import reconstruct_two_pass_bhc as _two_pass_bhc

# 1. NIST SRD 126 material table, 120 kVp spectrum and physics model: imported from
#    KatNet.correction.beam_hardening above.


# ---------------------------------------------------------------------------
# 2. Exact 3D Rotated-Ellipsoid Skull-Base Phantom & Analytic Ray Chords
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EllipsoidComponent:
    """Single additive 3D rotated ellipsoid in water-excluding / bone-equivalent basis.

    Each component contributes ``delta_water_frac`` (in liquid-water density units,
    1.000 = pure water) and ``delta_bone_frac`` (in ICRU-44 cortical bone 1.92 g/cm^3
    density units, 1.000 = 1.92 g/cm^3 cortical bone) inside the ellipsoid.
    ``rot_world_to_local`` is an orthogonal (3, 3) matrix mapping (p - center) to
    principal-axis coordinates.
    """

    name: str
    center_mm: tuple[float, float, float]
    radii_mm: tuple[float, float, float]
    rot_world_to_local: np.ndarray  # (3, 3) float64
    delta_water_frac: float
    delta_bone_frac: float


def _rot_xyz(yaw_deg: float = 0.0, pitch_deg: float = 0.0, roll_deg: float = 0.0) -> np.ndarray:
    """Orthogonal world-to-local rotation matrix R = Rx(pitch) @ Ry(roll) @ Rz(yaw)."""
    cz, sz = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cx, sx = math.cos(math.radians(pitch_deg)), math.sin(math.radians(pitch_deg))
    cy, sy = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
    rz = np.array([[cz, sz, 0.0], [-sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, sx], [0.0, -sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]], dtype=np.float64)
    return rx @ ry @ rz


def build_head_phantom() -> list[EllipsoidComponent]:
    """3D anthropomorphic skull-base phantom (all materials NIST SRD 126)."""
    eye = np.eye(3, dtype=np.float64)
    f_vault = 1.65 / 1.92
    f_clivus = 1.72 / 1.92
    f_petrous = 1.92 / 1.92
    f_brain = 1.035
    f_bleed = 1.055

    return [
        # Outer cranial vault (ICRU-44 bone, rho=1.65 g/cm^3)
        EllipsoidComponent("skull_outer", (0.0, 0.0, 0.0), (80.0, 95.0, 110.0), eye, 0.0, +f_vault),
        # Inner cranial cavity: displace vault bone, fill with +35 HU brain parenchyma
        EllipsoidComponent("brain_cavity", (0.0, 0.0, 0.0), (73.0, 88.0, 103.0), eye, +f_brain, -f_vault),
        # Bilateral oblique 3D petrous temporal pyramids (ICRU-44 bone, rho=1.92 g/cm^3)
        EllipsoidComponent(
            "petrous_left",
            (-38.0, -14.0, 0.0),
            (28.0, 11.0, 13.0),
            _rot_xyz(yaw_deg=+28.0, pitch_deg=+18.0),
            -f_brain,
            +f_petrous,
        ),
        EllipsoidComponent(
            "petrous_right",
            (+38.0, -14.0, 0.0),
            (28.0, 11.0, 13.0),
            _rot_xyz(yaw_deg=-28.0, pitch_deg=-18.0),
            -f_brain,
            +f_petrous,
        ),
        # Oblique clivus (ICRU-44 bone, rho=1.72 g/cm^3)
        EllipsoidComponent(
            "clivus",
            (0.0, +16.0, -6.0),
            (16.0, 8.0, 18.0),
            _rot_xyz(yaw_deg=0.0, pitch_deg=+32.0),
            -f_brain,
            +f_clivus,
        ),
        # Sphenoid air sinus (-1000 HU, displaces brain parenchyma)
        EllipsoidComponent("sphenoid_sinus", (0.0, +28.0, -12.0), (14.0, 11.0, 10.0), eye, -f_brain, 0.0),
        # Acute posterior-fossa hemorrhage (+55 HU -> +20 HU above parenchyma)
        EllipsoidComponent(
            "hemorrhage", (0.0, -34.0, -4.0), (6.5, 6.5, 6.5), eye, +(f_bleed - f_brain), 0.0
        ),
    ]


@dataclass(frozen=True)
class CylinderComponent:
    """Finite z-aligned circular cylinder for MTF water cylinder and axial SSP disc."""

    name: str
    center_mm: tuple[float, float, float]
    radius_mm: float
    half_height_mm: float
    delta_water_frac: float
    delta_bone_frac: float = 0.0


def build_mtf_cylinder_phantom() -> list[CylinderComponent]:
    """Noiseless r = 50 mm, |z| <= 18 mm water cylinder for edge MTF50 calibration."""
    return [CylinderComponent("water_cyl", (0.0, 0.0, 0.0), radius_mm=50.0, half_height_mm=18.0, delta_water_frac=1.0)]


def build_ssp_disc_phantom() -> list[CylinderComponent]:
    """Thin 0.25 mm axial high-contrast disc (r = 10 mm, +1000 HU water-equiv) for SSP FWHM."""
    return [
        CylinderComponent(
            "ssp_disc", (0.0, 0.0, 0.0), radius_mm=10.0, half_height_mm=0.125, delta_water_frac=2.0
        )
    ]


def ellipsoid_chord_torch(
    p_src: torch.Tensor,
    p_dst: torch.Tensor,
    comp: EllipsoidComponent,
) -> torch.Tensor:
    """Exact analytic ray-ellipsoid chord length in mm on CPU or GPU (float64).

    ``p_src`` broadcasts against ``p_dst`` (last dim = 3).
    """
    dev = p_dst.device
    dtype = p_dst.dtype
    rot = torch.as_tensor(comp.rot_world_to_local, device=dev, dtype=dtype)  # (3, 3)
    center = torch.as_tensor(comp.center_mm, device=dev, dtype=dtype)
    inv_r = 1.0 / torch.as_tensor(comp.radii_mm, device=dev, dtype=dtype)

    d = p_dst - p_src
    # Transform vector v -> (rot @ v) / radii = (v @ rot.T) * inv_r
    q = torch.matmul(d, rot.T) * inv_r
    c = torch.matmul(p_src - center, rot.T) * inv_r

    a = (q * q).sum(dim=-1)
    b = 2.0 * (q * c).sum(dim=-1)
    cc = (c * c).sum(dim=-1) - 1.0
    disc = b * b - 4.0 * a * cc
    hit = disc > 0.0
    sqrt_d = torch.sqrt(torch.clamp(disc, min=0.0))
    safe_a = torch.where(hit, a, torch.ones_like(a))
    t0 = torch.clamp((-b - sqrt_d) / (2.0 * safe_a), 0.0, 1.0)
    t1 = torch.clamp((-b + sqrt_d) / (2.0 * safe_a), 0.0, 1.0)
    ray_len = torch.linalg.vector_norm(d, dim=-1)
    return torch.where(hit, torch.clamp(t1 - t0, min=0.0) * ray_len, torch.zeros_like(a))


def cylinder_chord_torch(
    p_src: torch.Tensor,
    p_dst: torch.Tensor,
    comp: CylinderComponent,
) -> torch.Tensor:
    """Exact analytic ray-finite-z-cylinder chord length in mm (float64)."""
    cx, cy, cz = comp.center_mm
    r2 = float(comp.radius_mm) ** 2
    z_lo = cz - float(comp.half_height_mm)
    z_hi = cz + float(comp.half_height_mm)

    d = p_dst - p_src
    sx = p_src[..., 0] - cx
    sy = p_src[..., 1] - cy
    sz = p_src[..., 2]
    dx = d[..., 0]
    dy = d[..., 1]
    dz = d[..., 2]

    # Infinite circular cylinder x^2 + y^2 <= R^2
    a = dx * dx + dy * dy
    b = 2.0 * (sx * dx + sy * dy)
    c = sx * sx + sy * sy - r2
    disc = b * b - 4.0 * a * c
    parallel_xy = a < 1e-18
    in_cyl_xy = c <= 0.0
    safe_a = torch.where(parallel_xy, torch.ones_like(a), a)
    sqrt_d = torch.sqrt(torch.clamp(disc, min=0.0))
    t_xy0 = torch.where(parallel_xy, torch.where(in_cyl_xy, torch.zeros_like(a), torch.ones_like(a)), (-b - sqrt_d) / (2.0 * safe_a))
    t_xy1 = torch.where(parallel_xy, torch.where(in_cyl_xy, torch.ones_like(a), torch.zeros_like(a)), (-b + sqrt_d) / (2.0 * safe_a))
    valid_xy = torch.where(parallel_xy, in_cyl_xy, disc > 0.0)

    # Axial slab z_lo <= sz + t * dz <= z_hi
    parallel_z = dz.abs() < 1e-18
    in_slab_z = (sz >= z_lo) & (sz <= z_hi)
    safe_dz = torch.where(parallel_z, torch.ones_like(dz), dz)
    tz_a = (z_lo - sz) / safe_dz
    tz_b = (z_hi - sz) / safe_dz
    t_z0 = torch.where(parallel_z, torch.where(in_slab_z, torch.zeros_like(dz), torch.ones_like(dz)), torch.minimum(tz_a, tz_b))
    t_z1 = torch.where(parallel_z, torch.where(in_slab_z, torch.ones_like(dz), torch.zeros_like(dz)), torch.maximum(tz_a, tz_b))
    valid_z = torch.where(parallel_z, in_slab_z, torch.ones_like(valid_xy, dtype=torch.bool))

    t0 = torch.clamp(torch.maximum(t_xy0, t_z0), 0.0, 1.0)
    t1 = torch.clamp(torch.minimum(t_xy1, t_z1), 0.0, 1.0)
    ray_len = torch.linalg.vector_norm(d, dim=-1)
    valid = valid_xy & valid_z & (t1 > t0)
    return torch.where(valid, (t1 - t0) * ray_len, torch.zeros_like(a))


def resolve_voxel_spacing_zyx(
    z_coord: np.ndarray,
    y_coord: np.ndarray,
    x_coord: np.ndarray,
    voxel_spacing_zyx: tuple[float, float, float] | None = None,
) -> tuple[float, float, float]:
    """Physical voxel size ``(dz, dy, dx)`` in mm of the grid that the coordinates were taken from.

    The step between coordinates equals the voxel size only on a contiguous grid: two slices
    taken 12 mm apart from a 0.75 mm grid are still 0.75 mm thick. Whoever selects slices must
    therefore pass ``voxel_spacing_zyx`` from the reconstruction grid.

    Without it the spacing is read off the coordinates, and everything that does not look like a
    contiguous grid raises ``ValueError``: an axis with one coordinate, uneven steps, or a step of
    at least twice both other steps, which is what any skipped voxel along one axis of an
    isotropic grid produces. Gaps on grids with thin slices cannot be recognised this way.
    """
    if voxel_spacing_zyx is not None:
        spacing = tuple(float(v) for v in voxel_spacing_zyx)
        if len(spacing) != 3 or not all(math.isfinite(v) and v > 0.0 for v in spacing):
            raise ValueError(f"voxel_spacing_zyx must hold three positive lengths in mm, got {voxel_spacing_zyx!r}")
        return spacing
    hint = "pass voxel_spacing_zyx=(dz, dy, dx) of the reconstruction grid"
    steps = []
    for name, coord in (("z", z_coord), ("y", y_coord), ("x", x_coord)):
        c = np.asarray(coord, dtype=np.float64)
        if c.size < 2:
            raise ValueError(f"The {name} voxel size cannot be read off {c.size} coordinate(s); {hint}")
        step = float(abs(c[1] - c[0]))
        if step == 0.0 or not np.allclose(np.diff(c), c[1] - c[0], rtol=0.0, atol=1e-3 * step):
            raise ValueError(f"The {name} coordinates are not evenly spaced; {hint}")
        steps.append(step)
    middle, largest = sorted(steps)[1:]
    if largest >= 2.0 * middle * (1.0 - 1e-6):
        raise ValueError(f"Coordinate steps (z, y, x) = {tuple(steps)} mm look like selected slices, not a contiguous grid; {hint}")
    return steps[0], steps[1], steps[2]


def eval_phantom_ground_truth(
    components: list[EllipsoidComponent | CylinderComponent],
    z_coord: np.ndarray,
    y_coord: np.ndarray,
    x_coord: np.ndarray,
    physics: PhysicsModel,
    *,
    voxel_spacing_zyx: tuple[float, float, float] | None = None,
    sub: int = 4,
    device: torch.device | str = "cpu",
    z_chunk: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate subvoxel-averaged (mu_70, hu_70, water_frac, bone_frac) -> returns (mu_70, hu_70, bone_frac).

    The coordinates are voxel centres and may be any selection of slices, rows or columns. The
    averaging volume is ``voxel_spacing_zyx``; it may be left out for a contiguous grid only, see
    ``resolve_voxel_spacing_zyx``.
    """
    dev = torch.device(device)
    z = np.asarray(z_coord, dtype=np.float64)
    y = np.asarray(y_coord, dtype=np.float64)
    x = np.asarray(x_coord, dtype=np.float64)
    dz, dy, dx = resolve_voxel_spacing_zyx(z, y, x, voxel_spacing_zyx)

    offs = (np.arange(sub, dtype=np.float64) + 0.5) / sub - 0.5
    oz, oy, ox = np.meshgrid(offs * dz, offs * dy, offs * dx, indexing="ij")
    sub_offsets = torch.as_tensor(
        np.stack([ox.ravel(), oy.ravel(), oz.ravel()], axis=-1), device=dev, dtype=torch.float64
    )  # (sub^3, 3)

    x_t = torch.as_tensor(x, device=dev, dtype=torch.float64)
    y_t = torch.as_tensor(y, device=dev, dtype=torch.float64)
    z_t = torch.as_tensor(z, device=dev, dtype=torch.float64)
    yy, xx = torch.meshgrid(y_t, x_t, indexing="ij")  # (H, W)

    out_w = np.zeros((z.size, y.size, x.size), dtype=np.float64)
    out_b = np.zeros((z.size, y.size, x.size), dtype=np.float64)

    for z0 in range(0, z.size, z_chunk):
        z1 = min(z0 + z_chunk, z.size)
        zz_c = z_t[z0:z1]  # (Bz,)
        # Base voxel centers: (Bz, H, W, 3)
        pts_base = torch.stack(
            [
                xx[None].expand(z1 - z0, -1, -1),
                yy[None].expand(z1 - z0, -1, -1),
                zz_c[:, None, None].expand(-1, y.size, x.size),
            ],
            dim=-1,
        )
        w_acc = torch.zeros((z1 - z0, y.size, x.size), device=dev, dtype=torch.float64)
        b_acc = torch.zeros((z1 - z0, y.size, x.size), device=dev, dtype=torch.float64)
        # Process sub-voxels in loop so memory stays small even at 512x512
        for s_idx in range(sub_offsets.shape[0]):
            pts = pts_base + sub_offsets[s_idx]
            w_s = torch.zeros_like(w_acc)
            b_s = torch.zeros_like(b_acc)
            for comp in components:
                if isinstance(comp, EllipsoidComponent):
                    rot = torch.as_tensor(comp.rot_world_to_local, device=dev, dtype=torch.float64)
                    center = torch.as_tensor(comp.center_mm, device=dev, dtype=torch.float64)
                    inv_r = 1.0 / torch.as_tensor(comp.radii_mm, device=dev, dtype=torch.float64)
                    local = torch.matmul(pts - center, rot.T) * inv_r
                    inside = (local * local).sum(dim=-1) <= 1.0
                else:
                    cx, cy, cz = comp.center_mm
                    r2 = (pts[..., 0] - cx) ** 2 + (pts[..., 1] - cy) ** 2
                    inside = (r2 <= comp.radius_mm ** 2) & ((pts[..., 2] - cz).abs() <= comp.half_height_mm)
                if comp.delta_water_frac != 0.0:
                    w_s = w_s + torch.where(inside, comp.delta_water_frac, 0.0)
                if comp.delta_bone_frac != 0.0:
                    b_s = b_s + torch.where(inside, comp.delta_bone_frac, 0.0)
            w_acc += torch.clamp(w_s, min=0.0)
            b_acc += torch.clamp(b_s, min=0.0)
        inv_sub = 1.0 / float(sub_offsets.shape[0])
        out_w[z0:z1] = (w_acc * inv_sub).cpu().numpy()
        out_b[z0:z1] = (b_acc * inv_sub).cpu().numpy()

    mu_70 = physics.mu_water_70 * out_w + physics.mu_bone_70 * out_b
    hu_70 = physics.mu_to_hu(mu_70)
    return mu_70.astype(np.float32), hu_70.astype(np.float32), out_b.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Scanner Phase-Diagram Cells (C1..C6) & Curved Helical Geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CellSpec:
    cell_id: str
    cell_idx: int
    detector_rows: int
    pitch_factor: float
    n_turns: float
    hypothetical_design_point: bool
    pass1_z_half_mm: float
    detector_cols: int = 512
    views_per_turn: int = 1152
    sod_mm: float = 595.0
    sdd_mm: float = 1085.6
    du_iso_mm: float = 0.55
    dv_iso_mm: float = 0.60

    @property
    def du_det_mm(self) -> float:
        return self.du_iso_mm * self.sdd_mm / self.sod_mm

    @property
    def dv_det_mm(self) -> float:
        return self.dv_iso_mm * self.sdd_mm / self.sod_mm

    @property
    def collimation_mm(self) -> float:
        return self.detector_rows * self.dv_iso_mm

    @property
    def pitch_mm_per_turn(self) -> float:
        return self.pitch_factor * self.collimation_mm

    @property
    def half_cone_deg(self) -> float:
        return math.degrees(math.atan((0.5 * self.collimation_mm) / self.sod_mm))


CELL_SPECS: dict[str, CellSpec] = {
    "C1": CellSpec("C1", 1, detector_rows=64, pitch_factor=0.55, n_turns=7.0, hypothetical_design_point=False, pass1_z_half_mm=54.0),
    "C2": CellSpec("C2", 2, detector_rows=192, pitch_factor=0.55, n_turns=3.0, hypothetical_design_point=False, pass1_z_half_mm=114.0),
    "C3": CellSpec("C3", 3, detector_rows=192, pitch_factor=1.00, n_turns=4.0, hypothetical_design_point=True, pass1_z_half_mm=114.0),
    "C4": CellSpec("C4", 4, detector_rows=320, pitch_factor=0.55, n_turns=3.0, hypothetical_design_point=False, pass1_z_half_mm=114.0),
    "C5": CellSpec("C5", 5, detector_rows=320, pitch_factor=1.00, n_turns=3.0, hypothetical_design_point=True, pass1_z_half_mm=114.0),
    "C6": CellSpec("C6", 6, detector_rows=320, pitch_factor=1.35, n_turns=3.0, hypothetical_design_point=True, pass1_z_half_mm=114.0),
}


def build_scan_geometry(
    spec: CellSpec,
    *,
    volume_shape: tuple[int, int, int] = (64, 320, 320),
    voxel_spacing_zyx: tuple[float, float, float] = (0.75, 0.75, 0.75),
    z_center_mm: float = 0.0,
) -> tuple[SimpleNamespace, SimpleNamespace]:
    """Build exact KatNet- and diffct-compatible curved-detector helical geometry."""
    D, H, W = map(int, volume_shape)
    dz, dy, dx = map(float, voxel_spacing_zyx)
    n_views = int(round(spec.n_turns * spec.views_per_turn))
    delta_s = 2.0 * math.pi / float(spec.views_per_turn)
    source_pos = delta_s * (np.arange(n_views, dtype=np.float64) - 0.5 * (n_views - 1))
    pitch_mm = spec.pitch_mm_per_turn
    turn_z = pitch_mm / (2.0 * math.pi)
    gantry_movements = turn_z * source_pos

    psize_u_rad = spec.du_det_mm / spec.sdd_mm
    psize_w_mm = spec.dv_det_mm
    col_coords = psize_u_rad * (np.arange(spec.detector_cols, dtype=np.float64) - 0.5 * (spec.detector_cols - 1))
    row_coords = psize_w_mm * (np.arange(spec.detector_rows, dtype=np.float64) - 0.5 * (spec.detector_rows - 1))
    cf1_col_coords = col_coords + 0.5 * psize_u_rad

    alpha_m = 0.5 * psize_u_rad * spec.detector_cols
    m_psi = max(8, int(round(0.5 * spec.detector_rows * (1.0 + (0.5 * math.pi + alpha_m) * math.tan(alpha_m)))))
    psi_list = np.linspace(-0.5 * math.pi - alpha_m, 0.5 * math.pi + alpha_m, 2 * m_psi + 1, dtype=np.float64)

    x_coord = dx * (np.arange(W, dtype=np.float64) - 0.5 * (W - 1))
    y_coord = dy * (np.arange(H, dtype=np.float64) - 0.5 * (H - 1))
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
        pitch_per_turn_orig=np.float32(pitch_mm),
        gantry_begin_z=np.float32(0.0),
        gantry_movements=gantry_movements.astype(np.float32),
        source_pos=source_pos.astype(np.float32),
        psi_list=psi_list.astype(np.float32),
        td_smoothing=np.float32(0.6),
        hu_factor=np.float32(nist_mu_mm_inv("water", 70.0)),
        flip_x_direction=False,
        phantom_voxel_size_xy=float(dx),
        phantom_voxel_size_z=float(dz),
        x_coord=x_coord.astype(np.float32),
        y_coord=y_coord.astype(np.float32),
        z_coord=z_coord.astype(np.float32),
        # Protocol metadata
        cell_id=spec.cell_id,
        pitch_factor=float(spec.pitch_factor),
        du_iso_mm=float(spec.du_iso_mm),
        dv_iso_mm=float(spec.dv_iso_mm),
    )
    parser = SimpleNamespace(
        du=float(spec.du_det_mm),
        dv=float(spec.dv_det_mm),
        dangles=np.zeros(n_views, dtype=np.float64),
        dz=np.zeros(n_views, dtype=np.float64),
        drho=np.zeros(n_views, dtype=np.float64),
    )
    return geometry, parser


def project_analytic_sinograms(
    components: list[EllipsoidComponent | CylinderComponent],
    geometry: SimpleNamespace,
    *,
    sub_rays: int = 2,
    device: torch.device | str = "cpu",
    view_chunk: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent analytic curved-detector ray-chord projection (zero inverse crime).

    Returns ``(L_water_mm, L_bone_eq_mm)`` with shape ``(N_views, V_rows, U_cols)``
    in float32 (accumulated internally in float64).
    """
    dev = torch.device(device)
    n_views = int(geometry.total_projs)
    rows = int(geometry.detector_rows)
    cols = int(geometry.detector_cols)
    sod = float(geometry.sod)
    sdd = float(geometry.sdd)
    du_rad = float(geometry.detector_psize_u)
    dw_mm = float(geometry.detector_psize_w)

    phi_all = torch.as_tensor(
        np.asarray(geometry.source_pos, dtype=np.float64) + float(geometry.lambda_0),
        device=dev,
        dtype=torch.float64,
    )
    zs_all = torch.as_tensor(
        np.asarray(geometry.gantry_movements, dtype=np.float64) + float(geometry.gantry_begin_z),
        device=dev,
        dtype=torch.float64,
    )
    col_base = torch.as_tensor(np.asarray(geometry.col_coords, dtype=np.float64), device=dev, dtype=torch.float64)
    row_base = torch.as_tensor(np.asarray(geometry.row_coords, dtype=np.float64), device=dev, dtype=torch.float64)

    sub_offs = (np.arange(sub_rays, dtype=np.float64) + 0.5) / sub_rays - 0.5
    sub_pairs = [(float(ow * dw_mm), float(ou * du_rad)) for ow in sub_offs for ou in sub_offs]
    inv_n_sub = 1.0 / float(len(sub_pairs))

    out_w = np.zeros((n_views, rows, cols), dtype=np.float32)
    out_b = np.zeros((n_views, rows, cols), dtype=np.float32)

    for v0 in range(0, n_views, view_chunk):
        v1 = min(v0 + view_chunk, n_views)
        phi = phi_all[v0:v1]  # (B,)
        zs = zs_all[v0:v1]
        c_phi = torch.cos(phi)
        s_phi = torch.sin(phi)
        p_src = torch.stack([sod * c_phi, sod * s_phi, zs], dim=-1)[:, None, None, :]  # (B,1,1,3)
        ev = torch.stack([-c_phi, -s_phi, torch.zeros_like(c_phi)], dim=-1)[:, None, None, :]
        eu = torch.stack([-s_phi, c_phi, torch.zeros_like(c_phi)], dim=-1)[:, None, None, :]

        lw_acc = torch.zeros((v1 - v0, rows, cols), device=dev, dtype=torch.float64)
        lb_acc = torch.zeros((v1 - v0, rows, cols), device=dev, dtype=torch.float64)

        for dw_off, du_off in sub_pairs:
            alpha = col_base + du_off  # (U,)
            w_row = row_base + dw_off  # (V,)
            ca = (sdd * torch.cos(alpha))[None, None, :, None]  # (1,1,U,1)
            sa = (sdd * torch.sin(alpha))[None, None, :, None]
            # p_dst: (B, V, U, 3)
            p_dst = p_src + ca * ev + sa * eu
            p_dst = p_dst.expand(-1, rows, -1, -1).clone()
            p_dst[..., 2] = p_dst[..., 2] + w_row[None, :, None]

            lw_sub = torch.zeros_like(lw_acc)
            lb_sub = torch.zeros_like(lb_acc)
            for comp in components:
                if isinstance(comp, EllipsoidComponent):
                    ch = ellipsoid_chord_torch(p_src, p_dst, comp)
                else:
                    ch = cylinder_chord_torch(p_src, p_dst, comp)
                if comp.delta_water_frac != 0.0:
                    lw_sub = lw_sub + comp.delta_water_frac * ch
                if comp.delta_bone_frac != 0.0:
                    lb_sub = lb_sub + comp.delta_bone_frac * ch
            lw_acc += torch.clamp(lw_sub, min=0.0)
            lb_acc += torch.clamp(lb_sub, min=0.0)

        out_w[v0:v1] = (lw_acc * inv_n_sub).cpu().numpy().astype(np.float32)
        out_b[v0:v1] = (lb_acc * inv_n_sub).cpu().numpy().astype(np.float32)

    return out_w, out_b


# ---------------------------------------------------------------------------
# 4. Noise Synthesis (Deterministic Paired Poisson & Compound 120 kVp Poisson)
# ---------------------------------------------------------------------------


def noise_seed(cell_idx: int, seed_idx: int) -> int:
    """Deterministic acquisition noise seed formula."""
    return 20261202 + 1000 * int(cell_idx) + 10 * int(seed_idx)


def add_poisson_noise_mono(
    p_mono: np.ndarray,
    *,
    i0: float = 3.0e5,
    seed: int,
    view_chunk: int = 256,
    max_workers: int | None = None,
) -> np.ndarray:
    """Exact Beer-Lambert Poisson noise on 70 keV monoenergetic projections (deterministic chunked default_rng)."""
    p_arr = np.asarray(p_mono, dtype=np.float32)
    n_views = p_arr.shape[0]
    out = np.empty_like(p_arr, dtype=np.float32)
    chunks = [(v0, min(v0 + view_chunk, n_views)) for v0 in range(0, n_views, view_chunk)]
    workers = min(len(chunks), max(1, (os.cpu_count() or 4) if max_workers is None else int(max_workers)), 8)

    def _run_chunk(idx_bounds: tuple[int, tuple[int, int]]) -> None:
        c_idx, (v0, v1) = idx_bounds
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), c_idx]))
        lam = float(i0) * np.exp(-p_arr[v0:v1].astype(np.float64))
        counts = np.maximum(rng.poisson(lam).astype(np.float64), 1.0)
        out[v0:v1] = (-np.log(counts / float(i0))).astype(np.float32)

    if workers <= 1:
        for item in enumerate(chunks):
            _run_chunk(item)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_run_chunk, enumerate(chunks)))
    return out


def add_poisson_noise_poly_120kvp(
    l_water_mm: np.ndarray,
    l_bone_eq_mm: np.ndarray,
    physics: PhysicsModel,
    *,
    i0: float = 3.0e5,
    seed: int,
    view_chunk: int = 128,
    max_workers: int | None = None,
) -> np.ndarray:
    """Exact compound energy-integrating Poisson noise on 22-bin 120 kVp projections + water LUT."""
    lw_all = np.asarray(l_water_mm, dtype=np.float32)
    lb_all = np.asarray(l_bone_eq_mm, dtype=np.float32)
    n_views = lw_all.shape[0]
    out = np.empty_like(lw_all, dtype=np.float32)
    e = physics.energies_kev
    pw = physics.photon_weights
    mu_w = physics.mu_water_e
    mu_b = physics.mu_bone_e
    denom = float(i0) * float(np.sum(pw * e))
    e_min = float(e[0])
    chunks = [(v0, min(v0 + view_chunk, n_views)) for v0 in range(0, n_views, view_chunk)]
    workers = min(len(chunks), max(1, (os.cpu_count() or 4) if max_workers is None else int(max_workers)), 8)

    def _run_chunk(idx_bounds: tuple[int, tuple[int, int]]) -> None:
        c_idx, (v0, v1) = idx_bounds
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), c_idx]))
        lw = lw_all[v0:v1].astype(np.float64)
        lb = lb_all[v0:v1].astype(np.float64)
        signal = np.zeros_like(lw, dtype=np.float64)
        for k in range(e.size):
            lam_k = float(i0) * pw[k] * np.exp(-(mu_w[k] * lw + mu_b[k] * lb))
            signal += e[k] * rng.poisson(lam_k).astype(np.float64)
        signal = np.maximum(signal, e_min)
        p_poly = -np.log(signal / denom)
        out[v0:v1] = physics.water_precorrect(p_poly).astype(np.float32)

    if workers <= 1:
        for item in enumerate(chunks):
            _run_chunk(item)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_run_chunk, enumerate(chunks)))
    return out


# ---------------------------------------------------------------------------
# 5. Reconstruction Operators (KatNet, Stierstorfer WFBP Q=0.6, Parker, Split-2D, 2-Pass BHC, CGLS)
# ---------------------------------------------------------------------------


def reconstruct_katsevich(
    sinogram: np.ndarray | torch.Tensor,
    geometry: SimpleNamespace,
    *,
    device: torch.device | str = "cpu",
    filter_name: str = "shepp-logan",
    z_chunk_size: int = 16,
    cf_batch_size: int = 256,
    cf5_col_chunk: int = 128,
    backproject_lambda_chunk_size: int = 64,
    stream_filtering: bool = True,
) -> np.ndarray:
    """Exact 1-PI curved-detector Katsevich reconstruction (returns mu in mm^-1)."""
    from KatNet.katnet_main import katsevich_reconstruct_pipeline

    dev = torch.device(device)
    sino_t = torch.as_tensor(sinogram, dtype=torch.float32)
    with torch.inference_mode():
        vol = katsevich_reconstruct_pipeline(
            sinogram=sino_t,
            geometry=geometry,
            recon_num=int(len(geometry.z_coord)),
            device=dev,
            dtype=torch.float32,
            filter_name=filter_name,
            cf5_col_chunk=int(cf5_col_chunk),
            backproject_lambda_chunk_size=int(backproject_lambda_chunk_size),
            lambda_range_method="pi_line",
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


def fuse_split_2d(
    vol_kat_mu: np.ndarray,
    vol_wfbp_mu: np.ndarray,
    dx_mm: float,
    dy_mm: float,
    *,
    f_low: float = 0.10,
    f_high: float = 0.20,
) -> np.ndarray:
    """FS-Hybrid ``WFBP + LP_2D(Kat - WFBP)`` via ``KatNet.baseline.fs_hybrid`` (square pixels)."""
    if not math.isclose(float(dx_mm), float(dy_mm), rel_tol=1e-6):
        raise ValueError(f"fuse_split_2d needs square pixels, got dx={dx_mm}, dy={dy_mm}")
    return fuse_frequency_split_2d(vol_kat_mu, vol_wfbp_mu, float(dx_mm), f_lo_cyc_mm=f_low, f_hi_cyc_mm=f_high)


def reconstruct_two_pass_bhc(
    g_poly_wpc: np.ndarray,
    spec: CellSpec,
    geometry_scoring: SimpleNamespace,
    parser: SimpleNamespace,
    physics: PhysicsModel,
    recon_fn: Callable[[np.ndarray, SimpleNamespace], np.ndarray],
    *,
    device: torch.device | str = "cpu",
    pass1_voxel_mm: float = 1.5,
    pass1_z_half_mm: float | None = None,
    pass1_xy_shape: tuple[int, int] = (160, 160),
    bone_threshold_hu: float = 300.0,
    bone_sigmoid_width_hu: float = 50.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Two-pass bone BHC (``KatNet.correction.beam_hardening``) with a first-pass grid of the simulated scanner."""
    z_half = float(spec.pass1_z_half_mm if pass1_z_half_mm is None else pass1_z_half_mm)
    n_z_p1 = int(round(2.0 * z_half / pass1_voxel_mm)) + 1
    if n_z_p1 % 2 == 0:
        n_z_p1 += 1
    geom_p1, _ = build_scan_geometry(
        spec,
        volume_shape=(n_z_p1, int(pass1_xy_shape[0]), int(pass1_xy_shape[1])),
        voxel_spacing_zyx=(pass1_voxel_mm, pass1_voxel_mm, pass1_voxel_mm),
        z_center_mm=0.0,
    )
    return _two_pass_bhc(
        g_poly_wpc, geom_p1, geometry_scoring, parser, physics, recon_fn, device=device,
        bone_threshold_hu=bone_threshold_hu, bone_sigmoid_width_hu=bone_sigmoid_width_hu,
    )


def reconstruct_diffct_cgls(
    sinogram: np.ndarray | torch.Tensor,
    geometry: SimpleNamespace,
    parser: SimpleNamespace,
    *,
    device: torch.device | str = "cpu",
    iterations: int = 30,
    pad_z_half_mm: float = 115.0,
    padded: bool = True,
    step_scale: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """30-iteration diffct CGLS on full-skull z-padded cubic solver grid (H4 baseline)."""
    from diffct import cgls
    from KatNet.baseline.recon_sirt import build_projector, solver_grid

    dev = torch.device(device)
    backend = "auto" if dev.type == "cuda" else "torch"

    # Build a cubic grid at in-plane dx covering the full skull z in [-pad_z_half_mm, +pad_z_half_mm]
    geom_for_grid = SimpleNamespace(**vars(geometry))
    z_orig = np.asarray(geometry.z_coord, dtype=np.float64)
    dx = float(geometry.phantom_voxel_size_xy) * float(step_scale)
    if step_scale != 1.0:
        geom_for_grid.x_coord = np.arange(
            float(geometry.x_coord[0]), float(geometry.x_coord[-1]) + 0.5 * dx, dx, dtype=np.float32
        )
        geom_for_grid.y_coord = np.arange(
            float(geometry.y_coord[0]), float(geometry.y_coord[-1]) + 0.5 * dx, dx, dtype=np.float32
        )
        geom_for_grid.phantom_voxel_size_xy = dx
    # Extend z_coord symmetrically to cover [-pad_z_half_mm, +pad_z_half_mm] before calling solver_grid
    z_lo = min(float(z_orig.min()), -float(pad_z_half_mm))
    z_hi = max(float(z_orig.max()), +float(pad_z_half_mm))
    n_z_ext = int(math.ceil((z_hi - z_lo) / dx)) + 1
    if n_z_ext % 2 == 0:
        n_z_ext += 1
    geom_for_grid.z_coord = (dx * (np.arange(n_z_ext, dtype=np.float64) - 0.5 * (n_z_ext - 1))).astype(np.float32)
    geom_for_grid.phantom_voxel_size_z = dx

    grid = solver_grid(geom_for_grid, padded=bool(padded))
    proj = build_projector(
        geometry,
        parser,
        tuple(grid.shape),
        float(grid.step),
        np.asarray(grid.center, dtype=np.float64),
        dev,
        apply_ffs=False,
        backend=backend,
    )
    # diffct expects projections as (N_views, cols, rows)
    sino_cr = torch.as_tensor(sinogram, device=dev, dtype=torch.float32).transpose(-2, -1).contiguous()
    meas_norm = max(float(torch.linalg.vector_norm(sino_cr).item()), 1e-30)
    x0 = torch.zeros(tuple(grid.shape), device=dev, dtype=torch.float32)
    iter_residuals: list[dict[str, float | int]] = []

    def _cb(it: int, resid: float, _vol: torch.Tensor) -> None:
        iter_residuals.append({"iteration": int(it), "relative_residual": float(resid) / meas_norm})

    with torch.inference_mode():
        res = cgls(proj, sino_cr, int(iterations), x0=x0, rtol=0.0, atol=0.0, callback=_cb)
        vol_solver = res.volume  # (Dz, Hy, Wx)

    # Resample linearly onto the exact geometry (z_coord, y_coord, x_coord)
    dz_s = float(grid.step)
    cz, cy, cx = float(grid.center[2]), float(grid.center[1]), float(grid.center[0])
    Dz, Hy, Wx = map(int, grid.shape)
    z_s = cz + dz_s * (np.arange(Dz, dtype=np.float64) - 0.5 * (Dz - 1))
    y_s = cy + dz_s * (np.arange(Hy, dtype=np.float64) - 0.5 * (Hy - 1))
    x_s = cx + dz_s * (np.arange(Wx, dtype=np.float64) - 0.5 * (Wx - 1))

    zt = torch.as_tensor(2.0 * (z_orig - z_s[0]) / max(z_s[-1] - z_s[0], 1e-6) - 1.0, device=dev, dtype=torch.float32)
    yt = torch.as_tensor(2.0 * (np.asarray(geometry.y_coord, dtype=np.float64) - y_s[0]) / max(y_s[-1] - y_s[0], 1e-6) - 1.0, device=dev, dtype=torch.float32)
    xt = torch.as_tensor(2.0 * (np.asarray(geometry.x_coord, dtype=np.float64) - x_s[0]) / max(x_s[-1] - x_s[0], 1e-6) - 1.0, device=dev, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(zt, yt, xt, indexing="ij")
    samp_grid = torch.stack([xx, yy, zz], dim=-1)[None]  # (1, D, H, W, 3)
    vol_out = F.grid_sample(
        vol_solver[None, None], samp_grid, mode="bilinear", padding_mode="border", align_corners=True
    )[0, 0]

    hist = getattr(res, "residual_history", None) or getattr(res, "residuals", None)
    rel_res = float(hist[-1]) / meas_norm if hist else (float(iter_residuals[-1]["relative_residual"]) if iter_residuals else float("nan"))
    info = {
        "solver_shape": list(grid.shape),
        "solver_step_mm": float(grid.step),
        "solver_z_span_mm": [float(z_s[0]), float(z_s[-1])],
        "iterations": int(iterations),
        "relative_residual": rel_res,
        "residual_log": iter_residuals,
    }
    return vol_out.detach().cpu().numpy().astype(np.float32), info


# ---------------------------------------------------------------------------
# 6. Pre-Registered Resolution Calibration (MTF50 Bisection + Axial SSP FWHM)
# ---------------------------------------------------------------------------


def apply_inplane_gaussian(vol: np.ndarray, sigma_px: float) -> np.ndarray:
    """Apply isotropic 2D in-plane Gaussian kernel to every axial slice."""
    if sigma_px <= 1e-6:
        return vol
    return gaussian_filter(vol.astype(np.float32), sigma=(0.0, float(sigma_px), float(sigma_px))).astype(np.float32)


def apply_axial_gaussian(vol: np.ndarray, sigma_z_mm: float, dz_mm: float) -> np.ndarray:
    """Apply 1D axial Gaussian kernel along z parameterized in physical millimeters."""
    if sigma_z_mm <= 1e-6 or dz_mm <= 1e-9:
        return vol
    sigma_z_px = float(sigma_z_mm) / float(dz_mm)
    if sigma_z_px <= 1e-6:
        return vol
    return gaussian_filter(vol.astype(np.float32), sigma=(sigma_z_px, 0.0, 0.0)).astype(np.float32)


def measure_cylinder_mtf50(
    vol: np.ndarray,
    x_coord: np.ndarray,
    y_coord: np.ndarray,
    *,
    radius_mm: float = 50.0,
    roi_width_mm: float = 24.0,
) -> dict[str, Any]:
    """Measure average edge MTF50/MTF10 across 4 cardinal ROIs on the central slice."""
    sl = np.asarray(vol[vol.shape[0] // 2], dtype=np.float64)
    dx = float(abs(x_coord[1] - x_coord[0]))
    dy = float(abs(y_coord[1] - y_coord[0]))
    rw = max(12, int(round(roi_width_mm / dx)))
    rh = max(12, int(round(roi_width_mm / dy)))
    centers = [(+radius_mm, 0.0), (-radius_mm, 0.0), (0.0, +radius_mm), (0.0, -radius_mm)]
    mtf50s, mtf10s, curves = [], [], []
    for cx, cy in centers:
        ix = int(round((cx - float(x_coord[0])) / dx))
        iy = int(round((cy - float(y_coord[0])) / dy))
        x0 = max(0, min(sl.shape[1] - rw, ix - rw // 2))
        y0 = max(0, min(sl.shape[0] - rh, iy - rh // 2))
        try:
            res = compute_edge_mtf(sl, (x0, y0, rw, rh), (dy, dx), oversampling=4)
            if np.isfinite(res["mtf50"]) and res["mtf50"] > 0:
                mtf50s.append(float(res["mtf50"]))
                mtf10s.append(float(res["mtf10"]))
                curves.append((res["frequency"], res["mtf"]))
        except ValueError:
            continue
    if len(mtf50s) < 3:
        raise RuntimeError(f"Only {len(mtf50s)}/4 valid edge MTF ROIs")
    return {
        "mtf50": float(np.mean(mtf50s)),
        "mtf10": float(np.nanmean(mtf10s)),
        "valid_rois": len(mtf50s),
        "curves": curves,
    }


def measure_ssp_fwhm_mm(
    vol: np.ndarray,
    z_coord: np.ndarray,
    x_coord: np.ndarray,
    y_coord: np.ndarray,
    *,
    core_radius_mm: float = 5.0,
) -> float:
    """Measure axial slice sensitivity profile (SSP) FWHM in mm through central disc core."""
    yy, xx = np.meshgrid(y_coord, x_coord, indexing="ij")
    core = (xx * xx + yy * yy) <= (core_radius_mm ** 2)
    profile = np.asarray([float(np.mean(vol[zi][core])) for zi in range(vol.shape[0])], dtype=np.float64)
    # Subtract edge baseline
    baseline = 0.5 * (profile[0] + profile[-1])
    prof = profile - baseline
    peak_idx = int(np.argmax(prof))
    peak_val = float(prof[peak_idx])
    if peak_val <= 1e-6:
        raise RuntimeError("SSP disc peak not detected")
    half = 0.5 * peak_val
    z = np.asarray(z_coord, dtype=np.float64)
    # Left crossing
    left_z = float(z[0])
    for i in range(peak_idx, 0, -1):
        if prof[i - 1] <= half <= prof[i]:
            frac = (half - prof[i - 1]) / max(prof[i] - prof[i - 1], 1e-12)
            left_z = float(z[i - 1] + frac * (z[i] - z[i - 1]))
            break
    # Right crossing
    right_z = float(z[-1])
    for i in range(peak_idx, prof.size - 1):
        if prof[i + 1] <= half <= prof[i]:
            frac = (half - prof[i + 1]) / max(prof[i] - prof[i + 1], 1e-12)
            right_z = float(z[i + 1] - frac * (z[i + 1] - z[i]))
            break
    return float(max(right_z - left_z, 0.0))


def calibrate_mtf50_gaussian_match(
    vol_kat: np.ndarray,
    vol_wfbp: np.ndarray,
    x_coord: np.ndarray,
    y_coord: np.ndarray,
    *,
    radius_mm: float = 50.0,
    roi_width_mm: float = 24.0,
    trigger_rel_tol: float = 0.05,
    target_rel_tol: float = 0.03,
    bisection_steps: int = 20,
) -> dict[str, Any]:
    """Pre-registered 20-step bisection finding sigma_match (px) for the sharper operator."""
    m_kat = measure_cylinder_mtf50(vol_kat, x_coord, y_coord, radius_mm=radius_mm, roi_width_mm=roi_width_mm)
    m_wfbp = measure_cylinder_mtf50(vol_wfbp, x_coord, y_coord, radius_mm=radius_mm, roi_width_mm=roi_width_mm)
    rel_raw = abs(m_kat["mtf50"] - m_wfbp["mtf50"]) / max(min(m_kat["mtf50"], m_wfbp["mtf50"]), 1e-8)

    if rel_raw <= trigger_rel_tol:
        return {
            "applied_to": "none",
            "sigma_px": 0.0,
            "raw_mtf50_kat": m_kat["mtf50"],
            "raw_mtf50_wfbp": m_wfbp["mtf50"],
            "matched_mtf50_kat": m_kat["mtf50"],
            "matched_mtf50_wfbp": m_wfbp["mtf50"],
            "raw_rel_diff": float(rel_raw),
            "matched_rel_diff": float(rel_raw),
            "curves_kat": m_kat["curves"],
            "curves_wfbp": m_wfbp["curves"],
        }

    sharper_is_kat = m_kat["mtf50"] > m_wfbp["mtf50"]
    sharp_vol = vol_kat if sharper_is_kat else vol_wfbp
    target_mtf50 = m_wfbp["mtf50"] if sharper_is_kat else m_kat["mtf50"]

    lo, hi = 0.0, 4.0
    best_sigma = 0.0
    best_m = m_kat if sharper_is_kat else m_wfbp
    for _ in range(bisection_steps):
        mid = 0.5 * (lo + hi)
        cand = apply_inplane_gaussian(sharp_vol, mid)
        mc = measure_cylinder_mtf50(cand, x_coord, y_coord, radius_mm=radius_mm, roi_width_mm=roi_width_mm)
        best_sigma, best_m = mid, mc
        if abs(mc["mtf50"] - target_mtf50) / max(target_mtf50, 1e-8) <= target_rel_tol:
            break
        if mc["mtf50"] > target_mtf50:
            lo = mid
        else:
            hi = mid

    matched_kat = best_m if sharper_is_kat else m_kat
    matched_wfbp = m_wfbp if sharper_is_kat else best_m
    rel_matched = abs(matched_kat["mtf50"] - matched_wfbp["mtf50"]) / max(
        min(matched_kat["mtf50"], matched_wfbp["mtf50"]), 1e-8
    )
    return {
        "applied_to": "kat" if sharper_is_kat else "wfbp",
        "sigma_px": float(best_sigma),
        "raw_mtf50_kat": m_kat["mtf50"],
        "raw_mtf50_wfbp": m_wfbp["mtf50"],
        "matched_mtf50_kat": matched_kat["mtf50"],
        "matched_mtf50_wfbp": matched_wfbp["mtf50"],
        "raw_rel_diff": float(rel_raw),
        "matched_rel_diff": float(rel_matched),
        "curves_kat": matched_kat["curves"],
        "curves_wfbp": matched_wfbp["curves"],
    }


def calibrate_ssp_gaussian_match(
    vol_kat: np.ndarray,
    vol_wfbp: np.ndarray,
    z_coord: np.ndarray,
    x_coord: np.ndarray,
    y_coord: np.ndarray,
    *,
    core_radius_mm: float = 5.0,
    trigger_rel_tol: float = 0.10,
    target_rel_tol: float = 0.03,
    bisection_steps: int = 20,
    max_sigma_z_mm: float = 2.0,
) -> dict[str, Any]:
    """Symmetric 1D axial SSP-FWHM matching in physical mm."""
    dz_mm = float(abs(z_coord[1] - z_coord[0]))
    raw_kat = measure_ssp_fwhm_mm(vol_kat, z_coord, x_coord, y_coord, core_radius_mm=core_radius_mm)
    raw_wfbp = measure_ssp_fwhm_mm(vol_wfbp, z_coord, x_coord, y_coord, core_radius_mm=core_radius_mm)
    rel_raw = abs(raw_kat - raw_wfbp) / max(min(raw_kat, raw_wfbp), 1e-8)

    if rel_raw <= trigger_rel_tol:
        return {
            "ssp_applied_to": "none",
            "sigma_z_mm": 0.0,
            "raw_ssp_fwhm_kat_mm": float(raw_kat),
            "raw_ssp_fwhm_wfbp_mm": float(raw_wfbp),
            "raw_ssp_rel_diff": float(rel_raw),
            "matched_ssp_fwhm_kat_mm": float(raw_kat),
            "matched_ssp_fwhm_wfbp_mm": float(raw_wfbp),
            "matched_ssp_rel_diff": float(rel_raw),
        }

    # Smaller SSP FWHM = sharper axial operator; broaden it symmetrically to match target FWHM
    sharper_is_kat = raw_kat < raw_wfbp
    sharp_vol = vol_kat if sharper_is_kat else vol_wfbp
    target_fwhm = raw_wfbp if sharper_is_kat else raw_kat

    lo, hi = 0.0, float(max_sigma_z_mm)
    best_sigma_mm = 0.0
    best_fwhm = raw_kat if sharper_is_kat else raw_wfbp
    for _ in range(bisection_steps):
        mid = 0.5 * (lo + hi)
        cand = apply_axial_gaussian(sharp_vol, mid, dz_mm)
        cand_fwhm = measure_ssp_fwhm_mm(cand, z_coord, x_coord, y_coord, core_radius_mm=core_radius_mm)
        best_sigma_mm, best_fwhm = mid, cand_fwhm
        if abs(cand_fwhm - target_fwhm) / max(target_fwhm, 1e-8) <= target_rel_tol:
            break
        if cand_fwhm < target_fwhm:
            lo = mid
        else:
            hi = mid

    matched_kat = best_fwhm if sharper_is_kat else raw_kat
    matched_wfbp = raw_wfbp if sharper_is_kat else best_fwhm
    rel_matched = abs(matched_kat - matched_wfbp) / max(min(matched_kat, matched_wfbp), 1e-8)
    return {
        "ssp_applied_to": "kat" if sharper_is_kat else "wfbp",
        "sigma_z_mm": float(best_sigma_mm),
        "raw_ssp_fwhm_kat_mm": float(raw_kat),
        "raw_ssp_fwhm_wfbp_mm": float(raw_wfbp),
        "raw_ssp_rel_diff": float(rel_raw),
        "matched_ssp_fwhm_kat_mm": float(matched_kat),
        "matched_ssp_fwhm_wfbp_mm": float(matched_wfbp),
        "matched_ssp_rel_diff": float(rel_matched),
    }


def compute_inverse_neq_ratio(
    noise_kat_hu: np.ndarray,
    noise_wfbp_hu: np.ndarray,
    x_coord: np.ndarray,
    y_coord: np.ndarray,
    curves_kat: list[tuple[np.ndarray, np.ndarray]],
    curves_wfbp: list[tuple[np.ndarray, np.ndarray]],
    roi_width_mm: float = 24.0,
) -> dict[str, float]:
    """Annular frequency-resolved inverse-NEQ noise-power ratio I_Kat / I_WFBP."""
    dx = float(abs(x_coord[1] - x_coord[0]))
    dy = float(abs(y_coord[1] - y_coord[0]))
    rw = max(16, int(round(roi_width_mm / dx)))
    rh = max(16, int(round(roi_width_mm / dy)))
    # 5 pure-parenchyma ROI centers inside cranial cavity (avoiding petrous/clivus/sinus/bleed)
    centers_mm = [(0.0, +4.0), (-26.0, +24.0), (+26.0, +24.0), (-28.0, -40.0), (+28.0, -40.0)]
    rois = []
    H, W = noise_kat_hu.shape[1], noise_kat_hu.shape[2]
    for cx, cy in centers_mm:
        ix = int(round((cx - float(x_coord[0])) / dx))
        iy = int(round((cy - float(y_coord[0])) / dy))
        x0 = max(0, min(W - rw, ix - rw // 2))
        y0 = max(0, min(H - rh, iy - rh // 2))
        rois.append((x0, y0, rw, rh))

    # Central 5 slices around z = +10 mm (above petrous & bleed)
    z_mid = noise_kat_hu.shape[0] // 2
    sl_slice = slice(max(0, z_mid - 2), min(noise_kat_hu.shape[0], z_mid + 3))
    nps_k = compute_nps(noise_kat_hu[sl_slice], (dy, dx), rois, detrend="mean", window="hann")
    nps_w = compute_nps(noise_wfbp_hu[sl_slice], (dy, dx), rois, detrend="mean", window="hann")

    nps2d_k = np.asarray(nps_k["nps_2d"], dtype=np.float64)
    nps2d_w = np.asarray(nps_w["nps_2d"], dtype=np.float64)
    df_y = 1.0 / (rh * dy)
    df_x = 1.0 / (rw * dx)
    fy = np.fft.fftshift(np.fft.fftfreq(rh, d=dy))
    fx = np.fft.fftshift(np.fft.fftfreq(rw, d=dx))
    rad = np.hypot(fy[:, None], fx[None, :])
    step = min(df_x, df_y)
    f_max = min(0.5 / dx, 0.5 / dy)
    edges = np.arange(0.0, f_max + step, step)
    centers = 0.5 * (edges[:-1] + edges[1:])

    def _mean_mtf(curves: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        vals = []
        for freq, mtf in curves:
            row = np.full_like(centers, np.nan)
            in_sup = (centers >= freq[0]) & (centers <= freq[-1])
            row[in_sup] = np.interp(centers[in_sup], freq, mtf)
            vals.append(row)
        arr = np.stack(vals, axis=0)
        count = np.sum(np.isfinite(arr), axis=0)
        mean_c = np.nanmean(arr, axis=0)
        mean_c[count < 3] = np.nan
        return mean_c

    mtf_k = _mean_mtf(curves_kat)
    mtf_w = _mean_mtf(curves_wfbp)
    valid = (centers > 0.0) & np.isfinite(mtf_k) & np.isfinite(mtf_w)
    i_kat, i_wfbp = 0.0, 0.0
    for j in np.flatnonzero(valid):
        m = (rad >= edges[j]) & (rad < edges[j + 1])
        pk = float(np.sum(nps2d_k[m]) * df_x * df_y)
        pw = float(np.sum(nps2d_w[m]) * df_x * df_y)
        i_kat += pk / (max(float(mtf_k[j]), 0.05) ** 2)
        i_wfbp += pw / (max(float(mtf_w[j]), 0.05) ** 2)
    return {
        "inv_neq_kat": float(i_kat),
        "inv_neq_wfbp": float(i_wfbp),
        "inv_neq_sd_ratio": float(math.sqrt(i_kat / max(i_wfbp, 1e-18))),
    }


# ---------------------------------------------------------------------------
# 7. ROIs, Metrics, Paired Statistics & H1-H4 Verdict Rules
# ---------------------------------------------------------------------------


def build_head_roi_masks(
    gt_hu: np.ndarray,
    z_coord: np.ndarray,
    y_coord: np.ndarray,
    x_coord: np.ndarray,
    *,
    erosion_mm: float = 2.25,
) -> dict[str, np.ndarray]:
    """Build exact physical-mm PF, Soft, Bleed, Bleed_BG masks and assert GT_SD == 0."""
    z = np.asarray(z_coord, dtype=np.float64)
    y = np.asarray(y_coord, dtype=np.float64)
    x = np.asarray(x_coord, dtype=np.float64)
    dz, dy, dx = resolve_voxel_spacing_zyx(z, y, x)

    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    # Pure parenchyma voxels (+35 HU) with tolerance 1e-3 HU
    is_brain = np.abs(gt_hu.astype(np.float64) - 35.0) < 1e-2
    # Erode by physical distance >= erosion_mm along each axis
    ez = max(1, int(math.ceil(erosion_mm / dz - 1e-9)))
    ey = max(1, int(math.ceil(erosion_mm / dy - 1e-9)))
    ex = max(1, int(math.ceil(erosion_mm / dx - 1e-9)))
    # Ellipsoidal 3D erosion structuring element of physical radius erosion_mm
    sz = np.arange(-ez, ez + 1) * dz
    sy = np.arange(-ey, ey + 1) * dy
    sx = np.arange(-ex, ex + 1) * dx
    szz, syy, sxx = np.meshgrid(sz, sy, sx, indexing="ij")
    struct = (sxx * sxx + syy * syy + szz * szz) <= (erosion_mm ** 2 + 1e-9)
    pure_brain = binary_erosion(is_brain, structure=struct, border_value=0)

    r_bleed = np.sqrt((xx - 0.0) ** 2 + (yy + 34.0) ** 2 + (zz + 4.0) ** 2)
    not_bleed = r_bleed > 9.0

    pf_mask = pure_brain & not_bleed & (yy >= -56.0) & (yy <= -8.0) & (np.abs(xx) <= 42.0) & (np.abs(zz) <= 14.0)
    pf_bar_mask = pure_brain & not_bleed & (yy >= -22.0) & (yy <= -8.0) & (np.abs(xx) <= 18.0) & (np.abs(zz) <= 8.0)
    soft_mask = pure_brain & not_bleed & (np.abs(zz) <= 18.0)
    bleed_mask = (r_bleed <= 4.5) & (np.abs(gt_hu.astype(np.float64) - 55.0) < 1e-2)
    bleed_bg_mask = pure_brain & (r_bleed >= 9.0) & (r_bleed <= 16.0)

    masks = {
        "PF": pf_mask,
        "PF_bar": pf_bar_mask,
        "Soft": soft_mask,
        "Bleed": bleed_mask,
        "Bleed_BG": bleed_bg_mask,
    }
    for name, mask in masks.items():
        if int(mask.sum()) == 0:
            raise ValueError(f"ROI '{name}' is empty on grid shape {gt_hu.shape}")
        gt_sd = float(np.std(gt_hu[mask].astype(np.float64)))
        if gt_sd > 1e-6:
            raise ValueError(f"ROI '{name}' is not pure: GT_SD = {gt_sd:.6g} HU")
    return masks


def verify_c6_geometric_coverage(spec: CellSpec | None = None, fov_radius_mm: float = 95.0) -> dict[str, Any]:
    """Exact analytic Tam-Danielsson, Stierstorfer WFBP (Q=0.6), and Parker non-clipping bounds for C6."""
    s = CELL_SPECS["C6"] if spec is None else spec
    r_fov = float(fov_radius_mm)
    sod = float(s.sod_mm)
    h = float(s.pitch_mm_per_turn)
    half_col_iso = 0.5 * s.collimation_mm
    alpha_max = math.asin(r_fov / sod)
    # Tam-Danielsson max half-height projected to isocenter: (h / (2*pi)) * (pi/2 + alpha_max) / cos(alpha_max)
    td_max_iso = (h / (2.0 * math.pi)) * (0.5 * math.pi + alpha_max) / math.cos(alpha_max)
    # Stierstorfer WFBP Q=0.6 opposite-view effective half-window sum at r_fov:
    # Half-turn axial feed = h / 2; opposite rays at r_fov cover +/- half_col_iso * (SOD +/- r_fov) / SOD
    # Wait: minimum covered axial span per azimuth across two opposite half-turns is 2 * half_col_iso * sqrt(1 - (r/SOD)^2)
    wfbp_opp_span_iso = 2.0 * half_col_iso * math.sqrt(1.0 - (r_fov / sod) ** 2)
    wfbp_half_turn_feed_iso = 0.5 * h
    # Secondary Parker short-scan max |z - z_s| projected to isocenter at worst-case r_fov:
    # half_scan = pi/2 + alpha_max, max magnification SOD / (SOD - r_fov)
    parker_max_iso = (h / (2.0 * math.pi)) * (0.5 * math.pi + alpha_max) * (sod / (sod - r_fov))
    return {
        "cell_id": s.cell_id,
        "half_collimation_iso_mm": half_col_iso,
        "td_max_iso_mm": td_max_iso,
        "td_ok": td_max_iso < half_col_iso,
        "wfbp_opp_span_iso_mm": wfbp_opp_span_iso,
        "wfbp_half_turn_feed_iso_mm": wfbp_half_turn_feed_iso,
        "wfbp_ok": wfbp_opp_span_iso > wfbp_half_turn_feed_iso,
        "parker_max_iso_mm": parker_max_iso,
        "parker_ok": parker_max_iso < half_col_iso,
    }


def score_reconstruction_hu(
    recon_hu: np.ndarray,
    gt_hu: np.ndarray,
    masks: dict[str, np.ndarray],
    *,
    noiseless_hu: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact unclipped float64 PF_RMSE, Soft_RMSE, PF_bias, Brain_SD, Bleed_CNR."""
    r = np.asarray(recon_hu, dtype=np.float64)
    g = np.asarray(gt_hu, dtype=np.float64)
    pf_err = r[masks["PF"]] - g[masks["PF"]]
    soft_err = r[masks["Soft"]] - g[masks["Soft"]]
    out = {
        "pf_rmse": float(np.sqrt(np.mean(pf_err * pf_err))),
        "soft_rmse": float(np.sqrt(np.mean(soft_err * soft_err))),
        "pf_bias": float(np.mean(pf_err)),
        "soft_bias": float(np.mean(soft_err)),
        "raw_brain_sd": float(np.std(r[masks["Soft"]])),
    }
    if "PF_bar" in masks:
        bar_err = r[masks["PF_bar"]] - g[masks["PF_bar"]]
        out["pf_bar_bias"] = float(np.mean(bar_err))
        out["pf_bar_rmse"] = float(np.sqrt(np.mean(bar_err * bar_err)))
    # Secondary clipped [-1000, 2000] HU diagnostic
    rc = np.clip(r, -1000.0, 2000.0)
    out["pf_rmse_clipped"] = float(np.sqrt(np.mean((rc[masks["PF"]] - g[masks["PF"]]) ** 2)))
    if noiseless_hu is not None:
        noise_only = r - np.asarray(noiseless_hu, dtype=np.float64)
        out["brain_sd"] = float(np.std(noise_only[masks["Soft"]]))
        bg_sd = float(np.std(noise_only[masks["Bleed_BG"]]))
        contrast = float(np.mean(r[masks["Bleed"]]) - np.mean(r[masks["Bleed_BG"]]))
        out["bleed_contrast_hu"] = contrast
        out["bleed_cnr"] = float(contrast / max(bg_sd, 1e-12))
    return out


def paired_t_and_bootstrap_ci(
    values: np.ndarray | list[float],
    *,
    bootstrap_seed: int = 20261203,
    n_resamples: int = 10000,
) -> dict[str, float]:
    """Primary paired Student-t 95% CI (df = n - 1) + secondary paired percentile bootstrap 95% CI."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = int(arr.size)
    if n < 2:
        raise ValueError(f"Need >= 2 paired realizations for CI, got {n}")
    mean_val = float(np.mean(arr))
    sd_val = float(np.std(arr, ddof=1))
    se = sd_val / math.sqrt(n)
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    t_lo = mean_val - t_crit * se
    t_hi = mean_val + t_crit * se

    rng = np.random.default_rng(int(bootstrap_seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot_means = np.mean(arr[idx], axis=1)
    b_lo, b_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": n,
        "mean": mean_val,
        "sd": sd_val,
        "t_ci95_lo": float(t_lo),
        "t_ci95_hi": float(t_hi),
        "boot_ci95_lo": float(b_lo),
        "boot_ci95_hi": float(b_hi),
    }


def evaluate_decoupling_verdicts(metrics: dict[str, Any]) -> dict[str, Any]:
    """Evaluate H1-H4 decoupling acceptance criteria (refutation takes precedence)."""
    verdicts: dict[str, Any] = {}

    # --- H1 ---
    if "H1" in metrics and metrics["H1"] is not None:
        h1 = metrics["H1"]
        c1_gain_hu = h1["C1_mono_pf_wfbp"] - h1["C1_mono_pf_kat"]
        c1_gain_rel = c1_gain_hu / max(h1["C1_mono_pf_wfbp"], 1e-8)
        c1_sup = (c1_gain_hu <= 1.5) and (c1_gain_rel < 0.10)
        c1_ref = (c1_gain_rel >= 0.15) and (c1_gain_hu >= 2.0)

        wc_sup = all(
            h1[f"{c}_pf_reduction"] >= 0.15 and h1[f"{c}_soft_reduction"] >= 0.15 for c in ("C3", "C5", "C6")
        )
        wc_ref = any(
            h1[f"{c}_pf_reduction"] < 0.10 or h1[f"{c}_soft_reduction"] < 0.10 for c in ("C3", "C5", "C6")
        )

        sd_c1 = h1["C1_sd_ratio"]["mean"]
        sd_c1_lo = h1["C1_sd_ratio"]["t_ci95_lo"]
        sd_c4 = h1["C4_sd_ratio"]["mean"]
        sd_c5 = h1["C5_sd_ratio"]["mean"]
        sd_c6 = h1["C6_sd_ratio"]["mean"]
        mono_diff_lo = h1["C4_minus_C6_sd_ratio"]["t_ci95_lo"]

        noise_sup = (
            (sd_c1 >= 1.30)
            and (sd_c1_lo > 1.25)
            and (sd_c6 < sd_c5 < sd_c4)
            and (sd_c6 <= 1.25)
            and (mono_diff_lo > 0.0)
        )
        noise_ref = (sd_c1 < 1.20) or (sd_c6 >= sd_c5) or (sd_c5 >= sd_c4) or (sd_c6 > 1.35)

        if c1_ref or wc_ref or noise_ref:
            v1 = "not supported"
        elif c1_sup and wc_sup and noise_sup:
            v1 = "supported"
        else:
            v1 = "inconclusive"
        verdicts["H1"] = {
            "verdict": v1,
            "c1_sup": c1_sup,
            "c1_ref": c1_ref,
            "wc_sup": wc_sup,
            "wc_ref": wc_ref,
            "noise_sup": noise_sup,
            "noise_ref": noise_ref,
        }

    # --- H2 ---
    if "H2" in metrics and metrics["H2"] is not None:
        h2 = metrics["H2"]
        mask_sup = all(
            (h2[c]["wpc_pf_reduction"] < 0.10) and (h2[c]["wpc_kat_pf_bias"] <= -6.0) for c in ("C3", "C5")
        )
        mask_ref = all(h2[c]["wpc_pf_reduction"] >= 0.15 for c in ("C3", "C5"))

        bhc_sup = all(
            (h2[c]["bias_reduction_frac"] >= 0.60)
            and (abs(h2[c]["bhc_kat_pf_bias"]) <= 4.0)
            and (h2[c]["bhc_pf_reduction"] >= 0.15)
            and (h2[c]["bhc_soft_reduction"] >= 0.15)
            and (h2[c]["noisy_bhc_pf_reduction_mean"] >= 0.10)
            and (h2[c]["noisy_bhc_diff_ci"]["t_ci95_lo"] > 0.0)
            for c in ("C3", "C5")
        )
        bhc_ref = any(
            (h2[c]["bias_reduction_frac"] < 0.50)
            or (h2[c]["bhc_pf_reduction"] < 0.10)
            or (h2[c]["noisy_bhc_diff_ci"]["t_ci95_lo"] <= 0.0)
            for c in ("C3", "C5")
        )

        if mask_ref or bhc_ref:
            v2 = "not supported"
        elif mask_sup and bhc_sup:
            v2 = "supported"
        else:
            v2 = "inconclusive"
        verdicts["H2"] = {"verdict": v2, "mask_sup": mask_sup, "mask_ref": mask_ref, "bhc_sup": bhc_sup, "bhc_ref": bhc_ref}

    # --- H3 ---
    if "H3" in metrics and metrics["H3"] is not None:
        h3 = metrics["H3"]
        c4_pf_red = h3["C4_noiseless_pf_red"]
        c4_soft_red = h3["C4_noiseless_soft_red"]
        geom_sup = (max(c4_pf_red, c4_soft_red) >= 0.05) and (min(c4_pf_red, c4_soft_red) >= -0.01)
        geom_ref = (max(c4_pf_red, c4_soft_red) < 0.02) or (min(c4_pf_red, c4_soft_red) < -0.02)

        noisy_sup = all(
            (h3[c]["sd_ratio"]["mean"] <= 1.05)
            and (h3[c]["cnr_ratio"]["mean"] >= 0.95)
            and (h3[c]["pf_reduction_vs_kat_mean"] >= 0.10)
            and (h3[c]["kat_minus_split_pf_ci"]["t_ci95_lo"] > 0.0)
            for c in ("C1", "C2", "C4")
        )
        noisy_ref = any(
            (h3[c]["sd_ratio"]["mean"] > 1.10)
            or (h3[c]["cnr_ratio"]["mean"] < 0.90)
            or (h3[c]["pf_reduction_vs_kat_mean"] < 0.05)
            or (h3[c]["kat_minus_split_pf_ci"]["t_ci95_lo"] <= 0.0)
            for c in ("C1", "C2", "C4")
        )
        if geom_ref or noisy_ref:
            v3 = "not supported"
        elif geom_sup and noisy_sup:
            v3 = "supported"
        else:
            v3 = "inconclusive"
        verdicts["H3"] = {"verdict": v3, "geom_sup": geom_sup, "geom_ref": geom_ref, "noisy_sup": noisy_sup, "noisy_ref": noisy_ref}

    # --- H4 ---
    if "H4" in metrics and metrics["H4"] is not None:
        h4 = metrics["H4"]
        speed_sup = all(
            (h4[k]["median_s_per_slice"] <= 0.50) and (h4[k]["peak_vram_gib"] <= 16.0)
            for k in ("V64", "V192", "V320")
        )
        speed_ref = any(
            (h4[k]["median_s_per_slice"] > 1.00) or (h4[k]["peak_vram_gib"] > 24.0)
            for k in ("V64", "V192", "V320")
        )
        acc_ratio = h4["V192_kat_pf_rmse"] / max(h4["V192_cgls30_pf_rmse"], 1e-8)
        speedup = h4["V192_cgls30_wall_s"] / max(h4["V192"]["median_wall_s"], 1e-8)
        # Refutation takes precedence: > 25 HU overrides <= 1.05x CGLS-30
        acc_ref = (acc_ratio > 1.15) or (h4["V192_kat_pf_rmse"] > 25.0) or (speedup < 5.0)
        acc_sup = (acc_ratio <= 1.05) and (speedup >= 10.0) and (not acc_ref)

        if speed_ref or acc_ref:
            v4 = "not supported"
        elif speed_sup and acc_sup:
            v4 = "supported"
        else:
            v4 = "inconclusive"
        verdicts["H4"] = {
            "verdict": v4,
            "speed_sup": speed_sup,
            "speed_ref": speed_ref,
            "acc_sup": acc_sup,
            "acc_ref": acc_ref,
            "acc_ratio": float(acc_ratio),
            "speedup_vs_cgls30": float(speedup),
        }

    # Overall batch verdict
    v_list = [verdicts[k]["verdict"] for k in ("H1", "H2", "H3", "H4") if k in verdicts]
    if len(v_list) == 4 and all(v == "supported" for v in v_list):
        overall = "supported"
    elif verdicts.get("H1", {}).get("verdict") == "not supported" or verdicts.get("H4", {}).get("verdict") == "not supported":
        overall = "not supported"
    elif any(v == "supported" for v in v_list) and any(v == "not supported" for v in v_list):
        overall = "partly supported"
    elif any(v == "not supported" for v in v_list):
        overall = "not supported"
    else:
        overall = "inconclusive"
    verdicts["overall"] = overall
    return verdicts


__all__ = [
    "CELL_SPECS",
    "CellSpec",
    "CylinderComponent",
    "EllipsoidComponent",
    "NIST_AIR_MU_EN_OVER_RHO_CM2_G",
    "NIST_DENSITIES_G_CM3",
    "NIST_ENERGIES_KEV",
    "NIST_MU_OVER_RHO_CM2_G",
    "PhysicsModel",
    "SPECTRUM_ENERGIES_KEV",
    "add_poisson_noise_mono",
    "add_poisson_noise_poly_120kvp",
    "apply_inplane_gaussian",
    "build_head_phantom",
    "build_head_roi_masks",
    "build_mtf_cylinder_phantom",
    "build_physics_model",
    "build_scan_geometry",
    "build_ssp_disc_phantom",
    "calibrate_mtf50_gaussian_match",
    "compute_inverse_neq_ratio",
    "cylinder_chord_torch",
    "ellipsoid_chord_torch",
    "eval_phantom_ground_truth",
    "evaluate_decoupling_verdicts",
    "fuse_split_2d",
    "measure_cylinder_mtf50",
    "measure_ssp_fwhm_mm",
    "nist_mu_mm_inv",
    "noise_seed",
    "paired_t_and_bootstrap_ci",
    "project_analytic_sinograms",
    "project_diffct_bone_fraction",
    "reconstruct_diffct_cgls",
    "reconstruct_katsevich",
    "reconstruct_parker_fdk",
    "reconstruct_stierstorfer_wfbp",
    "reconstruct_two_pass_bhc",
    "resolve_voxel_spacing_zyx",
    "score_reconstruction_hu",
    "segment_water_displacement_bone_fraction",
    "verify_c6_geometric_coverage",
]
