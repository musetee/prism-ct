"""Prespecified lesion sites, H0/H1 phantoms, patch indexing and scan protocols.

Every site is fixed by analytic anatomy alone; no reconstruction is read here. Running the
module writes ``results/qc/site_verification.json``::

    python -m forward_recon.sites
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from . import _paths
from .convex_distance import ConvexSolid, ellipsoid_solid, forbild_solid

import research.forbild_head_3d as F3D  # noqa: E402
import research.head_cb_closeout as C  # noqa: E402
import research.head_cone_beam as H  # noqa: E402
from scripts.run_head_ct_benchmark import build_cell_spec  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Grids, lesions and sites
# ---------------------------------------------------------------------------

PATCH_N = 32
PATCH_NZ = 5
VOXEL_MM = 0.75
NPS_N = 64
NPS_Z_MM: tuple[float, ...] = (10.125, 13.125, 16.125, 19.125, 22.125, 25.125)

PHANTOMS: dict[str, dict[str, Any]] = {
    "closed_dome": {"vol_shape": (224, 320, 320), "pass1_xy": (160, 160), "bg_hu": 35.0},
    "forbild": {"vol_shape": (128, 352, 352), "pass1_xy": (176, 176), "bg_hu": 50.0},
}
CLOSED_DOME_HEMORRHAGE = "pf_hemorrhage"
TARGET_NAME = "study_target"


@dataclass(frozen=True)
class Site:
    site_id: str
    phantom: str
    region: str
    center_xyz_mm: tuple[float, float, float]
    mirror_of: str | None = None


@dataclass(frozen=True)
class Lesion:
    diameter_mm: float
    contrast_hu: float
    lesion_tag: str = ""

    def __post_init__(self) -> None:
        if not self.lesion_tag:
            object.__setattr__(self, "lesion_tag", f"d{_num(self.diameter_mm)}_c{_num(self.contrast_hu)}")

    @property
    def delta_water_frac(self) -> float:
        return float(self.contrast_hu) / 1000.0


def _num(value: float) -> str:
    return f"{float(value):g}".replace(".", "p")


CLOSED_DOME_SITES: tuple[Site, ...] = (
    Site("S0_interpetrous_anchor", "closed_dome", "inter_petrous", (0.0, -34.0, -10.0)),
    Site("S1_interpetrous_ant", "closed_dome", "inter_petrous", (0.0, -23.0, -12.0)),
    Site("S2_lat_cereb_left", "closed_dome", "lateral_cerebellar", (-26.0, -46.0, -12.0)),
    Site("S3_lat_cereb_right", "closed_dome", "lateral_cerebellar", (26.0, -46.0, -12.0), "S2_lat_cereb_left"),
    Site("S4_sup_pf_left", "closed_dome", "superior_pf", (-18.0, -36.0, 2.0)),
    Site("S5_sup_pf_right", "closed_dome", "superior_pf", (18.0, -36.0, 2.0), "S4_sup_pf_left"),
)
# Mirrored pair returned by ``select_forbild_pair`` (geometry only, see its docstring).
FORBILD_SITES: tuple[Site, ...] = (
    Site("F0_skullbase_left", "forbild", "forbild_skull_base", (-12.0, 18.0, 12.0)),
    Site("F1_skullbase_right", "forbild", "forbild_skull_base", (12.0, 18.0, 12.0), "F0_skullbase_left"),
)
SITES: dict[str, Site] = {s.site_id: s for s in CLOSED_DOME_SITES + FORBILD_SITES}
LARGE_LESION_SITES = ("S0_interpetrous_anchor", "S2_lat_cereb_left")  # 14 mm anchor / factorial
ANCHOR = (SITES["S0_interpetrous_anchor"], Lesion(14.0, 20.0, "d14_c20_anchor"))


def volume_axes(phantom: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Voxel centres ``(z, y, x)`` in mm (float64) of the full reconstruction grid."""
    return tuple(VOXEL_MM * (np.arange(n, dtype=np.float64) - 0.5 * (n - 1)) for n in PHANTOMS[phantom]["vol_shape"])


@dataclass(frozen=True)
class PatchIndex:
    """First indices of a ``(5, 32, 32)`` patch on the full grid, plus its axes."""

    iz0: int
    iy0: int
    ix0: int
    z_mm: np.ndarray
    y_mm: np.ndarray
    x_mm: np.ndarray

    def extract(self, volume: np.ndarray, z_offset_index: int = 0) -> np.ndarray:
        """Crop the last three axes; ``z_offset_index`` is the first grid slice held by ``volume``."""
        z0 = self.iz0 - z_offset_index
        if z0 < 0 or z0 + self.z_mm.size > volume.shape[-3]:
            raise IndexError(f"Patch slices [{self.iz0}, {self.iz0 + self.z_mm.size}) are outside the z-slab")
        return volume[..., z0:z0 + self.z_mm.size, self.iy0:self.iy0 + self.y_mm.size, self.ix0:self.ix0 + self.x_mm.size]

    def box_mm(self) -> tuple[np.ndarray, np.ndarray]:
        """Outer voxel edges ``(lo, hi)`` in (x, y, z) order."""
        h = 0.5 * VOXEL_MM
        return (np.array([self.x_mm[0], self.y_mm[0], self.z_mm[0]]) - h,
                np.array([self.x_mm[-1], self.y_mm[-1], self.z_mm[-1]]) + h)


def patch_index(center_xyz_mm: tuple[float, float, float], phantom: str) -> PatchIndex:
    """Patch start indices around a lesion centre."""
    z, y, x = volume_axes(phantom)
    cx, cy, cz = map(float, center_xyz_mm)
    ix0 = int(round((cx - x[0]) / VOXEL_MM - (PATCH_N - 1) / 2.0))
    iy0 = int(round((cy - y[0]) / VOXEL_MM - (PATCH_N - 1) / 2.0))
    izc = int(np.argmin(np.abs(z - cz)))
    iz0 = izc - PATCH_NZ // 2
    if min(ix0, iy0, iz0) < 0 or ix0 + PATCH_N > x.size or iy0 + PATCH_N > y.size or iz0 + PATCH_NZ > z.size:
        raise ValueError(f"Patch at {center_xyz_mm} leaves the {phantom} grid")
    return PatchIndex(iz0, iy0, ix0, z[iz0:iz0 + PATCH_NZ], y[iy0:iy0 + PATCH_N], x[ix0:ix0 + PATCH_N])


@dataclass(frozen=True)
class UniformBrainIndex:
    """The v1.2 uniform-brain NPS region: 6 separate slices, central 64 x 64 pixels."""

    iz: tuple[int, ...]
    iy0: int
    ix0: int

    def extract(self, volume: np.ndarray, z_offset_index: int = 0) -> np.ndarray:
        rows = [i - z_offset_index for i in self.iz]
        if min(rows) < 0 or max(rows) >= volume.shape[-3]:
            raise IndexError("Uniform-brain slices are outside the z-slab")
        return volume[..., rows, self.iy0:self.iy0 + NPS_N, self.ix0:self.ix0 + NPS_N]


def uniform_brain_index(phantom: str = "closed_dome") -> UniformBrainIndex:
    if phantom != "closed_dome":
        raise ValueError("The uniform-brain reference region is defined for the Closed-Dome phantom only")
    z, y, x = volume_axes(phantom)
    iz = tuple(int(np.argmin(np.abs(z - v))) for v in NPS_Z_MM)
    if not np.allclose(z[list(iz)], NPS_Z_MM, atol=1e-9):
        raise ValueError("NPS slices are not on the grid")
    return UniformBrainIndex(iz, y.size // 2 - NPS_N // 2, x.size // 2 - NPS_N // 2)


def required_slices(phantom: str, site_ids: list[str] | tuple[str, ...]) -> tuple[int, int]:
    """First and one-past-last grid slice read by the given sites and the NPS region."""
    rows: list[int] = []
    for s in site_ids:
        p = patch_index(SITES[s].center_xyz_mm, phantom)
        rows += [p.iz0, p.iz0 + PATCH_NZ - 1]
    if phantom == "closed_dome":
        rows += list(uniform_brain_index(phantom).iz)
    return min(rows), max(rows) + 1


# ---------------------------------------------------------------------------
# 2. H0 / H1 phantoms
# ---------------------------------------------------------------------------


def target_component(center_xyz_mm: tuple[float, float, float], lesion: Lesion) -> H.EllipsoidComponent:
    """Spherical water-equivalent target (no bone fraction)."""
    r = 0.5 * float(lesion.diameter_mm)
    return H.EllipsoidComponent(
        TARGET_NAME, tuple(map(float, center_xyz_mm)), (r, r, r), np.eye(3, dtype=np.float64), lesion.delta_water_frac, 0.0,
    )


def closed_dome_h0() -> list[H.EllipsoidComponent]:
    """v1.2 Closed-Dome phantom without the posterior-fossa hemorrhage; the dome bleed stays."""
    full = C.build_spherical_head_phantom()
    kept = [c for c in full if c.name != CLOSED_DOME_HEMORRHAGE]
    if len(kept) != len(full) - 1:
        raise RuntimeError(f"Expected exactly one {CLOSED_DOME_HEMORRHAGE!r} component")
    return kept


def closed_dome_h1(center_xyz_mm: tuple[float, float, float], lesion: Lesion) -> list[H.EllipsoidComponent]:
    return closed_dome_h0() + [target_component(center_xyz_mm, lesion)]


def closed_dome_hemorrhage() -> H.EllipsoidComponent:
    return next(c for c in C.build_spherical_head_phantom() if c.name == CLOSED_DOME_HEMORRHAGE)


@lru_cache(maxsize=1)
def forbild_h0() -> F3D.ForbildHeadModel:
    """The unmodified FORBILD head; it has no lesion at the two study sites."""
    return F3D.load_forbild_head_model()


def forbild_h1(center_xyz_mm: tuple[float, float, float], lesion: Lesion) -> F3D.ForbildHeadModel:
    """Copy of the FORBILD model with one soft-tissue sphere of highest priority.

    The sphere has density ``1.050 + contrast/1000``; it must lie in homogeneous parenchyma,
    where replacing the brain density equals adding the contrast. The official model is not
    modified, so both v1.2 entry points work on the copy unchanged.
    """
    base = forbild_h0()
    r = 0.5 * float(lesion.diameter_mm)
    target = F3D.ForbildPrimitive(
        index=len(base.all_primitives), name=TARGET_NAME, kind="Sphere",
        center_mm=tuple(map(float, center_xyz_mm)), axes_mm=(r, r, r), rot=np.eye(3, dtype=np.float64),
        rho=F3D.FORBILD_BRAIN_RHO + lesion.delta_water_frac, is_bone=False,
    )
    return dataclasses.replace(
        base, all_primitives=[*base.all_primitives, target], macro_primitives=[*base.macro_primitives, target],
    )


def eval_forbild_h1_ground_truth(center, lesion: Lesion, physics: H.PhysicsModel, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    """``eval_forbild_ground_truth`` of the H1 model."""
    return F3D.eval_forbild_ground_truth(forbild_h1(center, lesion), physics, **kwargs)


def project_forbild_h1_sinograms(center, lesion: Lesion, geometry: SimpleNamespace, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    """``project_forbild_sinograms`` of the H1 model (exact float64 ray-interval CSG)."""
    return F3D.project_forbild_sinograms(forbild_h1(center, lesion), geometry, **kwargs)


def sphere_path_mm(
    center_xyz_mm, diameter_mm: float, geometry: SimpleNamespace, *, sub_rays: int = 2,
    device: torch.device | str = "cpu", view_chunk: int = 32,
) -> np.ndarray:
    """Exact ray-sphere chord averaged over the v1.2 sub-rays, ``(views, rows, cols)`` in mm.

    Chords are computed in float64 on the same rays as both v1.2 projectors, so
    ``contrast/1000 * path`` is the H1 - H0 water path for either phantom.
    """
    unit = dataclasses.replace(target_component(center_xyz_mm, Lesion(diameter_mm, 1000.0)), delta_water_frac=1.0)
    return H.project_analytic_sinograms([unit], geometry, sub_rays=sub_rays, device=device, view_chunk=view_chunk)[0]


# ---------------------------------------------------------------------------
# 3. Analytic ground truth on arbitrary sub-grids
# ---------------------------------------------------------------------------


def forbild_density(pts_mm: np.ndarray, model: F3D.ForbildHeadModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(rho, is_bone, owner)`` at points ``(..., 3)`` with the v1.2 painting order.

    ``owner`` is the index of the winning macro primitive, -1 for air outside the head and
    -2/-3 for the right/left inner-ear micro structures.
    """
    shape = pts_mm.shape[:-1]
    rho = np.zeros(shape)
    bone = np.zeros(shape, dtype=bool)
    owner = np.full(shape, -1, dtype=np.int64)
    for prim in model.macro_primitives:
        inside = F3D._point_inside_primitive_np(pts_mm, prim)
        rho[inside], bone[inside], owner[inside] = prim.rho, prim.is_bone, prim.index
    flat = pts_mm.reshape(-1, 3)
    for arr, code in ((model.right_ear_spheres, -2), (model.left_ear_ellipsoids, -3)):
        radii = arr[:, 3:4].repeat(3, axis=1) if arr.shape[1] == 4 else arr[:, 3:6]
        lo, hi = (arr[:, :3] - radii).min(axis=0), (arr[:, :3] + radii).max(axis=0)
        near = np.flatnonzero(np.all((flat >= lo) & (flat <= hi), axis=1))
        for start in range(0, near.size, 4096):
            sel = near[start:start + 4096]
            d = (flat[sel][:, None, :] - arr[None, :, :3]) / radii[None]
            hit = sel[np.any(np.sum(d * d, axis=-1) <= 1.0, axis=1)]
            rho.reshape(-1)[hit] = 0.0 if code == -2 else F3D.FORBILD_BONE_RHO
            bone.reshape(-1)[hit] = code == -3
            owner.reshape(-1)[hit] = code
    return rho, bone, owner


def ground_truth_hu(
    phantom: str, z_mm: np.ndarray, y_mm: np.ndarray, x_mm: np.ndarray, physics: H.PhysicsModel,
    *, center=None, lesion: Lesion | None = None, sub: int = 4,
) -> np.ndarray:
    """``sub^3``-supersampled 70 keV ground truth (NIST cortical bone) of reconstruction voxels.

    The coordinates may be any selection of voxel centres, contiguous or not and in any order. The
    averaging volume is always one voxel of the reconstruction grid, ``VOXEL_MM`` along each axis.
    """
    if phantom == "closed_dome":
        comps = closed_dome_h0() if lesion is None else closed_dome_h1(center, lesion)
        return H.eval_phantom_ground_truth(comps, z_mm, y_mm, x_mm, physics, voxel_spacing_zyx=(VOXEL_MM,) * 3, sub=sub)[1]
    model = forbild_h0() if lesion is None else forbild_h1(center, lesion)
    bone_rho = float(physics.mu_bone_70 / physics.mu_water_70)
    offs = ((np.arange(sub) + 0.5) / sub - 0.5) * VOXEL_MM
    acc = np.zeros((len(z_mm), len(y_mm), len(x_mm)))
    for oz in offs:
        for oy in offs:
            for ox in offs:
                zz, yy, xx = np.meshgrid(z_mm + oz, y_mm + oy, x_mm + ox, indexing="ij")
                rho, bone, _ = forbild_density(np.stack([xx, yy, zz], axis=-1), model)
                acc += np.where(bone, bone_rho, rho)
    return ((acc / sub ** 3 - 1.0) * 1000.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Clearance, precedence and confinement checks
# ---------------------------------------------------------------------------


def anatomy_solids(phantom: str) -> tuple[ConvexSolid, list[ConvexSolid]]:
    """``(brain cavity, every other structure inside it)`` of the H0 phantom."""
    if phantom == "closed_dome":
        kind = {"petrous_left": "bone", "petrous_right": "bone", "clivus": "bone", "sphenoid_sinus": "air",
                "frontal_sinus": "air", "dome_subdural_bleed": "soft_insert"}
        solids = {c.name: ellipsoid_solid(c.name, kind.get(c.name, "brain"), c.center_mm, c.radii_mm, c.rot_world_to_local)
                  for c in closed_dome_h0() if c.name != "skull_outer"}
        cavity = solids.pop("brain_cavity")
        if set(solids) != set(kind):
            raise RuntimeError(f"Unexpected Closed-Dome inserts: {sorted(solids)}")
        return cavity, list(solids.values())
    model = forbild_h0()
    labels = {2: "ventricle_12", 3: "frontal_sinus_7", 4: "eye_1", 5: "eye_2", 6: "sphere_3", 7: "sphere_4",
              8: "bone_14", 9: "bone_15", 10: "bone_8", 11: "bone_9", 12: "bone_10", 13: "bone_11",
              14: "subdural_13", 15: "protuberance_16", 16: "protuberance_17", 17: "temporal_bone_right"}
    macro = model.macro_primitives

    def material(p: F3D.ForbildPrimitive) -> str:
        return "bone" if p.is_bone else ("air" if p.rho == 0.0 else "soft_insert")

    others = [forbild_solid(p, material(p), labels[p.index]) for p in macro[2:]]
    # The right inner-ear air spheres lie inside the temporal bone (asserted by the v1.2 parser).
    others += [ellipsoid_solid(f"left_ear_{i}", "bone", e[:3], e[3:6], np.eye(3)) for i, e in enumerate(model.left_ear_ellipsoids)]
    return forbild_solid(macro[1], "brain", "brain_cavity"), others


def clearance_report(phantom: str, center_xyz_mm, lo: np.ndarray, hi: np.ndarray) -> dict[str, Any]:
    """Exact distances from the site centre and from its patch box to every non-brain structure."""
    p = np.asarray(center_xyz_mm, dtype=np.float64)
    cavity, others = anatomy_solids(phantom)
    point = {"skull_inner_table": cavity.depth(p)}
    box = {"skull_inner_table": cavity.box_depth(lo, hi)}
    kind = {"skull_inner_table": "bone"}
    for s in others:
        point[s.name], box[s.name], kind[s.name] = s.distance(p), s.box_gap(lo, hi), s.material
    if phantom == "forbild":  # keep one entry for the 144 left inner-ear ellipsoids
        ear = [n for n in point if n.startswith("left_ear_")]
        for d in (point, box):
            d["left_inner_ear"] = min(d.pop(n) for n in ear)
        kind["left_inner_ear"] = "bone"
        kind = {k: v for k, v in kind.items() if k in point}
    near = min(point, key=point.get)
    near_bone = min((n for n in point if kind[n] == "bone"), key=point.get)
    near_box = min(box, key=box.get)
    return {
        "center_to_structure_mm": {k: round(v, 4) for k, v in sorted(point.items(), key=lambda kv: kv[1])},
        "structure_material": kind,
        "nearest_structure": near, "nearest_structure_mm": round(point[near], 4),
        "nearest_bone": near_bone, "nearest_bone_mm": round(point[near_bone], 4),
        "patch_box_to_structure_mm": {k: round(v, 4) for k, v in sorted(box.items(), key=lambda kv: kv[1])},
        "patch_box_nearest": near_box, "patch_box_clearance_mm": round(box[near_box], 4),
    }


def lesion_owner_is_pure_brain(phantom: str, center, lesion: Lesion, n: int = 25) -> bool:
    """Precedence check: before insertion every sampled point of the sphere is plain parenchyma;
    after insertion the target is the active material at every one of them."""
    r = 0.5 * lesion.diameter_mm
    t = np.linspace(-r, r, n)
    gx, gy, gz = np.meshgrid(t, t, t, indexing="ij")
    pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    pts = pts[np.sum(pts * pts, axis=1) <= r * r * (1 - 1e-9)] + np.asarray(center, dtype=np.float64)
    if phantom == "closed_dome":
        inside = {}
        for c in closed_dome_h1(center, lesion):
            q = (pts - np.asarray(c.center_mm)) @ np.asarray(c.rot_world_to_local).T / np.asarray(c.radii_mm)
            inside[c.name] = np.sum(q * q, axis=1) <= 1.0
        need = {"skull_outer", "brain_cavity", TARGET_NAME}
        return all(bool(m.all()) if name in need else not m.any() for name, m in inside.items())
    target = forbild_h1(center, lesion).macro_primitives[-1]
    _, _, before = forbild_density(pts, forbild_h0())
    _, bone, after = forbild_density(pts, forbild_h1(center, lesion))
    return bool(np.all(before == 1) and np.all(after == target.index) and not bone.any())


def confinement_report(phantom: str, center, lesion: Lesion, physics: H.PhysicsModel, sub: int = 4) -> dict[str, Any]:
    """Compare sub-sampled H1 - H0 ground truth with the target sphere on a surrounding block."""
    z, y, x = volume_axes(phantom)
    c = np.asarray(center, dtype=np.float64)
    r = 0.5 * lesion.diameter_mm
    half = max(r + 4.0, 0.5 * PATCH_N * VOXEL_MM + 1.0)
    sel = [np.flatnonzero(np.abs(a - v) <= h) for a, v, h in ((z, c[2], r + 4.0), (y, c[1], half), (x, c[0], half))]
    zz, yy, xx = z[sel[0]], y[sel[1]], x[sel[2]]
    h0 = ground_truth_hu(phantom, zz, yy, xx, physics, sub=sub)
    diff = ground_truth_hu(phantom, zz, yy, xx, physics, center=center, lesion=lesion, sub=sub) - h0
    grid = np.stack(np.meshgrid(zz - c[2], yy - c[1], xx - c[0], indexing="ij"))
    h = 0.5 * VOXEL_MM
    nearest = np.sqrt(np.sum(np.maximum(np.abs(grid) - h, 0.0) ** 2, axis=0))
    farthest = np.sqrt(np.sum((np.abs(grid) + h) ** 2, axis=0))
    outside, core = nearest >= r, farthest <= r
    volume = float(diff.astype(np.float64).sum()) * VOXEL_MM ** 3 / lesion.contrast_hu
    return {
        "block_shape_zyx": list(diff.shape),
        "n_voxels_outside_sphere": int(outside.sum()),
        "max_abs_diff_outside_hu": float(np.abs(diff[outside]).max()),
        "core_min_diff_hu": float(diff[core].min()), "core_max_diff_hu": float(diff[core].max()),
        "sampled_volume_over_sphere_volume": round(volume / (4.0 / 3.0 * math.pi * r ** 3), 5),
    }


def verify_site(site: Site, lesions: list[Lesion], physics: H.PhysicsModel) -> dict[str, Any]:
    """All geometric acceptance checks of one site; ``passed`` is their conjunction."""
    idx = patch_index(site.center_xyz_mm, site.phantom)
    lo, hi = idx.box_mm()
    bg = PHANTOMS[site.phantom]["bg_hu"]
    clear = clearance_report(site.phantom, site.center_xyz_mm, lo, hi)
    gt = ground_truth_hu(site.phantom, idx.z_mm, idx.y_mm, idx.x_mm, physics)
    homogeneous = bool(np.max(np.abs(gt - bg)) < 1e-3 and float(gt.max() - gt.min()) == 0.0)
    rows, ok = {}, homogeneous and clear["patch_box_clearance_mm"] > 0.0
    for les in lesions:
        conf = confinement_report(site.phantom, site.center_xyz_mm, les, physics)
        r = 0.5 * les.diameter_mm
        c = np.asarray(site.center_xyz_mm)
        row = {
            "diameter_mm": les.diameter_mm, "contrast_hu": les.contrast_hu,
            "sphere_surface_clearance_mm": round(clear["nearest_structure_mm"] - r, 4),
            "sphere_inside_patch_xy": bool(np.all(c[:2] - r >= lo[:2]) and np.all(c[:2] + r <= hi[:2])),
            "material_precedence_ok": lesion_owner_is_pure_brain(site.phantom, site.center_xyz_mm, les),
            "confinement": conf,
        }
        row["passed"] = bool(
            row["sphere_surface_clearance_mm"] > 0.0 and row["sphere_inside_patch_xy"] and row["material_precedence_ok"]
            and conf["max_abs_diff_outside_hu"] == 0.0
            and max(abs(conf["core_min_diff_hu"] - les.contrast_hu), abs(conf["core_max_diff_hu"] - les.contrast_hu)) < 1e-2
        )
        ok = ok and row["passed"]
        rows[les.lesion_tag] = row
    return {
        "site_id": site.site_id, "phantom": site.phantom, "region": site.region,
        "center_xyz_mm": list(site.center_xyz_mm), "mirror_of": site.mirror_of,
        "patch_start_index_zyx": [idx.iz0, idx.iy0, idx.ix0], "patch_shape_zyx": [PATCH_NZ, PATCH_N, PATCH_N],
        "patch_box_lo_xyz_mm": lo.tolist(), "patch_box_hi_xyz_mm": hi.tolist(),
        "patch_center_offset_xyz_mm": [float(idx.x_mm.mean() - site.center_xyz_mm[0]),
                                       float(idx.y_mm.mean() - site.center_xyz_mm[1]),
                                       float(idx.z_mm[PATCH_NZ // 2] - site.center_xyz_mm[2])],
        "nominal_bg_hu": bg, "h0_patch_min_hu": float(gt.min()), "h0_patch_max_hu": float(gt.max()),
        "h0_patch_homogeneous": homogeneous, "clearance": clear, "lesions": rows, "passed": bool(ok),
    }


def default_lesions(site: Site) -> list[Lesion]:
    out = [Lesion(6.0, 10.0)]
    if site.site_id in LARGE_LESION_SITES:
        out.append(Lesion(14.0, 20.0))
    return out


def select_forbild_pair(refine: int = 40) -> dict[str, Any]:
    """Reproduce the FORBILD site choice from geometry alone.

    Candidates are mirrored centres ``(+-x, y, z)`` on a 1 mm lattice with ``y >= 15 mm`` and
    ``|z| <= 12 mm`` whose two patch boxes do not overlap (``x >= 12 mm``) and contain only
    plain parenchyma. The pair with the largest patch-box clearance wins; a voxel distance map
    ranks the candidates and the exact distances re-rank the first ``refine``.
    """
    from scipy.ndimage import distance_transform_edt, minimum_filter

    z, y, x = volume_axes("forbild")
    keep = np.flatnonzero(np.abs(z) <= 25.0)
    zz, yy, xx = np.meshgrid(z[keep], y, x, indexing="ij")
    _, _, owner = forbild_density(np.stack([xx, yy, zz], axis=-1), forbild_h0())
    dist = distance_transform_edt(owner == 1).astype(np.float32) * VOXEL_MM
    box_min = minimum_filter(dist, size=(PATCH_NZ, PATCH_N, PATCH_N))  # window [i-16, i+15] in-plane
    ranked = []
    for cz in range(-12, 13):
        for cy in range(15, 100):
            for cx in range(12, 80):
                pair = [patch_index((s * cx, cy, cz), "forbild") for s in (-1, 1)]
                g = min(float(box_min[p.iz0 + 2 - keep[0], p.iy0 + 16, p.ix0 + 16]) for p in pair)
                if g > 0.0:
                    ranked.append((g, cx, cy, cz))
    ranked.sort(reverse=True)
    cavity, others = anatomy_solids("forbild")
    exact = []
    for _, cx, cy, cz in ranked[:refine]:
        gaps = []
        for s in (-1, 1):
            lo, hi = patch_index((s * cx, cy, cz), "forbild").box_mm()
            gaps += [cavity.box_depth(lo, hi), *(o.box_gap(lo, hi) for o in others if not o.name.startswith("left_ear_"))]
        exact.append((round(min(gaps), 4), cx, cy, cz))
    exact.sort(reverse=True)
    return {"rule": " ".join((select_forbild_pair.__doc__ or "").split()), "n_valid_pairs": len(ranked),
            "selected_abs_x_y_z_mm": list(exact[0][1:]), "selected_patch_box_clearance_mm": exact[0][0],
            "runners_up": [list(e) for e in exact[1:6]]}


# ---------------------------------------------------------------------------
# 5. Protocols and phase-shifted geometries
# ---------------------------------------------------------------------------

PHI0_DEGS: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
PROTOCOL_NAMES: dict[str, str] = {
    "C5": "C5_320row_p1.00_120kVp_2passBHC",
    "R64": "R64_64row_p1.00_120kVp_2passBHC",
    "C5S5": "C5S5_320row_p1.00_SODx5_120kVp_2passBHC",
}


def protocol_key(protocol: str) -> str:
    """``C5``, ``R64`` or ``C5S5`` from a full protocol name (the part before the first ``_``)."""
    key = protocol.split("_", 1)[0]
    if key not in PROTOCOL_NAMES:
        raise ValueError(f"Unknown protocol {protocol!r}; expected a name starting with {sorted(PROTOCOL_NAMES)}")
    return key


def protocol_spec(phantom: str, protocol: str) -> H.CellSpec:
    """Scan specification.

    ``C5``   320 rows, p = 1.00, 192 mm/turn, half-cone 9.17 deg (locked v1.2 cell).
    ``R64``  64 rows, p = 1.00, 38.4 mm/turn, half-cone 1.85 deg, clinical fan; the v1.2
             ``control_64row_p100_k1`` with its 7 turns. Cone angle AND rows per turn change.
    ``C5S5`` C5 with SOD and SDD times 5: half-cone 1.85 deg, same 320 rows and 192 mm/turn feed.
             Only the ray obliquity changes (the fan angle shrinks with it, 13.56 to 2.71 deg).

    C5 vs C5S5 therefore isolates cone obliquity; C5S5 vs R64 isolates row sampling, feed and fan.
    """
    key = protocol_key(protocol)
    c5 = build_cell_spec("C5", phantom)
    if key == "C5":
        return c5
    if phantom != "closed_dome":
        raise ValueError(f"Protocol {key} is defined for the Closed-Dome phantom only")
    if key == "C5S5":
        return dataclasses.replace(c5, cell_id="C5S5", sod_mm=5.0 * c5.sod_mm, sdd_mm=5.0 * c5.sdd_mm)
    feed = 64 * c5.dv_iso_mm
    n_turns = 7.0
    # Same Pass-1 half-height rule as v1.2 build_cell_spec, capped by the 84 mm volume half-height.
    z_half = min(84.0, max(48.0, 0.5 * n_turns * feed - 0.85 * feed))
    return dataclasses.replace(c5, cell_id="R64", detector_rows=64, n_turns=n_turns, pass1_z_half_mm=z_half)


def helix_coverage(phantom: str, protocol: str) -> dict[str, float | bool]:
    """Check that every voxel slice has its complete PI-line segment inside the scan."""
    spec = protocol_spec(phantom, protocol)
    z_max = float(volume_axes(phantom)[0][-1]) + 0.5 * VOXEL_MM
    r = {"closed_dome": 90.0, "forbild": 120.0}[phantom]
    half_fan_at_r = math.asin(r / spec.sod_mm)
    need = z_max + spec.pitch_mm_per_turn * (0.5 + half_fan_at_r / math.pi)
    travel = 0.5 * spec.n_turns * spec.pitch_mm_per_turn
    return {"volume_half_z_mm": z_max, "table_travel_half_mm": travel, "required_half_travel_mm": round(need, 3),
            "covered": bool(travel >= need)}


def make_phase_shifted_geometries(geometry: SimpleNamespace, phi0_deg: float) -> tuple[SimpleNamespace, SimpleNamespace, float]:
    """``(physical, recon, z_offset_mm)`` for one starting gantry angle.

    *physical*: source angle ``phi0 + s`` at height ``h s / 2pi``, object centred at z = 0. Use
    it for every forward projection. *recon*: the Katsevich code assumes ``z = h * angle / 2pi``,
    so source and voxels are both moved by ``z_offset = h * phi0 / 360`` with phi0 wrapped to
    (-180, 180] deg. Both describe the same scan; detector data are shared without change.

    The shifts are added in float64 and stored in the float32 arrays ``source_pos`` and
    ``gantry_movements``; ``lambda_0`` and ``gantry_begin_z`` stay 0. This is the arithmetic of
    the v1.2 phase sweep. Keeping the angle in ``lambda_0`` instead rounds the view
    angles differently (up to 4.8e-7 rad) and the v1.2 path cache no longer matches.
    """
    wrapped = float(phi0_deg) % 360.0
    wrapped = wrapped - 360.0 if wrapped > 180.0 else wrapped
    phi0_rad = math.radians(wrapped)
    z_offset = float(geometry.pitch_per_turn_orig) / (2.0 * math.pi) * phi0_rad
    physical = SimpleNamespace(**vars(geometry))
    physical.source_pos = (np.asarray(geometry.source_pos, dtype=np.float64) + phi0_rad).astype(np.float32)
    physical.lambda_0 = np.float32(0.0)
    physical.gantry_begin_z = np.float32(0.0)
    recon = SimpleNamespace(**vars(physical))
    recon.gantry_movements = (np.asarray(geometry.gantry_movements, dtype=np.float64) + z_offset).astype(np.float32)
    recon.z_coord = (np.asarray(geometry.z_coord, dtype=np.float64) + z_offset).astype(np.float32)
    return physical, recon, z_offset


# ---------------------------------------------------------------------------
# 6. Verification file
# ---------------------------------------------------------------------------


def verify_all(physics: H.PhysicsModel | None = None, *, search_forbild: bool = True) -> dict[str, Any]:
    physics = physics or H.build_physics_model()
    sites = [verify_site(s, default_lesions(s), physics) for s in SITES.values()]
    pairs = []
    for s in SITES.values():
        if s.mirror_of is None:
            continue
        a, b = (patch_index(SITES[k].center_xyz_mm, s.phantom) for k in (s.mirror_of, s.site_id))
        pairs.append({
            "left": s.mirror_of, "right": s.site_id,
            "ix_start_mirror_exact": bool(b.ix0 == volume_axes(s.phantom)[2].size - PATCH_N - a.ix0),
            "x_axes_mirror_exact": bool(np.array_equal(b.x_mm, -a.x_mm[::-1])),
            "same_y_and_z_rows": bool(a.iy0 == b.iy0 and a.iz0 == b.iz0),
        })
    z, y, x = volume_axes("closed_dome")
    ub = uniform_brain_index()
    gt = ground_truth_hu("closed_dome", z[list(ub.iz)], y[ub.iy0:ub.iy0 + NPS_N], x[ub.ix0:ub.ix0 + NPS_N], physics)
    protocols = {}
    for phantom, key in (("closed_dome", "C5"), ("closed_dome", "R64"), ("closed_dome", "C5S5"), ("forbild", "C5")):
        sp = protocol_spec(phantom, key)
        protocols[f"{phantom}:{PROTOCOL_NAMES[key]}"] = {
            "detector_rows": sp.detector_rows, "pitch_factor": sp.pitch_factor, "table_feed_mm_per_turn": sp.pitch_mm_per_turn,
            "n_turns": sp.n_turns, "total_views": int(round(sp.n_turns * sp.views_per_turn)), "sod_mm": sp.sod_mm,
            "sdd_mm": sp.sdd_mm, "half_cone_deg": round(sp.half_cone_deg, 4), "pass1_z_half_mm": round(sp.pass1_z_half_mm, 4),
            "half_fan_arc_deg": round(math.degrees(0.5 * sp.detector_cols * sp.du_det_mm / sp.sdd_mm), 4),
            "helix_coverage": helix_coverage(phantom, key),
        }
    notes = [
        "Sites were fixed from analytic anatomy only; no reconstruction or error map was read.",
        "FORBILD: +y is anterior in HeadPhantom.pha (frontal sinus y=+84 mm, eyes y=+43 mm, occipital protuberance "
        "y=-111.5 mm). The y >= 15 mm region that v1.2 calls Brain_PF_Base is skull base near the orbits, not the "
        "anatomical posterior fossa; describe these two sites as skull-base parenchyma.",
        "Closed-Dome: the two petrous ellipsoids carry opposite pitch angles, so the bone is not an exact left-right "
        "mirror image although the paired patches are; S4/S5 clearances differ by about 0.5 mm.",
    ]
    out: dict[str, Any] = {
        "schema": "pf_mechanism_v1/site_verification/1", "gt_supersampling": 4, "sites": sites, "mirror_pairs": pairs,
        "uniform_brain": {"z_mm": list(NPS_Z_MM), "iz": list(ub.iz), "iy0": ub.iy0, "ix0": ub.ix0, "shape": [6, NPS_N, NPS_N],
                          "gt_min_hu": float(gt.min()), "gt_max_hu": float(gt.max()),
                          "homogeneous": bool(np.max(np.abs(gt - 35.0)) < 1e-3)},
        "protocols": protocols, "notes": notes,
    }
    if search_forbild:
        sel = select_forbild_pair()
        sel["matches_prespecified_sites"] = tuple(sel["selected_abs_x_y_z_mm"]) == FORBILD_SITES[1].center_xyz_mm
        out["forbild_site_selection"] = sel
    out["all_passed"] = bool(
        all(s["passed"] for s in sites) and out["uniform_brain"]["homogeneous"]
        and all(p["ix_start_mirror_exact"] and p["x_axes_mirror_exact"] and p["same_y_and_z_rows"] for p in pairs)
        and all(p["helix_coverage"]["covered"] for p in protocols.values())
        and out.get("forbild_site_selection", {}).get("matches_prespecified_sites", True)
    )
    return out


def write_json_atomic(path: Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify all lesion sites and write site_verification.json")
    ap.add_argument("--out", type=Path, default=_paths.QC_DIR / "site_verification.json")
    args = ap.parse_args()
    report = verify_all()
    write_json_atomic(args.out, report)
    for s in report["sites"]:
        c = s["clearance"]
        print(f"{s['site_id']:24s} centre->{c['nearest_structure']} {c['nearest_structure_mm']:.2f} mm | "
              f"patch box->{c['patch_box_nearest']} {c['patch_box_clearance_mm']:.2f} mm | passed={s['passed']}")
    print(f"all_passed={report['all_passed']} -> {args.out}")
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
