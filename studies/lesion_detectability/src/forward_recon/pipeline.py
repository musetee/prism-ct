"""Forward projection, noise, two-pass bone BHC and the four reconstructions, cached as ROIs.

Setup checks (GPU)::

    python -m forward_recon.pipeline verify-h0-cache --cache-root R --phi 0
    python -m forward_recon.pipeline verify-slab     --cache-root R --phi 0 [--protocol C5]
    python -m forward_recon.pipeline validate-v12    --cache-root R --phi 2

``queue_runner`` enumerates the work units and calls :func:`run_units`.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import importlib.metadata
import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import torch

from . import _paths
from . import sites as S
from .physics_gpu import (
    add_poisson_noise_poly_120kvp_gpu, apply_bone_bhc_gpu, bone_fraction_gpu, forward_polychromatic_gpu,
)
from .seeds import noise_family_id, noise_seed
from .study_plan import METHODS4, Condition

import research.forbild_head_3d as F3D  # noqa: E402
import research.head_cb_closeout as C  # noqa: E402
import research.head_cone_beam as H  # noqa: E402
from solvers.fs_hybrid import fuse_frequency_split_2d  # noqa: E402

logger = logging.getLogger("pf_forward_recon")

# TF32 keeps about 10 mantissa bits. The Katsevich derivative (F.conv3d) subtracts nearly equal
# numbers, so on an A100 Exact 1-PI changed by up to 4.2 HU with the z-chunk grouping (exactly
# 0 HU with TF32 off). Process-wide, set on import.
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

SIGMA_Z_SSP_MM = 0.28382825874298074
SIGMA_XY_APOD_PX = 0.50
PASS1_VOXEL_MM = 1.5
SLAB_PAD = 6
SLAB_ALIGN = 16  # z-chunk of both backprojectors; aligned slabs reproduce the full-volume chunks
SLAB_TOL_HU = 1e-4
H0_CACHE_TOL = 1e-5  # 70 keV line integral; see verify_h0_subtraction
# Optional path cache of the earlier geometry benchmark ("v1.2"); an absent folder means direct projection.
DEFAULT_V12_ROOT = os.environ.get("PRISM_V12_CACHE", "v12_cache")


# ---------------------------------------------------------------------------
# 1. Scan geometry and reconstruction of the four methods
# ---------------------------------------------------------------------------


@dataclass
class Scan:
    """Geometries of one phase: ``physical`` for projection, ``recon`` for image grids."""

    physical: SimpleNamespace
    recon: SimpleNamespace        # output grid, possibly a z-slab
    p1_physical: SimpleNamespace  # coarse full-skull Pass-1 grid
    p1_recon: SimpleNamespace
    parser: SimpleNamespace
    z0: int                       # first full-grid slice of ``recon``
    n_full: int
    pass1_voxel_mm: float = PASS1_VOXEL_MM
    projector: Any = None

    @property
    def n_z(self) -> int:
        return int(len(self.recon.z_coord))


def slab_bounds(first: int, stop: int, n_full: int, pad: int = SLAB_PAD, align: int = SLAB_ALIGN) -> tuple[int, int]:
    """Contiguous slab with at least ``pad`` slices beyond ``[first, stop)``, aligned to z-chunks."""
    a, b = first - pad, stop + pad
    if a < 0 or b > n_full:
        raise ValueError(f"Slices [{first}, {stop}) leave no {pad}-slice padding on a {n_full}-slice grid")
    return a // align * align, min(-(-b // align) * align, n_full)


def build_scan(
    spec: H.CellSpec, phi0_deg: float, vol_shape: tuple[int, int, int], pass1_xy: tuple[int, int], *,
    slab: tuple[int, int] | None = None, voxel_mm: float = S.VOXEL_MM, pass1_voxel_mm: float = PASS1_VOXEL_MM,
) -> Scan:
    geom, parser = H.build_scan_geometry(spec, volume_shape=vol_shape, voxel_spacing_zyx=(voxel_mm,) * 3)
    n_p1 = int(round(2.0 * spec.pass1_z_half_mm / pass1_voxel_mm)) + 1
    n_p1 += n_p1 % 2 == 0
    geom_p1, _ = H.build_scan_geometry(spec, volume_shape=(n_p1, *pass1_xy), voxel_spacing_zyx=(pass1_voxel_mm,) * 3)
    physical, recon, _ = S.make_phase_shifted_geometries(geom, phi0_deg)
    p1_physical, p1_recon, _ = S.make_phase_shifted_geometries(geom_p1, phi0_deg)
    a, b = slab or (0, vol_shape[0])
    recon.z_coord = recon.z_coord[a:b].copy()
    return Scan(physical, recon, p1_physical, p1_recon, parser, a, vol_shape[0], pass1_voxel_mm)


def _wfbp(sino: torch.Tensor, geom: SimpleNamespace) -> np.ndarray:
    return H.reconstruct_stierstorfer_wfbp(sino, geom, device=sino.device)[0]


def _katsevich(sino: torch.Tensor, geom: SimpleNamespace) -> np.ndarray:
    return C.reconstruct_katsevich_variant(sino, geom, variant="bicubic_centered", device=sino.device)


def bone_corrected_sinogram(
    g_wpc: torch.Tensor, scan: Scan, physics: H.PhysicsModel, recon_fn: Callable[..., np.ndarray],
) -> torch.Tensor:
    """First pass of the v1.2 two-pass bone BHC: coarse full-skull image, bone path, correction."""
    from KatNet.baseline.recon_sirt import build_projector

    dev = g_wpc.device
    bone = bone_fraction_gpu(torch.as_tensor(recon_fn(g_wpc, scan.p1_recon), device=dev), physics)
    if scan.projector is None:
        scan.projector = build_projector(
            scan.p1_physical, scan.parser, tuple(bone.shape), scan.pass1_voxel_mm, np.zeros(3), dev,
            apply_ffs=False, backend="auto" if dev.type == "cuda" else "torch",
        )
    with torch.inference_mode():
        l_bone = torch.clamp(scan.projector.project(bone).transpose(-2, -1), 0.0, 140.0).contiguous()
        return apply_bone_bhc_gpu(g_wpc, l_bone, physics)


def reconstruct_methods4(sino: torch.Tensor, scan: Scan, physics: H.PhysicsModel, *, bone_bhc: bool) -> np.ndarray:
    """All four methods from one sinogram, ``(4, z, y, x)`` float32 HU in ``METHODS4`` order.

    WFBP and Exact 1-PI each run their own first BHC pass, as in v1.2.
    """
    raw = []
    for recon_fn in (_wfbp, _katsevich):
        g = bone_corrected_sinogram(sino, scan, physics, recon_fn) if bone_bhc else sino
        raw.append(physics.mu_to_hu(recon_fn(g, scan.recon)).astype(np.float32))
        del g
    dx = float(scan.recon.phantom_voxel_size_xy)
    wfbp, kat = raw[0], H.apply_inplane_gaussian(raw[1], SIGMA_XY_APOD_PX).astype(np.float32)
    ssp = H.apply_axial_gaussian(wfbp, SIGMA_Z_SSP_MM, float(scan.recon.phantom_voxel_size_z)).astype(np.float32)
    return np.stack([wfbp, ssp, kat, fuse_frequency_split_2d(kat, wfbp, dx)])


# ---------------------------------------------------------------------------
# 2. H0 material paths: v1.2 cache with the hemorrhage removed, or direct CSG projection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    cache_root: Path
    v12_root: Path | None = Path(DEFAULT_V12_ROOT)
    device: str = "cuda"
    mode: str = "z_slab"  # or "full_volume"
    manifest_sha256: str = ""



def _view_chunk(phantom: str, dev: torch.device) -> int:
    gb = torch.cuda.get_device_properties(dev).total_memory / 1024 ** 3 if dev.type == "cuda" else 16.0
    small = 4 if gb < 20.0 else 8 if gb < 32.0 else 16
    return small if phantom == "forbild" else 2 * small


def project_h0(phantom: str, geometry: SimpleNamespace, dev: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Direct 2 x 2 sub-ray CSG projection of the H0 phantom: ``(L_water, L_bone)`` in mm."""
    vc = _view_chunk(phantom, dev)
    if phantom == "forbild":
        return F3D.project_forbild_sinograms(S.forbild_h0(), geometry, sub_rays=2, device=dev, view_chunk=vc)
    return H.project_analytic_sinograms(S.closed_dome_h0(), geometry, sub_rays=2, device=dev, view_chunk=vc)


def add_water_path(lw: np.ndarray, path_mm: np.ndarray, delta: float, view_chunk: int = 128) -> np.ndarray:
    """``lw + delta * path`` evaluated in float64 and stored as float32."""
    out = np.empty_like(lw, dtype=np.float32)
    for v0 in range(0, lw.shape[0], view_chunk):
        s = slice(v0, v0 + view_chunk)
        out[s] = lw[s].astype(np.float64) + float(delta) * path_mm[s].astype(np.float64)
    return out


def subtract_hemorrhage(lw_v12: np.ndarray, geometry: SimpleNamespace, dev: torch.device) -> np.ndarray:
    c = S.closed_dome_hemorrhage()
    path = S.sphere_path_mm(c.center_mm, 2.0 * c.radii_mm[0], geometry, device=dev, view_chunk=_view_chunk("closed_dome", dev))
    return add_water_path(lw_v12, path, -c.delta_water_frac)


def _max_abs_diff(a: np.ndarray, b: np.ndarray, chunk: int = 128) -> float:
    return max(float(np.max(np.abs(a[i:i + chunk].astype(np.float64) - b[i:i + chunk]))) for i in range(0, a.shape[0], chunk))


def verify_h0_subtraction(
    lw_h0: np.ndarray, lb: np.ndarray, geometry: SimpleNamespace, physics: H.PhysicsModel, dev: torch.device,
) -> dict[str, Any]:
    """Compare cache-derived H0 paths with the direct H0 projection of every ray.

    The gate is ``1e-5`` on the 70 keV line integral. Path differences in mm are reported too;
    they cannot drop below about one float32 step (1.5e-5 mm for paths of 128 to 256 mm),
    because v1.2 stored its paths in float32.
    """
    ref_w, ref_b = project_h0("closed_dome", geometry, dev)
    dw, db = _max_abs_diff(lw_h0, ref_w), _max_abs_diff(lb, ref_b)
    integral = physics.mu_water_70 * dw + physics.mu_bone_70 * db
    return {"max_abs_diff_water_path_mm": dw, "max_abs_diff_bone_path_mm": db,
            "float32_step_at_max_path_mm": float(np.spacing(np.float32(ref_w.max()))),
            "max_abs_diff_line_integral_bound": integral, "tolerance_line_integral": H0_CACHE_TOL,
            "n_rays": int(lw_h0.size), "passed": bool(integral < H0_CACHE_TOL)}


def load_h0_paths(
    phantom: str, protocol: str, phi_idx: int, geometry: SimpleNamespace, physics: H.PhysicsModel, cfg: Config,
) -> tuple[np.ndarray, np.ndarray, str]:
    """``(L_water, L_bone, source)`` of H0, reusing the verified v1.2 cache when it exists."""
    dev = torch.device(cfg.device)
    shape = (int(geometry.total_projs), int(geometry.detector_rows), int(geometry.detector_cols))
    key = S.protocol_key(protocol)
    name = f"{phantom}_{key}_phi{phi_idx}"
    v12 = cfg.v12_root / name if cfg.v12_root and (phantom, key) == ("closed_dome", "C5") else None
    if v12 and (v12 / "lw.npy").is_file() and (v12 / "lb.npy").is_file():
        lw, lb = np.load(v12 / "lw.npy", mmap_mode="r"), np.load(v12 / "lb.npy")
        if lw.shape != shape or lb.shape != shape:
            raise ValueError(f"{v12}: shape {lw.shape} differs from the C5 scan {shape}")
        lw_h0 = subtract_hemorrhage(lw, geometry, dev)
        record = cfg.cache_root / "_setup" / f"h0_from_v12_{name}.json"
        if not record.is_file():
            S.write_json_atomic(record, {"v12_cache": str(v12), **verify_h0_subtraction(lw_h0, lb, geometry, physics, dev)})
        if not json.loads(record.read_text())["passed"]:
            raise RuntimeError(f"v1.2 cache {v12} does not reproduce the H0 projection, see {record}; "
                               "check the phase convention, or pass --no-v12-cache to project directly")
        return lw_h0, lb, f"v1.2 cache {name} minus hemorrhage"

    spec = dataclasses.asdict(S.protocol_spec(phantom, protocol))
    tag = hashlib.sha256(json.dumps([spec, phantom, phi_idx, shape, 2], sort_keys=True).encode()).hexdigest()
    folder = cfg.cache_root / "_projections" / name
    meta = folder / "meta.json"
    if meta.is_file() and json.loads(meta.read_text())["scan_sha256"] == tag:
        return np.load(folder / "lw.npy"), np.load(folder / "lb.npy"), "direct CSG projection (cached)"
    lw, lb = project_h0(phantom, geometry, dev)
    folder.mkdir(parents=True, exist_ok=True)
    for stem, arr in (("lw", lw), ("lb", lb)):
        tmp = folder / f".{stem}.{os.getpid()}.tmp.npy"
        np.save(tmp, arr)
        tmp.replace(folder / f"{stem}.npy")
    S.write_json_atomic(meta, {"scan_sha256": tag, "spec": spec, "phantom": phantom, "phi_idx": phi_idx, "sub_rays": 2})
    return lw, lb, "direct CSG projection"


# ---------------------------------------------------------------------------
# 3. Work units and their files
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Unit:
    """One output file: ``noiseless``, ``H0``, ``H1`` (draw shards) or ``fullvol`` (spot check)."""

    kind: str
    phi_idx: int
    draws: tuple[int, ...] = ()
    site_id: str | None = None
    lesion_tag: str | None = None

    def file_name(self) -> str:
        case = "H0" if self.site_id is None else f"H1_{self.site_id}_{self.lesion_tag}"
        if self.kind == "noiseless":
            return f"noiseless_phi{self.phi_idx}.npz"
        if self.kind == "fullvol":
            return f"fullvol_{case}_phi{self.phi_idx}_d{self.draws[0]:04d}.npz"
        return f"noisy_{case}_phi{self.phi_idx}_d{self.draws[0]:04d}_{self.draws[-1]:04d}.npz"


def save_npz_atomic(path: Path, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    """Write metadata first, then rename the array file into place: a visible ``.npz`` is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    S.write_json_atomic(path.with_suffix(".meta.json"), meta)
    tmp.replace(path)


def unit_seed(cond: Condition, unit: Unit, draw: int) -> tuple[int, str]:
    args = (cond.stage, cond.phantom, cond.protocol, unit.phi_idx, "H0" if unit.site_id is None else "H1",
            draw, unit.site_id, unit.lesion_tag)
    return noise_seed(*args), noise_family_id(*args)


@lru_cache(maxsize=1)
def provenance() -> dict[str, Any]:
    sha = os.environ.get("PF_GIT_SHA", "")
    if not sha:
        try:
            sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_paths.REPO_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            sha = "unknown"
    try:
        diffct = importlib.metadata.version("diffct")
    except importlib.metadata.PackageNotFoundError:
        diffct = "not installed"
    return {"git_sha": sha, "torch_version": torch.__version__, "diffct_version": diffct,
            "gpu_name": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "")}


class PhaseRunner:
    """Executes units of one condition and one starting angle, sharing the loaded H0 paths."""

    def __init__(self, cond: Condition, phi_idx: int, cfg: Config, physics: H.PhysicsModel) -> None:
        self.cond, self.phi_idx, self.cfg, self.physics = cond, phi_idx, cfg, physics
        self.dev = torch.device(cfg.device)
        ph = S.PHANTOMS[cond.phantom]
        self.spec = S.protocol_spec(cond.phantom, cond.protocol)
        self.full_args = (self.spec, S.PHI0_DEGS[phi_idx], ph["vol_shape"], ph["pass1_xy"])
        self.slab = slab_bounds(*S.required_slices(cond.phantom, cond.site_ids), ph["vol_shape"][0])
        self.scan = build_scan(*self.full_args, slab=self.slab if cfg.mode == "z_slab" else None)
        self.lw0, lb, self.source = load_h0_paths(cond.phantom, cond.protocol, phi_idx, self.scan.physical, physics, cfg)
        self.lb = torch.as_tensor(lb, device=self.dev)
        self.patches = {s: S.patch_index(S.SITES[s].center_xyz_mm, cond.phantom) for s in cond.site_ids}
        self.uniform = S.uniform_brain_index() if cond.phantom == "closed_dome" else None
        self._path: tuple[tuple[str, float] | None, np.ndarray | None] = (None, None)

    # -- sinograms ---------------------------------------------------------

    def water_path(self, site_id: str | None, tag: str | None) -> torch.Tensor:
        if site_id is None:
            return torch.as_tensor(self.lw0, device=self.dev)
        lesion = self.cond.lesion(site_id, tag)
        key = (site_id, lesion.diameter_mm)
        if self._path[0] != key:
            self._path = (key, S.sphere_path_mm(S.SITES[site_id].center_xyz_mm, lesion.diameter_mm, self.scan.physical,
                                                device=self.dev, view_chunk=_view_chunk("closed_dome", self.dev)))
        return torch.as_tensor(add_water_path(self.lw0, self._path[1], lesion.delta_water_frac), device=self.dev)

    def mono70(self, lw: torch.Tensor) -> torch.Tensor:
        return (self.physics.mu_water_70 * lw + self.physics.mu_bone_70 * self.lb).float()

    def noisy(self, lw: torch.Tensor, unit: Unit, draw: int) -> torch.Tensor:
        return add_poisson_noise_poly_120kvp_gpu(lw, self.lb, self.physics, i0=self.cond.i0, seed=unit_seed(self.cond, unit, draw)[0])

    def recon(self, sino: torch.Tensor, *, bone_bhc: bool = True, scan: Scan | None = None) -> np.ndarray:
        vols = reconstruct_methods4(sino, scan or self.scan, self.physics, bone_bhc=bone_bhc)
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()
        if not np.isfinite(vols).all():
            raise FloatingPointError("Non-finite voxels in a reconstruction")
        return vols

    # -- units -------------------------------------------------------------

    def run(self, unit: Unit) -> Path:
        t0 = time.perf_counter()
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.dev)
        build = {"noiseless": self._noiseless, "H0": self._noisy, "H1": self._noisy, "fullvol": self._fullvol}[unit.kind]
        arrays, extra = build(unit)
        centers = {s: list(S.SITES[s].center_xyz_mm) for s in self.cond.site_ids}
        lesion = self.cond.lesion(unit.site_id, unit.lesion_tag) if unit.site_id else None
        meta = {
            "stage": self.cond.stage, "phantom": self.cond.phantom, "protocol": self.cond.protocol, "phi_idx": self.phi_idx,
            "phi0_deg": S.PHI0_DEGS[self.phi_idx], "kind": unit.kind, "methods": list(METHODS4), "i0_photons": self.cond.i0,
            "center_xyz_mm": centers[unit.site_id] if unit.site_id else centers,
            "diameter_mm": lesion.diameter_mm if lesion else None, "contrast_hu": lesion.contrast_hu if lesion else None,
            "nominal_bg_hu": S.PHANTOMS[self.cond.phantom]["bg_hu"], "is_shared_h0": unit.kind in ("H0", "fullvol") and lesion is None,
            "recon_mode": self.cfg.mode, "z_slab_index": [self.scan.z0, self.scan.z0 + self.scan.n_z],
            "projection_source": self.source, "noise_sampler": "torch" if self.dev.type == "cuda" else "numpy",
            "manifest_sha256": self.cfg.manifest_sha256, **provenance(),
            "wall_sec": round(time.perf_counter() - t0, 3),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated(self.dev) / 1024 ** 3, 3) if self.dev.type == "cuda" else 0.0,
            **extra,
        }
        path = self.cfg.cache_root / self.cond.directory / unit.file_name()
        save_npz_atomic(path, arrays, meta)
        logger.info("%s (%.1f s)", path.name, meta["wall_sec"])
        return path

    def _noisy(self, unit: Unit) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        lw = self.water_path(unit.site_id, unit.lesion_tag)
        ids = [unit_seed(self.cond, unit, d) for d in unit.draws]
        out: dict[str, list[np.ndarray]] = {}
        for d in unit.draws:
            vols = self.recon(self.noisy(lw, unit, d))
            if unit.kind == "H1":
                out.setdefault("patch", []).append(self.patches[unit.site_id].extract(vols, self.scan.z0).copy())
                continue
            for s, p in self.patches.items():
                out.setdefault(f"patch__{s}", []).append(p.extract(vols, self.scan.z0).copy())
            if self.uniform:
                out.setdefault("uniform_brain", []).append(self.uniform.extract(vols, self.scan.z0).copy())
        arrays = {
            "draw_indices": np.asarray(unit.draws, dtype=np.int32), "seeds": np.asarray([i[0] for i in ids], dtype=np.uint64),
            "noise_family_ids": np.asarray([i[1] for i in ids]), **{k: np.stack(v).astype(np.float32) for k, v in out.items()},
        }
        for s in [unit.site_id] if unit.site_id else self.patches:
            suffix = "" if unit.site_id else f"__{s}"
            arrays.update(self._axes(s, suffix))
        return arrays, {"n_draws": len(unit.draws)}

    def _axes(self, site_id: str, suffix: str) -> dict[str, np.ndarray]:
        p = self.patches[site_id]
        return {f"x_patch_mm{suffix}": p.x_mm, f"y_patch_mm{suffix}": p.y_mm, f"z_patch_mm{suffix}": p.z_mm,
                f"center_xyz_mm{suffix}": np.asarray(S.SITES[site_id].center_xyz_mm, dtype=np.float64)}

    def _noiseless(self, unit: Unit) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        arrays: dict[str, np.ndarray] = {}
        for site, lesion in [(None, None), *self.cond.targets]:
            lw = self.water_path(site, lesion.lesion_tag if lesion else None)
            mono = self.recon(self.mono70(lw), bone_bhc=False)
            poly = self.recon(forward_polychromatic_gpu(lw, self.lb, self.physics))
            del lw
            for s in self.cond.site_ids if site is None else [site]:
                p = self.patches[s]
                key = f"h0__{s}" if site is None else f"h1__{s}__{lesion.lesion_tag}"
                gt = S.ground_truth_hu(self.cond.phantom, p.z_mm, p.y_mm, p.x_mm, self.physics,
                                       center=S.SITES[s].center_xyz_mm, lesion=lesion)
                arrays[f"gt_{key}"] = gt.astype(np.float32)
                arrays[f"mono70_{key}"] = p.extract(mono, self.scan.z0).copy()
                arrays[f"bhc120_{key}"] = p.extract(poly, self.scan.z0).copy()
                arrays.update(self._axes(s, f"__{s}"))
            if site is None and self.uniform:
                arrays["bhc120_h0__uniform_brain"] = self.uniform.extract(poly, self.scan.z0).copy()
        return arrays, {"targets": [[s, les.lesion_tag] for s, les in self.cond.targets]}

    def _fullvol(self, unit: Unit) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        lw = self.water_path(unit.site_id, unit.lesion_tag)
        seed, family = unit_seed(self.cond, unit, unit.draws[0])
        full, parity = self.compare_slab_full(self.noisy(lw, unit, unit.draws[0]))
        return ({"volumes_hu": full, "draw_indices": np.asarray(unit.draws, dtype=np.int32),
                 "seeds": np.asarray([seed], dtype=np.uint64), "noise_family_ids": np.asarray([family])},
                {"slab_vs_full": parity, "recon_mode": "full_volume", "z_slab_index": [0, full.shape[1]]})

    # -- slab parity -------------------------------------------------------

    def compare_slab_full(self, sino: torch.Tensor) -> tuple[np.ndarray, dict[str, Any]]:
        """Reconstruct one sinogram on the slab and on the full grid and compare every shared voxel.

        The two outermost slab slices are excluded for the gate: the SSP kernel reaches two slices
        and reflects at the slab edge. They lie inside the padding and are never cached.
        """
        a, b = self.slab
        full = self.recon(sino, scan=build_scan(*self.full_args))
        part = self.recon(sino, scan=build_scan(*self.full_args, slab=self.slab))
        diff = np.abs(part.astype(np.float64) - full[:, a:b])
        inner = slice(2 if a > 0 else 0, diff.shape[1] - (2 if b < full.shape[1] else 0))
        roi = {s: [float(v) for v in p.extract(diff, a).max(axis=(1, 2, 3))] for s, p in self.patches.items()}
        if self.uniform:
            roi["uniform_brain"] = [float(v) for v in self.uniform.extract(diff, a).max(axis=(1, 2, 3))]
        worst = [float(v) for v in diff[:, inner].max(axis=(1, 2, 3))]
        report = {"z_slab_index": [a, b], "methods": list(METHODS4), "max_abs_diff_hu": worst,
                  "max_abs_diff_including_slab_edges_hu": [float(v) for v in diff.max(axis=(1, 2, 3))],
                  "roi_max_abs_diff_hu": roi, "tolerance_hu": SLAB_TOL_HU, "passed": bool(max(worst) < SLAB_TOL_HU)}
        return full, report

    def slab_record(self) -> Path:
        a, b = self.slab
        return self.cfg.cache_root / "_setup" / f"slab_vs_full_{self.cond.phantom}_{S.protocol_key(self.cond.protocol)}_z{a}_{b}.json"

    def verify_slab_vs_full(self, *, force: bool = False) -> dict[str, Any]:
        """Parity on the noiseless 120 kVp H0 scan; computed once per phantom, protocol and slab."""
        record = self.slab_record()
        if force or not record.is_file():
            sino = forward_polychromatic_gpu(self.water_path(None, None), self.lb, self.physics)
            report = self.compare_slab_full(sino)[1]
            S.write_json_atomic(record, {"phantom": self.cond.phantom, "protocol": self.cond.protocol, "phi_idx": self.phi_idx,
                                         "sinogram": "noiseless 120 kVp H0", **report, **provenance()})
        return json.loads(record.read_text())


def run_units(cond: Condition, units: list[Unit], cfg: Config, *, before: Callable[[Unit], bool] | None = None) -> list[Path]:
    """Run units grouped by starting angle. ``before`` may veto a unit (finished or claimed elsewhere)."""
    physics = H.build_physics_model()
    written = []
    for phi in dict.fromkeys(u.phi_idx for u in units):
        runner = None
        for unit in sorted((u for u in units if u.phi_idx == phi), key=lambda u: (u.site_id or "", u.lesion_tag or "", u.kind)):
            if before and not before(unit):
                continue
            if runner is None:
                runner = PhaseRunner(cond, phi, cfg, physics)
                if cfg.mode == "z_slab" and not runner.verify_slab_vs_full()["passed"]:
                    raise RuntimeError(f"z-slab differs from the full volume, see {runner.slab_record()}; use --mode full_volume")
            written.append(runner.run(unit))
        del runner
        gc.collect()
    return written


# ---------------------------------------------------------------------------
# 4. Reproduction of the saved v1.2 noiseless values
# ---------------------------------------------------------------------------


def validate_against_v12(phi_idx: int, cfg: Config, tolerance_hu: float = 0.05) -> dict[str, Any]:
    """Anchor lesion = v1.2 Closed-Dome: compare noiseless PF errors with its saved values.

    This is the end-to-end check of the starting-angle convention, whose v1.2 helper script is
    not in the repository: native WFBP errors differ by many HU between angles.
    """
    site, lesion = S.ANCHOR
    cond = Condition("pilot", "closed_dome", S.PROTOCOL_NAMES["C5"], (phi_idx,), ((site.site_id, lesion),), 1, 3.0e5)
    run = PhaseRunner(cond, phi_idx, dataclasses.replace(cfg, mode="full_volume"), H.build_physics_model())
    z, y, x = S.volume_axes("closed_dome")
    gt = H.eval_phantom_ground_truth(C.build_spherical_head_phantom(), z, y, x, run.physics,
                                     voxel_spacing_zyx=(S.VOXEL_MM,) * 3, sub=4, device=run.dev)[1]
    masks, _ = C.build_spherical_head_roi_masks(gt, z, y, x)
    lw = run.water_path(site.site_id, lesion.lesion_tag)
    vols = {"mono70": run.recon(run.mono70(lw), bone_bhc=False),
            "bhc120": run.recon(forward_polychromatic_gpu(lw, run.lb, run.physics))}
    ref = json.loads((_paths.STUDY_ROOT / "results" / "checks" / "v12_reference_8phase.json").read_text())
    deg = str(S.PHI0_DEGS[phi_idx])
    mono_ref, bhc_ref = ref["validation"]["mono70_pf_vs_earlier_8phase_sweep"][deg], ref["per_phase_raw"][deg]["noiseless_bhc"]
    rows = []
    for spectrum, published in (("mono70", mono_ref), ("bhc120", bhc_ref)):
        for m, method in enumerate(METHODS4):
            score = C.score_phantom_b(vols[spectrum][m], gt, masks)
            for metric in ("pf_rmse", "pf_bleed_contrast_hu"):
                if metric in published.get(method, {}):
                    rows.append({"spectrum": spectrum, "method": method, "metric": metric, "published": published[method][metric],
                                 "reproduced": score[metric], "delta": score[metric] - published[method][metric]})
    worst = max(abs(r["delta"]) for r in rows)
    report = {"phi_idx": phi_idx, "rows": rows, "max_abs_delta_hu": worst, "tolerance_hu": tolerance_hu,
              "passed": bool(worst < tolerance_hu), **provenance()}
    S.write_json_atomic(cfg.cache_root / "_setup" / f"v12_reproduction_phi{phi_idx}.json", report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Setup checks of the forward and reconstruction pipeline")
    ap.add_argument("command", choices=("verify-h0-cache", "verify-slab", "validate-v12"))
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--v12-root", type=Path, default=Path(DEFAULT_V12_ROOT))
    ap.add_argument("--phi", type=int, default=0, choices=range(8))
    ap.add_argument("--phantom", choices=tuple(S.PHANTOMS), default="closed_dome")
    ap.add_argument("--protocol", choices=tuple(S.PROTOCOL_NAMES), default="C5")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = Config(args.cache_root, args.v12_root, args.device)
    if args.command == "validate-v12":
        report = validate_against_v12(args.phi, cfg)
    else:
        all_sites = tuple((s.site_id, S.Lesion(6.0, 10.0)) for s in S.SITES.values() if s.phantom == args.phantom)
        cond = Condition("pilot", args.phantom, S.PROTOCOL_NAMES[args.protocol], (args.phi,), all_sites, 1, 3.0e5)
        runner = PhaseRunner(cond, args.phi, cfg, H.build_physics_model())  # verifies the v1.2 cache on first use
        if args.command == "verify-slab":
            report = runner.verify_slab_vs_full(force=True)
        else:
            record = cfg.cache_root / "_setup" / f"h0_from_v12_{args.phantom}_{args.protocol}_phi{args.phi}.json"
            report = json.loads(record.read_text()) if record.is_file() else {"projection_source": runner.source, "passed": True}
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
