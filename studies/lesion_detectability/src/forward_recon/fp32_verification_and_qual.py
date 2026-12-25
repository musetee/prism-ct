"""FP32 checks and qualitative slice figures (TF32 off everywhere)::

    python -m forward_recon.fp32_verification_and_qual h100-parity          --cache-root R --out-dir O
    python -m forward_recon.fp32_verification_and_qual fp32-qual-and-legacy --cache-root R --out-dir O
    python -m forward_recon.fp32_verification_and_qual rebuild-qual-truth   --npz O/qualitative_slices_fp32.npz --cache-root R --out N.npz
    python -m forward_recon.fp32_verification_and_qual render-qual-figures  --npz N.npz --out-dir F
    python -m forward_recon.fp32_verification_and_qual render-truth-comparison --old O/qualitative_slices_fp32.npz --new N.npz --out-dir F

``fp32-qual-and-legacy`` consists of 17 parts (8 starting angles x 2 phantoms, and the slice
profile). Each finished part is kept in ``O/_parts`` and skipped by the next call, so a job that
reaches its time limit is simply submitted again; ``--parts`` takes name patterns to split the
work over jobs. The two result files are written by whichever call finds all parts complete.

``rebuild-qual-truth`` (CPU) writes a new slice file from an existing one: the reconstructions are
copied unchanged, the analytical truth is evaluated again, and matched noiseless patches with and
without the 6 mm, +10 HU target are added from the cache. It repairs an early file, whose
Closed-Dome truth was averaged over the 12 mm between its two slices instead of one voxel.

Every reconstruction goes through ``pipeline.PhaseRunner``. The shared cache is only read.
"""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import gc
import hashlib
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from scipy.ndimage import binary_erosion

from . import _paths
from . import pipeline as P
from . import sites as S
from .physics_gpu import forward_polychromatic_gpu
from .study_plan import METHODS4, Condition, load_conditions, manifest_sha256

import research.forbild_head_3d as F3D  # noqa: E402
import research.head_cb_closeout as C  # noqa: E402
import research.head_cone_beam as H  # noqa: E402
from solvers.fs_hybrid import fuse_frequency_split_2d  # noqa: E402

logger = logging.getLogger("pf_fp32")

DEFAULT_CACHE_ROOT = os.environ.get("PRISM_ROI_CACHE", "cache")
STAGE_OF = {"closed_dome": "eval_p0", "forbild": "eval_forbild"}
SPECTRA = ("mono70", "bhc120")

PARITY_PHI = 6  # the starting angle whose eval_p0 / eval_forbild shards ran on H100
PARITY_SLABS = {"closed_dome": (80, 160), "forbild": (64, 96)}

ANCHOR_SITE, ANCHOR_TAG = S.ANCHOR[0].site_id, S.ANCHOR[1].lesion_tag
HEMORRHAGE_DRAWS = (0, 1, 2, 3)
CORE_RADIUS_MM, EROSION_MM = 4.5, 2.25
SHELL_MM, RING_MM = (9.5, 16.0), (9.0, 12.0)
REFERENCES = {"shell_3d": "background_shell", "ring_2d": "background_ring"}

QUAL_PHASES = {"closed_dome": (0, 4), "forbild": (0,)}
# The slice of a site is the central slice of its scoring patch.
QUAL_SLICE_SITES = {"closed_dome": ("S0_interpetrous_anchor", "S4_sup_pf_left"), "forbild": ("F0_skullbase_left",)}
QUAL_TAG = "d6_c10"
QUAL_H1 = {"closed_dome": (("S0_interpetrous_anchor", 0), ("S4_sup_pf_left", 1), ("S5_sup_pf_right", 1)),  # (site, slice)
           "forbild": (("F0_skullbase_left", 0), ("F1_skullbase_right", 0))}
PATCH_SITES = {"closed_dome": ("S0_interpetrous_anchor",), "forbild": ("F0_skullbase_left", "F1_skullbase_right")}

# Expected voxel counts; a different count means a different ROI definition.
V12_VOXELS = {"closed_dome": {"WholeBrain": 3296330, "PF": 190652, "PF_Bleed": 836, "PF_BG": 32026},
              "forbild": {"Brain_All": 4970600, "Brain_PF_Base": 540921}}
RMSE_ROIS = {"closed_dome": {"whole_brain": "WholeBrain", "posterior_fossa": "PF"},
             "forbild": {"whole_brain": "Brain_All", "posterior_fossa": "Brain_PF_Base"}}


# ---------------------------------------------------------------------------
# 1. ROIs and metrics (CPU)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class HemorrhageRois:
    """Masks on a block around the 14 mm hemorrhage; ``z0/y0/x0`` are its first full-grid indices."""

    z0: int
    y0: int
    x0: int
    masks: dict[str, np.ndarray]

    def crop(self, volume: np.ndarray, z_offset_index: int = 0) -> np.ndarray:
        """The block of a volume whose first slice is full-grid slice ``z_offset_index``."""
        nz, ny, nx = self.masks["core"].shape
        a = self.z0 - z_offset_index
        if a < 0 or a + nz > volume.shape[-3]:
            raise IndexError("The hemorrhage ROIs are outside the z-slab")
        return volume[..., a:a + nz, self.y0:self.y0 + ny, self.x0:self.x0 + nx]


def hemorrhage_rois(physics: H.PhysicsModel) -> HemorrhageRois:
    """One lesion core with two background references around the same lesion.

    Core and shell repeat ``build_spherical_head_roi_masks`` (v1.2 ``PF_Bleed`` and ``PF_BG``):
    homogeneous voxels after a 2.25 mm spherical erosion, with r <= 4.5 mm and
    9.5 <= r <= 16.0 mm in 3D. The ring is 9.0 <= r <= 12.0 mm on the central slice only, by
    pixel centre as in ``observer_stats``; it must be plain parenchyma.
    """
    center, lesion = S.ANCHOR[0].center_xyz_mm, S.ANCHOR[1]
    half = SHELL_MM[1] + EROSION_MM + S.VOXEL_MM
    axes = S.volume_axes("closed_dome")
    keep = [np.flatnonzero(np.abs(a - c) <= half) for a, c in zip(axes, center[::-1])]
    z, y, x = (a[k] for a, k in zip(axes, keep))
    gt = S.ground_truth_hu("closed_dome", z, y, x, physics, center=center, lesion=lesion)
    n = int(np.ceil(EROSION_MM / S.VOXEL_MM - 1e-9))
    s = np.arange(-n, n + 1) * S.VOXEL_MM
    ball = s[:, None, None] ** 2 + s[None, :, None] ** 2 + s[None, None, :] ** 2 <= EROSION_MM ** 2 + 1e-9
    bg = S.PHANTOMS["closed_dome"]["bg_hu"]
    brain, bleed = (np.abs(gt - v) < 1e-2 for v in (bg, bg + lesion.contrast_hu))
    r2 = (y - center[1])[:, None] ** 2 + (x - center[0])[None, :] ** 2
    r = np.sqrt((z - center[2])[:, None, None] ** 2 + r2)
    ring = np.zeros_like(brain)
    iz = int(np.argmin(np.abs(z - center[2])))
    ring[iz] = (np.sqrt(r2) >= RING_MM[0]) & (np.sqrt(r2) <= RING_MM[1])
    if not brain[ring].all():
        raise ValueError("The in-plane ring touches bone, air or the lesion")
    masks = {"core": binary_erosion(bleed, ball) & (r <= CORE_RADIUS_MM),
             "background_shell": binary_erosion(brain, ball) & (r >= SHELL_MM[0]) & (r <= SHELL_MM[1]),
             "background_ring": ring}
    used = [np.flatnonzero(np.abs(a - c) <= SHELL_MM[1]) for a, c in zip((z, y, x), center[::-1])]  # drop the erosion margin
    box = tuple(slice(u[0], u[-1] + 1) for u in used)
    return HemorrhageRois(*(int(k[u[0]]) for k, u in zip(keep, used)), {k: m[box] for k, m in masks.items()})


def reference_metrics(block: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Contrast and artifact-inclusive CNR of one image block against both references.

    CNR is ``|mean(core) - mean(reference)| / SD(reference)`` (the v1.2 definition): the SD is
    taken over the reference voxels of the single image, so noise and streaks both enter.
    """
    block = np.asarray(block, dtype=np.float64)
    core = float(block[masks["core"]].mean())
    out = {}
    for name, key in REFERENCES.items():
        ref = block[masks[key]]
        contrast, sd = core - float(ref.mean()), float(ref.std(ddof=1))
        out[name] = {"contrast_hu": contrast, "cnr": abs(contrast) / sd, "reference_sd_hu": sd}
    return out


def summarize(per_phase: list[float]) -> dict[str, Any]:
    """Mean, sample SD and range over starting angles."""
    v = np.asarray(per_phase, dtype=np.float64)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max()),
            "per_phase": [float(a) for a in v]}


def summarize_hemorrhage(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Average the paired draws of each starting angle, then summarize over the angles.

    ``runs`` holds one row per angle, draw and method, with the metrics of both references.
    """
    phases = sorted({r["phi_idx"] for r in runs})

    def stat(method: str, value: Callable[[dict[str, Any]], float]) -> dict[str, Any]:
        rows = [r for r in runs if r["method"] == method]
        return summarize([float(np.mean([value(r) for r in rows if r["phi_idx"] == p])) for p in phases])

    out: dict[str, Any] = {}
    for m in METHODS4:
        out[m] = {ref: {k: stat(m, lambda r, ref=ref, k=k: r[ref][k]) for k in ("contrast_hu", "cnr", "reference_sd_hu")}
                  for ref in REFERENCES}
        out[m]["ring_minus_shell"] = {k: stat(m, lambda r, k=k: r["ring_2d"][k] - r["shell_3d"][k]) for k in ("contrast_hu", "cnr")}
    return out


def rmse(volume: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    err = volume[mask].astype(np.float64) - truth[mask]
    return float(np.sqrt(np.mean(err * err)))


def check_voxels(phantom: str, masks: dict[str, np.ndarray]) -> None:
    for name, expected in V12_VOXELS[phantom].items():
        if name in masks and int(masks[name].sum()) != expected:
            raise ValueError(f"{phantom} ROI {name} has {int(masks[name].sum())} voxels, expected {expected}")


# ---------------------------------------------------------------------------
# 2. Shared GPU helpers
# ---------------------------------------------------------------------------


class Study:
    """Frozen conditions, physics and full-grid RMSE masks, shared by all parts of a job."""

    def __init__(self, args: argparse.Namespace) -> None:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.cfg = P.Config(args.cache_root, args.v12_root, args.device, manifest_sha256=manifest_sha256(args.manifest))
        self.conditions: dict[str, Condition] = {ph: load_conditions(args.manifest, st)[0] for ph, st in STAGE_OF.items()}
        self.physics = H.build_physics_model()
        self.parts_dir = args.out_dir / "_parts"

    def runner(self, phantom: str, phi: int) -> P.PhaseRunner:
        return P.PhaseRunner(self.conditions[phantom], phi, self.cfg, self.physics)

    def provenance(self, runner: P.PhaseRunner | None = None) -> dict[str, Any]:
        return {**P.provenance(), "manifest_sha256": self.cfg.manifest_sha256,
                **({"projection_source": runner.source} if runner else {})}

    @cached_property
    def rois(self) -> HemorrhageRois:
        rois = hemorrhage_rois(self.physics)
        check_voxels("closed_dome", {"PF_Bleed": rois.masks["core"], "PF_BG": rois.masks["background_shell"]})
        return rois

    @cached_property
    def closed_dome_rmse(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Full-grid truth of the v1.2 phantom (hemorrhage present) and its RMSE masks."""
        z, y, x = S.volume_axes("closed_dome")
        gt = H.eval_phantom_ground_truth(C.build_spherical_head_phantom(), z, y, x, self.physics,
                                         voxel_spacing_zyx=(S.VOXEL_MM,) * 3, sub=4, device=self.cfg.device)[1]
        masks = C.build_spherical_head_roi_masks(gt, z, y, x)[0]
        check_voxels("closed_dome", masks)
        return gt, {k: masks[v] for k, v in RMSE_ROIS["closed_dome"].items()}

    @cached_property
    def forbild_rmse(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """The same for FORBILD; the numpy truth is slow, so it is threaded and kept on disk."""
        path = self.parts_dir / "forbild_truth.npy"
        if not path.is_file():
            z, y, x = S.volume_axes("forbild")
            S.forbild_h0()  # fill the model cache before the threads start
            with ThreadPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))) as pool:
                gt = np.concatenate(list(pool.map(lambda i: S.ground_truth_hu("forbild", z[i:i + 4], y, x, self.physics, sub=1),
                                                  range(0, z.size, 4))))
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npy")
            np.save(tmp, gt)
            tmp.replace(path)
        gt = np.load(path)
        masks = F3D.build_forbild_roi_masks(gt, S.forbild_h0(), voxel_spacing_zyx=(S.VOXEL_MM,) * 3)[0]
        check_voxels("forbild", masks)
        return gt, {k: masks[v] for k, v in RMSE_ROIS["forbild"].items()}


def gpu_family(name: str) -> str:
    """``NVIDIA A100 80GB PCIe`` and ``NVIDIA A100-PCIE-40GB`` are one family."""
    found = re.search(r"[AHLV]\d{3}", name)
    return found.group(0) if found else name


def compare_with_cache(path: Path, got: dict[str, np.ndarray]) -> dict[str, Any]:
    """Largest difference per method from arrays of a production cache file.

    ``got[key]`` is ``(4, ...)``, or ``(K, 4, ...)`` for the first ``K`` draws of a noisy shard.
    The GPU of the cached file is reported, because only a different family tests portability.
    """
    meta = path.with_suffix(".meta.json")
    if not path.is_file() or not meta.is_file():
        return {"file": str(path), "available": False}
    reference, this = json.loads(meta.read_text(encoding="utf-8"))["gpu_name"], P.provenance()["gpu_name"]
    diffs = {}
    with np.load(path, allow_pickle=False) as data:
        for key, value in got.items():
            ref = data[key]
            d = np.abs(value.astype(np.float64) - (ref[:len(value)] if key == "patch" else ref))
            if key == "patch":
                d = d.swapaxes(0, 1)
            diffs[key] = [float(v) for v in d.reshape(len(METHODS4), -1).max(axis=1)]
    return {"file": f"{path.parent.parent.name}/{path.parent.name}/{path.name}", "available": True,
            "cached_gpu": reference, "this_gpu": this, "cross_gpu_family": gpu_family(reference) != gpu_family(this),
            "methods": list(METHODS4), "max_abs_diff_hu": diffs, "max_abs_diff_hu_overall": max(max(v) for v in diffs.values())}


def noiseless_rois(runner: P.PhaseRunner, volumes: np.ndarray, spectrum: str = "bhc120", z0: int = 0) -> dict[str, np.ndarray]:
    """Lesion-free ROIs under their names in ``noiseless_phi*.npz``."""
    out = {f"{spectrum}_h0__{s}": p.extract(volumes, z0).copy() for s, p in runner.patches.items()}
    if runner.uniform and spectrum == "bhc120":
        out["bhc120_h0__uniform_brain"] = runner.uniform.extract(volumes, z0).copy()
    return out


def save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# 3. h100-parity
# ---------------------------------------------------------------------------


def run_h100_parity(args: argparse.Namespace) -> dict[str, Any]:
    """Slab against full volume at 270 degrees on an H100, and the ROIs against the cache."""
    gpu = P.provenance()["gpu_name"]
    if "H100" not in gpu and not args.allow_other_gpu:
        raise SystemExit(f"This check is for an H100, the job runs on {gpu!r} (--allow-other-gpu overrides)")
    study = Study(args)
    phantoms, arrays = {}, {}
    for phantom, slab in PARITY_SLABS.items():
        runner = study.runner(phantom, PARITY_PHI)
        if runner.slab != slab:
            raise RuntimeError(f"{phantom}: production slab {runner.slab} differs from {slab}")
        sino = forward_polychromatic_gpu(runner.water_path(None, None), runner.lb, study.physics)
        full, parity = runner.compare_slab_full(sino)
        rois = noiseless_rois(runner, full)
        cache = study.cfg.cache_root / runner.cond.directory / f"noiseless_phi{PARITY_PHI}.npz"
        phantoms[phantom] = {"protocol": runner.cond.protocol, "sinogram": "noiseless 120 kVp H0, two-pass bone BHC",
                             "projection_source": runner.source, "slab_vs_full": parity,
                             "full_volume_vs_production_cache": compare_with_cache(cache, rois)}
        arrays.update({f"{phantom}__{k}": v for k, v in rois.items()})
        logger.info("%s: slab against full %s HU", phantom, parity["max_abs_diff_hu"])
        del runner, sino, full
        gc.collect()
    report = {
        "schema": "pf_mechanism_v1/h100_phi6_parity/1", "phi_idx": PARITY_PHI, "phi0_deg": S.PHI0_DEGS[PARITY_PHI],
        "tolerance_hu": P.SLAB_TOL_HU, **study.provenance(), "phantoms": phantoms,
        "note": "'passed' refers to slab_vs_full only. The cache comparison has no threshold; it tests portability between "
                "GPU types only where cross_gpu_family is true. The cached FORBILD file of this angle was itself computed on "
                "an H100; its A100 counterpart is cache_checks.forbild_phi6 in fp32_legacy_recheck.json.",
        "passed": all(p["slab_vs_full"]["passed"] for p in phantoms.values()),
    }
    save_npz(args.out_dir / "h100_phi6_noiseless_h0_rois.npz", arrays)
    S.write_json_atomic(args.out_dir / "h100_phi6_parity.json", report)
    return report


# ---------------------------------------------------------------------------
# 4. fp32-qual-and-legacy
# ---------------------------------------------------------------------------


def qual_rows(phantom: str) -> list[int]:
    """Full-grid indices of the displayed slices."""
    return [S.patch_index(S.SITES[s].center_xyz_mm, phantom).iz0 + S.PATCH_NZ // 2 for s in QUAL_SLICE_SITES[phantom]]


def truth_slices(phantom: str, physics: H.PhysicsModel) -> dict[str, np.ndarray]:
    """Axes and analytical truth of the displayed slices."""
    z, y, x = S.volume_axes(phantom)
    z = z[qual_rows(phantom)]
    out = {f"{phantom}__x_mm": x, f"{phantom}__y_mm": y, f"{phantom}__z_mm": z,
           f"{phantom}__truth_h0": S.ground_truth_hu(phantom, z, y, x, physics)}
    if phantom == "closed_dome":
        site, lesion = S.ANCHOR
        out[f"{phantom}__truth_h1__{site.site_id}__{lesion.lesion_tag}"] = S.ground_truth_hu(
            phantom, z, y, x, physics, center=site.center_xyz_mm, lesion=lesion)
    return out


def noiseless_full(runner: P.PhaseRunner, lw: torch.Tensor, scan: P.Scan) -> dict[str, np.ndarray]:
    """Full-grid volumes of one anatomy at 70 keV and at 120 kVp with two-pass bone BHC."""
    return {"mono70": runner.recon(runner.mono70(lw), bone_bhc=False, scan=scan),
            "bhc120": runner.recon(forward_polychromatic_gpu(lw, runner.lb, runner.physics), scan=scan)}


def rmse_table(volumes: dict[str, np.ndarray], truth: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, Any]:
    return {sp: {m: {f"{roi}_rmse_hu": rmse(volumes[sp][i], truth, mask) for roi, mask in masks.items()}
                 for i, m in enumerate(METHODS4)} for sp in SPECTRA}


def phase_key(phantom: str, phi: int) -> str:
    return f"{phantom}__phi{S.PHI0_DEGS[phi]:03.0f}"


def closed_dome_part(study: Study, phi: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    runner, rois, rows = study.runner("closed_dome", phi), study.rois, qual_rows("closed_dome")
    cond, n_full = runner.cond, S.PHANTOMS["closed_dome"]["vol_shape"][0]
    n_block = rois.masks["core"].shape[0]
    slab = P.slab_bounds(min(rois.z0, *rows), max(rois.z0 + n_block, *(r + 1 for r in rows)), n_full)
    scan = P.build_scan(*runner.full_args, slab=slab)
    folder = study.cfg.cache_root / cond.directory
    key, arrays = phase_key("closed_dome", phi), {}

    # v1.2 anatomy (14 mm, +20 HU hemorrhage): noiseless RMSE on the full grid
    lw = runner.water_path(ANCHOR_SITE, ANCHOR_TAG)
    full = noiseless_full(runner, lw, P.build_scan(*runner.full_args))
    patch = runner.patches[ANCHOR_SITE]
    cached = {f"{sp}_h1__{ANCHOR_SITE}__{ANCHOR_TAG}": patch.extract(full[sp]).copy() for sp in SPECTRA}
    noiseless = {m: reference_metrics(v, rois.masks) for m, v in zip(METHODS4, rois.crop(full["bhc120"]))}
    out: dict[str, Any] = {
        "rmse": rmse_table(full, *study.closed_dome_rmse), "noiseless_hemorrhage": noiseless,
        "cache_checks": {"noiseless": compare_with_cache(folder / f"noiseless_phi{phi}.npz", cached)},
    }
    if phi == 0:  # this slab is not among the production gates, so it gets its own
        part = runner.recon(forward_polychromatic_gpu(lw, runner.lb, study.physics), scan=scan)
        inner = slice(2, part.shape[1] - 2)  # the SSP kernel reflects at the slab edge, as in compare_slab_full
        worst = [float(v) for v in np.abs(part.astype(np.float64) - full["bhc120"][:, slab[0]:slab[1]])[:, inner].max(axis=(1, 2, 3))]
        out["slab_vs_full"] = {"z_slab_index": list(slab), "max_abs_diff_hu": worst, "tolerance_hu": P.SLAB_TOL_HU,
                               "passed": max(worst) < P.SLAB_TOL_HU}
        if not out["slab_vs_full"]["passed"]:
            raise RuntimeError(f"Slab {slab} differs from the full volume: {worst} HU")
        del part
    del full

    # both references on the same images: eval_p0 hemorrhage draws 0-3
    unit = P.Unit("H1", phi, HEMORRHAGE_DRAWS, ANCHOR_SITE, ANCHOR_TAG)
    runs, patches = [], []
    for d in HEMORRHAGE_DRAWS:
        vols = runner.recon(runner.noisy(lw, unit, d), scan=scan)
        patches.append(patch.extract(vols, scan.z0).copy())
        runs += [{"phi_idx": phi, "draw_idx": d, "seed": P.unit_seed(cond, unit, d)[0], "method": m, **reference_metrics(v, rois.masks)}
                 for m, v in zip(METHODS4, rois.crop(vols, scan.z0))]
        if d == 0 and phi in QUAL_PHASES["closed_dome"]:
            arrays[f"{key}__noisy_h1__{ANCHOR_SITE}__{ANCHOR_TAG}__d0000"] = vols[:, [r - scan.z0 for r in rows]]
    out["hemorrhage_runs"] = runs
    shard = folder / f"noisy_H1_{ANCHOR_SITE}_{ANCHOR_TAG}_phi{phi}_d0000_0007.npz"
    out["cache_checks"]["noisy"] = compare_with_cache(shard, {"patch": np.stack(patches)})
    del lw

    if phi in QUAL_PHASES["closed_dome"]:
        local = [r - scan.z0 for r in rows]
        lw0 = runner.water_path(None, None)
        arrays[f"{key}__noiseless_h0"] = runner.recon(forward_polychromatic_gpu(lw0, runner.lb, study.physics), scan=scan)[:, local]
        arrays[f"{key}__noisy_h0__d0000"] = runner.recon(runner.noisy(lw0, P.Unit("H0", phi, (0,)), 0), scan=scan)[:, local]
        del lw0
        for site, row in QUAL_H1["closed_dome"]:
            vols = runner.recon(forward_polychromatic_gpu(runner.water_path(site, QUAL_TAG), runner.lb, study.physics), scan=scan)
            arrays[f"{key}__noiseless_h1__{site}__{QUAL_TAG}"] = vols[:, local[row]]
    return {**out, **study.provenance(runner)}, arrays


def forbild_part(study: Study, phi: int) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    runner, rows = study.runner("forbild", phi), qual_rows("forbild")
    lw = runner.water_path(None, None)
    full = noiseless_full(runner, lw, P.build_scan(*runner.full_args))
    got = {k: v for sp in SPECTRA for k, v in noiseless_rois(runner, full[sp], sp).items()}
    cache = study.cfg.cache_root / runner.cond.directory / f"noiseless_phi{phi}.npz"
    out = {"rmse": rmse_table(full, *study.forbild_rmse), "cache_checks": {"noiseless": compare_with_cache(cache, got)}}
    arrays = {}
    if phi in QUAL_PHASES["forbild"]:
        key = phase_key("forbild", phi)
        arrays[f"{key}__noiseless_h0"] = full["bhc120"][:, rows]
        local = [r - runner.scan.z0 for r in rows]
        arrays[f"{key}__noisy_h0__d0000"] = runner.recon(runner.noisy(lw, P.Unit("H0", phi, (0,)), 0))[:, local]
        for site, row in QUAL_H1["forbild"]:
            vols = runner.recon(forward_polychromatic_gpu(runner.water_path(site, QUAL_TAG), runner.lb, study.physics))
            arrays[f"{key}__noiseless_h1__{site}__{QUAL_TAG}"] = vols[:, local[row]]
    return {**out, **study.provenance(runner)}, arrays


def ssp_part(study: Study) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Thin-disc axial FWHM with the recipe of v1.2 ``run_ssp_ablation``, for the four methods."""
    dev, spec = torch.device(study.cfg.device), S.protocol_spec("forbild", "C5")
    dz, dx, out = 0.125, 0.75, {}
    for z0 in (0.0, 45.0):
        geom = H.build_scan_geometry(spec, volume_shape=(96, 64, 64), voxel_spacing_zyx=(dz, dx, dx), z_center_mm=z0)[0]
        lw = H.project_analytic_sinograms(C.build_ssp_disc_phantom_at_z(z0), geom, sub_rays=8, device=dev, view_chunk=32)[0]
        sino = torch.as_tensor(study.physics.mu_water_70 * lw, dtype=torch.float32, device=dev)
        wfbp = H.reconstruct_stierstorfer_wfbp(sino, geom, device=dev, fov_check_radius_mm=15.0, fov_check_z_half_mm=z0 + 4.0)[0]
        kat = H.apply_inplane_gaussian(P._katsevich(sino, geom), P.SIGMA_XY_APOD_PX)
        vols = (wfbp, H.apply_axial_gaussian(wfbp, P.SIGMA_Z_SSP_MM, dz), kat, fuse_frequency_split_2d(kat, wfbp, dx))
        out[f"z_{z0:.0f}mm"] = {m: H.measure_ssp_fwhm_mm(v, geom.z_coord, geom.x_coord, geom.y_coord) for m, v in zip(METHODS4, vols)}
    return {"ssp_fwhm_mm": out, **study.provenance()}, {}


PARTS: dict[str, Callable[[Study], tuple[dict[str, Any], dict[str, np.ndarray]]]] = {
    **{f"closed_dome_phi{p}": (lambda study, p=p: closed_dome_part(study, p)) for p in range(8)},
    **{f"forbild_phi{p}": (lambda study, p=p: forbild_part(study, p)) for p in range(8)},
    "ssp": ssp_part,
}


def code_fingerprint(manifest: Path) -> str:
    """Parts written by another version of this file or for another manifest are computed again."""
    return hashlib.sha256(Path(__file__).read_bytes() + manifest.read_bytes()).hexdigest()


def load_part(parts_dir: Path, name: str, fingerprint: str) -> dict[str, Any] | None:
    path = parts_dir / f"{name}.json"
    if not path.is_file():
        return None
    part = json.loads(path.read_text(encoding="utf-8"))
    return part if part["fingerprint"] == fingerprint else None


def assemble(parts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """``fp32_legacy_recheck.json`` from all finished parts."""
    table: dict[str, Any] = {}
    for phantom in STAGE_OF:
        phases = [parts[f"{phantom}_phi{p}"]["rmse"] for p in range(8)]
        table[phantom] = {sp: {m: {k: {"phi0_0deg": phases[0][sp][m][k], **summarize([ph[sp][m][k] for ph in phases])}
                                   for k in phases[0][sp][m]} for m in METHODS4} for sp in SPECTRA}
    closed = [parts[f"closed_dome_phi{p}"] for p in range(8)]
    runs = [r for part in closed for r in part["hemorrhage_runs"]]
    clean = [{"phi_idx": p, "method": m, **part["noiseless_hemorrhage"][m]} for p, part in enumerate(closed) for m in METHODS4]
    meta = ("gpu_name", "slurm_job_id", "git_sha", "torch_version", "diffct_version", "cudnn_allow_tf32",
            "cuda_matmul_allow_tf32", "manifest_sha256")
    return {
        "schema": "pf_mechanism_v1/fp32_legacy_recheck/1",
        "precision": "float32 reconstruction, TF32 off for cuDNN and CUDA matmul in every part",
        "phi0_deg": list(S.PHI0_DEGS), "methods": list(METHODS4),
        "noiseless_rmse": {
            "definitions": {
                "closed_dome": "v1.2 anatomy with the 14 mm, +20 HU hemorrhage; ROIs WholeBrain and PF",
                "forbild": "FORBILD head with NIST cortical bone at both energies; ROIs Brain_All and Brain_PF_Base of Table A2. "
                           "Brain_PF_Base (y >= 15 mm, |z| <= 15 mm) is skull-base parenchyma, not the anatomical posterior fossa",
                "summary": "mean, sample SD, minimum and maximum over 8 starting gantry angles; phi0_0deg is the 0 degree value"},
            **table},
        "axial_ssp_fwhm": {
            "definition": "0.25 mm thick, 10 mm radius disc, 70 keV, C5 FORBILD scan, 8 x 8 sub-rays, 0.125 mm slices, mean over "
                          "r <= 5 mm, disc thickness not deconvolved; the Exact 1-PI input is apodized in plane as in all images",
            "unit": "mm", **parts["ssp"]["ssp_fwhm_mm"]},
        "hemorrhage_shell_vs_ring": {
            "definition": {
                "lesion": "14 mm, +20 HU sphere at (0, -34, -10) mm, 120 kVp two-pass BHC, I0 = 3.0e5",
                "core": "r <= 4.5 mm in 3D after 2.25 mm erosion; identical for both references",
                "shell_3d": "9.5-16.0 mm 3D shell in eroded parenchyma",
                "ring_2d": f"9.0-12.0 mm annulus on the slice nearest z = -10 mm (z = {closed[0]['ring_slice_z_mm']} mm)",
                "cnr": "|mean(core) - mean(reference)| / SD(reference) within one noisy image (noise plus artifact)",
                "realizations": "eval_p0 d14_c20_anchor draws 0-3 at each angle; all methods and both references share each image",
                "summary": "draws averaged within each angle, then mean, sample SD and range over 8 angles"},
            "voxels": closed[0]["roi_voxels"],
            "noisy": summarize_hemorrhage(runs), "noiseless": summarize_hemorrhage(clean), "noisy_runs": runs},
        "slab_vs_full": closed[0]["slab_vs_full"],
        "cache_checks": {n: p["cache_checks"] for n, p in parts.items() if "cache_checks" in p},
        "provenance": {n: {k: p[k] for k in meta} for n, p in parts.items()},
    }


def run_fp32_recheck(args: argparse.Namespace) -> dict[str, Any] | None:
    """Compute the selected missing parts; return the final report once all 17 exist."""
    selected = [n for n in PARTS if any(fnmatch.fnmatch(n, pattern) for pattern in args.parts)]
    if not selected:
        raise SystemExit(f"--parts {args.parts} matches none of {list(PARTS)}")
    fingerprint = code_fingerprint(args.manifest)
    study = Study(args)
    for name in selected:
        if load_part(study.parts_dir, name, fingerprint):
            logger.info("%s: already finished", name)
            continue
        logger.info("%s: start", name)
        result, arrays = PARTS[name](study)
        if name.startswith("closed_dome"):
            z = S.volume_axes("closed_dome")[0][qual_rows("closed_dome")[0]]
            result |= {"roi_voxels": {k: int(m.sum()) for k, m in study.rois.masks.items()}, "ring_slice_z_mm": float(z)}
        save_npz(study.parts_dir / f"{name}.npz", arrays)
        S.write_json_atomic(study.parts_dir / f"{name}.json", {"fingerprint": fingerprint, **result})
        logger.info("%s: done", name)
        gc.collect()
    parts = {n: load_part(study.parts_dir, n, fingerprint) for n in PARTS}
    missing = [n for n, p in parts.items() if p is None]
    if missing:
        logger.info("Still missing, run again: %s", " ".join(missing))
        return None
    arrays = {"methods": np.asarray(METHODS4)}
    for phantom in STAGE_OF:
        arrays |= truth_slices(phantom, study.physics)
    for name in PARTS:
        with np.load(study.parts_dir / f"{name}.npz", allow_pickle=False) as data:
            arrays |= {k: data[k].astype(np.float32) for k in data.files}
    save_npz(args.out_dir / "qualitative_slices_fp32.npz", arrays)
    report = assemble(parts)
    S.write_json_atomic(args.out_dir / "fp32_legacy_recheck.json", report)
    return report


# ---------------------------------------------------------------------------
# 5. rebuild-qual-truth (CPU)
# ---------------------------------------------------------------------------


def matched_patches(phantom: str, site_id: str, cache: Any, slices: Any, physics: H.PhysicsModel) -> dict[str, np.ndarray]:
    """Noiseless 120 kVp patches without and with the target on the displayed slice of one site.

    Both come from the production cache at the gallery angle, so their difference is the isolated
    signal of each method. The lesion-free patch must be the one shown in the gallery slice.
    """
    index, key = S.patch_index(S.SITES[site_id].center_xyz_mm, phantom), phase_key(phantom, 0)
    k, lesion = S.PATCH_NZ // 2, S.Lesion(6.0, 10.0, QUAL_TAG)
    z, y, x = index.z_mm[k:k + 1], index.y_mm, index.x_mm
    for name, axis in (("z", index.z_mm), ("y", y), ("x", x)):
        if not np.array_equal(cache[f"{name}_patch_mm__{site_id}"], axis):
            raise ValueError(f"{site_id}: the cached {name} axis is not the patch axis")
    h0, h1 = (cache[f"bhc120_{name}"][:, k] for name in (f"h0__{site_id}", f"h1__{site_id}__{QUAL_TAG}"))
    row = int(np.flatnonzero(slices[f"{phantom}__z_mm"] == z[0])[0])
    shown = slices[f"{key}__noiseless_h0"][:, row, index.iy0:index.iy0 + y.size, index.ix0:index.ix0 + x.size]
    if not np.array_equal(shown, h0):
        raise ValueError(f"{site_id}: the cached patch is not the region shown in the gallery slice")
    truth = {"h0": S.ground_truth_hu(phantom, z, y, x, physics)[0],
             f"h1__{QUAL_TAG}": S.ground_truth_hu(phantom, z, y, x, physics, center=S.SITES[site_id].center_xyz_mm, lesion=lesion)[0]}
    return {f"{phantom}__patch__{site_id}__x_mm": x, f"{phantom}__patch__{site_id}__y_mm": y, f"{phantom}__patch__{site_id}__z_mm": z,
            **{f"{phantom}__patch__{site_id}__truth_{name}": v for name, v in truth.items()},
            f"{key}__patch__{site_id}__noiseless_h0": h0, f"{key}__patch__{site_id}__noiseless_h1__{QUAL_TAG}": h1}


def rebuild_qual_truth(npz_path: Path, cache_root: Path, manifest: Path, out: Path, extra: tuple[Path, ...] = ()) -> dict[str, float]:
    """Write ``out`` and return the largest HU change of every truth array.

    ``extra`` adds slices of newly computed parts; whatever they share with the file must be identical.
    """
    if out.exists():
        raise SystemExit(f"{out} exists; existing slice files are never replaced")
    physics, change = H.build_physics_model(), {}
    with np.load(npz_path, allow_pickle=False) as old:
        arrays = {k: old[k] for k in old.files}
    if tuple(arrays["methods"]) != METHODS4:
        raise ValueError(f"Method order {tuple(arrays['methods'])} differs from {METHODS4}")
    for phantom, stage in STAGE_OF.items():
        for name, new in truth_slices(phantom, physics).items():
            if "__truth_" in name:
                change[name] = float(np.abs(new.astype(np.float64) - arrays[name]).max())
            elif not np.array_equal(arrays[name], new):
                raise ValueError(f"{name} differs from the reconstruction grid")
            arrays[name] = new
        with np.load(cache_root / load_conditions(manifest, stage)[0].directory / "noiseless_phi0.npz", allow_pickle=False) as cache:
            for site_id in PATCH_SITES[phantom]:
                arrays |= matched_patches(phantom, site_id, cache, arrays, physics)
    for part in extra:
        with np.load(part, allow_pickle=False) as data:
            for k in data.files:
                if k in arrays and not np.array_equal(arrays[k], data[k]):
                    raise ValueError(f"{part}: {k} differs from the existing reconstruction")
                arrays[k] = data[k].astype(np.float32)
    save_npz(out, arrays)
    return change


# ---------------------------------------------------------------------------
# 6. render-qual-figures and render-truth-comparison (CPU)
# ---------------------------------------------------------------------------

FIGURE_STEMS = {"closed_dome": "fig0_closed_dome_qualitative", "forbild": "figS1_forbild_qualitative", "crops": "figS2_lesion_crops_noiseless"}
PHANTOM_NAMES = {"closed_dome": "Closed-Dome", "forbild": "FORBILD"}
COMPARISON_STEM = "fig_v20_vs_v21_gt_comparison"
WINDOW_HU, ERROR_HU, SIGNAL_HU, CHANGE_HU = (-20.0, 100.0), (-30.0, 30.0), (-2.0, 12.0), (-600.0, 600.0)
# Scale name: (colour map, limits, colour bar ticks, colour bar label, limits may be exceeded)
SCALES = {
    "image": ("gray", WINDOW_HU, (-20, 0, 20, 40, 60, 80, 100), "HU", True),
    "error": ("RdBu_r", ERROR_HU, (-30, -15, 0, 15, 30), "Error (HU)", True),
    "signal": ("viridis", SIGNAL_HU, (-2, 0, 2, 4, 6, 8, 10, 12), "Lesion present minus absent (HU)", False),
    "change": ("PuOr_r", CHANGE_HU, (-600, -300, 0, 300, 600), "Change (HU)", True),
}
ZOOM, ZOOM_BOX_MM = 2.0, 36.0
INSET_COLOR = "#F0E442"
# Sign of the per-site center-surround AUC difference, FS-Hybrid minus WFBP, at d6_c10 in
# results/auc_details.csv; every 95 % interval excludes zero.
FAVORS_HYBRID = ("S4_sup_pf_left", "S5_sup_pf_right")
FAVORS_WFBP = ("S0_interpetrous_anchor", "S1_interpetrous_ant", "S2_lat_cereb_left", "S3_lat_cereb_right")
SITE_COLORS = {**dict.fromkeys(FAVORS_HYBRID, "#56B4E9"), **dict.fromkeys(FAVORS_WFBP, "#E69F00")}
LABEL_DX = {"S1_interpetrous_ant": -1, "S2_lat_cereb_left": -1, "S4_sup_pf_left": -1, "F0_skullbase_left": -1}  # label left of the circle
OFF_PLANE = (0, (2.2, 1.4))  # dash pattern of sites whose centre lies outside the displayed slice
MINUS = "\N{MINUS SIGN}"


@dataclasses.dataclass(frozen=True)
class Row:
    """One figure row of full slices: the four method images and the matching view of the truth."""

    label: str
    data: str            # npz key suffix after the phase, or "error"
    z: int               # index of the displayed slice
    sites: tuple[str, ...] = ()
    inset: bool = False
    truth_zoom: bool = False  # enlarge the truth around the sites instead of repeating it


def z_text(z_mm: float) -> str:
    """Height of a displayed slice as stored with the arrays, never the nominal site height."""
    return f"z = {z_mm:+.3f} mm".replace("-", MINUS)


def on_plane(site_id: str, z_mm: float) -> bool:
    """Whether the centre of a site lies within the voxel depth of the displayed slice."""
    return abs(S.SITES[site_id].center_xyz_mm[2] - z_mm) <= 0.5 * S.VOXEL_MM


def head_box(truth: np.ndarray, x: np.ndarray, y: np.ndarray, margin_mm: float = 4.0) -> tuple[float, float, float, float]:
    """``(x0, x1, y0, y1)`` of the head in any displayed slice, plus a margin."""
    inside = (truth > -900.0).any(axis=0)
    xs, ys = x[inside.any(axis=0)], y[inside.any(axis=1)]
    return (max(xs[0] - margin_mm, x[0]), min(xs[-1] + margin_mm, x[-1]),
            max(ys[0] - margin_mm, y[0]), min(ys[-1] + margin_mm, y[-1]))


def pixel_extent(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    half = 0.5 * S.VOXEL_MM
    return x[0] - half, x[-1] + half, y[0] - half, y[-1] + half


def lesion_crops(npz: Any, phantom: str, site_id: str) -> dict[str, Any]:
    """Matched noiseless patches of one site, truth first, then the four methods.

    ``signal`` subtracts two noiseless images of the same scan. Positions are verified on the source
    arrays: the lesion-free patches must be cut-outs of the displayed slice, and the signal must lie
    within the target radius of the site.
    """
    head, key = f"{phantom}__patch__{site_id}__", f"{phase_key(phantom, 0)}__patch__{site_id}__"
    if f"{head}truth_h0" not in npz:
        raise ValueError(f"{site_id}: no matched patches in this file; write it with rebuild-qual-truth")
    x, y, z = (npz[f"{head}{a}_mm"] for a in "xyz")
    absent = np.concatenate([npz[f"{head}truth_h0"][None], npz[f"{key}noiseless_h0"]])
    present = np.concatenate([npz[f"{head}truth_h1__{QUAL_TAG}"][None], npz[f"{key}noiseless_h1__{QUAL_TAG}"]])
    row = int(np.flatnonzero(npz[f"{phantom}__z_mm"] == z[0])[0])
    iy, ix = (int(np.flatnonzero(npz[f"{phantom}__{a}_mm"] == v[0])[0]) for a, v in (("y", y), ("x", x)))
    full = np.concatenate([npz[f"{phantom}__truth_h0"][None, row], npz[f"{phase_key(phantom, 0)}__noiseless_h0"][:, row]])
    if not np.array_equal(full[:, iy:iy + y.size, ix:ix + x.size], absent):
        raise ValueError(f"{site_id}: the lesion-free patch is not a cut-out of the displayed slice")
    signal = present.astype(np.float64) - absent
    cx, cy, _ = S.SITES[site_id].center_xyz_mm
    outside = np.hypot(*np.meshgrid(x - cx, y - cy)) > 3.0
    if np.abs(signal[:, outside]).max() >= 0.75 * signal.max(axis=(1, 2)).min():
        raise ValueError(f"{site_id}: the lesion signal is not centred on the site")
    return {"x": x, "y": y, "z_mm": float(z[0]), "center": (cx, cy), "absent": absent, "present": present, "signal": signal}


class _Page:
    """Axes on a page measured in millimetres from the upper left corner, with the shared display scales."""

    def __init__(self, width: float, height: float) -> None:
        import matplotlib.pyplot as plt

        self.width, self.height = width, height
        self.fig = plt.figure(figsize=(width / 25.4, height / 25.4))

    def text(self, x: float, top: float, s: str, **kw: Any) -> None:
        self.fig.text(x / self.width, 1 - top / self.height, s, **{"va": "center", "fontsize": 6.5, "linespacing": 1.25, **kw})

    def axes(self, x: float, top: float, w: float, h: float) -> Any:
        return self.fig.add_axes((x / self.width, 1 - (top + h) / self.height, w / self.width, h / self.height))

    @staticmethod
    def show(ax: Any, image: np.ndarray, extent: tuple[float, ...], scale: str) -> Any:
        cmap, (lo, hi), *_ = SCALES[scale]
        im = ax.imshow(image, origin="lower", extent=extent, interpolation="none", cmap=cmap, vmin=lo, vmax=hi)
        ax.set(xticks=[], yticks=[])
        ax.spines[:].set(visible=True, color="#BBBBBB", linewidth=0.4)
        return im

    def colorbar(self, im: Any, scale: str, x: float, top: float, h: float) -> None:
        _, _, ticks, label, exceeds = SCALES[scale]
        bar = self.fig.colorbar(im, cax=self.axes(x, top, 2.0, h), extend="both" if exceeds else "neither", extendfrac=0.04)
        bar.set_label(label, labelpad=1.5)
        bar.set_ticks(ticks, labels=[str(t).replace("-", MINUS) for t in ticks])
        bar.outline.set_linewidth(0.4)

    def crop_row(self, crops: dict[str, Any], kind: str, lefts: list[float], top: float, tile: float, scale_bar: bool) -> Any:
        """Truth and methods of one site. Edge ticks point at the lesion centre and stay clear of it."""
        extent, (cx, cy) = pixel_extent(crops["x"], crops["y"]), crops["center"]
        for c, (image, left) in enumerate(zip(crops[kind], lefts)):
            ax = self.axes(left, top, tile, tile)
            im = self.show(ax, image, extent, "signal" if kind == "signal" else "image")
            tick = {"color": INSET_COLOR, "lw": 0.9, "solid_capstyle": "butt"}
            ax.plot([extent[0], extent[0] + 2.0], [cy, cy], **tick)
            ax.plot([cx, cx], [extent[3], extent[3] - 2.0], **tick)
            ax.set(xlim=extent[:2], ylim=extent[2:])
            if scale_bar and c == 0:
                ax.plot([extent[0] + 1.5, extent[0] + 11.5], [extent[2] + 1.5] * 2, color="white", lw=1.4, solid_capstyle="butt")
                ax.text(extent[0] + 1.5, extent[2] + 2.2, "10 mm", color="white", fontsize=5.5, ha="left", va="bottom")
        return im


def column_titles() -> list[str]:
    from observer_stats import figures as F

    return ["Ground truth", *(F.LABELS[m] for m in METHODS4)]


def _slice_figure(npz: Any, phantom: str, rows: tuple[Row, ...], crop_sites: tuple[str, ...], zoom_center: tuple[float, float],
                  legend: tuple[tuple[str, Any, str], ...], out_dir: Path) -> list[Path]:
    """Lesion-free full slices, followed by one row of lesion-present patches for every entry of ``crop_sites``."""
    from observer_stats import figures as F  # same typography, method names and deterministic writer
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    x, y, z, truth = (npz[f"{phantom}__{name}"] for name in ("x_mm", "y_mm", "z_mm", "truth_h0"))
    key, extent = phase_key(phantom, 0), pixel_extent(x, y)
    clean = npz[f"{key}__noiseless_h0"]
    x0, x1, y0, y1 = head_box(truth, x, y)
    crops = [lesion_crops(npz, phantom, s) for s in crop_sites]

    # millimetre layout
    left, right, top, gap, width, line = 11.0, 14.5, 5.5, 1.0, 180.0, 3.6
    tile_w = (width - left - right - 4 * gap) / 5
    tile_h = tile_w * (y1 - y0) / (x1 - x0)
    lefts = [left + c * (tile_w + gap) for c in range(5)]
    crop_top = top + len(rows) * (tile_h + gap) + 1.0
    legend_top = crop_top - 2.0 * gap if not crops else crop_top + len(crops) * (tile_w + gap) - gap
    height = legend_top + 1.2 + line * -(-len(legend) // 2) + 0.6

    with plt.rc_context(F._style()):
        page = _Page(width, height)

        def mark(ax: Any, sites: tuple[str, ...], z_mm: float) -> None:
            for s in sites:
                cx, cy, _ = S.SITES[s].center_xyz_mm
                color, side = SITE_COLORS.get(s, F.INK), LABEL_DX.get(s, 1)
                ax.add_patch(Circle((cx, cy), 3.0, fill=False, ec=color, lw=0.8, ls="-" if on_plane(s, z_mm) else OFF_PLANE))
                ax.annotate(s[:2], (cx + 3.0 * side, cy), xytext=(1.2 * side, 0), textcoords="offset points", color=color, fontsize=6,
                            fontweight="bold", ha="left" if side > 0 else "right", va="center_baseline")

        def inset(ax: Any, image: np.ndarray) -> None:
            cx, cy, h = *zoom_center, 0.5 * ZOOM_BOX_MM
            side = ZOOM * ZOOM_BOX_MM
            ax.add_patch(Rectangle((cx - h, cy - h), 2 * h, 2 * h, fill=False, ec=INSET_COLOR, lw=0.6, ls=(0, (2, 1.2))))
            low = cy > 0.5 * (y0 + y1)  # opposite end of the head from the zoomed region
            sub = ax.inset_axes((x1 - side - 1.5, y0 + 1.5 if low else y1 - side - 1.5, side, side), transform=ax.transData)
            page.show(sub, image, extent, "image")
            sub.set(xlim=(cx - h, cx + h), ylim=(cy - h, cy + h))
            sub.spines[:].set(color=INSET_COLOR, linewidth=0.8)
            sub.text(0.04, 0.96, "2×", transform=sub.transAxes, color=INSET_COLOR, fontsize=6, va="top",
                     bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.7, "pad": 0.8})

        for x_mm, name in zip(lefts, column_titles()):
            page.text(x_mm + 0.5 * tile_w, 0.6 * top, name, ha="center", fontsize=7)

        bars: list[tuple[Any, str, float, float]] = []  # image, scale, top, bottom

        def add_bar(im: Any, scale: str, a: float, b: float) -> None:
            if bars and bars[-1][1] == scale:  # neighbouring rows with one scale share a bar
                a = bars.pop()[2]
            bars.append((im, scale, a, b))

        for r, row in enumerate(rows):
            y_top = top + r * (tile_h + gap)
            error = row.data == "error"
            images = clean[:, row.z] - truth[row.z] if error else npz[f"{key}__{row.data}"][:, row.z]
            page.text(1.0, y_top + 2.4, "abcdef"[r], fontsize=8, fontweight="bold")
            page.text(6.8, y_top + 0.5 * tile_h, f"{row.label}\n{z_text(z[row.z])}", rotation=90, ha="center")
            for c, image in enumerate([truth[row.z], *images]):
                ax = page.axes(lefts[c], y_top, tile_w, tile_h)
                scale = "error" if error and c > 0 else "image"
                im = page.show(ax, image, extent, scale)
                ax.set(xlim=(x0, x1), ylim=(y0, y1))
                if c == 0:
                    if row.truth_zoom:  # half the field of view, centred on the sites
                        hx, hy = 0.5 * (x1 - x0) / ZOOM, 0.5 * (y1 - y0) / ZOOM
                        ax.set(xlim=(zoom_center[0] - hx, zoom_center[0] + hx), ylim=(zoom_center[1] - hy, zoom_center[1] + hy))
                        ax.text(0.03, 0.97, "2×", transform=ax.transAxes, color="white", fontsize=6, va="top")
                    mark(ax, row.sites, float(z[row.z]))
                    if r == 0:
                        ax.plot([x0 + 5, x0 + 55], [y0 + 5] * 2, color="white", lw=1.4, solid_capstyle="butt")
                        ax.text(x0 + 5, y0 + 7.5, "50 mm", color="white", fontsize=5.5, ha="left", va="bottom")
                if row.inset:
                    inset(ax, image)
            add_bar(im, scale, y_top, y_top + tile_h)
        for r, (site, crop) in enumerate(zip(crop_sites, crops)):
            y_top = crop_top + r * (tile_w + gap)
            page.text(1.0, y_top + 2.4, "abcdef"[len(rows) + r], fontsize=8, fontweight="bold")
            page.text(6.8, y_top + 0.5 * tile_w, f"{site[:2]}: lesion present\n{z_text(crop['z_mm'])}", rotation=90, ha="center")
            add_bar(page.crop_row(crop, "present", lefts, y_top, tile_w, r == 0), "image", y_top, y_top + tile_w)
        for im, scale, a, b in bars:
            page.colorbar(im, scale, width - right + 1.8, a + 3.0, b - a - 6.0)
        _legend(page.fig, legend, 0.3 / height)
        return F._save(page.fig, out_dir, FIGURE_STEMS[phantom])


def _crop_figure(npz: Any, out_dir: Path) -> list[Path]:
    """Lesion absent, lesion present and their difference at S0, F0 and F1 on two scales shared by all panels."""
    from observer_stats import figures as F
    import matplotlib.pyplot as plt

    sites = [(phantom, site) for phantom, names in PATCH_SITES.items() for site in names]
    kinds = (("absent", "Lesion\nabsent"), ("present", "Lesion\npresent"), ("signal", "Present\nminus absent"))
    left, right, top, gap, block_gap, tile = 22.0, 15.0, 5.5, 0.8, 3.0, 21.0
    lefts = [left + c * (tile + gap) for c in range(5)]
    block = 3 * tile + 2 * gap
    width, height = lefts[-1] + tile + right, top + 3 * block + 2 * block_gap + 0.6
    with plt.rc_context(F._style()):
        page = _Page(width, height)
        for x_mm, name in zip(lefts, column_titles()):
            page.text(x_mm + 0.5 * tile, 0.6 * top, name, ha="center", fontsize=6)
        for b, (phantom, site) in enumerate(sites):
            crops, y_top = lesion_crops(npz, phantom, site), top + b * (block + block_gap)
            page.text(1.0, y_top + 2.4, "abc"[b], fontsize=8, fontweight="bold")
            page.text(6.5, y_top + 0.5 * block, f"{site[:2]}, {PHANTOM_NAMES[phantom]}\n{z_text(crops['z_mm'])}", rotation=90, ha="center", fontsize=7)
            for r, (kind, label) in enumerate(kinds):
                row_top = y_top + r * (tile + gap)
                page.text(16.0, row_top + 0.5 * tile, label, rotation=90, ha="center")
                im = page.crop_row(crops, kind, lefts, row_top, tile, b == r == 0)
                if b == 0 and r == 0:
                    page.colorbar(im, "image", lefts[-1] + tile + 1.8, top + 4.0, block + block_gap)
                if b == 2 and r == 2:
                    page.colorbar(im, "signal", lefts[-1] + tile + 1.8, y_top - 4.0, block)
        return F._save(page.fig, out_dir, FIGURE_STEMS["crops"])


def _legend(fig: Any, entries: tuple[tuple[str, Any, str], ...], y: float) -> None:
    """Two-column legend of ``(colour, line style, text)``; every entry is a circle, or an edge tick for style None."""
    from matplotlib.legend_handler import HandlerPatch
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    def draw(legend: Any, orig_handle: Any, xdescent: float, ydescent: float, width: float, height: float, fontsize: float) -> Any:
        return Circle((0.5 * width - xdescent, 0.5 * height - ydescent), 2.3)

    handles = [Line2D([], [], color=color, lw=0.9) if ls is None else Circle((0, 0), fill=False, ec=color, lw=0.9, ls=ls) for color, ls, _ in entries]
    fig.legend(handles, [text for *_, text in entries], handler_map={Circle: HandlerPatch(patch_func=draw)}, loc="lower center",
               bbox_to_anchor=(0.5, y), ncol=2, handlelength=1.6, handletextpad=0.4, borderaxespad=0, borderpad=0, labelspacing=0.5)


def _site_entries(npz: Any) -> dict[str, tuple[tuple[str, Any, str], ...]]:
    """Legend of the Closed-Dome and of the FORBILD slice figure."""
    z = float(npz["closed_dome__z_mm"][0])
    (off,) = {S.SITES[s].center_xyz_mm[2] for s in FAVORS_WFBP if not on_plane(s, z)}
    return {"closed_dome": ((SITE_COLORS[FAVORS_WFBP[0]], "-", "S0–S3: center-surround AUC higher with WFBP"),
                            ("#222222", "-", "Solid: site center on the displayed slice"),
                            (SITE_COLORS[FAVORS_HYBRID[0]], "-", "S4, S5: center-surround AUC higher with FS-Hybrid"),
                            ("#222222", (0, (1.6, 1.0)), f"Dashed: off-plane projection, site center at z = {MINUS}{abs(off):.0f} mm")),
            "forbild": (("#222222", "-", "F0, F1: separate test locations, one lesion per scan; no lesion in a–c"),
                        (INSET_COLOR, None, "Edge ticks in d, e: lesion center"))}


def render_qual_figures(npz_path: Path, out_dir: Path) -> list[Path]:
    """Closed-Dome main figure, FORBILD supplement figure and matched lesion crops, all at a 0 degree starting angle."""
    with np.load(npz_path, allow_pickle=False) as file:
        npz = {k: file[k] for k in file.files if "phi180" not in k}
    if tuple(npz["methods"]) != METHODS4:
        raise ValueError(f"Method order {tuple(npz['methods'])} differs from {METHODS4}")
    closed = (
        Row("Noiseless, lesion absent", "noiseless_h0", 0, FAVORS_WFBP),
        Row("Error, lesion absent", "error", 0, FAVORS_WFBP, truth_zoom=True),
        Row("Error, lesion absent", "error", 1, FAVORS_HYBRID),
        Row("Noisy, lesion absent", "noisy_h0__d0000", 0, inset=True),
    )
    pair = tuple(s.site_id for s in S.FORBILD_SITES)
    forbild = (
        Row("Noiseless, lesion absent", "noiseless_h0", 0, pair),
        Row("Error, lesion absent", "error", 0, pair, truth_zoom=True),
        Row("Noisy, lesion absent", "noisy_h0__d0000", 0, inset=True),
    )
    legend = _site_entries(npz)
    return [*_slice_figure(npz, "closed_dome", closed, (), S.ANCHOR[0].center_xyz_mm[:2], legend["closed_dome"], Path(out_dir)),
            *_slice_figure(npz, "forbild", forbild, pair, (0.0, S.FORBILD_SITES[0].center_xyz_mm[1]), legend["forbild"], Path(out_dir)),
            *_crop_figure(npz, Path(out_dir))]


def truth_change(old: np.ndarray, new: np.ndarray) -> tuple[int, float]:
    """Number of changed pixels and the largest absolute change in HU."""
    d = np.abs(new.astype(np.float64) - old)
    return int((d > 0).sum()), float(d.max())


def render_truth_comparison(old_path: Path, new_path: Path, out_dir: Path) -> list[Path]:
    """Closed-Dome truth and error maps before and after the repair of the averaging depth, and their change."""
    from observer_stats import figures as F
    import matplotlib.pyplot as plt

    key, shown = f"{phase_key('closed_dome', 0)}__noiseless_h0", ("helical_wfbp", "fs_hybrid")
    with np.load(old_path, allow_pickle=False) as a, np.load(new_path, allow_pickle=False) as b:
        x, y, z = (b[f"closed_dome__{axis}_mm"] for axis in "xyz")
        for name in ("methods", "closed_dome__x_mm", "closed_dome__y_mm", "closed_dome__z_mm", key):
            if not np.array_equal(a[name], b[name]):
                raise ValueError(f"{name} differs between the files; only the truth may change")
        truth, clean = [f["closed_dome__truth_h0"] for f in (a, b)], b[key]
    names = {"truth": "Ground truth", **{m: f"{F.LABELS[m]} error" for m in shown}}
    x0, x1, y0, y1 = head_box(truth[1], x, y)
    left, right, top, gap, block_gap, width = 8.0, 15.0, 13.5, 0.8, 3.5, 180.0
    tile_w = (width - left - right - 4 * gap - block_gap) / 6
    tile_h = tile_w * (y1 - y0) / (x1 - x0)
    height = top + 3 * tile_h + 2 * gap + 0.6
    with plt.rc_context(F._style()):
        page = _Page(width, height)
        for i, what in enumerate(("sphenoid sinus", "petrous bones")):
            lefts = [left + i * (3 * tile_w + 2 * gap + block_gap) + c * (tile_w + gap) for c in range(3)]
            n, worst = truth_change(truth[0][i], truth[1][i])
            page.text(lefts[0], 2.2, "ab"[i], fontsize=8, fontweight="bold")
            page.text(lefts[0] + 3.5, 2.2, f"{z_text(z[i])}: false {what} removed", fontsize=7)
            page.text(lefts[0] + 3.5, 6.2, f"{n:,} of {truth[0][i].size:,} pixels changed, largest change {worst:.1f} HU", fontsize=6)
            for x_mm, title in zip(lefts, ("v2.0, 12 mm depth", f"v2.1, {S.VOXEL_MM:g} mm depth", f"v2.1 {MINUS} v2.0")):
                page.text(x_mm + 0.5 * tile_w, 11.0, title, ha="center")
            for r, (name, label) in enumerate(names.items()):
                y_top = top + r * (tile_h + gap)
                before, after = (t[i] if name == "truth" else clean[METHODS4.index(name), i] - t[i] for t in truth)
                if i == 0:
                    page.text(4.0, y_top + 0.5 * tile_h, label, rotation=90, ha="center")
                for c, image in enumerate((before, after, after.astype(np.float64) - before)):
                    ax = page.axes(lefts[c], y_top, tile_w, tile_h)
                    scale = "change" if c == 2 else "image" if name == "truth" else "error"
                    im = page.show(ax, image, pixel_extent(x, y), scale)
                    ax.set(xlim=(x0, x1), ylim=(y0, y1))
                    if i == 1 and (r, c) in ((0, 0), (1, 0), (2, 2)):
                        page.colorbar(im, scale, width - right + 1.8, y_top + 2.0, tile_h - 4.0)
        return F._save(page.fig, Path(out_dir), COMPARISON_STEM)


# ---------------------------------------------------------------------------
# 7. Command line
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="FP32 verification and qualitative figures")
    sub = ap.add_subparsers(dest="command", required=True)
    for name, text in (("h100-parity", "slab against full volume at 270 degrees on an H100"),
                       ("fp32-qual-and-legacy", "FP32 slices, RMSE, slice profile and shell-against-ring comparison")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--cache-root", type=Path, default=Path(DEFAULT_CACHE_ROOT))
        p.add_argument("--v12-root", type=Path, default=Path(P.DEFAULT_V12_ROOT))
        p.add_argument("--manifest", type=Path, default=_paths.STUDY_ROOT / "manifest_frozen.json")
        p.add_argument("--device", default="cuda")
        if name == "h100-parity":
            p.add_argument("--allow-other-gpu", action="store_true", help="run the same check on another GPU type")
        else:
            p.add_argument("--parts", nargs="+", default=["*"], help="part names or patterns, e.g. 'closed_dome_phi[0-3]' ssp")
    p = sub.add_parser("rebuild-qual-truth", help="new slice file with the truth evaluated again, on the CPU")
    p.add_argument("--npz", type=Path, required=True, help="existing qualitative_slices_fp32.npz (only read)")
    p.add_argument("--cache-root", type=Path, default=Path(DEFAULT_CACHE_ROOT))
    p.add_argument("--manifest", type=Path, default=_paths.STUDY_ROOT / "manifest_frozen.json")
    p.add_argument("--extra-part", type=Path, nargs="*", default=[], help="finished _parts/*.npz of fp32-qual-and-legacy to add")
    p.add_argument("--out", type=Path, required=True, help="new file, must not exist")
    p = sub.add_parser("render-qual-figures", help="draw the three image figures on the CPU")
    p.add_argument("--npz", type=Path, required=True, help="slice file written by rebuild-qual-truth")
    p.add_argument("--out-dir", type=Path, required=True)
    p = sub.add_parser("render-truth-comparison", help="draw truth and error maps before and after the repair")
    p.add_argument("--old", type=Path, required=True, help="slice file before rebuild-qual-truth")
    p.add_argument("--new", type=Path, required=True, help="slice file written by rebuild-qual-truth")
    p.add_argument("--out-dir", type=Path, required=True)
    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.command == "render-qual-figures":
        for path in render_qual_figures(args.npz, args.out_dir):
            print(path)
    elif args.command == "render-truth-comparison":
        for path in render_truth_comparison(args.old, args.new, args.out_dir):
            print(path)
    elif args.command == "rebuild-qual-truth":
        print(json.dumps(rebuild_qual_truth(args.npz, args.cache_root, args.manifest, args.out, tuple(args.extra_part)), indent=2))
    elif args.command == "h100-parity":
        report = run_h100_parity(args)
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
    else:
        report = run_fp32_recheck(args)
        print("complete" if report else "incomplete: submit again or run the remaining parts")


if __name__ == "__main__":
    main()
