"""Fixed-template 2D observers, the ROI-cache loader, and the per-image score table.

All observers are linear, use one template for every reconstruction method, and
score the central axial slice as ``sum(w * (patch - nominal_bg_hu))``.  There is
no per-image normalization, absolute value, fitted threshold, or artifact
subtraction.

H0 rows
-------
A shared H0 volume has no lesion, but its score depends on the template applied.
Each H0 patch is therefore scored once per target tag evaluated at that site;
``lesion_tag``, ``diameter_mm`` and ``contrast_hu`` of an H0 row name the target
task whose template was applied, and ``class_label``/``is_shared_h0`` mark it as
signal-absent.
"""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from .io_utils import read_json, write_rows

METHODS4: tuple[str, ...] = (
    "helical_wfbp",
    "helical_wfbp_ssp_matched",
    "exact_1pi_apodized",
    "fs_hybrid",
)
STAGES: tuple[str, ...] = (
    "pilot", "eval_p0", "eval_anchor", "eval_forbild", "eval_64row", "eval_factorial",
)
NOMINAL_BG_HU = {"closed_dome": 35.0, "forbild": 50.0}

PATCH_N = 32
PATCH_NZ = 5
CENTRAL_SLICE = 2
PIXEL_MM = 0.75
SUBPIXELS = 16

RING_INNER_OFFSET_MM = 2.0
RING_OUTER_OFFSET_MM = 5.0

# Eye filter of AAPM TG-233.
EYE_EXPONENT = 1.3
EYE_C_DEG2 = 0.040625
EYE_VIEW_MM = 500.0
EYE_MAGNIFICATION = 1.0
EYE_FFT_N = 64

SCORE_COLUMNS: tuple[str, ...] = (
    "stage", "phantom", "protocol", "phi_idx", "phi0_deg", "site_id", "lesion_tag",
    "diameter_mm", "contrast_hu", "class_label", "draw_idx", "noise_family_id",
    "is_shared_h0", "method", "score_npw", "score_cs", "score_npwe",
    "local_patch_mean_hu", "local_patch_sd_hu", "target_core_mean_hu",
    "bg_ring_mean_hu", "bg_ring_sd_hu", "cnr_signed",
)
OBSERVER_COLUMNS = ("score_npw", "score_cs", "score_npwe")
METRIC_COLUMNS = SCORE_COLUMNS[14:]
_INT_COLUMNS = {"phi_idx", "draw_idx"}
_FLOAT_COLUMNS = {"phi0_deg", "diameter_mm", "contrast_hu", *METRIC_COLUMNS}


class CacheIntegrityError(ValueError):
    """A cached ROI file or score table violates the file layout."""


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

def slice_radius_mm(radius_mm: float, z_slice_mm: float, cz_mm: float) -> float:
    """Radius of the sphere's cross-section in the plane ``z = z_slice_mm``."""
    return math.sqrt(max(radius_mm**2 - (z_slice_mm - cz_mm) ** 2, 0.0))


def _spacing(coord: np.ndarray, name: str) -> float:
    coord = np.asarray(coord, dtype=np.float64)
    steps = np.diff(coord)
    if coord.ndim != 1 or coord.size < 2 or not np.allclose(steps, steps[0], atol=1e-9) or steps[0] <= 0:
        raise ValueError(f"{name} must be a uniformly increasing 1-D coordinate axis")
    return float(steps.mean())


def area_weighted_annulus(
    x_mm: np.ndarray, y_mm: np.ndarray, cx: float, cy: float,
    r_outer: float, r_inner: float = 0.0, *, subpixels: int = SUBPIXELS,
) -> np.ndarray:
    """Fraction of every pixel covered by ``r_inner <= r <= r_outer`` (a disk when ``r_inner == 0``).

    Coverage is the mean of a deterministic ``subpixels x subpixels`` grid of
    cell-centred samples.  Output is ``(y, x)`` ordered.
    """
    dx, dy = _spacing(x_mm, "x_mm"), _spacing(y_mm, "y_mm")
    offsets = (np.arange(subpixels) + 0.5) / subpixels - 0.5
    xs = (np.asarray(x_mm, float)[:, None] + offsets * dx).ravel() - cx
    ys = (np.asarray(y_mm, float)[:, None] + offsets * dy).ravel() - cy
    r2 = ys[:, None] ** 2 + xs[None, :] ** 2
    inside = r2 <= r_outer**2
    if r_inner > 0:
        inside &= r2 >= r_inner**2
    return inside.reshape(len(y_mm), subpixels, len(x_mm), subpixels).mean(axis=(1, 3))


def eye_filter(f_cyc_mm: np.ndarray) -> np.ndarray:
    """TG-233 visual transfer ``rho^1.3 exp(-c rho^2)`` with ``rho`` in cyc/deg and zero DC."""
    rho = np.asarray(f_cyc_mm, float) * (EYE_VIEW_MM * math.pi / 180.0) / EYE_MAGNIFICATION
    return rho**EYE_EXPONENT * np.exp(-EYE_C_DEG2 * rho**2)


def eye_filtered_template(template: np.ndarray, pixel_mm: float) -> np.ndarray:
    """Filter a template with ``V_eye**2`` and return it on the original support.

    In the NPWE observer ``V_eye`` acts on both
    the image and the template, so the equivalent linear template on the raw image
    is ``V_eye**2 * t``: the signal term carries ``V_eye**2`` and the noise term
    ``V_eye**4``.

    The 32x32 template is zero-padded to 64x64 (frequency step
    ``1 / (64 * 0.75) = 0.02083 cyc/mm``, ``f = hypot(fx, fy)`` from ``fftfreq``),
    multiplied by the real, zero-phase ``V_eye(f)**2``, transformed back, and cropped
    to the original position.  Any wrapped image of the template is then at least
    33 pixels away from every retained pixel.  Cropping leaves a small nonzero
    template sum although the filter's DC gain is zero.
    """
    ny, nx = template.shape
    if max(ny, nx) * 2 > EYE_FFT_N:
        raise ValueError(f"template {template.shape} needs more than {EYE_FFT_N}-point zero padding")
    freq = np.fft.fftfreq(EYE_FFT_N, d=pixel_mm)
    gain = eye_filter(np.hypot(freq[:, None], freq[None, :])) ** 2
    padded = np.zeros((EYE_FFT_N, EYE_FFT_N))
    padded[:ny, :nx] = template
    return np.real(np.fft.ifft2(np.fft.fft2(padded) * gain))[:ny, :nx]


def _unit(template: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(template))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Template has no support on the patch")
    return template / norm


@dataclass(frozen=True)
class TemplateSet:
    """Unit-norm observer templates and measurement masks for one site and target size."""

    npw: np.ndarray
    cs: np.ndarray
    npwe: np.ndarray
    disk: np.ndarray       # area-weighted cross-section in [0, 1]
    core_mask: np.ndarray  # pixel centres with r <= max(0.65 R, R - 1.5 mm)
    ring_mask: np.ndarray  # pixel centres with R + 2 mm <= r <= R + 5 mm
    radius_mm: float
    slice_radius_mm: float
    ring_support_fraction: float  # annulus area on the patch / analytical annulus area

    def get(self, observer: str) -> np.ndarray:
        return {"score_npw": self.npw, "score_cs": self.cs, "score_npwe": self.npwe}[observer]


def build_templates(
    center_xyz_mm: Sequence[float], diameter_mm: float,
    x_patch_mm: np.ndarray, y_patch_mm: np.ndarray, z_slice_mm: float,
) -> TemplateSet:
    """Build all observer templates at the true lesion centre on the fixed patch support.

    The 14 mm target's ring reaches 12.0 mm, the patch half-width, so a centre that
    falls between pixel centres loses a sliver of ring on one side; the zero-sum
    scaling uses the ring area actually on the patch (``ring_support_fraction``).
    """
    cx, cy, cz = map(float, center_xyz_mm)
    radius = 0.5 * float(diameter_mm)
    r_slice = slice_radius_mm(radius, float(z_slice_mm), cz)
    if r_slice <= 0:
        raise ValueError(f"Slice z={z_slice_mm} mm does not intersect the target at z={cz} mm")
    x, y = np.asarray(x_patch_mm, float), np.asarray(y_patch_mm, float)
    dx, dy = _spacing(x, "x_patch_mm"), _spacing(y, "y_patch_mm")
    if (cx - r_slice < x[0] - dx / 2 or cx + r_slice > x[-1] + dx / 2
            or cy - r_slice < y[0] - dy / 2 or cy + r_slice > y[-1] + dy / 2):
        raise ValueError("Target cross-section extends beyond the patch support")
    r_in, r_out = radius + RING_INNER_OFFSET_MM, radius + RING_OUTER_OFFSET_MM

    disk = area_weighted_annulus(x, y, cx, cy, r_slice)
    ring = area_weighted_annulus(x, y, cx, cy, r_out, r_in)
    npwe = _unit(eye_filtered_template(disk, dx))
    if float(np.sum(npwe * disk)) < 0:
        npwe = -npwe
    r = np.hypot(y[:, None] - cy, x[None, :] - cx)
    return TemplateSet(
        npw=_unit(disk),
        cs=_unit(disk / disk.sum() - ring / ring.sum()),
        npwe=npwe,
        disk=disk,
        core_mask=r <= max(0.65 * radius, radius - 1.5),
        ring_mask=(r >= r_in) & (r <= r_out),
        radius_mm=radius,
        slice_radius_mm=r_slice,
        ring_support_fraction=float(ring.sum() * dx * dy / (math.pi * (r_out**2 - r_in**2))),
    )


def apply_template(patches: np.ndarray, template: np.ndarray, nominal_bg_hu: float) -> np.ndarray:
    """``sum(w * (patch - nominal_bg_hu))`` over the last two axes in float64."""
    values = np.asarray(patches, dtype=np.float64) - float(nominal_bg_hu)
    return values.reshape(*values.shape[:-2], -1) @ np.asarray(template, np.float64).ravel()


def measure_patches(patches: np.ndarray, templates: TemplateSet, nominal_bg_hu: float) -> dict[str, np.ndarray]:
    """All per-image observer scores and descriptive HU metrics for ``(..., 32, 32)`` patches."""
    p = np.asarray(patches, dtype=np.float64)
    ring = p[..., templates.ring_mask]
    core_mean = p[..., templates.core_mask].mean(axis=-1)
    ring_mean, ring_sd = ring.mean(axis=-1), ring.std(axis=-1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cnr = (core_mean - ring_mean) / ring_sd
    return {
        **{name: apply_template(p, templates.get(name), nominal_bg_hu) for name in OBSERVER_COLUMNS},
        "local_patch_mean_hu": p.mean(axis=(-2, -1)),
        "local_patch_sd_hu": p.std(axis=(-2, -1), ddof=1),
        "target_core_mean_hu": core_mean,
        "bg_ring_mean_hu": ring_mean,
        "bg_ring_sd_hu": ring_sd,
        "cnr_signed": cnr,
    }


# ---------------------------------------------------------------------------
# ROI cache
# ---------------------------------------------------------------------------

_H0_FILE = re.compile(r"noisy_H0_phi(\d+)_d(\d+)_(\d+)\.npz$")
_H1_FILE = re.compile(r"noisy_H1_(.+)_(d[\d.p]+_c-?[\d.p]+.*?)_phi(\d+)_d(\d+)_(\d+)\.npz$")
_TAG = re.compile(r"d([\d.p]+)_c(-?[\d.p]+)(?:_.*)?$")
_FAMILY = re.compile(
    r"(?P<stage>[^:]+):(?P<phantom>[^:]+):(?P<protocol>[^:]+):phi(?P<phi>\d+):"
    r"(?:H0|H1:(?P<site>[^:]+):(?P<tag>[^:]+)):d(?P<draw>\d+)$"
)


def parse_lesion_tag(tag: str) -> tuple[float, float]:
    """``d6_c10_default`` -> ``(6.0, 10.0)``; ``p`` is accepted as a decimal point."""
    match = _TAG.match(tag)
    if not match:
        raise CacheIntegrityError(f"Unrecognized lesion_tag {tag!r}")
    return float(match[1].replace("p", ".")), float(match[2].replace("p", "."))


@dataclass(frozen=True)
class Shard:
    draw_idx: np.ndarray
    seeds: np.ndarray
    families: np.ndarray
    patches: np.ndarray


class RoiCache:
    """One ``<cache_root>/<stage>/<phantom>_<protocol>/`` directory with strict integrity checks.

    ``phantom`` and ``protocol`` are read from the noise-family identifiers and must
    reproduce the directory name.  Every access re-checks methods, shapes,
    finiteness, class labels, and the agreement of file name, draw index, and family.
    """

    def __init__(self, directory: Path, stage: str) -> None:
        self.directory = Path(directory)
        if stage not in STAGES:
            raise CacheIntegrityError(f"Unknown stage {stage!r}; expected one of {STAGES}")
        self.stage = stage
        self.h0_files: dict[int, list[Path]] = {}
        self.h1_files: dict[tuple[str, str, int], list[Path]] = {}
        for path in sorted(self.directory.glob("noisy_*.npz")):
            if match := _H0_FILE.match(path.name):
                self.h0_files.setdefault(int(match[1]), []).append(path)
            elif match := _H1_FILE.match(path.name):
                self.h1_files.setdefault((match[1], match[2], int(match[3])), []).append(path)
            else:
                raise CacheIntegrityError(f"Unrecognized noisy shard name: {path.name}")
        if not self.h0_files or not self.h1_files:
            raise CacheIntegrityError(f"{self.directory} needs both H0 and H1 noisy shards")
        if orphans := {phi for _, _, phi in self.h1_files} - set(self.h0_files):
            raise CacheIntegrityError(f"H1 shards at phases {sorted(orphans)} have no H0 negatives")
        first = next(iter(self.h0_files.values()))[0]
        with np.load(first, allow_pickle=False) as data:
            fields = self._family(str(data["noise_family_ids"][0]))
        self.phantom, self.protocol = fields["phantom"], fields["protocol"]
        self._geometry: dict[tuple[str, str], tuple[np.ndarray, ...]] = {}
        if self.directory.name != f"{self.phantom}_{self.protocol}":
            raise CacheIntegrityError(
                f"Directory {self.directory.name!r} does not match family {self.phantom}_{self.protocol}"
            )

    @staticmethod
    def _family(identifier: str) -> dict[str, str]:
        match = _FAMILY.match(identifier)
        if not match:
            raise CacheIntegrityError(f"Malformed noise_family_id {identifier!r}")
        return match.groupdict()

    @property
    def phases(self) -> list[int]:
        return sorted(self.h0_files)

    @cached_property
    def targets(self) -> dict[str, list[str]]:
        """``lesion_tag -> sorted site ids`` present as H1 shards."""
        result: dict[str, set[str]] = {}
        for site, tag, _ in self.h1_files:
            result.setdefault(tag, set()).add(site)
        return {tag: sorted(sites) for tag, sites in sorted(result.items())}

    def _meta(self, path: Path) -> dict[str, Any]:
        for candidate in (path.with_suffix(".meta.json"), Path(str(path) + ".meta.json")):
            if candidate.exists():
                return read_json(candidate)
        raise CacheIntegrityError(f"Missing companion .meta.json for {path.name}")

    @cached_property
    def nominal_bg_hu(self) -> float:
        values = {
            float(self._meta(paths[0])["nominal_bg_hu"])
            for paths in (*self.h0_files.values(), *self.h1_files.values())
        }
        expected = NOMINAL_BG_HU.get(self.phantom)
        if len(values) != 1 or (expected is not None and values != {expected}):
            raise CacheIntegrityError(f"nominal_bg_hu {sorted(values)} disagrees with {self.phantom} ({expected})")
        return values.pop()

    def _load(self, paths: list[Path], key: str, cls: str, phi: int, site: str | None, tag: str | None,
              tail: tuple[int, ...]) -> Shard:
        parts: list[Shard] = []
        for path in paths:
            meta = self._meta(path)
            if tuple(meta.get("methods", ())) != METHODS4:
                raise CacheIntegrityError(f"{path.name}: methods {meta.get('methods')} != {METHODS4}")
            if bool(meta.get("is_shared_h0", cls == "H0")) != (cls == "H0"):
                raise CacheIntegrityError(f"{path.name}: is_shared_h0 disagrees with class {cls}")
            with np.load(path, allow_pickle=False) as data:
                if key not in data:
                    raise CacheIntegrityError(f"{path.name}: missing array {key!r}")
                part = Shard(
                    np.asarray(data["draw_indices"]).astype(np.int64), np.asarray(data["seeds"]),
                    np.asarray(data["noise_family_ids"]).astype(str), np.asarray(data[key]),
                )
            k = part.draw_idx.size
            if part.patches.shape != (k, len(METHODS4), *tail) or part.seeds.shape != (k,) or part.families.shape != (k,):
                raise CacheIntegrityError(f"{path.name}:{key} has shape {part.patches.shape}; expected {(k, 4, *tail)}")
            if not np.all(np.isfinite(part.patches)):
                raise CacheIntegrityError(f"{path.name}:{key} contains non-finite values")
            lo, hi = map(int, re.search(r"_d(\d+)_(\d+)\.npz$", path.name).groups())
            for draw, family in zip(part.draw_idx, part.families):
                f = self._family(family)
                expected = (self.stage, self.phantom, self.protocol, phi, site, tag, int(draw))
                found = (f["stage"], f["phantom"], f["protocol"], int(f["phi"]), f["site"], f["tag"], int(f["draw"]))
                if found != expected or not lo <= draw <= hi:
                    raise CacheIntegrityError(f"{path.name}: family {family!r} inconsistent with {expected}")
            parts.append(part)
        merged = Shard(*(np.concatenate([getattr(p, n) for p in parts])
                         for n in ("draw_idx", "seeds", "families", "patches")))
        if np.unique(merged.draw_idx).size != merged.draw_idx.size:
            raise CacheIntegrityError(f"Duplicate draws for {cls} phi{phi} {site} {tag}")
        order = np.argsort(merged.draw_idx)
        return Shard(merged.draw_idx[order], merged.seeds[order], merged.families[order], merged.patches[order])

    def h0(self, phi: int, site: str) -> Shard:
        return self._load(self.h0_files[phi], f"patch__{site}", "H0", phi, None, None, (PATCH_NZ, PATCH_N, PATCH_N))

    def h1(self, phi: int, site: str, tag: str) -> Shard | None:
        paths = self.h1_files.get((site, tag, phi))
        if not paths:
            return None
        return self._load(paths, "patch", "H1", phi, site, tag, (PATCH_NZ, PATCH_N, PATCH_N))

    def uniform_brain(self, phi: int) -> Shard | None:
        """Shared-H0 uniform-brain patches ``(K, 4, 6, 64, 64)``, or ``None`` when not cached."""
        with np.load(self.h0_files[phi][0], allow_pickle=False) as data:
            if "uniform_brain" not in data:
                return None
        return self._load(self.h0_files[phi], "uniform_brain", "H0", phi, None, None, (6, 64, 64))

    def noiseless(self, phi: int) -> dict[str, np.ndarray] | None:
        path = self.directory / f"noiseless_phi{phi}.npz"
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as data:
            return {k: np.asarray(data[k]) for k in data.files}

    @cached_property
    def noiseless_phases(self) -> list[int]:
        return sorted(int(re.search(r"phi(\d+)", p.name)[1]) for p in self.directory.glob("noiseless_phi*.npz"))

    def geometry(self, site: str, tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(center_xyz, x_patch, y_patch, z_patch)`` required to agree across every file that stores it."""
        if (site, tag) not in self._geometry:
            self._geometry[site, tag] = self._read_geometry(site, tag)
        return self._geometry[site, tag]

    def _read_geometry(self, site: str, tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        axes: dict[str, np.ndarray] = {}
        centers: list[np.ndarray] = []

        def collect(data: Any) -> None:
            for name in ("x_patch_mm", "y_patch_mm", "z_patch_mm"):
                for key in (f"{name}__{site}", name):
                    if key in data:
                        value = np.asarray(data[key], dtype=np.float64)
                        if name in axes and not np.allclose(axes[name], value, atol=1e-9):
                            raise CacheIntegrityError(f"{name} for {site} differs between cached files")
                        axes.setdefault(name, value)
                        break
            for key in (f"center_xyz_mm__{site}", "center_xyz_mm"):
                if key in data and np.asarray(data[key]).shape == (3,):
                    centers.append(np.asarray(data[key], dtype=np.float64))
                    break

        h1_paths = [p for (s, t, _), paths in self.h1_files.items() if (s, t) == (site, tag) for p in paths]
        for path in h1_paths:
            with np.load(path, allow_pickle=False) as data:
                collect(data)
            center = self._meta(path).get("center_xyz_mm")
            if isinstance(center, dict):
                center = center.get(site)
            if center is not None:
                centers.append(np.asarray(center, dtype=np.float64))
        for phi in self.noiseless_phases:
            with np.load(self.directory / f"noiseless_phi{phi}.npz", allow_pickle=False) as data:
                collect(data)
        if set(axes) != {"x_patch_mm", "y_patch_mm", "z_patch_mm"} or not centers:
            raise CacheIntegrityError(f"Patch coordinates or centre missing for {site}/{tag}")
        if any(c.shape != (3,) or not np.allclose(c, centers[0], atol=1e-9) for c in centers):
            raise CacheIntegrityError(f"center_xyz_mm for {site}/{tag} differs between cached files")
        x, y, z = axes["x_patch_mm"], axes["y_patch_mm"], axes["z_patch_mm"]
        if x.shape != (PATCH_N,) or y.shape != (PATCH_N,) or z.shape != (PATCH_NZ,):
            raise CacheIntegrityError(f"Patch axes for {site} have shapes {x.shape}, {y.shape}, {z.shape}")
        # The patch is centred on the target to within half a pixel, the slice likewise.
        offsets = (x.mean() - centers[0][0], y.mean() - centers[0][1], z[CENTRAL_SLICE] - centers[0][2])
        if max(map(abs, offsets)) > 0.5 * PIXEL_MM + 1e-6:
            raise CacheIntegrityError(f"Patch for {site} is off-centre by {offsets} mm")
        return centers[0], x, y, z

    def templates(self, site: str, tag: str) -> TemplateSet:
        center, x, y, z = self.geometry(site, tag)
        return build_templates(center, parse_lesion_tag(tag)[0], x, y, z[CENTRAL_SLICE])


def open_stage(cache_root: Path, stage: str) -> list[RoiCache]:
    """All phantom/protocol caches of one stage."""
    directories = sorted(p for p in (Path(cache_root) / stage).iterdir() if p.is_dir())
    if not directories:
        raise CacheIntegrityError(f"No cache directories under {Path(cache_root) / stage}")
    return [RoiCache(directory, stage) for directory in directories]


# ---------------------------------------------------------------------------
# Score table
# ---------------------------------------------------------------------------

ScoreTable = dict[str, np.ndarray]


def _table_from_rows(rows: Sequence[dict[str, Any]]) -> ScoreTable:
    table: ScoreTable = {}
    for column in SCORE_COLUMNS:
        values = [row[column] for row in rows]
        if column in _INT_COLUMNS:
            table[column] = np.asarray(values, dtype=np.int64)
        elif column in _FLOAT_COLUMNS:
            table[column] = np.asarray(values, dtype=np.float64)
        elif column == "is_shared_h0":
            table[column] = np.asarray(values, dtype=bool)
        else:
            table[column] = np.asarray(values, dtype=str)
    return table


def validate_table(table: ScoreTable) -> ScoreTable:
    """Reject anything that would silently bias inference; returns the table unchanged."""
    if tuple(table) != SCORE_COLUMNS:
        raise CacheIntegrityError(f"Score table columns differ from the layout: {tuple(table)}")
    if not table["stage"].size:
        raise CacheIntegrityError("Score table is empty")
    stages = set(table["stage"].tolist())
    if not stages <= set(STAGES):
        raise CacheIntegrityError(f"Unknown stages {stages - set(STAGES)}")
    if "pilot" in stages and len(stages) > 1:
        raise CacheIntegrityError("Pilot and evaluation rows must never share a score table")
    if not set(table["class_label"].tolist()) <= {"H0", "H1"}:
        raise CacheIntegrityError("class_label must be H0 or H1")
    if np.any(table["is_shared_h0"] != (table["class_label"] == "H0")):
        raise CacheIntegrityError("is_shared_h0 must be true exactly for H0 rows")
    if not set(table["method"].tolist()) <= set(METHODS4):
        raise CacheIntegrityError("Unknown reconstruction method in score table")
    for column in _FLOAT_COLUMNS:
        if not np.all(np.isfinite(table[column])):
            raise CacheIntegrityError(f"Non-finite values in column {column}")
    for identifier, stage, cls in set(zip(table["noise_family_id"].tolist(), table["stage"].tolist(),
                                          table["class_label"].tolist())):
        fields = RoiCache._family(identifier)
        if fields["stage"] != stage or (fields["site"] is None) != (cls == "H0"):
            raise CacheIntegrityError(f"Noise family {identifier} disagrees with stage {stage}/{cls}")
    keys = list(zip(table["noise_family_id"].tolist(), table["site_id"].tolist(),
                    table["lesion_tag"].tolist(), table["method"].tolist()))
    if len(set(keys)) != len(keys):
        raise CacheIntegrityError("Duplicate (family, site, target, method) rows")
    return table


def score_cache(cache: RoiCache) -> ScoreTable:
    """Score every noisy draw of one cache; H0 is scored with each target's template."""
    rows: list[dict[str, Any]] = []
    seeds: dict[int, str] = {}

    def register(shard: Shard) -> None:
        for seed, family in zip(shard.seeds.tolist(), shard.families.tolist()):
            if seeds.setdefault(int(seed), family) != family:
                raise CacheIntegrityError(f"Seed {seed} reused by {seeds[int(seed)]} and {family}")

    def append(shard: Shard, cls: str, phi: int, site: str, tag: str, templates: TemplateSet) -> None:
        register(shard)
        metrics = measure_patches(shard.patches[:, :, CENTRAL_SLICE], templates, cache.nominal_bg_hu)
        diameter, contrast = parse_lesion_tag(tag)
        for i, (draw, family) in enumerate(zip(shard.draw_idx.tolist(), shard.families.tolist())):
            for m, method in enumerate(METHODS4):
                rows.append({
                    "stage": cache.stage, "phantom": cache.phantom, "protocol": cache.protocol,
                    "phi_idx": phi, "phi0_deg": 45.0 * phi, "site_id": site, "lesion_tag": tag,
                    "diameter_mm": diameter, "contrast_hu": contrast, "class_label": cls,
                    "draw_idx": draw, "noise_family_id": family, "is_shared_h0": cls == "H0",
                    "method": method, **{k: float(v[i, m]) for k, v in metrics.items()},
                })

    for tag, sites in cache.targets.items():
        for site in sites:
            templates = cache.templates(site, tag)
            for phi in cache.phases:
                append(cache.h0(phi, site), "H0", phi, site, tag, templates)
                if (signal := cache.h1(phi, site, tag)) is not None:
                    append(signal, "H1", phi, site, tag, templates)
    return validate_table(_table_from_rows(rows))


def concat_tables(tables: Iterable[ScoreTable]) -> ScoreTable:
    tables = list(tables)
    return validate_table({c: np.concatenate([t[c] for t in tables]) for c in SCORE_COLUMNS})


def score_stage(cache_root: Path, stage: str) -> ScoreTable:
    return concat_tables(score_cache(cache) for cache in open_stage(cache_root, stage))


def write_score_table(path: Path, table: ScoreTable) -> Path:
    validate_table(table)
    rows = [dict(zip(SCORE_COLUMNS, values)) for values in zip(*(table[c].tolist() for c in SCORE_COLUMNS))]
    return write_rows(path, rows, SCORE_COLUMNS)


def read_score_table(path: Path) -> ScoreTable:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows: list[dict[str, Any]] = list(csv.DictReader(handle))
    for row in rows:
        if row["is_shared_h0"] not in ("True", "False"):
            raise CacheIntegrityError(f"Invalid is_shared_h0 value {row['is_shared_h0']!r}")
        row["is_shared_h0"] = row["is_shared_h0"] == "True"
    return validate_table(_table_from_rows(rows))
