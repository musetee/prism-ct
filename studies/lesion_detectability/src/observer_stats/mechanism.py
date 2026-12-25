"""Mechanism analyses computed directly from cached ROI patches.

* Section 2.1: noiseless H0 background error and H1 - H0 signal transfer.
* Section 2.2: template-variance decomposition and local/uniform noise power spectra.
* Section 2.3: cross-fitted 2x2 exchange of conditional means and noise residuals.
* Section 2.4: the residual exchange repeated after matching local pixel SD.

Cross-fitting (2.3 and 2.4)
---------------------------
Draws of every ``(phase, class[, site])`` are split into two alternating halves.  The
means and SD factors applied to one half are estimated on the other half only.  For
source methods ``A`` (mean) and ``B`` (residual) an evaluated image is
``mean_A + scale * (x_B - mean_B)``, where the same ``mean_B`` is used for extraction
and, if ``A == B``, for restoration, so the native images are recovered to rounding.
The observer is linear, hence all scores follow from per-image scores and stratum
means; :func:`verify_image_level` confirms this on explicitly constructed images.
The bootstrap resamples noise families *within* each half, so no family can be in both
the estimation and the evaluation set, and recomputes means, SD factors, scores, and
AUCs for every replicate.

Interval type: the finite-sample error of the half-sample means acts as an extra random
shift of every off-diagonal stratum and biases off-diagonal AUCs toward 0.5.  Each
replicate adds the same bias once more, so percentile intervals sit on the wrong side of
the estimate; in simulation their coverage fell below 50% at 64 draws.  The reported
``ci95_*`` are therefore basic (reverse-percentile) intervals, whose simulated coverage
was 0.91-0.99, accompanied by a bias-corrected estimate.  The percentile interval is
kept as ``percentile95_*``.  Native diagonals are unbiased and unaffected.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .inference import (
    BASE_SEED, interval, resample_weights, variance_decomposition, weighted_auc,
)
from .io_utils import stable_seed, write_json, write_rows
from .observers import (
    CENTRAL_SLICE, METHODS4, PIXEL_MM, RoiCache, TemplateSet, apply_template,
)

LF_BAND_CYC_MM = 0.10
N_BOOT_DECOMPOSITION = 2000
DIAGONAL_TOLERANCE = 1e-10
MIN_FOLD_DRAWS = 4
SECTORS_DEG = (0.0, 45.0, 90.0, 135.0)
SPECTRA = (("mono70", "70 keV"), ("bhc120", "120 kVp BHC"))
WFBP, HYBRID = "helical_wfbp", "fs_hybrid"


# ---------------------------------------------------------------------------
# Section 2.1  Deterministic geometry and signal
# ---------------------------------------------------------------------------

def radial_profile(image: np.ndarray, r_mm: np.ndarray, bin_mm: float = 0.5 * PIXEL_MM) -> tuple[np.ndarray, np.ndarray]:
    """Mean over occupied radial bins; the abscissa is the mean pixel radius of each bin."""
    index = np.floor(r_mm / bin_mm).astype(int).ravel()
    counts = np.bincount(index)
    keep = counts > 0
    return (np.bincount(index, r_mm.ravel())[keep] / counts[keep],
            np.bincount(index, image.ravel())[keep] / counts[keep])


def radial_fwhm(image: np.ndarray, r_mm: np.ndarray, plateau_radius_mm: float, search_radius_mm: float) -> float:
    """Diameter at which the radial profile first falls to half of its central plateau.

    The plateau is the mean inside ``plateau_radius_mm``.  NaN when the plateau is not
    positive or no half-maximum crossing exists inside ``search_radius_mm``.
    """
    plateau = float(image[r_mm <= plateau_radius_mm].mean())
    if plateau <= 0:
        return float("nan")
    r, values = radial_profile(image, r_mm)
    start = int(np.searchsorted(r, plateau_radius_mm, "right")) - 1
    for i in range(max(start, 0), r.size - 1):
        if r[i + 1] > search_radius_mm:
            break
        if values[i] >= 0.5 * plateau > values[i + 1]:
            fraction = (values[i] - 0.5 * plateau) / (values[i] - values[i + 1])
            return float(2.0 * (r[i] + fraction * (r[i + 1] - r[i])))
    return float("nan")


def h0_error_metrics(recon: np.ndarray, truth: np.ndarray, templates: TemplateSet, nominal_bg_hu: float) -> dict[str, float]:
    """Signed bias, RMSE, and template-score error of a noiseless H0 slice.

    Bias and RMSE use pixels whose ground truth is pure background parenchyma, so bone
    partial-volume pixels cannot contribute; the observer error uses its full template.
    """
    error = np.asarray(recon, float) - np.asarray(truth, float)
    pure = np.abs(np.asarray(truth, float) - nominal_bg_hu) < 1e-2
    if not pure.any():
        raise ValueError("Patch contains no pure background pixels")
    return {
        "bias_hu": float(error[pure].mean()),
        "rmse_hu": float(np.sqrt(np.mean(error[pure] ** 2))),
        "target_bias_hu": float(np.sum(error * templates.disk) / templates.disk.sum()),
        "score_npw_error": float(np.sum(error * templates.npw)),
        "score_cs_error": float(np.sum(error * templates.cs)),
        "score_npwe_error": float(np.sum(error * templates.npwe)),
        "pure_background_fraction": float(pure.mean()),
    }


def signal_metrics(difference: np.ndarray, truth_difference: np.ndarray, templates: TemplateSet, r_mm: np.ndarray) -> dict[str, float]:
    """Recovered H1 - H0 signal relative to the analytical signal on the same slice."""
    d, t = np.asarray(difference, float), np.asarray(truth_difference, float)
    disk = templates.disk
    mean_d, mean_t = (float(np.sum(v * disk) / disk.sum()) for v in (d, t))
    inner_d, inner_t = (float(np.sum(v * templates.npw)) for v in (d, t))
    radius = templates.slice_radius_mm
    widths = [radial_fwhm(v, r_mm, 0.5 * radius, radius + 3.0) for v in (d, t)]
    return {
        "peak_hu": float(d[disk > 0].max()),
        "target_mean_hu": mean_d,
        "truth_target_mean_hu": mean_t,
        "target_mean_ratio": mean_d / mean_t,
        "template_signal": inner_d,
        "template_signal_ratio": inner_d / inner_t,
        "fwhm_mm": widths[0],
        "truth_fwhm_mm": widths[1],
    }


def analyse_geometry(cache: RoiCache, lesion_tag: str) -> dict[str, Any]:
    """Per-site, per-phase noiseless tables for both spectra at matched geometry."""
    h0_rows, signal_rows = [], []
    for phi in cache.noiseless_phases:
        bundle = cache.noiseless(phi) or {}
        for site in cache.targets[lesion_tag]:
            center, x, y, _ = cache.geometry(site, lesion_tag)
            templates = cache.templates(site, lesion_tag)
            r = np.hypot(y[:, None] - center[1], x[None, :] - center[0])
            truth0 = bundle[f"gt_h0__{site}"][CENTRAL_SLICE]
            key1 = f"{site}__{lesion_tag}"
            truth1 = bundle.get(f"gt_h1__{key1}")
            for spectrum, _label in SPECTRA:
                recon0 = bundle[f"{spectrum}_h0__{site}"]
                recon1 = bundle.get(f"{spectrum}_h1__{key1}")
                if recon0.shape != (4, 5, 32, 32):
                    raise ValueError(f"{spectrum}_h0__{site} has shape {recon0.shape}")
                for m, method in enumerate(METHODS4):
                    base = {"phantom": cache.phantom, "protocol": cache.protocol, "lesion_tag": lesion_tag,
                            "spectrum": spectrum, "site_id": site, "phi_idx": phi, "method": method}
                    slice0 = recon0[m, CENTRAL_SLICE]
                    h0_rows.append({**base, **h0_error_metrics(slice0, truth0, templates, cache.nominal_bg_hu)})
                    if recon1 is not None and truth1 is not None:
                        signal_rows.append({**base, **signal_metrics(
                            recon1[m, CENTRAL_SLICE].astype(float) - slice0,
                            truth1[CENTRAL_SLICE].astype(float) - truth0, templates, r)})

    def aggregate(rows: list[dict[str, Any]], metrics: Sequence[str]) -> list[dict[str, Any]]:
        out = []
        keys = sorted({(r["spectrum"], r["method"], r["site_id"]) for r in rows})
        for spectrum, method, site in keys:
            group = [r for r in rows if (r["spectrum"], r["method"], r["site_id"]) == (spectrum, method, site)]
            entry: dict[str, Any] = {"spectrum": spectrum, "method": method, "site_id": site, "n_phases": len(group)}
            for metric in metrics:
                v = np.array([g[metric] for g in group], float)
                entry[metric] = {"mean": v.mean(), "sd": v.std(ddof=1) if v.size > 1 else np.nan,
                                 "min": v.min(), "max": v.max()}
            out.append(entry)
        return out

    return {
        "h0_rows": h0_rows, "signal_rows": signal_rows,
        "h0_by_site": aggregate(h0_rows, ("bias_hu", "rmse_hu", "target_bias_hu", "score_npw_error")),
        "signal_by_site": aggregate(signal_rows, ("peak_hu", "target_mean_hu", "target_mean_ratio",
                                                  "template_signal_ratio", "fwhm_mm")),
    }


# ---------------------------------------------------------------------------
# Noisy patch stack
# ---------------------------------------------------------------------------

@dataclass
class PatchStack:
    """Central-slice patches as ``(phase, site, draw, method, 32, 32)`` per class."""

    h0: np.ndarray
    h1: np.ndarray
    v0: np.ndarray
    v1: np.ndarray
    phases: list[int]
    sites: list[str]
    templates: list[TemplateSet]
    nominal_bg_hu: float
    h0_linked: bool = True
    h1_linked: bool = False
    pixel_mm: float = PIXEL_MM
    methods: tuple[str, ...] = METHODS4

    def images(self, cls: str) -> np.ndarray:
        return self.h0 if cls == "H0" else self.h1

    def valid(self, cls: str) -> np.ndarray:
        return self.v0 if cls == "H0" else self.v1

    def scores(self, cls: str, observer: str = "score_npw") -> np.ndarray:
        """``(phase, site, draw, method)`` float64 scores; missing draws are NaN."""
        return np.stack([apply_template(self.images(cls)[:, s], t.get(observer), self.nominal_bg_hu)
                         for s, t in enumerate(self.templates)], axis=1)


def load_stack(cache: RoiCache, lesion_tag: str) -> PatchStack:
    sites, phases = cache.targets[lesion_tag], cache.phases
    shards: dict[tuple[str, int, int], Any] = {}
    draws: set[int] = set()
    for i, phi in enumerate(phases):
        for j, site in enumerate(sites):
            for cls, shard in (("H0", cache.h0(phi, site)), ("H1", cache.h1(phi, site, lesion_tag))):
                if shard is not None:
                    shards[cls, i, j] = (shard.draw_idx, shard.patches[:, :, CENTRAL_SLICE].astype(np.float32))
                    draws.update(shard.draw_idx.tolist())
    position = {d: k for k, d in enumerate(sorted(draws))}
    shape = (len(phases), len(sites), len(position), len(METHODS4), 32, 32)
    images = {cls: np.full(shape, np.nan, dtype=np.float32) for cls in ("H0", "H1")}
    valid = {cls: np.zeros(shape[:3], dtype=bool) for cls in ("H0", "H1")}
    for (cls, i, j), (index, patches) in shards.items():
        k = [position[d] for d in index.tolist()]
        images[cls][i, j, k] = patches
        valid[cls][i, j, k] = True
    return PatchStack(images["H0"], images["H1"], valid["H0"], valid["H1"], phases, sites,
                      [cache.templates(s, lesion_tag) for s in sites], cache.nominal_bg_hu,
                      h0_linked=len(sites) > 1)


# ---------------------------------------------------------------------------
# Section 2.2  Noise variance and NPS
# ---------------------------------------------------------------------------

def noise_power_spectrum(frames: np.ndarray, pixel_mm: float = PIXEL_MM, *, detrend: str = "mean",
                         window: str = "hann") -> tuple[np.ndarray, dict[str, float]]:
    """Centred 2D NPS of ``(n, ny, nx)`` zero-mean noise frames, v1.2 normalization.

    ``NPS = dx dy |DFT(w n)|^2 / (N mean(w^2))``.  The check dictionary contains the
    power integrated over the 2D DFT grid, the pixel variance of the same detrended
    frames, their ratio (statistical agreement for stationary noise), and the ratio to
    the taper-weighted variance (an exact Parseval identity).
    """
    noise = np.asarray(frames, dtype=np.float64)
    if detrend == "mean":
        noise = noise - noise.mean(axis=(1, 2), keepdims=True)
    elif detrend != "none":
        raise ValueError("detrend must be 'mean' or 'none'")
    _, ny, nx = noise.shape
    if window == "hann":
        taper = np.outer(np.hanning(ny), np.hanning(nx))
    elif window == "none":
        taper = np.ones((ny, nx))
    else:
        raise ValueError("window must be 'hann' or 'none'")
    power = np.mean(np.abs(np.fft.fft2(noise * taper)) ** 2, axis=0)
    nps = np.fft.fftshift(pixel_mm**2 * power / (nx * ny * np.mean(taper**2)))
    integrated = float(nps.sum() / (nx * ny * pixel_mm**2))
    variance = float(np.mean(noise**2))
    tapered = float(np.mean((noise * taper) ** 2) / np.mean(taper**2))
    return nps, {
        "integrated_power_hu2": integrated, "pixel_variance_hu2": variance,
        "integrated_over_pixel_variance": integrated / variance,
        "integrated_over_tapered_variance": integrated / tapered,
    }


def _frequency_grid(shape: tuple[int, int], pixel_mm: float) -> tuple[np.ndarray, np.ndarray]:
    fy = np.fft.fftshift(np.fft.fftfreq(shape[0], d=pixel_mm))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(shape[1], d=pixel_mm))[None, :]
    return np.hypot(fy, fx), np.degrees(np.arctan2(fy, fx)) % 180.0


def radial_average(nps_2d: np.ndarray, pixel_mm: float, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Radial average identical to v1.2 ``evaluation.nps.radial_average``, optionally restricted to a mask.

    On-axis frequencies lie exactly on bin edges, so their bin depends on rounding of the
    edge positions; the v1.2 edge arithmetic is repeated literally to keep both comparable.
    """
    f, _ = _frequency_grid(nps_2d.shape, pixel_mm)
    axes = [np.fft.fftshift(np.fft.fftfreq(n, d=pixel_mm)) for n in nps_2d.shape]
    step = min(abs(a[1] - a[0]) for a in axes)
    edges = np.arange(0.0, 0.5 / pixel_mm + step, step)
    index = np.digitize(f.ravel(), edges) - 1
    keep = index < edges.size - 1
    if mask is not None:
        keep &= mask.ravel()
    counts = np.bincount(index[keep], minlength=edges.size - 1)
    sums = np.bincount(index[keep], nps_2d.ravel()[keep], minlength=edges.size - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.5 * (edges[:-1] + edges[1:]), sums / counts


def lf_variance_polar(frequency: np.ndarray, nps: np.ndarray, band: float = LF_BAND_CYC_MM) -> float:
    """Published low-frequency variance ``2 pi int_0^band f NPS(f) df`` with linear interpolation."""
    ok = np.isfinite(nps)
    grid = np.linspace(0.0, band, 2001)
    return float(2.0 * math.pi * np.trapezoid(grid * np.interp(grid, frequency[ok], nps[ok]), grid))


def spectrum_summary(frames: np.ndarray, pixel_mm: float = PIXEL_MM) -> dict[str, Any]:
    """Radial and directional spectra, low-frequency band power, and Parseval checks.

    The headline estimate removes each frame's mean, as published.  Because that step
    also removes real noise below about one DFT bin, the band power without it is
    reported as ``sigma2_lf_polar_no_detrend_hu2``.
    """
    nps, check = noise_power_spectrum(frames, pixel_mm)
    raw, raw_check = noise_power_spectrum(frames, pixel_mm, detrend="none")
    frequency, radial = radial_average(nps, pixel_mm)
    f, angle = _frequency_grid(nps.shape, pixel_mm)
    step = 1.0 / (nps.shape[0] * pixel_mm)
    in_band = f <= LF_BAND_CYC_MM
    sectors = []
    for centre in SECTORS_DEG:
        mask = (np.abs((angle - centre + 90.0) % 180.0 - 90.0) <= 22.5) & (f > 0)
        sectors.append({
            "centre_deg": centre, "nps_hu2_mm2": radial_average(nps, pixel_mm, mask)[1],
            "lf_mean_nps_hu2_mm2": float(nps[mask & in_band].mean()) if (mask & in_band).any() else np.nan,
            "variance_hu2": float(nps[mask].sum() * step**2)})
    lf = lf_variance_polar(frequency, radial)
    return {
        "n_frames": int(len(frames)), "window_px": int(nps.shape[0]), "delta_f_cyc_mm": step,
        "frequency_cyc_mm": frequency, "nps_hu2_mm2": radial, "sectors": sectors,
        "lf_band_cyc_mm": [0.0, LF_BAND_CYC_MM],
        "n_radial_bins_in_lf_band": int(np.sum(frequency <= LF_BAND_CYC_MM)),
        "sigma2_lf_polar_hu2": lf,
        "sigma2_lf_2dfft_hu2": float(nps[in_band].sum() * step**2),
        "mean_lf_nps_hu2_mm2": lf / (math.pi * LF_BAND_CYC_MM**2),
        "sigma2_lf_polar_no_detrend_hu2": lf_variance_polar(*radial_average(raw, pixel_mm)),
        "parseval": check, "parseval_no_detrend": raw_check,
    }


def ensemble_residuals(images: np.ndarray) -> np.ndarray:
    """Residuals about the ensemble mean over axis 0, rescaled by ``sqrt(n / (n - 1))``.

    The factor makes every second moment (pixel variance, NPS) unbiased.
    """
    x = np.asarray(images, dtype=np.float64)
    n = x.shape[0]
    if n < 2:
        raise ValueError("At least two repeats are needed for residuals")
    return (x - x.mean(axis=0)) * math.sqrt(n / (n - 1))


def analyse_noise(stack: PatchStack, uniform: dict[int, np.ndarray] | None = None) -> dict[str, Any]:
    """Section 2.2 summary.  ``uniform`` maps phase to ``(draw, method, slice, 64, 64)`` H0 patches."""
    shape = (len(stack.phases), len(stack.sites))
    variance_rows, sd_rows = [], []
    spectra: dict[str, dict[str, Any]] = {"pf_h0": {}, "pf_h1": {}}
    for cls in ("H0", "H1"):
        ok = stack.valid(cls)
        if np.any(ok.sum(axis=2) < 2):
            raise ValueError(f"{cls}: every stratum needs at least two draws")
        for observer in ("score_npw", "score_cs", "score_npwe"):
            scores = stack.scores(cls, observer)
            for m, method in enumerate(stack.methods):
                variance_rows.append({
                    "class_label": cls, "observer": observer, "method": method,
                    **variance_decomposition(scores[..., m], ok, linked=stack.h0_linked if cls == "H0" else stack.h1_linked)})
        for m, method in enumerate(stack.methods):
            frames = []
            for p in range(shape[0]):
                for s in range(shape[1]):
                    residual = ensemble_residuals(stack.images(cls)[p, s, ok[p, s], m])
                    frames.append(residual)
                    sd_rows.append({"class_label": cls, "method": method, "phi_idx": stack.phases[p],
                                    "site_id": stack.sites[s], "local_sd_hu": float(np.sqrt(np.mean(residual**2)))})
            spectra[f"pf_{cls.lower()}"][method] = spectrum_summary(np.concatenate(frames), stack.pixel_mm)

    if uniform:
        spectra["uniform_64"], spectra["uniform_32"] = {}, {}
        for m, method in enumerate(stack.methods):
            frames = np.concatenate([
                ensemble_residuals(patches[:, m]).reshape(-1, *patches.shape[-2:]) for patches in uniform.values()])
            spectra["uniform_64"][method] = spectrum_summary(frames, stack.pixel_mm)
            # The same tissue read through the 32 px window used in the posterior fossa.
            quadrants = np.concatenate([frames[:, a:a + 32, b:b + 32] for a in (0, 32) for b in (0, 32)])
            spectra["uniform_32"][method] = spectrum_summary(quadrants, stack.pixel_mm)

    noise_sd = {}
    for m, method in enumerate(stack.methods):
        local = np.array([r["local_sd_hu"] for r in sd_rows if r["method"] == method and r["class_label"] == "H0"])
        pf_sd = float(np.sqrt(np.mean(local**2)))
        entry: dict[str, Any] = {"pf_h0_sd_hu": pf_sd, "pf_h0_sd_min": local.min(), "pf_h0_sd_max": local.max(),
                                 "uniform_sd_hu": None, "pf_over_uniform": None}
        if uniform:
            uniform_sd = math.sqrt(spectra["uniform_64"][method]["parseval_no_detrend"]["pixel_variance_hu2"])
            entry.update(uniform_sd_hu=uniform_sd, pf_over_uniform=pf_sd / uniform_sd)
        noise_sd[method] = entry
    return {"variance_rows": variance_rows, "local_sd_rows": sd_rows, "noise_sd": noise_sd, "spectra": spectra}


# ---------------------------------------------------------------------------
# Sections 2.3 and 2.4  Cross-fitted exchange of means and residuals
# ---------------------------------------------------------------------------

# Residual sources: raw WFBP, raw hybrid, hybrid scaled to WFBP SD, WFBP scaled to hybrid SD.
RESIDUALS = ("W", "H", "H_at_W_sd", "W_at_H_sd")
MEANS = ("W", "H")


def half_split(valid: np.ndarray, linked: bool) -> np.ndarray:
    """Fold labels (0/1, -1 when absent) alternating over present families, ``(phase, site, draw)``."""
    folds = np.full(valid.shape, -1)
    for p in range(valid.shape[0]):
        for s in range(valid.shape[1]):
            present = valid[p].any(axis=0) if linked else valid[p, s]
            folds[p, s, present] = np.arange(int(present.sum())) % 2
    folds[~valid] = -1
    return folds


@dataclass
class ExchangeData:
    """Per-class inputs of the exchange: scores, image Gram matrices, and folds for WFBP and hybrid."""

    scores: dict[str, np.ndarray]  # (stratum, 2, draw)
    gram: dict[str, np.ndarray]    # (stratum, 2, draw, draw), pixel-mean inner products
    folds: dict[str, np.ndarray]   # (stratum, draw)
    valid: dict[str, np.ndarray]   # (phase, site, draw)
    linked: dict[str, bool]


def prepare_exchange(stack: PatchStack, observer: str = "score_npw",
                     pair: tuple[str, str] = (WFBP, HYBRID)) -> ExchangeData:
    index = [stack.methods.index(m) for m in pair]
    g = len(stack.phases) * len(stack.sites)
    data = ExchangeData({}, {}, {}, {}, {"H0": stack.h0_linked, "H1": stack.h1_linked})
    for cls in ("H0", "H1"):
        valid = stack.valid(cls)
        folds = half_split(valid, data.linked[cls])
        for f in (0, 1):
            if np.any((folds == f).sum(axis=2) < MIN_FOLD_DRAWS):
                raise ValueError(f"{cls}: every fold of every stratum needs at least {MIN_FOLD_DRAWS} draws")
        n = valid.shape[2]
        data.valid[cls], data.folds[cls] = valid, folds.reshape(g, n)
        scores = np.nan_to_num(stack.scores(cls, observer)[..., index], nan=0.0)
        data.scores[cls] = scores.reshape(g, n, 2).transpose(0, 2, 1)
        x = np.nan_to_num(stack.images(cls)[:, :, :, index].astype(np.float64), nan=stack.nominal_bg_hu)
        x = (x - stack.nominal_bg_hu).reshape(g, n, 2, -1).transpose(0, 2, 1, 3)
        data.gram[cls] = x @ x.transpose(0, 1, 3, 2) / x.shape[-1]
    return data


def _exchange_class(data: ExchangeData, cls: str, weights: np.ndarray) -> dict[str, np.ndarray]:
    """Cross-fitted scores and dispersion of one class for resampling weights ``(stratum, draw)``."""
    scores, folds = data.scores[cls], data.folds[cls]
    masks = np.stack([folds == 0, folds == 1])  # (fold, stratum, draw)
    c = masks * weights  # (fold, stratum, draw)
    n = c.sum(axis=2)  # (fold, stratum)
    mean = np.einsum("fgn,gmn->fgm", c, scores) / n[..., None]

    # Pixel variance (ddof=1) about the fold mean from Gram matrices: no image access needed.
    gram = data.gram[cls]
    c4 = c.transpose(1, 0, 2)[:, None]  # (stratum, 1, fold, draw)
    quadratic = np.einsum("gmfn,gmfn->gmf", c4 @ gram, np.broadcast_to(c4, (*gram.shape[:2], 2, c.shape[2])))
    diagonal = np.einsum("fgn,gmnn->gmf", c, gram)
    nf = n.T[:, None, :]  # (stratum, 1, fold)
    pixel_var = ((diagonal - quadratic / nf) / (nf - 1.0)).transpose(2, 0, 1)  # (fold, stratum, method)

    other = np.where(folds == 0, 1, 0)  # estimation fold of each evaluated draw
    g = np.arange(scores.shape[0])[:, None]
    applied_mean = mean[other, g]  # (stratum, draw, method)
    residual = scores.transpose(0, 2, 1) - applied_mean
    ratio = np.sqrt(pixel_var[..., 0] / pixel_var[..., 1])  # SD_W / SD_H per (fold, stratum)
    scale = ratio[other, g]
    sources = np.stack([residual[..., 0], residual[..., 1], residual[..., 1] * scale, residual[..., 0] / scale])

    # Held-out dispersion about the evaluation fold's own mean, averaged over the two folds.
    variance = []
    for r in sources:
        m1 = np.einsum("fgn,gn->fg", c, r) / n
        variance.append(np.einsum("fgn,fgn->fg", c, (r[None] - m1[..., None]) ** 2) / (n - 1.0))
    held_ratio = ratio[::-1]
    sd_parity = np.sqrt(pixel_var[..., 1] / pixel_var[..., 0]) * held_ratio  # SD(a R_H) / SD(R_W)
    return {
        "scores": applied_mean.transpose(2, 0, 1)[:, None] + sources[None],  # (mean, residual, stratum, draw)
        "template_variance": np.stack(variance),  # (residual, fold, stratum)
        "pixel_variance": pixel_var, "sd_parity": sd_parity, "scale": ratio,
    }


def _stratum_auc(s1: np.ndarray, w1: np.ndarray, s0: np.ndarray, w0: np.ndarray) -> float:
    """Mean within-stratum weighted AUC for ``(stratum, draw)`` arrays."""
    greater = s1[:, :, None] > s0[:, None, :]
    equal = s1[:, :, None] == s0[:, None, :]
    kernel = greater + 0.5 * equal
    numerator = np.einsum("gi,gij,gj->g", w1, kernel, w0, optimize=True)
    return float(np.mean(numerator / (w1.sum(axis=1) * w0.sum(axis=1))))


def exchange_statistics(data: ExchangeData, w0: np.ndarray, w1: np.ndarray) -> dict[str, float]:
    """All scalar statistics of sections 2.3 and 2.4 for one set of resampling weights."""
    e0, e1 = _exchange_class(data, "H0", w0), _exchange_class(data, "H1", w1)
    # Equal stratum weight, also when draws are missing.
    u0, u1 = w0 / w0.sum(axis=1, keepdims=True), w1 / w1.sum(axis=1, keepdims=True)
    out: dict[str, float] = {}
    for a, mean in enumerate(MEANS):
        for b, residual in enumerate(RESIDUALS):
            s1, s0 = e1["scores"][a, b], e0["scores"][a, b]
            out[f"auc_pooled|M_{mean}+R_{residual}"] = weighted_auc(s1, u1, s0, u0)
            out[f"auc_within|M_{mean}+R_{residual}"] = _stratum_auc(s1, w1, s0, w0)
    for kind in ("auc_pooled", "auc_within"):
        v = {(a, b): out[f"{kind}|M_{a}+R_{b}"] for a in MEANS for b in RESIDUALS}
        out[f"{kind}|mean_effect_at_R_W"] = v["H", "W"] - v["W", "W"]
        out[f"{kind}|mean_effect_at_R_H"] = v["H", "H"] - v["W", "H"]
        out[f"{kind}|residual_effect_at_M_W"] = v["W", "H"] - v["W", "W"]
        out[f"{kind}|residual_effect_at_M_H"] = v["H", "H"] - v["H", "W"]
        out[f"{kind}|interaction"] = v["H", "H"] - v["H", "W"] - v["W", "H"] + v["W", "W"]
        out[f"{kind}|total_difference"] = v["H", "H"] - v["W", "W"]
        for a in MEANS:
            out[f"{kind}|residual_effect_at_M_{a}_both_at_W_sd"] = v[a, "H_at_W_sd"] - v[a, "W"]
            out[f"{kind}|residual_effect_at_M_{a}_both_at_H_sd"] = v[a, "H"] - v[a, "W_at_H_sd"]
    for cls, e in (("H0", e0), ("H1", e1)):
        pixel = e["pixel_variance"].mean(axis=(0, 1))
        template = e["template_variance"].mean(axis=(1, 2))
        out[f"pixel_sd_ratio_H_over_W|{cls}"] = math.sqrt(pixel[1] / pixel[0])
        out[f"matched_sd_ratio_H_over_W|{cls}"] = float(e["sd_parity"].mean())
        for b, residual in enumerate(RESIDUALS):
            out[f"template_variance|{cls}|R_{residual}"] = float(template[b])
        out[f"template_variance_ratio|{cls}|before"] = float(template[1] / template[0])
        out[f"template_variance_ratio|{cls}|after_H_to_W"] = float(template[2] / template[0])
        out[f"template_variance_ratio|{cls}|after_W_to_H"] = float(template[1] / template[3])
    return out


def verify_image_level(stack: PatchStack, data: ExchangeData, observer: str = "score_npw",
                       pair: tuple[str, str] = (WFBP, HYBRID)) -> dict[str, float]:
    """Build all four exchanged image sets explicitly and compare their scores.

    Raises when a native diagonal departs from the original score by 1e-10 or more.
    """
    index = [stack.methods.index(m) for m in pair]
    n_site = len(stack.sites)
    diagonal = off_diagonal = 0.0
    for cls in ("H0", "H1"):
        weights = data.valid[cls].reshape(data.folds[cls].shape).astype(np.float64)
        shortcut = _exchange_class(data, cls, weights)["scores"]
        for g, folds in enumerate(data.folds[cls]):
            p, s = divmod(g, n_site)
            x = stack.images(cls)[p, s][:, index].astype(np.float64)
            template = stack.templates[s].get(observer)
            original = apply_template(x, template, stack.nominal_bg_hu)
            for evaluate in (0, 1):
                draws = np.flatnonzero(folds == evaluate)
                centre = x[folds == 1 - evaluate].mean(axis=0)
                for a in (0, 1):
                    for b in (0, 1):
                        image = centre[a] + (x[draws, b] - centre[b])
                        score = apply_template(image, template, stack.nominal_bg_hu)
                        off_diagonal = max(off_diagonal, float(np.abs(score - shortcut[a, b, g, draws]).max()))
                        if a == b:
                            diagonal = max(diagonal, float(np.abs(score - original[draws, b]).max()))
    if not diagonal < DIAGONAL_TOLERANCE:
        raise AssertionError(f"Native diagonal reproduction error {diagonal:.3g} >= {DIAGONAL_TOLERANCE}")
    if not off_diagonal < 1e-8:
        raise AssertionError(f"Score-level exchange departs from image-level exchange by {off_diagonal:.3g}")
    return {"max_abs_diagonal_error": diagonal, "max_abs_image_vs_score_level_error": off_diagonal}


def exchange_interval(estimate: float, replicates: np.ndarray) -> dict[str, float]:
    """Cross-fitted estimate, its bootstrap bias correction, and basic plus percentile intervals."""
    percentile = interval(estimate, replicates)
    lo, hi = percentile["ci95_lo"], percentile["ci95_hi"]
    bias = float(np.nanmean(replicates)) - estimate
    return {
        "estimate": float(estimate), "estimate_bias_corrected": float(estimate) - bias,
        "ci95_lo": 2.0 * estimate - hi, "ci95_hi": 2.0 * estimate - lo,
        "percentile95_lo": lo, "percentile95_hi": hi, "bootstrap_bias": bias,
        "n_valid_replicates": percentile["n_valid_replicates"],
    }


def analyse_exchange(stack: PatchStack, *, n_boot: int = N_BOOT_DECOMPOSITION, seed: int = BASE_SEED,
                     observer: str = "score_npw") -> dict[str, Any]:
    """Sections 2.3 and 2.4 with paired family-bootstrap intervals for every statistic."""
    data = prepare_exchange(stack, observer)
    verification = verify_image_level(stack, data, observer)
    shapes = {cls: data.folds[cls].shape for cls in ("H0", "H1")}
    ones = {cls: data.valid[cls].reshape(shapes[cls]).astype(np.float64) for cls in shapes}
    point = exchange_statistics(data, ones["H0"], ones["H1"])
    rng = np.random.default_rng(seed)
    replicates = {k: np.full(n_boot, np.nan) for k in point}

    def draw(cls: str) -> np.ndarray:
        """Weights resampled inside each half, redrawn when a half keeps a single distinct family."""
        valid, folds = data.valid[cls], data.folds[cls].reshape(data.valid[cls].shape)
        out = np.zeros(valid.shape)
        for f in (0, 1):
            while True:
                w = resample_weights(rng, valid & (folds == f), data.linked[cls], 1)[0].reshape(valid.shape)
                if np.all((w > 0).sum(axis=2) >= 2):
                    break
            out += w
        return out.reshape(shapes[cls])

    for i in range(n_boot):
        for key, value in exchange_statistics(data, draw("H0"), draw("H1")).items():
            replicates[key][i] = value
    parity = {}
    for cls in ("H0", "H1"):
        e = _exchange_class(data, cls, ones[cls])
        parity[cls] = {"min": e["sd_parity"].min(), "max": e["sd_parity"].max(), "mean": e["sd_parity"].mean(),
                       "scale_min": e["scale"].min(), "scale_max": e["scale"].max()}
    return {
        "observer": observer, "n_boot": n_boot, "bootstrap_seed": seed, "pair": {"W": WFBP, "H": HYBRID},
        "verification": verification, "held_out_sd_parity_by_stratum_fold": parity,
        "interval_type": "basic (reverse percentile) over paired noise families within cross-fitting halves",
        "statistics": {k: exchange_interval(point[k], replicates[k]) for k in point},
    }


def matched_lf_power(stack: PatchStack, pair: tuple[str, str] = (WFBP, HYBRID)) -> dict[str, Any]:
    """Posterior-fossa low-frequency power of both methods before and after SD matching.

    The SD factor of each stratum and half comes from the opposite half.
    """
    result: dict[str, Any] = {}
    for cls in ("H0", "H1"):
        valid = stack.valid(cls)
        folds = half_split(valid, stack.h0_linked if cls == "H0" else stack.h1_linked)
        frames: dict[str, list[np.ndarray]] = {"W": [], "H": [], "H_at_W_sd": []}
        for p in range(valid.shape[0]):
            for s in range(valid.shape[1]):
                images = [stack.images(cls)[p, s, :, stack.methods.index(m)] for m in pair]
                residual = {f: [ensemble_residuals(x[folds[p, s] == f]) for x in images] for f in (0, 1)}
                for f in (0, 1):
                    estimate = residual[1 - f]
                    scale = math.sqrt(np.mean(estimate[0] ** 2) / np.mean(estimate[1] ** 2))
                    frames["W"].append(residual[f][0])
                    frames["H"].append(residual[f][1])
                    frames["H_at_W_sd"].append(scale * residual[f][1])
        summary = {k: spectrum_summary(np.concatenate(v), stack.pixel_mm) for k, v in frames.items()}
        for key in ("sigma2_lf_polar_hu2", "sigma2_lf_polar_no_detrend_hu2"):
            values = {k: v[key] for k, v in summary.items()}
            result.setdefault(cls, {})[key] = {
                **values, "ratio_before": values["H"] / values["W"], "ratio_after": values["H_at_W_sd"] / values["W"]}
        result[cls]["frequency_cyc_mm"] = summary["W"]["frequency_cyc_mm"]
        result[cls]["nps_hu2_mm2"] = {k: v["nps_hu2_mm2"] for k, v in summary.items()}
    return result


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_mechanism(cache: RoiCache, lesion_tag: str, *, n_boot: int = N_BOOT_DECOMPOSITION,
                  base_seed: int = BASE_SEED) -> dict[str, Any]:
    """All four analyses for one evaluation cache and target."""
    if cache.stage == "pilot":
        raise ValueError("Pilot draws are excluded from mechanism inference")
    condition = {"stage": cache.stage, "phantom": cache.phantom, "protocol": cache.protocol, "lesion_tag": lesion_tag}
    stack = load_stack(cache, lesion_tag)
    uniform = {phi: shard.patches for phi in cache.phases if (shard := cache.uniform_brain(phi)) is not None}
    return {
        "condition": condition, "sites": stack.sites, "phases": stack.phases,
        "geometry": analyse_geometry(cache, lesion_tag),
        "noise": analyse_noise(stack, uniform),
        "exchange": analyse_exchange(stack, n_boot=n_boot, seed=stable_seed(base_seed, "exchange", *condition.values())),
        "matched_lf_power": matched_lf_power(stack),
    }


def write_mechanism(out_dir: Path, results: Sequence[dict[str, Any]]) -> list[Path]:
    out_dir = Path(out_dir)
    paths = [write_json(out_dir / "mechanism_summary.json", {"conditions": list(results)})]
    tables: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        prefix = result["condition"]
        tables.setdefault("mechanism_h0_error", []).extend(
            {**prefix, **r} for r in result["geometry"]["h0_rows"])
        tables.setdefault("mechanism_signal", []).extend(
            {**prefix, **r} for r in result["geometry"]["signal_rows"])
        tables.setdefault("mechanism_variance", []).extend(
            {**prefix, **r} for r in result["noise"]["variance_rows"])
        tables.setdefault("mechanism_local_sd", []).extend(
            {**prefix, **r} for r in result["noise"]["local_sd_rows"])
        tables.setdefault("mechanism_exchange", []).extend(
            {**prefix, "statistic": k, **v} for k, v in result["exchange"]["statistics"].items())
        for region, methods in result["noise"]["spectra"].items():
            tables.setdefault("mechanism_nps", []).extend(
                {**prefix, "region": region, "method": method, "frequency_cyc_mm": f, "nps_hu2_mm2": v}
                for method, spectrum in methods.items()
                for f, v in zip(spectrum["frequency_cyc_mm"], spectrum["nps_hu2_mm2"]))
            tables.setdefault("mechanism_lf_power", []).extend({
                **prefix, "region": region, "method": method,
                **{k: spectrum[k] for k in ("n_frames", "window_px", "delta_f_cyc_mm", "n_radial_bins_in_lf_band",
                                            "sigma2_lf_polar_hu2", "sigma2_lf_2dfft_hu2", "mean_lf_nps_hu2_mm2",
                                            "sigma2_lf_polar_no_detrend_hu2")},
                **spectrum["parseval"],
                **{f"lf_nps_sector_{int(s['centre_deg'])}deg": s["lf_mean_nps_hu2_mm2"] for s in spectrum["sectors"]},
            } for method, spectrum in methods.items())
    return paths + [write_rows(out_dir / f"{name}.csv", rows) for name, rows in tables.items() if rows]
