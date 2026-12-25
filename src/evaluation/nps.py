"""Noise and residual-noise power spectrum utilities with physical units."""

from __future__ import annotations

import numpy as np
from collections.abc import Sequence

ROI = tuple[int, int, int, int]  # x, y, width, height


def _normalize_rois(roi: ROI | Sequence[ROI]) -> list[ROI]:
    """Normalize one ROI or a sequence of ROIs and require equal patch sizes."""
    values = list(roi)
    if len(values) == 4 and all(np.isscalar(value) for value in values):
        rois = [tuple(map(int, values))]
    else:
        rois = [tuple(map(int, value)) for value in values]
    if not rois or any(len(value) != 4 for value in rois):
        raise ValueError("roi must be (x, y, width, height) or a non-empty sequence of such ROIs")
    sizes = {(value[2], value[3]) for value in rois}
    if len(sizes) != 1:
        raise ValueError("All NPS ROIs must have the same width and height")
    return rois


def _as_stack(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float64)
    if array.ndim == 2:
        return array[None]
    if array.ndim != 3:
        raise ValueError("NPS input must be 2-D or a 3-D stack")
    return array


def _crop(image: np.ndarray, roi: ROI | None) -> np.ndarray:
    if roi is None:
        return image
    x, y, width, height = map(int, roi)
    if min(x, y) < 0 or min(width, height) <= 0 or y + height > image.shape[0] or x + width > image.shape[1]:
        raise ValueError(f"ROI {roi} exceeds image shape {image.shape}; expected (x, y, width, height)")
    return image[y:y + height, x:x + width]


def _detrend(patch: np.ndarray, mode: str) -> np.ndarray:
    if mode == "mean":
        return patch - patch.mean()
    if mode == "linear":
        yy, xx = np.indices(patch.shape)
        design = np.column_stack((np.ones(patch.size), xx.ravel(), yy.ravel()))
        coefficients, *_ = np.linalg.lstsq(design, patch.ravel(), rcond=None)
        return patch - (design @ coefficients).reshape(patch.shape)
    raise ValueError("detrend must be 'mean' or 'linear'")


def radial_average(nps_2d: np.ndarray, pixel_spacing_mm: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Radially average a centered 2-D NPS into cycles/mm."""
    dy, dx = map(float, pixel_spacing_mm)
    fy = np.fft.fftshift(np.fft.fftfreq(nps_2d.shape[0], d=dy))
    fx = np.fft.fftshift(np.fft.fftfreq(nps_2d.shape[1], d=dx))
    radius = np.hypot(fy[:, None], fx[None, :])
    step = min(abs(fy[1] - fy[0]), abs(fx[1] - fx[0]))
    maximum = min(0.5 / dy, 0.5 / dx)
    edges = np.arange(0.0, maximum + step, step)
    indices = np.digitize(radius.ravel(), edges) - 1
    values = np.full(edges.size - 1, np.nan)
    for index in range(values.size):
        selected = nps_2d.ravel()[indices == index]
        if selected.size:
            values[index] = selected.mean()
    return 0.5 * (edges[:-1] + edges[1:]), values


def normalize_nps(frequency: np.ndarray, nps: np.ndarray) -> np.ndarray:
    """Normalize a radial NPS so its integral over frequency is one."""
    frequency, nps = _validate_curve(frequency, nps, "NPS")
    area = float(_trapezoid(nps, frequency))
    if not np.isfinite(area) or area <= 0:
        raise ValueError("NPS area must be finite and positive")
    return nps / area


def _trapezoid(values: np.ndarray, x: np.ndarray) -> float:
    # np.trapz was removed in NumPy 2.x in favour of np.trapezoid.  The lazy
    # branch keeps NumPy 1.x support without evaluating the missing attribute.
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(integrate(values, x))


def _validate_curve(
    frequency: np.ndarray, values: np.ndarray, name: str
) -> tuple[np.ndarray, np.ndarray]:
    frequency = np.asarray(frequency, dtype=np.float64).reshape(-1)
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if frequency.size < 2 or values.size != frequency.size:
        raise ValueError(f"{name} and frequency must have the same length of at least two")
    if not np.all(np.isfinite(frequency)) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} and frequency must contain only finite values")
    if np.any(np.diff(frequency) <= 0):
        raise ValueError("frequency must be strictly increasing")
    return frequency, values


def align_nnps_curves(
    frequency_a: np.ndarray,
    nnps_a: np.ndarray,
    frequency_b: np.ndarray,
    nnps_b: np.ndarray,
    num_points: int | None = None,
    frequency_min: float | None = None,
    frequency_max: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linearly align two nNPS curves inside their valid overlapping range."""
    fa, a = _validate_curve(frequency_a, nnps_a, "nNPS A")
    fb, b = _validate_curve(frequency_b, nnps_b, "nNPS B")
    lower = max(fa[0], fb[0], -np.inf if frequency_min is None else float(frequency_min))
    upper = min(fa[-1], fb[-1], np.inf if frequency_max is None else float(frequency_max))
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("nNPS curves have no valid overlapping frequency range")
    if num_points is None:
        count_a = int(np.count_nonzero((fa >= lower) & (fa <= upper)))
        count_b = int(np.count_nonzero((fb >= lower) & (fb <= upper)))
        num_points = max(count_a, count_b, 2)
    if int(num_points) < 2:
        raise ValueError("num_points must be at least two")
    common = np.linspace(lower, upper, int(num_points))
    return common, np.interp(common, fa, a), np.interp(common, fb, b)


def compute_nnps_distance(
    frequency_a: np.ndarray,
    nnps_a: np.ndarray,
    frequency_b: np.ndarray,
    nnps_b: np.ndarray,
    metric: str = "l2",
    *,
    num_points: int | None = None,
    frequency_min: float | None = None,
    frequency_max: float | None = None,
) -> float:
    """Compute a continuous L1 or L2 distance on a common frequency grid."""
    common, a, b = align_nnps_curves(
        frequency_a, nnps_a, frequency_b, nnps_b, num_points,
        frequency_min, frequency_max,
    )
    difference = a - b
    if metric == "l1":
        return _trapezoid(np.abs(difference), common)
    if metric == "l2":
        return float(np.sqrt(_trapezoid(difference**2, common)))
    raise ValueError("metric must be 'l1' or 'l2'")


def compute_nps_features(frequency: np.ndarray, nps: np.ndarray, noise_std: float) -> dict[str, float]:
    finite = np.isfinite(nps)
    f = frequency[finite]
    power = nps[finite]
    area = _trapezoid(power, f)
    denominator = float(np.sum(power))
    return {
        "noise_std": float(noise_std),
        "nps_area": area,
        # The peak of a spectrum without positive power is undefined; argmax
        # would otherwise silently report the first (lowest) frequency bin.
        "nps_peak_frequency": float(f[np.argmax(power)]) if power.size and power.max() > 0 else float("nan"),
        "nps_centroid_frequency": float(np.sum(f * power) / denominator) if denominator > 0 else float("nan"),
    }


def _normalize_radial_nps(frequency: np.ndarray, radial_nps: np.ndarray) -> np.ndarray:
    """Unit-area normalization of a radial NPS that tolerates degenerate input.

    Empty radial bins (NaN) are excluded from the trapezoid integral and stay
    NaN in the output.  A spectrum without positive power — for example an
    exactly zero residual in a noiseless validation — has no meaningful
    normalized shape, so every bin is NaN instead of raising and discarding
    the otherwise valid zero NPS.
    """
    finite = np.isfinite(radial_nps)
    nnps = np.full(radial_nps.shape, np.nan)
    if np.count_nonzero(finite) >= 2 and np.any(radial_nps[finite] > 0):
        nnps[finite] = normalize_nps(frequency[finite], radial_nps[finite])
    return nnps


def compute_nps(
    image: np.ndarray,
    pixel_spacing_mm: tuple[float, float],
    roi: ROI | Sequence[ROI],
    detrend: str = "mean",
    window: str = "hann",
) -> dict[str, np.ndarray | float]:
    """Compute NPS averaged over all frames and equal-sized rectangular ROIs.

    The normalized ``nnps`` is NaN in empty radial bins and everywhere when
    the spectrum has no positive power (e.g. an exactly zero residual); the
    unnormalized ``nps`` and ``nps_2d`` stay valid in those cases.
    """
    dy, dx = map(float, pixel_spacing_mm)
    spectra, standard_deviations = [], []
    rois = _normalize_rois(roi)
    for frame in _as_stack(image):
        for current_roi in rois:
            noise = _detrend(_crop(frame, current_roi), detrend)
            standard_deviations.append(float(noise.std()))
            if window == "hann":
                weights = np.outer(np.hanning(noise.shape[0]), np.hanning(noise.shape[1]))
            elif window == "none":
                weights = np.ones(noise.shape)
            else:
                raise ValueError("window must be 'hann' or 'none'")
            window_power = float(np.mean(weights**2))
            spectrum = np.fft.fftshift(np.fft.fft2(noise * weights))
            spectra.append(dx * dy * np.abs(spectrum) ** 2 / (noise.size * window_power))
    nps_2d = np.mean(spectra, axis=0)
    frequency, radial_nps = radial_average(nps_2d, (dy, dx))
    nnps = _normalize_radial_nps(frequency, radial_nps)
    return {
        "frequency": frequency,
        "nps": radial_nps,
        "nnps": nnps,
        "nps_2d": nps_2d,
        "roi_count": len(rois),
        "sample_count": len(spectra),
        **compute_nps_features(frequency, radial_nps, float(np.mean(standard_deviations))),
    }


def compute_residual_nps(
    image: np.ndarray,
    reference: np.ndarray,
    pixel_spacing_mm: tuple[float, float],
    roi: ROI | Sequence[ROI] | None = None,
    detrend: str = "mean",
    window: str = "hann",
) -> dict[str, np.ndarray | float]:
    """Compute a residual noise spectrum from image-reference in HU."""
    residual = np.asarray(image) - np.asarray(reference)
    if roi is None:
        roi = (0, 0, residual.shape[-1], residual.shape[-2])
    result = compute_nps(residual, pixel_spacing_mm, roi, detrend=detrend, window=window)
    result["residual"] = residual
    return result


def compute_nps_distance(
    nnps_a: np.ndarray,
    nnps_b: np.ndarray,
    frequency: np.ndarray | tuple[np.ndarray, np.ndarray] | None = None,
    metric: str = "l2",
) -> float:
    """Backward-compatible wrapper for :func:`compute_nnps_distance`."""
    a, b = np.asarray(nnps_a, float), np.asarray(nnps_b, float)
    if not isinstance(frequency, tuple) and a.shape != b.shape:
        raise ValueError("Different nNPS lengths require frequency=(frequency_a, frequency_b)")
    if isinstance(frequency, tuple):
        return compute_nnps_distance(frequency[0], nnps_a, frequency[1], nnps_b, metric)
    if frequency is None:
        frequency = np.arange(a.size, dtype=float)
    return compute_nnps_distance(frequency, a, frequency, b, metric)
