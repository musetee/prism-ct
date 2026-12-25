"""Oversampled slanted-edge MTF utilities for CT phantom images."""

from __future__ import annotations

import numpy as np

ROI = tuple[int, int, int, int]  # x, y, width, height


def _crop(image: np.ndarray, roi: ROI) -> np.ndarray:
    x, y, width, height = map(int, roi)
    if min(x, y) < 0 or min(width, height) <= 0 or y + height > image.shape[0] or x + width > image.shape[1]:
        raise ValueError(f"ROI {roi} exceeds image shape {image.shape}; expected (x, y, width, height)")
    return np.asarray(image[y:y + height, x:x + width], dtype=np.float64)


def compute_esf(
    image: np.ndarray,
    roi: ROI,
    pixel_spacing_mm: tuple[float, float],
    oversampling: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate an oversampled ESF by fitting the edge and binning normal distances."""
    if oversampling < 1:
        raise ValueError("oversampling must be positive")
    from scipy.ndimage import sobel

    patch = _crop(image, roi)
    dy, dx = map(float, pixel_spacing_mm)
    gy, gx = sobel(patch, axis=0), sobel(patch, axis=1)
    magnitude = np.hypot(gx, gy)
    threshold = np.percentile(magnitude, 90)
    yy, xx = np.indices(patch.shape)
    selected = magnitude >= threshold
    weights = magnitude[selected]
    if weights.size < 8 or np.sum(weights) <= 0:
        raise ValueError("MTF ROI does not contain a detectable edge")
    points = np.column_stack((xx[selected] * dx, yy[selected] * dy))
    center = np.average(points, axis=0, weights=weights)
    covariance = np.cov((points - center).T, aweights=weights)
    _, vectors = np.linalg.eigh(covariance)
    tangent = vectors[:, -1]
    normal = np.array([-tangent[1], tangent[0]])
    coordinates = np.stack((xx * dx, yy * dy), axis=-1)
    distance = np.tensordot(coordinates - center, normal, axes=([-1], [0]))
    bin_width = min(dx, dy) / oversampling
    edges = np.arange(distance.min(), distance.max() + bin_width, bin_width)
    indices = np.digitize(distance.ravel(), edges) - 1
    positions = 0.5 * (edges[:-1] + edges[1:])
    esf = np.full(positions.shape, np.nan)
    for index in range(esf.size):
        values = patch.ravel()[indices == index]
        if values.size:
            esf[index] = values.mean()
    valid = np.isfinite(esf)
    if valid.sum() < 8:
        raise ValueError("Too few populated oversampled ESF bins")
    esf = np.interp(positions, positions[valid], esf[valid])
    if esf[-1] < esf[0]:
        esf = esf[::-1]
        positions = -positions[::-1]
    return positions, esf


def compute_lsf(position_mm: np.ndarray, esf: np.ndarray) -> np.ndarray:
    """Differentiate the ESF with respect to physical position."""
    return np.gradient(esf, position_mm)


def find_mtf_crossing(frequency: np.ndarray, mtf: np.ndarray, level: float) -> float:
    """Interpolate the first downward MTF crossing."""
    below = np.flatnonzero(mtf <= level)
    if not below.size or below[0] == 0:
        return float("nan")
    high, low = int(below[0]), int(below[0] - 1)
    return float(np.interp(level, [mtf[high], mtf[low]], [frequency[high], frequency[low]]))


def compute_edge_mtf(
    image: np.ndarray,
    roi: ROI,
    pixel_spacing_mm: tuple[float, float],
    oversampling: int = 4,
) -> dict[str, np.ndarray | float]:
    """Return slanted-edge ESF, LSF, MTF, MTF50, and MTF10 in cycles/mm."""
    position, esf = compute_esf(image, roi, pixel_spacing_mm, oversampling)
    lsf = compute_lsf(position, esf)
    windowed_lsf = lsf * np.hanning(lsf.size)
    mtf = np.abs(np.fft.rfft(windowed_lsf))
    if mtf[0] <= 0:
        raise ValueError("Edge ROI produced zero MTF DC response")
    mtf /= mtf[0]
    frequency = np.fft.rfftfreq(lsf.size, d=float(np.mean(np.diff(position))))
    return {
        "position_mm": position,
        "esf": esf,
        "lsf": lsf,
        "frequency": frequency,
        "mtf": mtf,
        "mtf50": find_mtf_crossing(frequency, mtf, 0.5),
        "mtf10": find_mtf_crossing(frequency, mtf, 0.1),
    }
