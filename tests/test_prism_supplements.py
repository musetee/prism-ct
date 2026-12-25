"""Unit and regression tests for PRISM-CT P0 fixes and P1 supplement utilities."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scripts.run_prism_supplements import (  # noqa: E402
    build_low_contrast_ttf_phantom,
    compute_circular_radial_ttf,
    compute_equal_dose_i0,
    compute_radial_edge_width_10_90,
)


def test_equal_dose_i0_scales_linearly_with_pitch():
    assert math.isclose(compute_equal_dose_i0(1.0, 3.0e5), 3.0e5, rel_tol=1e-12)
    assert math.isclose(compute_equal_dose_i0(0.55, 3.0e5), 1.65e5, rel_tol=1e-12)
    assert math.isclose(compute_equal_dose_i0(1.35, 3.0e5), 4.05e5, rel_tol=1e-12)
    with pytest.raises(ValueError):
        compute_equal_dose_i0(0.0, 3.0e5)


def test_radial_edge_width_recovers_analytic_gaussian_blur():
    # Synthetic spherical lesion r=7 mm blurred with Gaussian sigma=1.0 mm
    # Analytic 10-90% width of erfc((r - r0)/(sqrt(2)*sigma))/2 is 2 * 1.28155 * sigma ~= 2.563 mm
    sigma_mm = 1.0
    coords = np.arange(-16.0, 16.5, 0.5, dtype=np.float64)
    zz, yy, xx = np.meshgrid(coords, coords, coords, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy + zz * zz)
    vol = 35.0 + 20.0 * 0.5 * (1.0 - erf((rr - 7.0) / (math.sqrt(2.0) * sigma_mm)))
    res = compute_radial_edge_width_10_90(vol, coords, coords, coords, center_xyz_mm=(0.0, 0.0, 0.0), radius_mm=7.0)
    assert abs(res["contrast_hu"] - 20.0) < 0.25
    expected_w = 2.0 * 1.2815515655446004 * sigma_mm
    assert abs(res["width_10_90_mm"] - expected_w) < 0.20


def test_low_contrast_ttf_phantom_spec():
    comps = build_low_contrast_ttf_phantom(contrast_hu=20.0)
    assert len(comps) == 2
    assert math.isclose(comps[0].delta_water_frac, 1.035, abs_tol=1e-9)
    assert math.isclose(comps[1].delta_water_frac, 0.020, abs_tol=1e-9)


def test_circular_radial_ttf_matches_analytic_gaussian_mtf50():
    # Gaussian LSF with sigma=0.75 mm has analytic MTF50 = sqrt(2 ln 2) / (2 pi sigma) ~= 0.2498 cyc/mm
    sigma_mm = 0.75
    coords = np.arange(-54.0, 54.5, 0.75, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.hypot(xx, yy)
    img = 35.0 + 20.0 * 0.5 * (1.0 - erf((rr - 30.0) / (math.sqrt(2.0) * sigma_mm)))
    res = compute_circular_radial_ttf(img, coords, coords, radius_mm=30.0, half_window_mm=10.0)
    expected_mtf50 = math.sqrt(2.0 * math.log(2.0)) / (2.0 * math.pi * sigma_mm)
    assert abs(res["ttf50"] - expected_mtf50) < 0.015
    assert abs(res["contrast_hu"] - 20.0) < 0.25


def test_pwls_mono70_uses_unified_transmission_weights():
    src = (ROOT / "src" / "scripts" / "run_head_ct_benchmark.py").read_text(encoding="utf-8")
    assert 'compute_statistical_weights(p_mono, mode="transmission")' in src
    assert 'compute_statistical_weights(p_m1_h, mode="transmission")' in src
    assert 'compute_statistical_weights(p_mono, mode="uniform")' not in src
    assert 'compute_statistical_weights(p_m1_h, mode="uniform")' not in src


def test_hc_cylinder_uses_unbiased_radial_esf_ttf():
    src = (ROOT / "src" / "scripts" / "run_prism_supplements.py").read_text(encoding="utf-8")
    assert "H.measure_cylinder_mtf50(" not in src
    assert "compute_circular_radial_ttf(sl_avg, g_h.x_coord, g_h.y_coord, radius_mm=50.0, half_window_mm=10.0)" in src
    assert '"b4_hc_radial_ttf"' in src
