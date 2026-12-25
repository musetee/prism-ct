"""The averaging depth of the analytic ground truth is the voxel size, never the slice separation."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

import research.head_cb_closeout as C
import research.head_cone_beam as H

REPO_ROOT = Path(__file__).resolve().parents[1]


def centred(n: int, step: float) -> np.ndarray:
    return step * (np.arange(n, dtype=np.float64) - 0.5 * (n - 1))


@pytest.mark.parametrize("spacing", [(0.75, 0.75, 0.75), (1.5, 1.5, 1.5), (0.75, 0.5, 0.5), (1.0, 2.0, 2.0), (0.125, 0.75, 0.75), (0.7, 0.7, 0.7)])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_contiguous_grids_keep_the_spacing_of_their_first_step(spacing, dtype):
    """Every grid used by the benchmark resolves to the value that the former inline rule gave."""
    axes = [centred(n, d).astype(dtype) for n, d in zip((224, 320, 352), spacing)]
    want = tuple(float(abs(np.float64(a[1]) - np.float64(a[0]))) for a in axes)
    assert H.resolve_voxel_spacing_zyx(*axes) == want == pytest.approx(spacing, rel=1e-4)
    assert H.resolve_voxel_spacing_zyx(*(a[::-1] for a in axes)) == pytest.approx(want, rel=1e-4)
    assert H.resolve_voxel_spacing_zyx(*axes, spacing) == spacing  # metadata wins


@pytest.mark.parametrize("z", [
    [-10.125, 1.875],  # the two slices of Figure 1
    [1.875, -10.125],
    [10.125, 13.125, 16.125, 19.125, 22.125, 25.125],  # evenly spaced noise-power slices
    [0.375, 1.875],  # a single skipped slice
    [-0.375, 0.375, 1.875],  # uneven
    [0.375, 0.375],
    [-10.125],  # one slice says nothing about its thickness
    [],
])
def test_selected_slices_need_the_grid_spacing(z):
    physics, xy = H.build_physics_model(), centred(8, 0.75)
    with pytest.raises(ValueError, match="voxel_spacing_zyx"):
        H.resolve_voxel_spacing_zyx(z, xy, xy)
    with pytest.raises(ValueError, match="voxel_spacing_zyx"):
        H.eval_phantom_ground_truth(H.build_head_phantom(), z, xy, xy, physics, sub=1)
    assert H.resolve_voxel_spacing_zyx(z, xy, xy, (0.75, 0.75, 0.75)) == (0.75, 0.75, 0.75)


@pytest.mark.parametrize("bad", [(0.75, 0.75), (0.75, 0.0, 0.75), (-0.75, 0.75, 0.75), (float("nan"), 0.75, 0.75)])
def test_invalid_spacing_is_rejected(bad):
    with pytest.raises(ValueError, match="three positive"):
        H.resolve_voxel_spacing_zyx(*(centred(4, 0.75),) * 3, bad)


def test_masks_refuse_selected_slices():
    """3D erosion between slices that are not neighbours has no meaning."""
    z, xy = np.array([-10.125, 1.875]), centred(16, 0.75)
    for build in (H.build_head_roi_masks, C.build_spherical_head_roi_masks):
        with pytest.raises(ValueError, match="voxel_spacing_zyx"):
            build(np.zeros((2, 16, 16), np.float32), z, xy, xy)


def test_every_call_outside_the_tests_passes_the_spacing():
    calls = []
    for folder in ("src/research", "src/scripts", "scripts", "studies"):
        for path in sorted((REPO_ROOT / folder).rglob("*.py")):
            if "tests" in path.parts:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) == "eval_phantom_ground_truth":
                    calls.append(path.name)
                    assert "voxel_spacing_zyx" in {k.arg for k in node.keywords}, f"{path}:{node.lineno}"
    # The known callers, so that a scan that finds nothing cannot pass.
    assert sorted(calls) == ["fp32_verification_and_qual.py", "pipeline.py", "run_head_ct_benchmark.py", "sites.py"]
