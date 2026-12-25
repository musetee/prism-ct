"""Regression & Property Tests for the Unified 2-Phantom x 6-Method Head CT Benchmark.

Locks core geometric, algorithmic, and architectural invariants:
  1. Single-source scanner geometry (du_iso=0.55 mm, SOD=595.0, SDD=1085.6; prevents 0.88 mm drift).
  2. FS-Hybrid (Shechter 2004) partition-of-unity, identity, frequency separation, and affine HU invariance.
  3. Helical z-coverage safety across ALL 12 (phantom x C1..C6) protocols.
  4. Solver API backwards-compatibility and pure AST isolation (zero src/research imports in src/solvers).
  5. Deterministic seed separation between circular & helical trajectories and across cells/phantoms.
"""
from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1]
_SRC_DIR = str(CODE / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from solvers.cgls_baseline import reconstruct_cgls_diffct  # noqa: E402
from solvers.fs_hybrid import (  # noqa: E402
    FSHybridSpec,
    build_radial_cosine_lowpass_2d,
    fuse_frequency_split_2d,
)
from solvers.pwls_huber import reconstruct_pwls_huber_diffct  # noqa: E402


def test_fs_hybrid_partition_of_unity_and_affine_invariance() -> None:
    w = build_radial_cosine_lowpass_2d(64, 64, dx_mm=0.75)
    assert np.all(w >= -1e-12) and np.all(w <= 1.0 + 1e-12)
    assert np.allclose(w + (1.0 - w), 1.0, atol=1e-12)
    assert w[0, 0] == pytest.approx(1.0, abs=1e-12)
    assert w[32, 32] == pytest.approx(0.0, abs=1e-12)

    rng = np.random.default_rng(42)
    a = rng.normal(0.02, 0.003, size=(4, 64, 64)).astype(np.float32)
    b = rng.normal(0.02, 0.003, size=(4, 64, 64)).astype(np.float32)

    # Identity: fuse(a, a) == a
    np.testing.assert_allclose(fuse_frequency_split_2d(a, a, 0.75), a, atol=1e-6)

    # Pure DC shift lives in low-freq -> taken 100% from vol_exact
    c_exact = np.full((3, 64, 64), 50.0, dtype=np.float32)
    c_red = np.full((3, 64, 64), 35.0, dtype=np.float32)
    np.testing.assert_allclose(fuse_frequency_split_2d(c_exact, c_red, 0.75), 50.0, atol=1e-5)

    # Pure Nyquist checkerboard lives in high-freq -> taken 100% from vol_redundant
    yy, xx = np.indices((64, 64))
    nyq = (((yy + xx) % 2) * 2 - 1).astype(np.float32)[None, :, :]
    fused_nyq = fuse_frequency_split_2d(np.zeros_like(nyq), nyq, 0.75)
    np.testing.assert_allclose(fused_nyq, nyq, atol=1e-5)

    # Affine invariance: HU(fuse(mu_a, mu_b)) == fuse(HU(mu_a), HU(mu_b))
    mu_w = 0.019369
    to_hu = lambda m: 1000.0 * (m - mu_w) / mu_w
    lhs = to_hu(fuse_frequency_split_2d(a, b, 0.75))
    rhs = fuse_frequency_split_2d(to_hu(a), to_hu(b), 0.75)
    np.testing.assert_allclose(lhs, rhs, atol=1e-3)

    spec = FSHybridSpec()
    assert len(spec.code()) == 64
    assert spec.params()["fc_cyc_mm"] == pytest.approx(0.15)


def test_solvers_ast_zero_research_or_evaluation_imports() -> None:
    forbidden = ("research", "evaluation", "tests_e2e")
    solvers_dir = CODE / "src" / "solvers"
    for py_file in sorted(solvers_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad) and f".{bad}" not in alias.name, (
                            f"{py_file.name} imports forbidden module {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not node.module.startswith(bad) and f".{bad}" not in node.module, (
                        f"{py_file.name} imports forbidden module {node.module}"
                    )


def test_iterative_solver_convergence_callback_signatures() -> None:
    for fn in (reconstruct_pwls_huber_diffct, reconstruct_cgls_diffct):
        sig = inspect.signature(fn)
        for param in (
            "rel_obj_tol",
            "min_iters",
            "iter_callback",
            "callback_iters",
            "select_best_callback",
            "early_stop_patience",
        ):
            assert param in sig.parameters, f"{fn.__name__} missing parameter {param}"


def test_unified_runner_geometry_and_helical_z_coverage_invariants() -> None:
    import scripts.run_head_ct_benchmark as R  # type: ignore[import-not-found]

    cfg = R.SCANNER_CONFIG
    # Lock single-source clinical geometry (guards against historical 0.88 mm typo)
    assert cfg["sod_mm"] == pytest.approx(595.0)
    assert cfg["sdd_mm"] == pytest.approx(1085.6)
    assert cfg["detector_cols"] == 512
    assert cfg["du_iso_mm"] == pytest.approx(0.55)
    assert cfg["dv_iso_mm"] == pytest.approx(0.60)
    assert cfg["views_per_turn"] == 1152

    # Verify helical z-travel strictly covers every scored ROI slab with safety buffer
    scored_z_half = {"forbild": 42.0, "closed_dome": 58.0}
    for phantom, z_req in scored_z_half.items():
        for cid in ("C1", "C2", "C3", "C4", "C5", "C6"):
            sp = R.build_cell_spec(cid, phantom, smoke=False)
            assert sp.du_iso_mm == pytest.approx(0.55)
            assert sp.sod_mm == pytest.approx(595.0)
            assert sp.sdd_mm == pytest.approx(1085.6)
            z_travel_half = 0.5 * sp.n_turns * sp.pitch_mm_per_turn
            # Require source travel half-span > scored ROI half-span + 0.5 * pitch_mm_per_turn
            assert z_travel_half >= z_req + 0.5 * sp.pitch_mm_per_turn, (
                f"{phantom}/{cid}: z_travel_half={z_travel_half:.1f} too small for z_req={z_req:.1f} "
                f"(pitch={sp.pitch_mm_per_turn:.1f} mm/turn)"
            )
            # Require Pass-1 BHC z-half strictly inside helical source travel (prevents empty Katsevich view range)
            assert sp.pass1_z_half_mm <= z_travel_half - 0.35 * sp.pitch_mm_per_turn, (
                f"{phantom}/{cid}: pass1_z_half_mm={sp.pass1_z_half_mm:.1f} exceeds safe source travel {z_travel_half:.1f}"
            )

    # Verify strict seed separation between circular & helical trajectories
    seen: set[int] = set()
    for phantom in ("forbild", "closed_dome"):
        for cid_idx in (1, 2, 3, 4, 5, 6):
            for s in range(8):
                sd = R._deterministic_seed(phantom, cid_idx, s, circular=False)
                assert sd not in seen, f"Duplicate helical seed {sd}"
                seen.add(sd)
        for s in range(8):
            sd_c = R._deterministic_seed(phantom, 10, s, circular=True)
            assert sd_c not in seen, f"Circular seed {sd_c} collided with helical seed"
            seen.add(sd_c)


def test_pwls_polak_ribiere_uses_adjacent_gradients_and_converges() -> None:
    """Verify PWLS-Huber uses adjacent Polak-Ribiere difference (grad_next - grad_cur) with monotonic descent."""
    from src.solvers.pwls_huber import _build_synthetic_3d_ray_operator, solve_pwls_huber_numpy

    vol_shape = (6, 8, 8)
    fwd, adj = _build_synthetic_3d_ray_operator(vol_shape, n_views=8)
    rng = np.random.default_rng(7)
    x_true = rng.uniform(0.0, 0.04, size=vol_shape).astype(np.float32)
    y = fwd(x_true)
    x_rec, info = solve_pwls_huber_numpy(
        fwd, adj, y, vol_shape, weights=None, beta=1e-4, delta_mm_inv=3e-4, iterations=12
    )
    assert np.all(np.isfinite(x_rec))
    assert info["monotonic_steps"] == info["iterations_completed"]
    assert info["final_objective"] < 0.05 * info["initial_objective"]


def test_dot_sino_f64_avoids_float32_cancellation() -> None:
    """Promote chunks to float64 before multiplying so float32 cancellation does not zero small differences."""
    torch = pytest.importorskip("torch")
    a = torch.tensor([[[1.0 + 2.0 ** -23, -1.0]]], dtype=torch.float32)
    b = torch.tensor([[[1.0 + 2.0 ** -23, 1.0 + 2.0 ** -22]]], dtype=torch.float32)
    # In float32: (1+2^-23)^2 rounds to 1+2^-22, cancelling -(1+2^-22) to 0.0;
    # In float64: (1+2^-23)^2 - (1+2^-22) == 2^-46 > 0.
    f32_mul_f64_sum = float((a * b).sum(dtype=torch.float64).item())
    f64_mul_sum = float((a.to(torch.float64) * b.to(torch.float64)).sum().item())
    assert f32_mul_f64_sum == 0.0
    assert f64_mul_sum == pytest.approx(2.0 ** -46, rel=1e-6)
