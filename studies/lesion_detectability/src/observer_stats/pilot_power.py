"""Blinded pilot difficulty decision and pilot-based precision projection.

Blinding: :func:`blinded_pooled_auc` returns one number averaged over all methods,
and :func:`recommend_contrast` accepts only that number.  Per-method AUCs, method
differences, and the simulated difference itself never leave this module; the power
report contains interval half-widths only.

Precision model: pilot scores are split into stratum means and centred residuals.
Residual covariance is pooled over pilot strata and keeps cross-method pairing; for
shared H0 families the cross-site block is kept too.  Stratum means (H0 level and
H1 - H0 signal per method) get method-joint Gaussian site effects and cross-phase
effects whose covariances are the pilot between-stratum covariances minus the
sampling covariance of the pilot means.  Shared H0 noise common to all sites cancels
in between-site differences, so only its site-specific part is subtracted there.
Every simulated 6-site x 8-phase study is
analysed with the influence-function SE of the pooled AUC difference, which is
checked against the paired family bootstrap on one simulated study per ``N``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .inference import (
    BASE_SEED, CONTRASTS, ScoreCube, bootstrap_statistics, build_cube, interval, linearized_se_difference,
    stratum_auc_matrix, summarize_auc_matrix,
)
from .io_utils import stable_seed, write_json
from .observers import ScoreTable, read_score_table, score_stage, write_score_table

DEFAULT_TAG = "d6_c10_default"
DEFAULT_DIAMETER_MM = 6.0
DEFAULT_CONTRAST_HU = 10.0
AUC_HIGH, AUC_LOW = 0.95, 0.55
HALF_WIDTH_TARGET = 0.05
N_GRID = (32, 64, 128)
FULL_SITES, FULL_PHASES = 6, 8


def recommend_contrast(blinded_auc: float) -> float:
    """Frozen rule: +5 HU above 0.95, +15 HU below 0.55, otherwise +10 HU (6 mm target)."""
    if not 0.0 <= blinded_auc <= 1.0:
        raise ValueError(f"Blinded AUC {blinded_auc} is outside [0, 1]")
    if blinded_auc > AUC_HIGH:
        return 5.0
    return 15.0 if blinded_auc < AUC_LOW else DEFAULT_CONTRAST_HU


def blinded_pooled_auc(cube: ScoreCube, column: str = "score_npw") -> float:
    """Pooled AUC averaged over methods; nothing method-specific is returned."""
    w0 = cube.flat_valid("H0")[None].astype(np.float32)
    w1 = cube.flat_valid("H1")[None].astype(np.float32)
    values = [
        summarize_auc_matrix(
            stratum_auc_matrix(cube.flat("H1", column, m), w1, cube.flat("H0", column, m), w0),
            len(cube.phases), len(cube.sites))["pooled"][0]
        for m in cube.methods]
    return float(np.mean(values))


def pilot_cube(table: ScoreTable, lesion_tag: str = DEFAULT_TAG, expected_draws: int | None = None) -> ScoreCube:
    if set(table["stage"].tolist()) != {"pilot"}:
        raise ValueError("The pilot decision accepts pilot rows only")
    keys = {(a, b) for a, b in zip(table["phantom"].tolist(), table["protocol"].tolist())}
    if len(keys) != 1:
        raise ValueError(f"Expected a single pilot phantom/protocol, found {sorted(keys)}")
    phantom, protocol = keys.pop()
    condition = {"stage": "pilot", "phantom": phantom, "protocol": protocol, "lesion_tag": lesion_tag}
    return build_cube(table, condition, expected_draws=expected_draws)


def difficulty_report(cube: ScoreCube) -> dict[str, Any]:
    auc = blinded_pooled_auc(cube)
    return {
        "blinded_pooled_auc_mean_over_methods": auc,
        "n_methods_averaged": len(cube.methods),
        "recommended_diameter_mm": DEFAULT_DIAMETER_MM,
        "recommended_contrast_hu": recommend_contrast(auc),
        "rule": {"if_gt": AUC_HIGH, "then_hu": 5.0, "if_lt": AUC_LOW, "else_if_low_hu": 15.0,
                 "otherwise_hu": DEFAULT_CONTRAST_HU},
        "n_h0_expected": sum(r["n_expected"] for r in cube.denominators if r["class_label"] == "H0"),
        "n_h0_complete": int(cube.v0.sum()),
        "n_h1_expected": sum(r["n_expected"] for r in cube.denominators if r["class_label"] == "H1"),
        "n_h1_complete": int(cube.v1.sum()),
    }


# ---------------------------------------------------------------------------
# Pilot model
# ---------------------------------------------------------------------------

def _psd_root(covariance: np.ndarray) -> np.ndarray:
    """Factor ``L`` with ``L @ L.T`` equal to the nearest positive-semidefinite matrix."""
    values, vectors = np.linalg.eigh(0.5 * (covariance + covariance.T))
    return vectors * np.sqrt(np.clip(values, 0.0, None))


@dataclass
class PilotModel:
    """Method-joint noise and stratum-mean covariances estimated from pilot scores."""

    grand: np.ndarray        # (2M,) H0 means followed by H1 - H0 signal
    site_cov: np.ndarray     # (2M, 2M)
    phase_cov: np.ndarray    # (2M, 2M)
    h0_within: np.ndarray    # (M, M) same-site noise covariance
    h0_cross: np.ndarray     # (M, M) noise covariance between two sites of one H0 volume
    h1_within: np.ndarray    # (M, M)
    n_pilot_draws: float
    n_pilot_strata: int


def fit_pilot_model(cube: ScoreCube, column: str = "score_npw") -> PilotModel:
    h0, h1 = cube.h0[column], cube.h1[column]
    if min(cube.v0.sum(axis=2).min(), cube.v1.sum(axis=2).min()) < 2:
        raise ValueError("Every pilot stratum needs at least two complete draws per class")
    n_phase, n_site, _, n_method = h0.shape
    mean0, mean1 = np.nanmean(h0, axis=2), np.nanmean(h1, axis=2)
    r0, r1 = h0 - mean0[:, :, None], h1 - mean1[:, :, None]

    def pooled(a: np.ndarray, b: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, int]:
        return a[ok].T @ b[ok], int(ok.sum()) - 1

    def combine(parts: list[tuple[np.ndarray, int]]) -> np.ndarray:
        total = sum(p[0] for p in parts) / sum(p[1] for p in parts)
        return 0.5 * (total + total.T)

    strata = [(p, s) for p in range(n_phase) for s in range(n_site)]
    h0_within = combine([pooled(r0[p, s], r0[p, s], cube.v0[p, s]) for p, s in strata])
    h1_within = combine([pooled(r1[p, s], r1[p, s], cube.v1[p, s]) for p, s in strata])
    h0_cross = np.zeros((n_method, n_method))
    if cube.h0_linked and n_site > 1:
        h0_cross = combine([pooled(r0[p, s], r0[p, q], cube.v0[p, s] & cube.v0[p, q])
                            for p, s in strata for q in range(n_site) if q != s])

    inv0 = float(np.mean(1.0 / cube.v0.sum(axis=2)))
    inv1 = float(np.mean(1.0 / cube.v1.sum(axis=2)))
    error = np.block([[h0_within * inv0, -h0_within * inv0],
                      [-h0_within * inv0, h0_within * inv0 + h1_within * inv1]])
    v = np.concatenate([mean0, mean1 - mean0], axis=-1)  # (phase, site, 2M)
    zero = np.zeros((2 * n_method, 2 * n_method))
    phase_cov, site_cov = zero, zero
    if n_phase > 1:
        dev = (v - v.mean(axis=0, keepdims=True)).reshape(-1, 2 * n_method)
        phase_cov = dev.T @ dev / (n_site * (n_phase - 1)) - error
    if n_site > 1:
        site_mean = v.mean(axis=0)
        # Noise shared by all sites of an H0 volume does not add between-site variance.
        shared = np.kron([[1.0, -1.0], [-1.0, 1.0]], h0_cross * inv0)
        site_cov = np.cov(site_mean, rowvar=False) - (phase_cov + error - shared) / n_phase
    return PilotModel(v.mean(axis=(0, 1)), site_cov, phase_cov, h0_within, h0_cross, h1_within,
                      float(cube.v0.sum(axis=2).mean()), n_phase * n_site)


def simulate_cube(model: PilotModel, n_draws: int, rng: np.random.Generator, *, contrast_scale: float = 1.0,
                  n_sites: int = FULL_SITES, n_phases: int = FULL_PHASES) -> ScoreCube:
    """Draw one synthetic study with the full paired design."""
    m = model.h0_within.shape[0]
    stratum = (model.grand
               + (rng.standard_normal((1, n_sites, 2 * m)) @ _psd_root(model.site_cov).T)
               + (rng.standard_normal((n_phases, n_sites, 2 * m)) @ _psd_root(model.phase_cov).T))
    mean0 = stratum[..., :m]
    mean1 = mean0 + contrast_scale * stratum[..., m:]
    h0_cov = (np.kron(np.eye(n_sites), model.h0_within - model.h0_cross)
              + np.kron(np.ones((n_sites, n_sites)), model.h0_cross))
    noise0 = rng.standard_normal((n_phases, n_draws, n_sites * m)) @ _psd_root(h0_cov).T
    noise0 = noise0.reshape(n_phases, n_draws, n_sites, m).transpose(0, 2, 1, 3)
    noise1 = rng.standard_normal((n_phases, n_sites, n_draws, m)) @ _psd_root(model.h1_within).T
    valid = np.ones((n_phases, n_sites, n_draws), dtype=bool)
    return ScoreCube(
        {"score": mean0[:, :, None] + noise0}, {"score": mean1[:, :, None] + noise1}, valid, valid.copy(),
        list(range(n_phases)), [f"site{i}" for i in range(n_sites)])


def _truncate(cube: ScoreCube, n: int) -> ScoreCube:
    return ScoreCube({"score": cube.h0["score"][:, :, :n]}, {"score": cube.h1["score"][:, :, :n]},
                     cube.v0[:, :, :n], cube.v1[:, :, :n], cube.phases, cube.sites)


def _select_methods(cube: ScoreCube, methods: tuple[str, ...]) -> ScoreCube:
    index = [cube.methods.index(m) for m in methods]
    return ScoreCube({"score": cube.h0["score"][..., index]}, {"score": cube.h1["score"][..., index]},
                     cube.v0, cube.v1, cube.phases, cube.sites, methods=methods)


def project_precision(
    model: PilotModel, *, contrast_hu: float = DEFAULT_CONTRAST_HU, n_grid: Sequence[int] = N_GRID,
    n_sim: int = 200, n_boot_check: int = 1000, base_seed: int = BASE_SEED, target: float = HALF_WIDTH_TARGET,
) -> dict[str, Any]:
    """Distribution of the projected 95% CI half-width of the primary contrast for each ``N``.

    The same simulated strata are reused (truncated) across ``N``.  The signal scales
    linearly from the pilot contrast to ``contrast_hu``.
    """
    a, b, _ = CONTRASTS[0]
    rng = np.random.default_rng(stable_seed(base_seed, "pilot_power", contrast_hu))
    grid = sorted(set(map(int, n_grid)))
    half_widths = {n: np.empty(n_sim) for n in grid}
    checks: dict[int, dict[str, float]] = {}
    for i in range(n_sim):
        full = simulate_cube(model, grid[-1], rng, contrast_scale=contrast_hu / DEFAULT_CONTRAST_HU)
        for n in grid:
            cube = _truncate(full, n)
            half_widths[n][i] = 1.959963984540054 * linearized_se_difference(cube, "score", a, b)
            if i == 0 and n_boot_check:
                _, boot = bootstrap_statistics(_select_methods(cube, (a, b)), ("score",), n_boot_check, stable_seed(base_seed, "check", n))
                ci = interval(0.0, boot["score"][a]["pooled"] - boot["score"][b]["pooled"])
                checks[n] = {"linearized_half_width": float(half_widths[n][0]),
                             "bootstrap_half_width": 0.5 * (ci["ci95_hi"] - ci["ci95_lo"])}
    rows = []
    for n in grid:
        hw = half_widths[n]
        rows.append({
            "n_draws_per_class_per_phase": n, "half_width_mean": float(hw.mean()),
            "half_width_median": float(np.median(hw)), "half_width_p90": float(np.percentile(hw, 90)),
            "half_width_max": float(hw.max()), "fraction_meeting_target": float(np.mean(hw <= target)),
            "bootstrap_check": checks.get(n)})

    def smallest(key: str) -> int | None:
        return next((r["n_draws_per_class_per_phase"] for r in rows if r[key] <= target), None)

    return {
        "contrast": f"{a} - {b} pooled AUC", "target_half_width": target, "assumed_contrast_hu": contrast_hu,
        "design": {"sites": FULL_SITES, "phases": FULL_PHASES}, "n_simulated_studies": n_sim, "rows": rows,
        "smallest_n_median_meets_target": smallest("half_width_median"),
        "smallest_n_p90_meets_target": smallest("half_width_p90"),
        "pilot_basis": {"strata": model.n_pilot_strata, "mean_draws_per_stratum": model.n_pilot_draws},
    }


def run_pilot(table: ScoreTable, out_dir: Path, *, n_sim: int = 200, n_boot_check: int = 1000,
              expected_draws: int | None = None) -> dict[str, Any]:
    cube = pilot_cube(table, expected_draws=expected_draws)
    difficulty = difficulty_report(cube)
    power = project_precision(fit_pilot_model(cube), contrast_hu=difficulty["recommended_contrast_hu"],
                              n_sim=n_sim, n_boot_check=n_boot_check)
    report = {"difficulty": difficulty, "precision": power}
    write_json(Path(out_dir) / "pilot_power.json", report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scores", type=Path, help="scores_pilot.csv")
    source.add_argument("--cache-root", type=Path, help="ROI cache root containing pilot/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-sim", type=int, default=200)
    parser.add_argument("--n-boot-check", type=int, default=1000)
    parser.add_argument("--expected-draws", type=int, default=None)
    args = parser.parse_args(argv)
    if args.scores:
        table = read_score_table(args.scores)
    else:
        table = score_stage(args.cache_root, "pilot")
        write_score_table(args.out / "scores_pilot.csv", table)
    report = run_pilot(table, args.out, n_sim=args.n_sim, n_boot_check=args.n_boot_check,
                       expected_draws=args.expected_draws)
    print(f"Blinded pooled AUC {report['difficulty']['blinded_pooled_auc_mean_over_methods']:.3f} -> "
          f"+{report['difficulty']['recommended_contrast_hu']:g} HU; smallest N (median half-width <= "
          f"{HALF_WIDTH_TARGET}): {report['precision']['smallest_n_median_meets_target']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
