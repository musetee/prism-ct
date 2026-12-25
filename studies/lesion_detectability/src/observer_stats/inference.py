"""Paired empirical ROC inference on fixed-template scores.

Estimands
---------
A *stratum* is one ``(phase, site)`` pair; all strata carry equal weight.

* Pooled AUC compares every H1 score with every H0 score across all strata.  A
  stratum-dependent background shift therefore lowers it.
* Within-stratum AUC compares H1 with H0 of the same stratum only and is immune to
  such shifts.  The gap between the two isolates the cost of cross-stratum bias.

All AUC summaries are averages of blocks of the stratum-by-stratum matrix
``A[g, h] = P(H1 score in g > H0 score in h) + 0.5 P(tie)``, so pooled, per-site,
per-phase, within-stratum, and leave-one-out values share one set of resamples.

Bootstrap
---------
Noise families are resampled with replacement within ``(phase, class)``.  A shared
H0 family keeps all of its linked sites; H1 families exist per site and are
resampled within their site so every site keeps equal weight.  All methods always
move together.  Intervals are percentile intervals conditional on the specified
anatomy, sites, and phases; they do not generalize over sites or phases.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

from .io_utils import stable_seed, write_json, write_rows
from .observers import METHODS4, METRIC_COLUMNS, OBSERVER_COLUMNS, ScoreTable

N_BOOT = 5000
BASE_SEED = 20261216
CHUNK = 2000  # large enough that multithreaded BLAS overhead stays negligible

CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("fs_hybrid", "helical_wfbp", "primary"),
    ("fs_hybrid", "helical_wfbp_ssp_matched", "key_secondary"),
    ("exact_1pi_apodized", "helical_wfbp", "secondary"),
    ("helical_wfbp_ssp_matched", "helical_wfbp", "secondary"),
)


def contrast_name(a: str, b: str) -> str:
    return f"{a} - {b}"


# ---------------------------------------------------------------------------
# Empirical AUC
# ---------------------------------------------------------------------------

def auc_rank(h1: np.ndarray, h0: np.ndarray) -> float:
    """Empirical AUC with half credit for ties (Mann-Whitney rank sum)."""
    h1, h0 = np.ravel(h1), np.ravel(h0)
    if not h1.size or not h0.size:
        return float("nan")
    ranks = rankdata(np.concatenate([h1, h0]))
    return float((ranks[: h1.size].sum() - h1.size * (h1.size + 1) / 2.0) / (h1.size * h0.size))


def auc_bruteforce(h1: np.ndarray, h0: np.ndarray) -> float:
    """Reference O(n^2) pairwise AUC used to verify :func:`auc_rank`."""
    d = np.ravel(h1)[:, None] - np.ravel(h0)[None, :]
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def weighted_auc(h1: np.ndarray, w1: np.ndarray, h0: np.ndarray, w0: np.ndarray) -> float:
    """AUC for nonnegatively weighted samples; zero-weight entries may be NaN."""
    k1, k0 = w1 > 0, w0 > 0
    h1, w1, h0, w0 = h1[k1], w1[k1], h0[k0], w0[k0]
    if not h1.size or not h0.size:
        return float("nan")
    order = np.argsort(h0)
    h0 = h0[order]
    cumulative = np.concatenate([[0.0], np.cumsum(w0[order])])
    below = cumulative[np.searchsorted(h0, h1, "left")] + cumulative[np.searchsorted(h0, h1, "right")]
    return float(0.5 * np.dot(w1, below) / (w1.sum() * cumulative[-1]))


def placements(h1: np.ndarray, h0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-case placement values whose means both equal the AUC."""
    s1, s0 = np.sort(h1), np.sort(h0)
    v1 = (np.searchsorted(s0, h1, "left") + np.searchsorted(s0, h1, "right")) / (2.0 * s0.size)
    v0 = 1.0 - (np.searchsorted(s1, h0, "left") + np.searchsorted(s1, h0, "right")) / (2.0 * s1.size)
    return v1, v0


# ---------------------------------------------------------------------------
# Score cube
# ---------------------------------------------------------------------------

@dataclass
class ScoreCube:
    """Scores of one condition arranged as ``(phase, site, draw, method)`` per class.

    ``v0``/``v1`` flag complete cases: a family-site entry counts only when all methods
    are present, so no method is ever compared on a different set of images.
    """

    h0: dict[str, np.ndarray]
    h1: dict[str, np.ndarray]
    v0: np.ndarray
    v1: np.ndarray
    phases: list[int]
    sites: list[str]
    methods: tuple[str, ...] = METHODS4
    h0_linked: bool = True
    h1_linked: bool = False
    condition: dict[str, Any] = field(default_factory=dict)
    denominators: list[dict[str, Any]] = field(default_factory=list)

    @property
    def n_strata(self) -> int:
        return len(self.phases) * len(self.sites)

    def flat(self, cls: str, column: str, method: str) -> np.ndarray:
        """``(stratum, draw)`` scores with strata in phase-major order; invalid entries are NaN."""
        values = (self.h0 if cls == "H0" else self.h1)[column][..., self.methods.index(method)]
        return values.reshape(self.n_strata, -1)

    def flat_valid(self, cls: str) -> np.ndarray:
        return (self.v0 if cls == "H0" else self.v1).reshape(self.n_strata, -1)


def list_conditions(table: ScoreTable) -> list[dict[str, str]]:
    keys = sorted(set(zip(*(table[c].tolist() for c in ("stage", "phantom", "protocol", "lesion_tag")))))
    return [dict(zip(("stage", "phantom", "protocol", "lesion_tag"), key)) for key in keys]


def build_cube(
    table: ScoreTable, condition: dict[str, str], *,
    columns: Sequence[str] = METRIC_COLUMNS,
    expected_draws: int | None = None,
    expected_phases: Sequence[int] | None = None,
    expected_sites: Sequence[str] | None = None,
) -> ScoreCube:
    """Arrange one condition and account for every expected image.

    Without explicit expectations, the expected draws are the union of draw indices of
    either class and the expected strata are the full phase-by-site grid observed.
    """
    select = np.ones(table["stage"].size, dtype=bool)
    for key in ("stage", "phantom", "protocol", "lesion_tag"):
        select &= table[key] == condition[key]
    if not select.any():
        raise ValueError(f"No rows for condition {condition}")
    t = {c: v[select] for c, v in table.items()}
    phases = sorted(set(t["phi_idx"].tolist()) | set(expected_phases or ()))
    sites = sorted(set(t["site_id"].tolist()) | set(expected_sites or ()))
    draws = sorted(set(t["draw_idx"].tolist()) | set(range(expected_draws or 0)))
    pi, si, di = ({v: i for i, v in enumerate(values)} for values in (phases, sites, draws))
    p = np.array([pi[v] for v in t["phi_idx"].tolist()])
    s = np.array([si[v] for v in t["site_id"].tolist()])
    d = np.array([di[v] for v in t["draw_idx"].tolist()])
    m = np.array([METHODS4.index(v) for v in t["method"].tolist()])
    shape = (len(phases), len(sites), len(draws), len(METHODS4))

    arrays: dict[str, dict[str, np.ndarray]] = {}
    valid: dict[str, np.ndarray] = {}
    linked: dict[str, bool] = {}
    denominators: list[dict[str, Any]] = []
    for cls in ("H0", "H1"):
        rows = t["class_label"] == cls
        index = (p[rows], s[rows], d[rows], m[rows])
        arrays[cls] = {}
        present = np.zeros(shape, dtype=bool)
        present[index] = True
        valid[cls] = present.all(axis=-1)
        for column in columns:
            values = np.full(shape, np.nan)
            values[index] = t[column][rows]
            values[~valid[cls]] = np.nan
            arrays[cls][column] = values
        spans: dict[str, set[str]] = {}
        for family, site in set(zip(t["noise_family_id"][rows].tolist(), t["site_id"][rows].tolist())):
            spans.setdefault(family, set()).add(site)
        linked[cls] = any(len(v) > 1 for v in spans.values())
        for i, phase in enumerate(phases):
            for j, site in enumerate(sites):
                complete = valid[cls][i, j]
                partial = present[i, j].any(axis=-1) & ~complete
                denominators.append({
                    "class_label": cls, "phi_idx": phase, "site_id": site,
                    "n_expected": len(draws), "n_complete": int(complete.sum()),
                    "n_partial_methods": int(partial.sum()),
                    "missing_draws": " ".join(str(draws[k]) for k in np.flatnonzero(~complete)),
                })
    return ScoreCube(
        arrays["H0"], arrays["H1"], valid["H0"], valid["H1"], phases, sites,
        h0_linked=linked["H0"], h1_linked=linked["H1"], condition=dict(condition), denominators=denominators,
    )


# ---------------------------------------------------------------------------
# Paired family bootstrap
# ---------------------------------------------------------------------------

def family_counts(rng: np.random.Generator, present: np.ndarray, n_boot: int,
                  groups: np.ndarray | None = None) -> np.ndarray:
    """Multinomial resampling counts ``(n_boot, n_draws)`` over present families, per group if given."""
    counts = np.zeros((n_boot, present.size), dtype=np.float32)
    for group in ([None] if groups is None else np.unique(groups)):
        index = np.flatnonzero(present if group is None else present & (groups == group))
        if index.size:
            counts[:, index] = rng.multinomial(index.size, np.full(index.size, 1.0 / index.size), size=n_boot)
    return counts


def resample_weights(rng: np.random.Generator, valid: np.ndarray, linked: bool, n_boot: int,
                     groups: np.ndarray | None = None) -> np.ndarray:
    """Resampling weights ``(n_boot, stratum, draw)`` for one class.

    ``valid`` is ``(phase, site, draw)``.  Linked families receive one count per phase
    that every site shares.  ``groups`` optionally restricts resampling to folds.
    """
    n_phase, n_site, n_draw = valid.shape
    weights = np.empty((n_boot, n_phase, n_site, n_draw), dtype=np.float32)
    for p in range(n_phase):
        if linked:
            weights[:, p] = family_counts(rng, valid[p].any(axis=0), n_boot, groups)[:, None, :]
        else:
            for s in range(n_site):
                weights[:, p, s] = family_counts(rng, valid[p, s], n_boot, groups)
    weights *= valid
    return weights.reshape(n_boot, n_phase * n_site, n_draw)


def stratum_auc_matrix(s1: np.ndarray, w1: np.ndarray, s0: np.ndarray, w0: np.ndarray) -> np.ndarray:
    """``A[b, g, h]``: weighted AUC of H1 stratum ``g`` against H0 stratum ``h`` per resample ``b``.

    Integer resampling counts keep every float32 partial sum exact up to 2**24 pairs.
    """
    n_boot, g1, _ = w1.shape
    g0, n0 = s0.shape
    h0 = s0.reshape(-1)
    result = np.empty((n_boot, g1, g0))
    for g in range(g1):
        with np.errstate(invalid="ignore"):
            kernel = (s1[g][:, None] > h0).astype(np.float32) + 0.5 * (s1[g][:, None] == h0).astype(np.float32)
        left = (w1[:, g] @ kernel.astype(np.float32)).reshape(n_boot, g0, n0)
        result[:, g] = np.einsum("bhn,bhn->bh", left, w0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return result / (w1.sum(axis=2)[:, :, None] * w0.sum(axis=2)[:, None, :])


def _mean(values: np.ndarray, axis: int | tuple[int, ...]) -> np.ndarray:
    """Mean that skips empty strata and stays NaN only when every stratum is empty."""
    finite = np.isfinite(values)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(finite, values, 0.0).sum(axis=axis) / finite.sum(axis=axis)


def summarize_auc_matrix(matrix: np.ndarray, n_phase: int, n_site: int) -> dict[str, np.ndarray]:
    """Equal-stratum-weight AUC summaries for ``(b, stratum, stratum)`` matrices."""
    a = matrix.reshape(-1, n_phase, n_site, n_phase, n_site)
    within = np.einsum("bgg->bg", matrix)
    out = {"pooled": _mean(a, (1, 2, 3, 4)), "within_mean": _mean(within, 1), "within": within}
    out["per_site"] = np.stack([_mean(a[:, :, s, :, s], (1, 2)) for s in range(n_site)], axis=1)
    out["per_phase"] = np.stack([_mean(a[:, p, :, p, :], (1, 2)) for p in range(n_phase)], axis=1)
    if n_site > 1:
        keep = [np.delete(np.arange(n_site), s) for s in range(n_site)]
        out["leave_one_site_out"] = np.stack(
            [_mean(a[:, :, k][:, :, :, :, k], (1, 2, 3, 4)) for k in keep], axis=1)
    if n_phase > 1:
        keep = [np.delete(np.arange(n_phase), p) for p in range(n_phase)]
        out["leave_one_phase_out"] = np.stack(
            [_mean(a[:, k][:, :, :, k], (1, 2, 3, 4)) for k in keep], axis=1)
    return out


def stratum_means(scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted mean per stratum, ``(b, stratum)``."""
    clean = np.where(np.isfinite(scores), scores, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.einsum("bgn,gn->bg", weights.astype(np.float64), clean) / weights.sum(axis=2)


def _weight_chunks(cube: ScoreCube, n_boot: int, seed: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    for start in range(0, n_boot, CHUNK):
        size = min(CHUNK, n_boot - start)
        yield (resample_weights(rng, cube.v0, cube.h0_linked, size),
               resample_weights(rng, cube.v1, cube.h1_linked, size))


def _statistics(cube: ScoreCube, column: str, w0: np.ndarray, w1: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    result = {}
    for method in cube.methods:
        s0, s1 = cube.flat("H0", column, method), cube.flat("H1", column, method)
        stats = summarize_auc_matrix(stratum_auc_matrix(s1, w1, s0, w0), len(cube.phases), len(cube.sites))
        stats["mean_difference"] = _mean(stratum_means(s1, w1) - stratum_means(s0, w0), 1)
        result[method] = stats
    return result


def bootstrap_statistics(
    cube: ScoreCube, columns: Sequence[str], n_boot: int, seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Point estimates and replicates as ``[column][method][statistic]`` arrays.

    The same resampled families are applied to every column and method, so any
    difference of replicates is a paired difference.
    """
    ones0 = cube.flat_valid("H0")[None].astype(np.float32)
    ones1 = cube.flat_valid("H1")[None].astype(np.float32)
    point = {c: {m: {k: v[0] for k, v in stats.items()} for m, stats in _statistics(cube, c, ones0, ones1).items()}
             for c in columns}
    chunks: dict[str, dict[str, dict[str, list[np.ndarray]]]] = {
        c: {m: {} for m in cube.methods} for c in columns}
    for w0, w1 in _weight_chunks(cube, n_boot, seed):
        for column in columns:
            for method, stats in _statistics(cube, column, w0, w1).items():
                for key, value in stats.items():
                    if key != "within":
                        chunks[column][method].setdefault(key, []).append(value)
    replicates = {c: {m: {k: np.concatenate(v) for k, v in stats.items()} for m, stats in methods.items()}
                  for c, methods in chunks.items()}
    return point, replicates


def interval(estimate: float, replicates: np.ndarray) -> dict[str, float]:
    """Estimate with its percentile 95% interval."""
    finite = replicates[np.isfinite(replicates)]
    lo, hi = np.percentile(finite, [2.5, 97.5]) if finite.size else (np.nan, np.nan)
    return {"estimate": float(estimate), "ci95_lo": float(lo), "ci95_hi": float(hi),
            "n_valid_replicates": int(finite.size)}


def linearized_se_difference(cube: ScoreCube, column: str, a: str, b: str) -> float:
    """Influence-function SE of ``pooled AUC(a) - pooled AUC(b)`` under the bootstrap's sampling design.

    Requires complete, balanced strata.  Shared H0 families contribute the sum of their
    linked sites' placement values, which carries the cross-site correlation.
    """
    if not (cube.v0.all() and cube.v1.all()):
        raise ValueError("Linearized SE requires complete strata")
    v1, v0 = 0.0, 0.0
    for method, sign in ((a, 1.0), (b, -1.0)):
        s1, s0 = cube.flat("H1", column, method), cube.flat("H0", column, method)
        p1, p0 = placements(s1.ravel(), s0.ravel())
        v1 = v1 + sign * p1.reshape(cube.v1.shape)
        v0 = v0 + sign * p0.reshape(cube.v0.shape)

    def part(v: np.ndarray, linked: bool) -> float:
        units = v.sum(axis=1, keepdims=True) if linked else v
        return float(units.var(axis=-1, ddof=1).sum() / v.shape[-1])

    return float(np.sqrt(part(v1, cube.h1_linked) + part(v0, cube.h0_linked)) / cube.n_strata)


# ---------------------------------------------------------------------------
# Score dispersion
# ---------------------------------------------------------------------------

def variance_decomposition(scores: np.ndarray, valid: np.ndarray, *, linked: bool) -> dict[str, float]:
    """Within- and between-stratum variance of scores shaped ``(phase, site, draw)``.

    ``between_raw`` is the ddof=1 variance of stratum means.  With finite repeats it is
    inflated by the sampling variance of those means; ``between_corrected`` subtracts
    ``mean_g(s_g^2 / n_g)``.  That correction assumes independent stratum means.  Shared
    H0 families correlate the sites of one phase, so ``between_corrected_linked``
    additionally restores the mean between-stratum covariance of the sample means (and
    equals ``between_corrected`` for unlinked classes).  Corrected values may be
    negative; they are not truncated.
    """
    n_phase, n_site, _ = scores.shape
    g_total = n_phase * n_site
    flat, ok = scores.reshape(g_total, -1), valid.reshape(g_total, -1)
    n = ok.sum(axis=1)
    if np.any(n < 2):
        raise ValueError("Every stratum needs at least two complete draws")
    means = np.array([flat[g, ok[g]].mean() for g in range(g_total)])
    variances = np.array([flat[g, ok[g]].var(ddof=1) for g in range(g_total)])
    within = float(variances.mean())
    between = float(means.var(ddof=1)) if g_total > 1 else float("nan")
    bias = float(np.mean(variances / n))
    covariance_sum = 0.0
    if linked:
        for p in range(n_phase):
            for s in range(n_site):
                for q in range(n_site):
                    both = valid[p, s] & valid[p, q]
                    k = int(both.sum())
                    if s != q and k >= 2:
                        cov = np.cov(scores[p, s, both], scores[p, q, both])[0, 1]
                        covariance_sum += cov * k / (n[p * n_site + s] * n[p * n_site + q])
    linked_bias = bias - covariance_sum / (g_total * (g_total - 1)) if g_total > 1 else float("nan")
    grid = means.reshape(n_phase, n_site)
    return {
        "within": within,
        "between_raw": between,
        "between_corrected": between - bias,
        "between_corrected_linked": between - linked_bias,
        "finite_repeat_bias": bias,
        "between_phase_within_site_raw": float(grid.var(axis=0, ddof=1).mean()) if n_phase > 1 else float("nan"),
        "total": float(flat[ok].var(ddof=1)),
        "mean": float(means.mean()),
    }


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

_GROUPED = {
    "per_site": "sites", "per_phase": "phases", "leave_one_site_out": "sites", "leave_one_phase_out": "phases",
}


def _describe(point: dict[str, np.ndarray], boot: dict[str, np.ndarray], cube: ScoreCube) -> dict[str, Any]:
    labels = {"sites": cube.sites, "phases": [str(p) for p in cube.phases]}
    out: dict[str, Any] = {
        "pooled": interval(point["pooled"], boot["pooled"]),
        "within_mean": interval(point["within_mean"], boot["within_mean"]),
        "mean_difference": interval(point["mean_difference"], boot["mean_difference"]),
    }
    within = point["within"]
    finite = within[np.isfinite(within)]
    out["within_distribution"] = {
        "min": finite.min() if finite.size else np.nan, "max": finite.max() if finite.size else np.nan,
        "sd": finite.std(ddof=1) if finite.size > 1 else np.nan, "n_strata": int(finite.size),
    }
    out["pooled_minus_within"] = interval(
        point["pooled"] - point["within_mean"], boot["pooled"] - boot["within_mean"])
    for key, axis in _GROUPED.items():
        if key in point:
            out[key] = {label: interval(point[key][i], boot[key][:, i]) for i, label in enumerate(labels[axis])}
    return out


def _difference(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: a[k] - b[k] for k in a}


def run_inference(
    table: ScoreTable, condition: dict[str, str], *, n_boot: int = N_BOOT, base_seed: int = BASE_SEED,
    observers: Sequence[str] = OBSERVER_COLUMNS, **expectations: Any,
) -> dict[str, Any]:
    """Complete paired ROC report for one evaluation condition."""
    if condition["stage"] == "pilot":
        raise ValueError("Pilot draws are excluded from inference; use pilot_power for the blinded pilot")
    cube = build_cube(table, condition, **expectations)
    seed = stable_seed(base_seed, "roc", *condition.values())
    point, boot = bootstrap_statistics(cube, observers, n_boot, seed)

    def cnr(cls: str, method: str) -> float:
        values = cube.flat(cls, "cnr_signed", method)
        return float(_mean(np.array([np.nanmean(v) if np.isfinite(v).any() else np.nan for v in values]), 0))

    report: dict[str, Any] = {
        "condition": dict(condition), "sites": cube.sites, "phases": cube.phases,
        "n_boot": n_boot, "bootstrap_seed": seed,
        "h0_families_linked_across_sites": cube.h0_linked,
        "h1_families_linked_across_sites": cube.h1_linked,
        "interval_scope": "percentile 95% CI over noise realizations, conditional on anatomy, sites, and phases",
        "denominators": {
            "rows": cube.denominators,
            "n_expected": sum(r["n_expected"] for r in cube.denominators),
            "n_complete": sum(r["n_complete"] for r in cube.denominators),
            "n_missing": sum(r["n_expected"] - r["n_complete"] for r in cube.denominators),
        },
        "observers": {},
    }
    for column in observers:
        methods: dict[str, Any] = {}
        for m, method in enumerate(cube.methods):
            entry = _describe(point[column][method], boot[column][method], cube)
            entry["within_per_stratum"] = [
                {"phi_idx": p, "site_id": s, "auc": float(point[column][method]["within"][i * len(cube.sites) + j])}
                for i, p in enumerate(cube.phases) for j, s in enumerate(cube.sites)]
            entry["h0_dispersion"] = (
                variance_decomposition(cube.h0[column][..., m], cube.v0, linked=cube.h0_linked)
                if np.all(cube.v0.sum(axis=2) >= 2) else None)
            entry["cnr_signed"] = {"h1_mean": cnr("H1", method), "h0_mean": cnr("H0", method)}
            methods[method] = entry
        contrasts = {}
        for a, b, role in CONTRASTS:
            described = _describe(_difference(point[column][a], point[column][b]),
                                  _difference(boot[column][a], boot[column][b]), cube)
            contrasts[contrast_name(a, b)] = {"role": role, **described}
        report["observers"][column] = {"methods": methods, "contrasts": contrasts}
    return report


def report_tables(report: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Flatten one report into tidy CSV rows."""
    prefix = report["condition"]
    summary, strata, details = [], [], []
    for observer, block in report["observers"].items():
        for kind in ("methods", "contrasts"):
            for name, entry in block[kind].items():
                base = {**prefix, "observer": observer, "kind": kind[:-1], "name": name}
                groups = [("pooled", "all", entry["pooled"]), ("within_mean", "all", entry["within_mean"]),
                          ("pooled_minus_within", "all", entry["pooled_minus_within"]),
                          ("mean_score_difference", "all", entry["mean_difference"])]
                groups += [(key, level, value) for key in _GROUPED if key in entry for level, value in entry[key].items()]
                details += [{**base, "statistic": k, "level": level, **value} for k, level, value in groups]
        for method, entry in block["methods"].items():
            base = {**prefix, "observer": observer, "method": method}
            dispersion = entry["h0_dispersion"] or {}
            summary.append({
                **base,
                "auc_pooled": entry["pooled"]["estimate"], "auc_pooled_lo": entry["pooled"]["ci95_lo"],
                "auc_pooled_hi": entry["pooled"]["ci95_hi"],
                "auc_within_mean": entry["within_mean"]["estimate"],
                "auc_within_lo": entry["within_mean"]["ci95_lo"], "auc_within_hi": entry["within_mean"]["ci95_hi"],
                **{f"auc_within_{k}": entry["within_distribution"][k] for k in ("min", "max", "sd")},
                "mean_h1_minus_h0": entry["mean_difference"]["estimate"],
                **{f"h0_{k}": (float(np.sqrt(dispersion[v])) if v in dispersion else None)
                   for k, v in (("sd_total", "total"), ("sd_within", "within"), ("sd_between_raw", "between_raw"))},
                "h0_var_between_corrected": dispersion.get("between_corrected"),
                "h0_var_between_corrected_linked": dispersion.get("between_corrected_linked"),
                "cnr_signed_h1": entry["cnr_signed"]["h1_mean"], "cnr_signed_h0": entry["cnr_signed"]["h0_mean"],
            })
            strata += [{**base, **row} for row in entry["within_per_stratum"]]
    denominators = [{**prefix, **row} for row in report["denominators"]["rows"]]
    return {"auc_summary": summary, "auc_details": details, "auc_per_stratum": strata, "denominators": denominators}


def write_inference(out_dir: Path, reports: Sequence[dict[str, Any]]) -> list[Path]:
    out_dir = Path(out_dir)
    paths = [write_json(out_dir / "inference_summary.json", {"conditions": list(reports)})]
    merged: dict[str, list[dict[str, Any]]] = {}
    for report in reports:
        for name, rows in report_tables(report).items():
            merged.setdefault(name, []).extend(rows)
    return paths + [write_rows(out_dir / f"{name}.csv", rows) for name, rows in merged.items()]
