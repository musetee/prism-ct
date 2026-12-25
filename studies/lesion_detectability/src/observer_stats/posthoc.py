"""Post hoc secondary analyses of the frozen scores (not part of the prespecified plan).

Everything here is computed from the cached score tables and ``mechanism_summary.json``;
no ROI file is read.  The prespecified primary endpoint is not modified.

* ``posthoc_h0_counterfactual``: pooled NPW AUC after replacing or removing only the
  noiseless lesion-free score offset of each ``(phase, site)`` stratum.  The same shift is
  applied to both classes, so the lesion signal and the noise stay untouched.  This is a
  simulation-only diagnostic because it needs the noiseless lesion-free image.
* ``posthoc_dprime_within``: ratio of the mean within-stratum signal to the RMS
  within-stratum SD.  Unlike AUC it does not saturate.
* ``posthoc_matched_cone``: wide- and narrow-cone protocols on the same two lesion sites.
* ``posthoc_factorial_joint``: size-by-contrast cells, main effects, and interaction at
  those two sites under one joint resampling of all noise families.

Intervals are percentile 95% intervals of the paired family bootstrap in
:mod:`observer_stats.inference`.  The first three analyses reuse the seed of each
condition's main report, so their replicates are the ones behind the main AUC intervals.

Resampling ``n`` draws with replacement shrinks the expected within-stratum variance by
``(n - 1) / n`` even with Bessel's correction, so the d' replicates center about
``1 / (2 n)`` above the estimate (1.6% at 32 draws) and their percentile intervals sit
correspondingly high.  ``bootstrap_bias`` reports this offset; the factor cancels in the
FS-Hybrid / WFBP ratio.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import inference
from .inference import ScoreCube, contrast_name, interval
from .io_utils import stable_seed, to_jsonable, write_rows
from .observers import OBSERVER_COLUMNS, ScoreTable, concat_tables, parse_lesion_tag

WFBP, SSP_WFBP, HYBRID = "helical_wfbp", "helical_wfbp_ssp_matched", "fs_hybrid"
MATCHED_SITES = ("S0_interpetrous_anchor", "S2_lat_cereb_left")
PRIMARY_LESION = (6.0, 10.0)
NOISY_SPECTRUM = "bhc120"  # spectrum of the noisy scans, hence of the matching noiseless offsets
CONE_ANGLE_DEG = {"C5_": 9.17, "R64_": 1.85, "C5S5_": 1.85}  # half-cone angle by protocol prefix
FACTORIAL_STAGES = ("eval_p0", "eval_factorial")

Pair = tuple[ScoreTable, dict[str, Any]]
Weights = tuple[np.ndarray, np.ndarray]


def _bootstrap(statistic: Callable[[np.ndarray, np.ndarray], dict[Any, np.ndarray]], ones: Weights,
               chunks: Iterator[Weights]) -> dict[Any, tuple[float, np.ndarray]]:
    """Point estimate and replicates of every named statistic; ``statistic`` maps weights to ``(b,)`` arrays."""
    point = statistic(*ones)
    parts = [statistic(w0, w1) for w0, w1 in chunks]
    return {k: (float(v[0]), np.concatenate([p[k] for p in parts])) for k, v in point.items()}


def _ones(cube: ScoreCube) -> Weights:
    return tuple(cube.flat_valid(c)[None].astype(np.float32) for c in ("H0", "H1"))


def _prefixed(prefix: str, value: dict[str, float]) -> dict[str, float]:
    return {f"{prefix}_{k}": value[k] for k in ("estimate", "ci95_lo", "ci95_hi")}


def _subset(table: ScoreTable, keep: np.ndarray) -> ScoreTable:
    return {c: v[keep] for c, v in table.items()}


def _is_primary_lesion(condition: dict[str, str]) -> bool:
    return parse_lesion_tag(condition["lesion_tag"]) == PRIMARY_LESION and "anchor" not in condition["lesion_tag"]


# ---------------------------------------------------------------------------
# 1. Background-only counterfactual
# ---------------------------------------------------------------------------

def noiseless_h0_scores(result: dict[str, Any], cube: ScoreCube, method: str) -> np.ndarray:
    """Noiseless H0 NPW score of every stratum, in the cube's phase-major order.

    ``score_npw_error`` is ``sum(w * (recon - truth))`` with the unit-norm template ``w``.
    Where the true patch is pure background it equals the noiseless NPW score itself, in the
    units of ``score_npw``; ``target_bias_hu`` is a disk mean and would need rescaling.
    """
    rows = {(r["phi_idx"], r["site_id"]): r for r in result["geometry"]["h0_rows"]
            if r["spectrum"] == NOISY_SPECTRUM and r["method"] == method}
    strata = [(p, s) for p in cube.phases for s in cube.sites]
    if missing := [k for k in strata if k not in rows]:
        raise ValueError(f"No noiseless H0 entry for {method} at {missing}")
    if any(rows[k]["pure_background_fraction"] < 1.0 for k in strata):
        raise ValueError("The noiseless H0 score is only known for patches of pure background")
    return np.array([rows[k]["score_npw_error"] for k in strata], float)


def counterfactual_rows(pairs: Sequence[Pair], results: Sequence[dict[str, Any]], *,
                        expected_draws: int | None = None) -> list[dict[str, Any]]:
    """Pooled NPW AUC of native and offset-corrected scores, with paired differences from both natives."""
    column, rows = "score_npw", []
    for table, report in pairs:
        condition = report["condition"]
        if condition["stage"] not in ("eval_p0", "eval_forbild") or not _is_primary_lesion(condition):
            continue
        matching = [r for r in results if r["condition"] == condition]
        if len(matching) != 1:
            raise ValueError(f"Expected one mechanism result for {condition}, found {len(matching)}")
        cube = inference.build_cube(table, condition, columns=(column,), expected_draws=expected_draws)
        offset = {m: noiseless_h0_scores(matching[0], cube, m) for m in (WFBP, HYBRID)}
        variants = {
            "native_wfbp": (WFBP, np.zeros(cube.n_strata)),
            "native_fshybrid": (HYBRID, np.zeros(cube.n_strata)),
            "wfbp_with_fshybrid_h0_offset": (WFBP, offset[HYBRID] - offset[WFBP]),
            "wfbp_self_centered": (WFBP, -offset[WFBP]),
            "fshybrid_self_centered": (HYBRID, -offset[HYBRID]),
        }

        def pooled(w0: np.ndarray, w1: np.ndarray) -> dict[str, np.ndarray]:
            out = {}
            for name, (method, shift) in variants.items():
                s0, s1 = (cube.flat(c, column, method) + shift[:, None] for c in ("H0", "H1"))
                matrix = inference.stratum_auc_matrix(s1, w1, s0, w0)
                out[name] = inference.summarize_auc_matrix(matrix, len(cube.phases), len(cube.sites))["pooled"]
            return out

        stats = _bootstrap(pooled, _ones(cube),
                           inference._weight_chunks(cube, report["n_boot"], report["bootstrap_seed"]))
        for name, (method, shift) in variants.items():
            estimate, replicates = stats[name]
            row = {**condition, "observer": column, "variant": name, "source_method": method,
                   "mean_abs_shift": float(np.abs(shift).mean()),
                   **_prefixed("auc_pooled", interval(estimate, replicates))}
            for native in ("native_wfbp", "native_fshybrid"):
                base, base_replicates = stats[native]
                row |= _prefixed(f"minus_{native}", interval(estimate - base, replicates - base_replicates))
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 2. Within-stratum detectability index
# ---------------------------------------------------------------------------

def weighted_moments(scores: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frequency-weighted mean and Bessel-corrected variance per stratum, each ``(b, stratum)``.

    ``scores`` is ``(stratum, draw)``, ``weights`` is ``(b, stratum, draw)``.  The result
    equals the ordinary mean and ``ddof=1`` variance of the sample in which every draw is
    repeated ``weight`` times; strata with a total weight of at most one are NaN.
    """
    finite = np.isfinite(scores)
    count = np.maximum(finite.sum(axis=1, keepdims=True), 1)
    center = np.where(finite, scores, 0.0).sum(axis=1, keepdims=True) / count
    x = np.where(finite, scores - center, 0.0)  # centring avoids cancellation in the second moment
    w = weights.astype(np.float64)
    total = w.sum(axis=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.einsum("bgn,gn->bg", w, x) / total
        variance = (np.einsum("bgn,gn->bg", w, x * x) - total * mean**2) / (total - 1.0)
    valid = total > 1.0
    return np.where(valid, mean + center[:, 0], np.nan), np.where(valid, np.maximum(variance, 0.0), np.nan)


def dprime_within(s0: np.ndarray, w0: np.ndarray, s1: np.ndarray, w1: np.ndarray) -> dict[str, np.ndarray]:
    """``mean_g(mu1 - mu0) / sqrt(mean_g((var1 + var0) / 2))`` with its numerator and denominator."""
    (m0, v0), (m1, v1) = weighted_moments(s0, w0), weighted_moments(s1, w1)
    signal, variance = inference._mean(m1 - m0, 1), inference._mean(0.5 * (v1 + v0), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"dprime": signal / np.sqrt(variance), "signal": signal, "noise_sd": np.sqrt(variance)}


def _biased_interval(estimate: float, replicates: np.ndarray) -> dict[str, float]:
    """Percentile interval with the mean offset of the replicates from the estimate."""
    finite = replicates[np.isfinite(replicates)]
    return {**interval(estimate, replicates), "bootstrap_bias": float(finite.mean() - estimate) if finite.size else np.nan}


def dprime_rows(pairs: Sequence[Pair], *, expected_draws: int | None = None) -> list[dict[str, Any]]:
    """Within-stratum d' per method, and the paired FS-Hybrid versus WFBP difference and ratio."""
    rows = []
    for table, report in pairs:
        cube = inference.build_cube(table, report["condition"], columns=OBSERVER_COLUMNS, expected_draws=expected_draws)

        def indices(w0: np.ndarray, w1: np.ndarray) -> dict[tuple[str, str, str], np.ndarray]:
            return {(o, m, k): v for o in OBSERVER_COLUMNS for m in cube.methods
                    for k, v in dprime_within(cube.flat("H0", o, m), w0, cube.flat("H1", o, m), w1).items()}

        stats = _bootstrap(indices, _ones(cube),
                           inference._weight_chunks(cube, report["n_boot"], report["bootstrap_seed"]))
        for observer in OBSERVER_COLUMNS:
            base = {**report["condition"], "observer": observer}
            for method in cube.methods:
                rows.append({**base, "kind": "method", "name": method, "n_strata": cube.n_strata,
                             **_biased_interval(*stats[observer, method, "dprime"]),
                             "mean_signal": stats[observer, method, "signal"][0],
                             "rms_within_sd": stats[observer, method, "noise_sd"][0]})
            (a, boot_a), (b, boot_b) = (stats[observer, m, "dprime"] for m in (HYBRID, WFBP))
            with np.errstate(divide="ignore", invalid="ignore"):
                derived = (("difference", contrast_name(HYBRID, WFBP), _biased_interval(a - b, boot_a - boot_b)),
                           ("ratio", f"{HYBRID} / {WFBP}", _biased_interval(np.divide(a, b), boot_a / boot_b)))
            rows += [{**base, "kind": kind, "name": name, "n_strata": cube.n_strata, **value,
                      "mean_signal": None, "rms_within_sd": None} for kind, name, value in derived]
    return rows


# ---------------------------------------------------------------------------
# 3. Cone angle at matched sites
# ---------------------------------------------------------------------------

def _cone_angle(protocol: str) -> float | None:
    return next((angle for prefix, angle in CONE_ANGLE_DEG.items() if protocol.startswith(prefix)), None)


def matched_cone_rows(pairs: Sequence[Pair], *, expected_draws: int | None = None) -> list[dict[str, Any]]:
    """FS-Hybrid contrasts and lesion-free variance per protocol, all on ``MATCHED_SITES``.

    Conditions that already consist of exactly these sites keep their main report; the
    six-site primary condition is restricted and passed through the same inference.  The
    result is empty unless both the primary and the narrow-cone stage cover the sites.
    """
    selected = [(t, r) for t, r in pairs if r["condition"]["stage"] in ("eval_p0", "eval_64row")
                and _is_primary_lesion(r["condition"]) and set(MATCHED_SITES) <= set(r["sites"])]
    if {r["condition"]["stage"] for _, r in selected} != {"eval_p0", "eval_64row"}:
        return []
    rows = []
    for table, report in selected:
        condition = report["condition"]
        if set(report["sites"]) != set(MATCHED_SITES):
            report = inference.run_inference(_subset(table, np.isin(table["site_id"], MATCHED_SITES)), condition,
                                             n_boot=report["n_boot"], expected_draws=expected_draws)
        for observer in OBSERVER_COLUMNS:
            block = report["observers"][observer]
            for reference in (WFBP, SSP_WFBP):
                name = contrast_name(HYBRID, reference)
                row = {**condition, "cone_angle_deg": _cone_angle(condition["protocol"]),
                       "sites": "+".join(MATCHED_SITES), "observer": observer, "contrast_name": name,
                       **_prefixed("pooled", block["contrasts"][name]["pooled"]),
                       **_prefixed("within", block["contrasts"][name]["within_mean"])}
                for label, method in (("fshybrid", HYBRID), ("reference", reference)):
                    entry = block["methods"][method]
                    dispersion = entry["h0_dispersion"] or {}
                    row |= {f"{label}_pooled_auc": entry["pooled"]["estimate"],
                            f"{label}_h0_var_between_corrected_linked": dispersion.get("between_corrected_linked"),
                            f"{label}_h0_var_within": dispersion.get("within")}
                rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# 4. Joint factorial bootstrap
# ---------------------------------------------------------------------------

def factorial_cubes(pairs: Sequence[Pair]) -> tuple[dict[tuple[float, float], ScoreCube], np.ndarray]:
    """One two-site cube per ``(diameter, contrast)`` cell and the labels of all noise families.

    Each cube carries a ``family`` column that indexes the returned labels, so images that
    share a noise family (the lesion-free scans of one stage) are recognized in every cell.
    A cell may draw its sites from different conditions, as the 14 mm, +20 HU cell does.
    Returns no cubes unless the stages jointly supply a complete 2x2 design at both sites.
    """
    if not set(FACTORIAL_STAGES) <= {r["condition"]["stage"] for _, r in pairs}:
        return {}, np.empty(0, dtype=str)
    designs = {(r["condition"]["phantom"], r["condition"]["protocol"]) for _, r in pairs
               if r["condition"]["stage"] == "eval_factorial"}
    if len(designs) > 1:
        raise ValueError("The factorial stage must use a single phantom and protocol")
    (phantom, protocol), = designs
    tables = {str(t["stage"][0]): t for t, r in pairs if r["condition"]["stage"] in FACTORIAL_STAGES}
    table = concat_tables(tables[s] for s in FACTORIAL_STAGES)
    table = _subset(table, np.isin(table["site_id"], MATCHED_SITES) & (table["phantom"] == phantom)
                    & (table["protocol"] == protocol))
    if not table["stage"].size:
        return {}, np.empty(0, dtype=str)
    families, codes = np.unique(table["noise_family_id"], return_inverse=True)
    table["family"] = codes.astype(float)
    grid = {"expected_draws": int(table["draw_idx"].max()) + 1, "expected_sites": MATCHED_SITES,
            "expected_phases": sorted(set(table["phi_idx"].tolist()))}

    sources: dict[tuple[float, float], dict[str, ScoreCube]] = {}
    for condition in inference.list_conditions(table):
        cube = inference.build_cube(table, condition, columns=(*OBSERVER_COLUMNS, "family"), **grid)
        cell = sources.setdefault(parse_lesion_tag(condition["lesion_tag"]), {})
        for j, site in enumerate(cube.sites):
            if cube.v1[:, j].any():
                if site in cell:
                    raise ValueError(f"{site} of one factorial cell is supplied by more than one condition")
                cell[site] = cube
    complete = {cell: s for cell, s in sorted(sources.items()) if set(s) == set(MATCHED_SITES)}
    if len(complete) != 4 or any(len({cell[i] for cell in complete}) != 2 for i in (0, 1)):
        return {}, families

    cubes = {}
    for cell, by_site in complete.items():
        ordered = [(j, by_site[site]) for j, site in enumerate(sorted(MATCHED_SITES))]

        def stack(get: Callable[[ScoreCube], np.ndarray]) -> np.ndarray:
            return np.stack([get(cube)[:, j] for j, cube in ordered], axis=1)

        columns = (*OBSERVER_COLUMNS, "family")
        cubes[cell] = ScoreCube(
            h0={c: stack(lambda q, c=c: q.h0[c]) for c in columns}, h1={c: stack(lambda q, c=c: q.h1[c]) for c in columns},
            v0=stack(lambda q: q.v0), v1=stack(lambda q: q.v1), phases=ordered[0][1].phases, sites=sorted(MATCHED_SITES),
            condition={site: f"{by_site[site].condition['stage']}:{by_site[site].condition['lesion_tag']}"
                       for site in sorted(MATCHED_SITES)})
    return cubes, families


def joint_weights(cubes: dict[tuple[float, float], ScoreCube], families: np.ndarray, n_boot: int,
                  seed: int) -> Iterator[dict[tuple[float, float], Weights]]:
    """Resampling weights of all cells from one draw of counts per noise family.

    Families are resampled within the groups that share everything but the draw index:
    stage, phase, and class, plus site and lesion for H1.  Only families with at least one
    complete image enter.
    """
    codes = {(cell, cls): np.where(cube.flat_valid(cls), cube.flat(cls, "family", cube.methods[0]), families.size).astype(int)
             for cell, cube in cubes.items() for cls in ("H0", "H1")}
    present = np.zeros(families.size + 1, dtype=bool)
    for index in codes.values():
        present[index.ravel()] = True
    present[-1] = False  # placeholder of missing images, always resampled zero times
    groups = np.array([f.rsplit(":", 1)[0] for f in families.tolist()] + [""])
    rng = np.random.default_rng(seed)
    for start in range(0, n_boot, inference.CHUNK):
        counts = inference.family_counts(rng, present, min(inference.CHUNK, n_boot - start), groups)
        yield {cell: (counts[:, codes[cell, "H0"]], counts[:, codes[cell, "H1"]]) for cell in cubes}


def factorial_effects(cells: dict[tuple[float, float], np.ndarray]) -> dict[str, np.ndarray]:
    """Main effects and interaction of a 2x2 ``(diameter, contrast)`` design, high minus low level."""
    (d0, c0), (d1, c1) = min(cells), max(cells)
    low, high = cells[d0, c1] - cells[d0, c0], cells[d1, c1] - cells[d1, c0]
    return {
        "contrast_main_effect": 0.5 * (low + high),
        "diameter_main_effect": 0.5 * (cells[d1, c0] - cells[d0, c0] + cells[d1, c1] - cells[d0, c1]),
        "size_by_contrast_interaction": high - low,
    }


def factorial_joint_rows(pairs: Sequence[Pair]) -> list[dict[str, Any]]:
    """Cells and effects of ``FS-Hybrid - WFBP`` pooled AUC at the two matched sites.

    ``scope`` is ``site_mean`` (AUC pooled over phases within each site, then averaged over
    the two sites) or ``pooled_sites`` (one AUC over all phases and both sites).
    """
    cubes, families = factorial_cubes(pairs)
    if not cubes:
        return []
    n_boot = next(r["n_boot"] for _, r in pairs if r["condition"]["stage"] == "eval_factorial")
    scopes = ("site_mean", "pooled_sites")

    def aucs(weights: dict[tuple[float, float], Weights]) -> dict[tuple[Any, ...], np.ndarray]:
        out = {}
        for cell, cube in cubes.items():
            w0, w1 = weights[cell]
            for observer in OBSERVER_COLUMNS:
                for method in (HYBRID, WFBP):
                    stats = inference.summarize_auc_matrix(
                        inference.stratum_auc_matrix(cube.flat("H1", observer, method), w1,
                                                     cube.flat("H0", observer, method), w0),
                        len(cube.phases), len(cube.sites))
                    out["site_mean", observer, method, cell] = stats["per_site"].mean(axis=1)
                    out["pooled_sites", observer, method, cell] = stats["pooled"]
        return out

    point = aucs({cell: _ones(cube) for cell, cube in cubes.items()})
    parts = [aucs(w) for w in joint_weights(cubes, families, n_boot, stable_seed(inference.BASE_SEED, "posthoc_factorial_joint"))]
    boot = {k: np.concatenate([p[k] for p in parts]) for k in point}

    rows = []
    for observer in OBSERVER_COLUMNS:
        for scope in scopes:
            base = {"observer": observer, "contrast_name": contrast_name(HYBRID, WFBP), "scope": scope}
            estimate, replicates = ({c: v[scope, observer, HYBRID, c] - v[scope, observer, WFBP, c] for c in cubes}
                                    for v in (point, boot))
            for cell, cube in cubes.items():
                rows.append({
                    **base, "quantity": "cell", "diameter_mm": cell[0], "contrast_hu": cell[1],
                    **interval(estimate[cell][0], replicates[cell]),
                    "wfbp_auc": point[scope, observer, WFBP, cell][0],
                    "fshybrid_auc": point[scope, observer, HYBRID, cell][0],
                    "sources": ";".join(f"{site}={source}" for site, source in cube.condition.items())})
            effects, effect_replicates = factorial_effects(estimate), factorial_effects(replicates)
            rows += [{**base, "quantity": name, "diameter_mm": None, "contrast_hu": None,
                      **interval(value[0], effect_replicates[name]),
                      "wfbp_auc": None, "fshybrid_auc": None, "sources": None} for name, value in effects.items()]
    return rows


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_posthoc(pairs: Sequence[Pair], results: Sequence[dict[str, Any]] = (), *,
                expected_draws: int | None = None) -> dict[str, list[dict[str, Any]]]:
    """All post hoc tables that the supplied stages allow, as ``{table name: rows}``.

    ``pairs`` holds each main report with the score table it came from.  The counterfactual
    additionally needs the mechanism ``results`` and is omitted without them.
    """
    tables = {
        "posthoc_h0_counterfactual": counterfactual_rows(pairs, results, expected_draws=expected_draws) if results else [],
        "posthoc_dprime_within": dprime_rows(pairs, expected_draws=expected_draws),
        "posthoc_matched_cone": matched_cone_rows(pairs, expected_draws=expected_draws),
        "posthoc_factorial_joint": factorial_joint_rows(pairs),
    }
    return {name: to_jsonable(rows) for name, rows in tables.items() if rows}


def write_posthoc(out_dir: Path, tables: dict[str, list[dict[str, Any]]]) -> list[Path]:
    return [write_rows(Path(out_dir) / f"{name}.csv", rows) for name, rows in tables.items()]
