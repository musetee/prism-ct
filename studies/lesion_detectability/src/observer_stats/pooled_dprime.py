"""Pooled and within-stratum detectability index d' of the primary task, with paired bootstrap intervals.

    python -m observer_stats.pooled_dprime --out results/pooled_dprime.csv

Both indices divide the mean lesion response by a root-mean-square score SD. The pooled index uses the
variance of all scores in a class, which includes differences in mean score between lesion sites and
starting angles. The within-stratum index averages the variance inside each site and angle. Equal sampling
gives both the same numerator. Replicates reuse the seed and the resampled noise families of the main report.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from . import inference, posthoc
from .io_utils import read_json, write_rows
from .observers import ScoreTable, read_score_table

STUDY_ROOT = Path(__file__).resolve().parents[2]
OBSERVER = "score_npw"


def pooled_moments(scores: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and sample variance over all strata and draws, one value per row of ``weights``."""
    valid = np.isfinite(scores).reshape(-1)
    s = scores.reshape(-1)[valid]
    w = weights.reshape(len(weights), -1)[:, valid].astype(float)
    center = s.mean()
    x, n = s - center, w.sum(axis=1)
    mean = w @ x / n
    return mean + center, (w @ x**2 - n * mean**2) / (n - 1.0)


def dprime_pooled(s0: np.ndarray, w0: np.ndarray, s1: np.ndarray, w1: np.ndarray) -> np.ndarray:
    (m0, v0), (m1, v1) = pooled_moments(s0, w0), pooled_moments(s1, w1)
    return (m1 - m0) / np.sqrt((v1 + v0) / 2.0)


def rows(table: ScoreTable, report: dict[str, Any], *, expected_draws: int | None = None) -> list[dict[str, Any]]:
    cube = inference.build_cube(table, report["condition"], columns=(OBSERVER,), expected_draws=expected_draws)

    def indices(w0: np.ndarray, w1: np.ndarray) -> dict[tuple[str, str], np.ndarray]:
        out = {}
        for m in cube.methods:
            s0, s1 = cube.flat("H0", OBSERVER, m), cube.flat("H1", OBSERVER, m)
            out[m, "pooled"] = dprime_pooled(s0, w0, s1, w1)
            out[m, "within"] = posthoc.dprime_within(s0, w0, s1, w1)["dprime"]
        return out

    stats = posthoc._bootstrap(indices, posthoc._ones(cube), inference._weight_chunks(
        cube, report["n_boot"], report["bootstrap_seed"]))
    return [{**report["condition"], "observer": OBSERVER, "method": method, "scope": scope,
             **inference.interval(*stats[method, scope])}
            for method in cube.methods for scope in ("pooled", "within")]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--results", type=Path, default=STUDY_ROOT / "results")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    table = read_score_table(args.results / "scores" / "scores_eval_p0.csv")
    report = next(r for r in read_json(args.results / "inference_summary.json")["conditions"]
                  if (r["condition"]["stage"], r["condition"]["lesion_tag"]) == ("eval_p0", "d6_c10"))
    write_rows(args.out, rows(table, report, expected_draws=32))


if __name__ == "__main__":
    main()
