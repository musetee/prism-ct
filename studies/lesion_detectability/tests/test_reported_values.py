"""Released results against the reported values, and checks of the pooled detectability index."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))

from observer_stats import check_reported_values, pooled_dprime, posthoc  # noqa: E402


def test_released_results_match_every_reported_value(capsys):
    assert check_reported_values.main() == 0, capsys.readouterr().out


def test_pooled_moments_equal_the_unweighted_sample_moments():
    rng = np.random.default_rng(1)
    scores = rng.normal(3.0, 2.0, (4, 16)) + 100.0 * np.arange(4)[:, None]
    mean, variance = pooled_dprime.pooled_moments(scores, np.ones((1, 4, 16)))
    assert mean[0] == pytest.approx(scores.mean()) and variance[0] == pytest.approx(scores.var(ddof=1))


def test_only_the_pooled_index_sees_offsets_between_strata():
    rng = np.random.default_rng(2)
    s0 = rng.normal(0.0, 1.0, (6, 400))
    s1 = rng.normal(2.0, 1.0, (6, 400))
    offset = 50.0 * np.arange(6)[:, None]
    ones = np.ones((1, 6, 400))
    within = [posthoc.dprime_within(a, ones, b, ones)["dprime"][0] for a, b in ((s0, s1), (s0 + offset, s1 + offset))]
    pooled = [pooled_dprime.dprime_pooled(a, ones, b, ones)[0] for a, b in ((s0, s1), (s0 + offset, s1 + offset))]
    assert within[0] == pytest.approx(within[1]) and within[0] == pytest.approx(2.0, abs=0.1)
    assert pooled[0] == pytest.approx(2.0, abs=0.1) and pooled[1] < 0.05


def test_pooled_table_is_reproduced_from_the_scores(tmp_path):
    pooled_dprime.main(["--out", str(tmp_path / "new.csv")])
    new, old = (list(csv.DictReader(p.open(newline=""))) for p in (tmp_path / "new.csv", STUDY / "results" / "pooled_dprime.csv"))
    assert [(r["method"], r["scope"]) for r in new] == [(r["method"], r["scope"]) for r in old]
    for a, b in zip(new, old):
        for column in ("estimate", "ci95_lo", "ci95_hi"):
            assert float(a[column]) == pytest.approx(float(b[column]), rel=1e-9)
