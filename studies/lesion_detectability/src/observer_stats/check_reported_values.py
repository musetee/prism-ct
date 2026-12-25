"""Compare the values reported for the study with the released result files.

    python -m observer_stats.check_reported_values

Each reported value is rounded as printed. The check fails when a released result, rounded to the same
number of decimals, differs. It needs only NumPy and finishes in seconds.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[2] / "results"
WFBP, SSP, EXACT, HYBRID = METHODS = ("helical_wfbp", "helical_wfbp_ssp_matched", "exact_1pi_apodized", "fs_hybrid")
OBSERVERS = ("score_npw", "score_cs", "score_npwe")
GAIN = f"{HYBRID} - {WFBP}"
Check = tuple[str, float, float, int]  # label, reported value, released value, decimals


def table(file: str, **where: str) -> list[dict[str, str]]:
    with (RESULTS / f"{file}.csv").open(newline="", encoding="utf-8") as handle:
        return [r for r in csv.DictReader(handle) if all(r[k] == v for k, v in where.items())]


def one(file: str, **where: str) -> dict[str, str]:
    rows = table(file, **where)
    if len(rows) != 1:
        raise ValueError(f"{file} {where}: expected one row, found {len(rows)}")
    return rows[0]


def compare(label: str, reported: tuple[float, ...], row: dict[str, str], columns: tuple[str, ...], decimals: int) -> Iterator[Check]:
    for value, column in zip(reported, columns, strict=True):
        yield f"{label}, {column}", value, float(row[column]), decimals


def primary() -> Iterator[Check]:
    """NPW scores and detection of the 6 mm, +10 HU lesion over 48 site-angle strata."""
    where = {"stage": "eval_p0", "lesion_tag": "d6_c10", "observer": "score_npw"}
    reported = {
        WFBP: (64.0, 9289.0, 118.6, (.701, .699, .704), (1.000, 1.000, 1.000), (.67, .66, .68), (5.90, 5.82, 6.18)),
        SSP: (63.8, 9246.1, 107.1, (.701, .698, .703), (1.000, 1.000, 1.000), (.67, .66, .68), (6.19, 6.11, 6.48)),
        EXACT: (64.6, 133.5, 231.6, (.992, .990, .994), (.998, .996, .999), (3.42, 3.32, 3.52), (4.31, 4.24, 4.53)),
        HYBRID: (64.7, 132.9, 195.8, (.995, .993, .996), (.999, .998, 1.000), (3.59, 3.50, 3.70), (4.69, 4.62, 4.92)),
    }
    for method, (response, between, within, pooled, matched, d_pooled, d_within) in reported.items():
        auc = one("auc_summary", **where, method=method)
        yield f"{method} lesion response", response, float(auc["mean_h1_minus_h0"]), 1
        variance = one("mechanism_variance", **where, class_label="H0", method=method)
        yield from compare(f"{method} H0 variance", (between, within), variance, ("between_corrected_linked", "within"), 1)
        yield from compare(method, pooled, auc, ("auc_pooled", "auc_pooled_lo", "auc_pooled_hi"), 3)
        yield from compare(method, matched, auc, ("auc_within_mean", "auc_within_lo", "auc_within_hi"), 3)
        for scope, values in (("pooled", d_pooled), ("within", d_within)):
            yield from compare(f"{method} {scope} d'", values, one("pooled_dprime", method=method, scope=scope),
                               ("estimate", "ci95_lo", "ci95_hi"), 2)
    ratio = one("posthoc_dprime_within", **where, kind="ratio")
    yield from compare("within-stratum d' ratio", (.794, .779, .811), ratio, ("estimate", "ci95_lo", "ci95_hi"), 3)


def observers() -> Iterator[Check]:
    """Pooled AUC of every method and observer in the primary dataset."""
    reported = {"score_npw": (.701, .701, .992, .995), "score_cs": (.996, .997, .994, .996), "score_npwe": (.911, .921, .840, .909)}
    for observer, values in reported.items():
        for method, value in zip(METHODS, values, strict=True):
            row = one("auc_summary", stage="eval_p0", lesion_tag="d6_c10", observer=observer, method=method)
            yield f"{method} {observer} pooled AUC", value, float(row["auc_pooled"]), 3


def background_and_contrast() -> Iterator[Check]:
    """Noiseless lesion contrast and lesion-free error at 120 kVp with bone correction."""
    reported = {WFBP: (8.717, 18.884, -23.4, 26.7), SSP: (8.696, 18.878, -23.4, 26.5),
                EXACT: (8.739, 18.894, -0.9, 4.6), HYBRID: (8.768, 18.921, -0.9, 4.7)}
    for method, (small, large, low, high) in reported.items():
        for tag, value in (("d6_c10", small), ("d14_c20_anchor", large)):
            rows = table("mechanism_signal", stage="eval_p0", lesion_tag=tag, spectrum="bhc120", method=method)
            yield f"{method} contrast {tag}", value, float(np.mean([float(r["target_mean_hu"]) for r in rows])), 3
        errors = [float(r["target_bias_hu"]) for r in
                  table("mechanism_h0_error", stage="eval_p0", lesion_tag="d6_c10", spectrum="bhc120", method=method)]
        yield f"{method} smallest background error", low, min(errors), 1
        yield f"{method} largest background error", high, max(errors), 1
        if method in (WFBP, HYBRID):
            yield f"{method} background error range", 50.1 if method == WFBP else 5.6, max(errors) - min(errors), 1


def exchange_and_offset() -> Iterator[Check]:
    """Pooled NPW AUC after exchanging means, noise, or only the background offset."""
    cells = ("M_W+R_W", "M_W+R_H", "M_H+R_W", "M_H+R_H")
    for stage, values, offset in (("eval_p0", (.701, .699, .999, .995), .999), ("eval_forbild", (.729, .727, .996, .979), .995)):
        for cell, value in zip(cells, values, strict=True):
            row = one("mechanism_exchange", stage=stage, lesion_tag="d6_c10", statistic=f"auc_pooled|{cell}")
            yield f"{stage} {cell}", value, float(row["estimate_bias_corrected"]), 3
        row = one("posthoc_h0_counterfactual", stage=stage, variant="wfbp_with_fshybrid_h0_offset")
        yield f"{stage} WFBP with FS-Hybrid background offset", offset, float(row["auc_pooled_estimate"]), 3


def conditions() -> Iterator[Check]:
    """FS-Hybrid minus WFBP pooled AUC in the second phantom and at matched cone angles."""
    columns = ("pooled_estimate", "pooled_ci95_lo", "pooled_ci95_hi")
    cone = {
        ("9.17", "eval_p0"): ((.267, .262, .271), (-.003, -.005, -.001), (-.001, -.004, .002)),
        ("1.85", "R64_64row_p1.00_120kVp_2passBHC"): ((.002, .001, .004), (-.004, -.007, -.002), (-.006, -.009, -.002)),
        ("1.85", "C5S5_320row_s5_p1.00_120kVp_2passBHC"): ((.004, .002, .006), (-.003, -.004, -.001), (-.006, -.008, -.003)),
    }
    for (angle, key), values in cone.items():
        where = {"stage": key} if key == "eval_p0" else {"protocol": key}
        for observer, reported in zip(OBSERVERS, values, strict=True):
            row = one("posthoc_matched_cone", **where, cone_angle_deg=angle, observer=observer, contrast_name=GAIN)
            yield from compare(f"S0 and S2, {key}, {observer}", reported, row, columns, 3)
    for observer, reported in zip(OBSERVERS, ((.250, .242, .256), (-.027, -.035, -.020), (-.003, -.007, .002)), strict=True):
        row = one("auc_details", stage="eval_forbild", observer=observer, kind="contrast", name=GAIN, statistic="pooled", level="all")
        yield from compare(f"FORBILD, {observer}", reported, row, ("estimate", "ci95_lo", "ci95_hi"), 3)


def factorial() -> Iterator[Check]:
    """Lesion diameter by contrast at S0 and S2, NPW."""
    where = {"observer": "score_npw", "contrast_name": GAIN, "scope": "site_mean"}
    cells = {("6.0", "10.0"): (.737, .999, .263, .258, .267), ("6.0", "20.0"): (.904, 1.000, .096, .093, .100),
             ("14.0", "10.0"): (.757, 1.000, .243, .241, .245), ("14.0", "20.0"): (.919, 1.000, .081, .078, .083)}
    for (diameter, contrast), values in cells.items():
        row = one("posthoc_factorial_joint", **where, quantity="cell", diameter_mm=diameter, contrast_hu=contrast)
        yield from compare(f"{diameter} mm, +{contrast} HU", values, row,
                           ("wfbp_auc", "fshybrid_auc", "estimate", "ci95_lo", "ci95_hi"), 3)


SECTIONS = (primary, observers, background_and_contrast, exchange_and_offset, conditions, factorial)


def main() -> int:
    failures = 0
    for section in SECTIONS:
        checks = list(section())
        wrong = [c for c in checks if abs(round(c[2], c[3]) - c[1]) > 1e-9]
        failures += len(wrong)
        print(f"{section.__name__:<26}{len(checks) - len(wrong):>4} of {len(checks)} values match")
        for label, reported, released, decimals in wrong:
            print(f"    {label}: reported {reported:.{decimals}f}, released {released:.{decimals + 2}f}")
    print("PASSED" if not failures else f"FAILED: {failures} values differ")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
