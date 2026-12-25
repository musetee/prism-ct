"""One-command reproduction of every summary, table, and figure.

From raw ROI caches::

    python -m observer_stats.reproduce --cache-root <root> --out <dir>

From cached scores and the cached mechanism summary (no ROI files needed)::

    python -m observer_stats.reproduce --scores scores_eval_*.csv \
        --mechanism-json mechanism_summary.json --out <dir>

``--verify-against <earlier out dir>`` compares SHA-256 hashes of every regenerated
file with the earlier manifest and exits with status 1 on any mismatch.  When both
``eval_p0`` and ``eval_factorial`` are present, ``factorial_summary.csv`` joins their
matched cells into one size-by-contrast table per site.  The ``posthoc_*.csv`` tables hold
the post hoc score analyses of :mod:`observer_stats.posthoc`.  Outputs carry no timestamps
or paths.  Figure bytes additionally depend on the matplotlib version and installed fonts,
which the manifest records.  Pilot draws are never read.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

if not __package__:  # allow `python path/to/reproduce.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "observer_stats"

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402

from . import figures, inference, mechanism, posthoc  # noqa: E402
from .io_utils import read_json, sha256_file, to_jsonable, write_json, write_rows  # noqa: E402
from .observers import (  # noqa: E402
    OBSERVER_COLUMNS, STAGES, ScoreTable, open_stage, parse_lesion_tag, read_score_table, score_stage,
    write_score_table,
)

MANIFEST = "reproduce_manifest.json"
FACTORIAL_STAGES = ("eval_p0", "eval_factorial")
FACTORIAL_COLUMNS = (
    "site_id", "diameter_mm", "contrast_hu", "source_stage", "lesion_tag", "observer", "contrast_name",
    "pooled_estimate", "pooled_ci95_lo", "pooled_ci95_hi", "within_estimate", "within_ci95_lo", "within_ci95_hi",
    "wfbp_pooled_auc", "fshybrid_pooled_auc",
)


def _site_within_differences(
    cube: inference.ScoreCube, site: str, a: str, b: str, *, n_boot: int, seed: int,
) -> dict[str, dict[str, float]]:
    """Within-stratum ``AUC(a) - AUC(b)`` at one site for each observer, averaged over phases.

    Resampling runs over the whole condition with its report's seed, so the replicates are
    the ones behind that report's ``per_site`` pooled intervals.
    """
    n_site = len(cube.sites)
    strata = np.arange(len(cube.phases)) * n_site + cube.sites.index(site)

    def differences(w0: np.ndarray, w1: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for column in OBSERVER_COLUMNS:
            x, y = (inference.summarize_auc_matrix(
                inference.stratum_auc_matrix(cube.flat("H1", column, m)[strata], w1[:, strata],
                                             cube.flat("H0", column, m)[strata], w0[:, strata]),
                strata.size, 1)["within_mean"] for m in (a, b))
            out[column] = x - y
        return out

    point = differences(*(cube.flat_valid(c)[None].astype(np.float32) for c in ("H0", "H1")))
    chunks = [differences(w0, w1) for w0, w1 in inference._weight_chunks(cube, n_boot, seed)]
    return {c: inference.interval(point[c][0], np.concatenate([k[c] for k in chunks])) for c in OBSERVER_COLUMNS}


def factorial_rows(
    pairs: Sequence[tuple[ScoreTable, dict[str, Any]]], *, expected_draws: int | None = None,
) -> list[dict[str, Any]]:
    """Per-site size-by-contrast cells of ``FS-Hybrid - WFBP``, joined over the P0 and factorial stages.

    ``pairs`` holds each report with the score table it came from.  Pooled values are copied
    from the reports' per-site entries.  Only sites, phantoms, and protocols that occur in the
    factorial stage are used; the result is empty unless both stages are present.
    """
    a, b, _ = inference.CONTRASTS[0]
    name = inference.contrast_name(a, b)
    if not set(FACTORIAL_STAGES) <= {r["condition"]["stage"] for _, r in pairs}:
        return []

    def place(report: dict[str, Any], site: str) -> tuple[str, str, str]:
        return report["condition"]["phantom"], report["condition"]["protocol"], site

    matched = {place(r, s) for _, r in pairs if r["condition"]["stage"] == "eval_factorial" for s in r["sites"]}
    if len({p[:2] for p in matched}) > 1:
        raise ValueError("The factorial stage must use a single phantom and protocol")
    cells: dict[tuple[str, float, float], list[dict[str, Any]]] = {}
    for table, report in pairs:
        condition = report["condition"]
        sites = [s for s in report["sites"] if place(report, s) in matched]
        if condition["stage"] not in FACTORIAL_STAGES or not sites:
            continue
        cube = inference.build_cube(table, condition, expected_draws=expected_draws)
        for site in sites:
            cell = (site, *parse_lesion_tag(condition["lesion_tag"]))
            if cell in cells:
                raise ValueError(f"Factorial cell {cell} is supplied by more than one condition")
            within = _site_within_differences(
                cube, site, a, b, n_boot=report["n_boot"], seed=report["bootstrap_seed"])
            cells[cell] = []
            for observer in OBSERVER_COLUMNS:
                block = report["observers"][observer]
                row = dict(zip(FACTORIAL_COLUMNS, (*cell, condition["stage"], condition["lesion_tag"], observer, name)))
                for scope, value in (("pooled", block["contrasts"][name]["per_site"][site]), ("within", within[observer])):
                    row |= {f"{scope}_{k}": value[k] for k in ("estimate", "ci95_lo", "ci95_hi")}
                row["wfbp_pooled_auc"] = block["methods"][b]["per_site"][site]["estimate"]
                row["fshybrid_pooled_auc"] = block["methods"][a]["per_site"][site]["estimate"]
                cells[cell].append(row)
    return [row for cell in sorted(cells) for row in cells[cell]]


def reproduce(
    out_dir: Path, *, cache_root: Path | None = None, scores: Sequence[Path] = (), mechanism_json: Path | None = None,
    n_boot: int = inference.N_BOOT, n_boot_exchange: int = mechanism.N_BOOT_DECOMPOSITION,
    expected_draws: int | None = None, make_figures: bool = True,
) -> dict[str, Any]:
    """Regenerate all outputs under ``out_dir`` and return the hash manifest."""
    out_dir = Path(out_dir)
    if not scores and cache_root is None:
        raise ValueError("Provide --cache-root and/or --scores")
    stages = [] if cache_root is None else [
        s for s in STAGES if s != "pilot" and (Path(cache_root) / s).is_dir()]
    tables = [read_score_table(p) for p in scores] or [score_stage(cache_root, s) for s in stages]
    tables.sort(key=lambda t: STAGES.index(str(t["stage"][0])))  # independent of argument order
    paths: list[Path] = []
    seen: set[str] = set()
    for table in tables:
        names = sorted(set(table["stage"].tolist()))
        if "pilot" in names:
            raise ValueError("Pilot scores cannot enter the evaluation reproduction")
        if seen & set(names):
            raise ValueError(f"Stage {sorted(seen & set(names))} supplied more than once")
        seen |= set(names)
        paths.append(write_score_table(out_dir / "scores" / f"scores_{'_'.join(names)}.csv", table))
    if not tables:
        raise ValueError("No evaluation stages found")

    pairs = [(table, to_jsonable(inference.run_inference(table, condition, n_boot=n_boot, expected_draws=expected_draws)))
             for table in tables for condition in inference.list_conditions(table)]
    reports = [report for _, report in pairs]
    paths += inference.write_inference(out_dir, reports)
    factorial = factorial_rows(pairs, expected_draws=expected_draws)
    if factorial:
        paths.append(write_rows(out_dir / "factorial_summary.csv", factorial, FACTORIAL_COLUMNS))

    results: list[dict[str, Any]] = []
    if mechanism_json is not None:
        results = read_json(mechanism_json)["conditions"]
    elif cache_root is not None:
        results = [to_jsonable(mechanism.run_mechanism(cache, tag, n_boot=n_boot_exchange))
                   for stage in stages for cache in open_stage(cache_root, stage) for tag in cache.targets]
    supplementary = posthoc.run_posthoc(pairs, results, expected_draws=expected_draws)
    paths += posthoc.write_posthoc(out_dir, supplementary)
    if results:
        paths += mechanism.write_mechanism(out_dir, results)
        if make_figures:
            paths += figures.make_figures(reports, results, out_dir / "figures", supplementary)

    manifest = {
        "settings": {"n_boot": n_boot, "expected_draws": expected_draws, "base_seed": inference.BASE_SEED,
                     "n_boot_exchange": sorted({r["exchange"]["n_boot"] for r in results})},
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "files": {p.relative_to(out_dir).as_posix(): sha256_file(p) for p in sorted(set(paths))},
    }
    write_json(out_dir / MANIFEST, manifest)
    return manifest


def compare_manifests(current: dict[str, Any], reference: dict[str, Any]) -> list[str]:
    """Regenerated files that are absent from, or differ from, the reference manifest."""
    return [name for name, digest in current["files"].items() if reference["files"].get(name) != digest]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--scores", type=Path, nargs="+", default=[])
    parser.add_argument("--mechanism-json", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=inference.N_BOOT)
    parser.add_argument("--n-boot-exchange", type=int, default=mechanism.N_BOOT_DECOMPOSITION)
    parser.add_argument("--expected-draws", type=int)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--verify-against", type=Path, help="earlier output directory to compare hashes with")
    args = parser.parse_args(argv)
    if not args.scores and args.cache_root is None:
        parser.error("provide --cache-root and/or --scores")
    reference = read_json(args.verify_against / MANIFEST) if args.verify_against else None
    manifest = reproduce(
        args.out, cache_root=args.cache_root, scores=args.scores, mechanism_json=args.mechanism_json,
        n_boot=args.n_boot, n_boot_exchange=args.n_boot_exchange, expected_draws=args.expected_draws,
        make_figures=not args.no_figures)
    print(f"Wrote {len(manifest['files'])} files to {args.out}")
    if reference is not None:
        mismatched = compare_manifests(manifest, reference)
        if mismatched:
            print("Reproduction mismatch: " + ", ".join(mismatched), file=sys.stderr)
            return 1
        missing = len(set(reference["files"]) - set(manifest["files"]))
        print(f"All {len(manifest['files'])} files reproduce exactly ({missing} reference files not regenerated)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
