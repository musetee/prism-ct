"""Resumable work queue of one manifest: plan, write Slurm files, run, report.

    python -m forward_recon.queue_runner plan   --manifest M --cache-root R --stage pilot
    python -m forward_recon.queue_runner sbatch --manifest M --cache-root R --stage pilot --out-dir jobs/
    python -m forward_recon.queue_runner run    --manifest M --cache-root R --jobs jobs/pilot_jobs.json --index 0

Nothing is submitted from here. Finished draws are found on disk and never planned again. At run
time every draw is claimed with an exclusive file, so overlapping jobs cannot compute it twice.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import shlex
import time
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from . import sites as S
from .pipeline import DEFAULT_V12_ROOT, Config, Unit, provenance, run_units, slab_bounds, unit_seed
from .seeds import STAGES
from .study_plan import METHODS4, Condition, load_conditions, manifest_sha256

logger = logging.getLogger("pf_queue")

# Site-specific settings of the generated Slurm files; set the variables for your own cluster.
CLUSTER_PYTHON = os.environ.get("PRISM_CLUSTER_PYTHON", "python")
NUMBA_CACHE = os.environ.get("PRISM_NUMBA_CACHE", "/tmp/numba_cache")
SHORT_PARTITIONS = os.environ.get("PRISM_SHORT_PARTITIONS", "gpu_short")
LONG_PARTITIONS = os.environ.get("PRISM_LONG_PARTITIONS", "gpu_long")
SHORT_LIMIT_MIN = 30

# Planning figures, replaced by measured wall times as soon as shards exist. Backprojection:
# v1.2 stage3_throughput (WFBP 0.229 + Exact 1-PI 0.145 s per 512 x 512 slice).
BACKPROJECTION_S_PER_PIXEL = (0.229 + 0.145) / 512 ** 2
FIXED_S_PER_RECON = 20.0  # noise, filtering, bone projection, image filters (assumed)
SETUP_S = 300.0           # H0 paths and first-use checks of a job (assumed)


# ---------------------------------------------------------------------------
# 1. What is finished, what is missing
# ---------------------------------------------------------------------------


def _case_glob(phi: int, site: str | None, tag: str | None) -> str:
    return f"noisy_{'H0' if site is None else f'H1_{site}_{tag}'}_phi{phi}_d*_*.npz"


def shard_draws(path: Path, cond: Condition, phi: int, site: str | None, tag: str | None) -> set[int]:
    """Draws held by a shard; raises when its content contradicts the manifest."""
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as data:
        draws, seeds, names = data["draw_indices"].tolist(), data["seeds"].tolist(), set(data.files)
    unit = Unit("H0" if site is None else "H1", phi, tuple(draws), site, tag)
    need = {"patch"} if site else {f"patch__{s}" for s in cond.site_ids} | ({"uniform_brain"} if cond.phantom == "closed_dome" else set())
    if seeds != [unit_seed(cond, unit, d)[0] for d in draws] or not need <= names or tuple(meta["methods"]) != METHODS4 \
            or float(meta["i0_photons"]) != cond.i0:
        raise RuntimeError(f"{path} does not match the manifest (seeds, sites, methods or I0); move it away before planning")
    return set(draws)


def finished_draws(root: Path, cond: Condition, phi: int, site: str | None, tag: str | None) -> set[int]:
    done: set[int] = set()
    for path in sorted((root / cond.directory).glob(_case_glob(phi, site, tag))):
        draws = shard_draws(path, cond, phi, site, tag)
        if done & draws:
            raise RuntimeError(f"{path} repeats draws {sorted(done & draws)} of another shard")
        done |= draws
    return done


def _noiseless_done(root: Path, cond: Condition, phi: int) -> bool:
    path = root / cond.directory / f"noiseless_phi{phi}.npz"
    if not path.is_file():
        return False
    with np.load(path, allow_pickle=False) as data:
        return {f"bhc120_h1__{s}__{les.lesion_tag}" for s, les in cond.targets} <= set(data.files)


def missing_units(cond: Condition, root: Path, shard_size: int = 8) -> list[Unit]:
    """Units still to compute; shards keep a fixed draw raster and never span a finished draw."""
    units = []
    for phi in cond.phases:
        if not _noiseless_done(root, cond, phi):
            units.append(Unit("noiseless", phi))
        for site, tag in [(None, None), *((s, les.lesion_tag) for s, les in cond.targets)]:
            done = finished_draws(root, cond, phi, site, tag)
            run: list[int] = []
            for d in range(cond.n_draws + 1):
                if run and (d == cond.n_draws or d in done or d % shard_size == 0):
                    units.append(Unit("H0" if site is None else "H1", phi, tuple(run), site, tag))
                    run = []
                if d < cond.n_draws and d not in done:
                    run.append(d)
    for phi, draw, site, tag in cond.spot_checks:
        unit = Unit("fullvol", phi, (draw,), site, tag)
        if not (root / cond.directory / unit.file_name()).is_file():
            units.append(unit)
    return units


# ---------------------------------------------------------------------------
# 2. Runtime estimate and job packing
# ---------------------------------------------------------------------------


def seconds_per_recon(cond: Condition, root: Path) -> tuple[float, str]:
    """Wall time of one noisy four-method reconstruction on the z-slab."""
    measured = []
    for p in root.glob(f"*/{cond.phantom}_{cond.protocol}/noisy_*.meta.json"):
        m = json.loads(p.read_text(encoding="utf-8"))
        if m.get("n_draws"):
            measured.append(m["wall_sec"] / m["n_draws"])
    if measured:
        return float(median(measured)), f"measured median of {len(measured)} shards"
    nz, ny, nx = S.PHANTOMS[cond.phantom]["vol_shape"]
    a, b = slab_bounds(*S.required_slices(cond.phantom, cond.site_ids), nz)
    p1 = S.PHANTOMS[cond.phantom]["pass1_xy"]
    pixels = (b - a) * ny * nx + 2.0 * S.protocol_spec(cond.phantom, cond.protocol).pass1_z_half_mm / 1.5 * p1[0] * p1[1]
    return FIXED_S_PER_RECON + BACKPROJECTION_S_PER_PIXEL * pixels, "v1.2 throughput model, not measured"


def unit_seconds(unit: Unit, cond: Condition, per_recon: float) -> float:
    if unit.kind == "noiseless":
        return 2.0 * (1 + len(cond.targets)) * per_recon
    if unit.kind == "fullvol":
        nz = S.PHANTOMS[cond.phantom]["vol_shape"][0]
        a, b = slab_bounds(*S.required_slices(cond.phantom, cond.site_ids), nz)
        return (1.0 + nz / (b - a)) * per_recon
    return len(unit.draws) * per_recon


def pack_jobs(cond: Condition, units: list[Unit], per_recon: float, target_min: float) -> list[dict[str, Any]]:
    """Group units of one starting angle into jobs of about ``target_min`` (setup included)."""
    jobs: list[dict[str, Any]] = []
    for phi in dict.fromkeys(u.phi_idx for u in units):
        current: dict[str, Any] | None = None
        for u in (u for u in units if u.phi_idx == phi):
            t = unit_seconds(u, cond, per_recon)
            if current is None or current["est_sec"] + t > 60.0 * target_min:
                current = {"directory": cond.directory, "phi_idx": phi, "est_sec": SETUP_S, "units": []}
                jobs.append(current)
            current["units"].append(asdict(u))
            current["est_sec"] += t
    return jobs


def plan(conditions: Iterable[Condition], root: Path, shard_size: int = 8, target_min: float = 22.0) -> dict[str, Any]:
    jobs, rows = [], []
    for cond in conditions:
        per, source = seconds_per_recon(cond, root)
        units = missing_units(cond, root, shard_size)
        new = pack_jobs(cond, units, per, target_min)
        jobs += new
        rows.append({"condition": cond.directory, "missing_units": len(units),
                     "missing_noisy_draws": sum(len(u.draws) for u in units if u.kind in ("H0", "H1")),
                     "seconds_per_recon": round(per, 1), "estimate_source": source, "jobs": len(new),
                     "gpu_hours": round(sum(j["est_sec"] for j in new) / 3600.0, 2)})
    return {"jobs": jobs, "conditions": rows, "gpu_hours_total": round(sum(r["gpu_hours"] for r in rows), 2)}


# ---------------------------------------------------------------------------
# 3. Slurm files
# ---------------------------------------------------------------------------


def _hms(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def render_sbatch(
    *, name: str, indices: list[int], minutes: int, jobs_file: Path, manifest: Path, cache_root: Path, repo: Path,
    python: str = CLUSTER_PYTHON, v12_root: str = DEFAULT_V12_ROOT, max_parallel: int = 4, mode: str = "z_slab",
    git_sha: str | None = None,
) -> str:
    """One array job; runs of at most 30 min go to the short partitions.

    ``git_sha`` overrides the commit recorded in the metadata, for a deployed copy without ``.git``.
    """
    q = shlex.quote
    partitions = SHORT_PARTITIONS if minutes <= SHORT_LIMIT_MIN else LONG_PARTITIONS
    log_dir = cache_root / "_logs"
    return f"""#!/bin/bash
#SBATCH --job-name=pf_{name}
#SBATCH --partition={partitions}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time={_hms(minutes)}
#SBATCH --array={",".join(map(str, indices))}%{max_parallel}
#SBATCH --output={log_dir}/%x_%A_%a.log

set -euo pipefail
export PYTHONPATH={q(str(repo / S._paths.STUDY_ROOT.relative_to(S._paths.REPO_ROOT) / "src"))}
export PYTHONUNBUFFERED=1
export PF_GIT_SHA={q(git_sha or provenance()["git_sha"])}
export NUMBA_CACHE_DIR={q(NUMBA_CACHE)}
cd {q(str(repo))}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
srun {q(python)} -m forward_recon.queue_runner run \\
    --manifest {q(str(manifest))} --jobs {q(str(jobs_file))} --index "$SLURM_ARRAY_TASK_ID" \\
    --cache-root {q(str(cache_root))} --v12-root {q(v12_root)} --mode {mode} --minutes {minutes}
"""


def write_sbatch(
    result: dict[str, Any], out_dir: Path, label: str, manifest: Path, *, cache_root: Path, **kw: Any,
) -> list[Path]:
    """Write the job list and one array script per partition class; returns the scripts.

    Also creates ``cache_root/_logs``: Slurm opens the log before the script runs, so a missing
    folder makes the job fail without any output.
    """
    out_dir = Path(out_dir).resolve()
    (Path(cache_root) / "_logs").mkdir(parents=True, exist_ok=True)
    jobs_file = out_dir / f"{label}_jobs.json"
    S.write_json_atomic(jobs_file, {"manifest_sha256": manifest_sha256(manifest), **result})
    groups: dict[str, list[tuple[int, int]]] = {}
    for i, job in enumerate(result["jobs"]):
        minutes = int(math.ceil(1.3 * job["est_sec"] / 300.0)) * 5  # 30 % margin, 5 min steps
        groups.setdefault("short" if minutes <= SHORT_LIMIT_MIN else "long", []).append((i, minutes))
    scripts = []
    for cls, items in groups.items():
        path = out_dir / f"{label}_{cls}.sbatch"
        path.write_text(render_sbatch(name=label, indices=[i for i, _ in items], minutes=max(m for _, m in items),
                                      jobs_file=jobs_file, manifest=Path(manifest).resolve(), cache_root=cache_root, **kw), encoding="utf-8")
        scripts.append(path)
    return scripts


# ---------------------------------------------------------------------------
# 4. Execution with per-draw claims
# ---------------------------------------------------------------------------


class Claims:
    """Exclusive claim files, one per draw; a claim expires with the wall time of its job."""

    def __init__(self, root: Path, cond: Condition, minutes: float) -> None:
        self.folder = root / "_claims" / cond.directory
        self.ttl = 60.0 * minutes + 300.0
        self.held: list[Path] = []
        self.folder.mkdir(parents=True, exist_ok=True)

    def _paths(self, unit: Unit) -> list[Path]:
        stem = re.sub(r"(_d\d+)+(_\d+)?\.npz$|\.npz$", "", unit.file_name())
        return [self.folder / f"{stem}_d{d:04d}" for d in unit.draws] or [self.folder / stem]

    def acquire(self, unit: Unit) -> bool:
        taken: list[Path] = []
        for p in self._paths(unit):
            try:
                if p.exists() and time.time() > float(json.loads(p.read_text() or "{}").get("expires", math.inf)):
                    p.unlink(missing_ok=True)
                fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                for q in taken:
                    q.unlink(missing_ok=True)
                return False
            with os.fdopen(fd, "w") as f:
                json.dump({"job": os.environ.get("SLURM_JOB_ID", ""), "pid": os.getpid(), "expires": time.time() + self.ttl}, f)
            taken.append(p)
        self.held += taken
        return True

    def release(self) -> None:
        for p in self.held:
            p.unlink(missing_ok=True)
        self.held.clear()


def run_job(job: dict[str, Any], conditions: list[Condition], cfg: Config, minutes: float) -> list[Path]:
    """Run one packed job, skipping finished or claimed units and stopping before the time limit."""
    cond = next(c for c in conditions if c.directory == job["directory"])
    units = [Unit(**{**u, "draws": tuple(u["draws"])}) for u in job["units"]]
    claims, start = Claims(cfg.cache_root, cond, minutes), time.monotonic()
    per = seconds_per_recon(cond, cfg.cache_root)[0]

    def finished(u: Unit) -> bool:
        if u.kind == "noiseless":
            return _noiseless_done(cfg.cache_root, cond, u.phi_idx)
        if u.kind == "fullvol":
            return (cfg.cache_root / cond.directory / u.file_name()).is_file()
        return bool(set(u.draws) & finished_draws(cfg.cache_root, cond, u.phi_idx, u.site_id, u.lesion_tag))

    def before(u: Unit) -> bool:
        if time.monotonic() - start + 1.1 * unit_seconds(u, cond, per) > 60.0 * minutes:
            logger.warning("skip %s: not enough time left, plan again", u.file_name())
            return False
        if not claims.acquire(u):
            logger.info("skip %s: claimed by another job", u.file_name())
            return False
        if finished(u):
            logger.info("skip %s: already on disk", u.file_name())
            return False
        return True

    try:
        return run_units(cond, units, cfg, before=before)
    finally:
        claims.release()


def main() -> None:
    ap = argparse.ArgumentParser(description="Plan, script and run the shared GPU queue")
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("plan", "sbatch", "run"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--cache-root", type=Path, required=True)
        p.add_argument("--stage", choices=STAGES)
        p.add_argument("--v12-root", default=DEFAULT_V12_ROOT)
        p.add_argument("--mode", choices=("z_slab", "full_volume"), default="z_slab")
        if name != "run":
            p.add_argument("--shard-size", type=int, default=8)
            p.add_argument("--target-min", type=float, default=22.0, help="estimated minutes per job")
        if name == "sbatch":
            p.add_argument("--out-dir", type=Path, required=True)
            p.add_argument("--repo", type=Path, default=S._paths.REPO_ROOT, help="repository path on the cluster")
            p.add_argument("--python", default=CLUSTER_PYTHON)
            p.add_argument("--max-parallel", type=int, default=4)
            p.add_argument("--git-sha", help="commit to record in the metadata (default: PF_GIT_SHA, else HEAD of this checkout)")
        if name == "run":
            p.add_argument("--jobs", type=Path, required=True)
            p.add_argument("--index", type=int, required=True)
            p.add_argument("--minutes", type=float, default=30.0)
            p.add_argument("--no-v12-cache", action="store_true", help="project H0 directly")
            p.add_argument("--device", default="cuda")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    conditions = load_conditions(args.manifest, args.stage)

    if args.command == "run":
        payload = json.loads(args.jobs.read_text(encoding="utf-8"))
        sha = manifest_sha256(args.manifest)
        if payload["manifest_sha256"] != sha:
            raise SystemExit("The manifest changed after planning; run 'sbatch' again")
        cfg = Config(args.cache_root, None if args.no_v12_cache else Path(args.v12_root), args.device, args.mode, sha)
        written = run_job(payload["jobs"][args.index], conditions, cfg, args.minutes)
        print(f"{len(written)} files written")
        return

    result = plan(conditions, args.cache_root, args.shard_size, args.target_min)
    print(json.dumps({k: v for k, v in result.items() if k != "jobs"}, indent=2))
    if args.command == "sbatch":
        for script in write_sbatch(result, args.out_dir, args.stage or "all", args.manifest, cache_root=args.cache_root.resolve(),
                                   repo=args.repo, python=args.python, v12_root=args.v12_root,
                                   max_parallel=args.max_parallel, mode=args.mode, git_sha=args.git_sha):
            print(f"sbatch {script}")


if __name__ == "__main__":
    main()
