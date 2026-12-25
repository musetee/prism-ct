"""Deterministic noise seeds and the collision-checked registry.

    python -m forward_recon.seeds --manifest manifest_pilot.json --out seed_registry.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from . import _paths  # noqa: F401

from scripts.run_head_ct_benchmark import _deterministic_seed  # noqa: E402

STUDY_TAG = "pf_mechanism_v1"  # part of every hashed seed: changing it changes all noise draws
STAGES: tuple[str, ...] = ("pilot", "eval_p0", "eval_anchor", "eval_forbild", "eval_64row", "eval_factorial")
SHARED_H0, NO_LESION = "SHARED_H0", "NONE"


def _digest64(parts: tuple[Any, ...]) -> int:
    text = json.dumps(list(parts), separators=(",", ":"), ensure_ascii=True)
    return int.from_bytes(hashlib.sha256(text.encode("ascii")).digest()[:8], "big")


def _labels(class_label: str, site_id: str | None, lesion_tag: str | None) -> tuple[str, str]:
    if class_label == "H0":
        if site_id not in (None, SHARED_H0) or lesion_tag not in (None, NO_LESION):
            raise ValueError("H0 is shared by all sites and has no lesion")
        return SHARED_H0, NO_LESION
    if class_label != "H1" or not site_id or not lesion_tag:
        raise ValueError("class_label must be H0, or H1 with a site and a lesion tag")
    return site_id, lesion_tag


def noise_seed(stage: str, phantom: str, protocol: str, phi_idx: int, class_label: str,
               draw_idx: int, site_id: str | None = None, lesion_tag: str | None = None) -> int:
    """Unsigned 64-bit seed of one noisy sinogram."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}")
    site, tag = _labels(class_label, site_id, lesion_tag)
    return _digest64((STUDY_TAG, stage, phantom, protocol, int(phi_idx), class_label, site, tag, int(draw_idx)))


def noise_family_id(stage: str, phantom: str, protocol: str, phi_idx: int, class_label: str,
                    draw_idx: int, site_id: str | None = None, lesion_tag: str | None = None) -> str:
    site, tag = _labels(class_label, site_id, lesion_tag)
    middle = "H0" if class_label == "H0" else f"H1:{site}:{tag}"
    return f"{stage}:{phantom}:{protocol}:phi{int(phi_idx)}:{middle}:d{int(draw_idx):04d}"


def stream_seed(seed: int, *parts: int) -> int:
    """Independent 64-bit sub-stream (view chunk, energy bin) of one sinogram seed."""
    return _digest64((STUDY_TAG, "stream", int(seed), *map(int, parts)))


def v12_reserved_seeds(n_realizations: int = 4096) -> set[int]:
    """Seeds of v1.2 Block E, ``_deterministic_seed('closed_dome', 5, s) + 1e6 * phase``.

    Phase 0 includes the v1.2 main-table seeds; v1.2 used at most 32 realizations.
    """
    return {_deterministic_seed("closed_dome", 5, s) + 1_000_000 * i for i in range(8) for s in range(n_realizations)}


def build_registry(conditions: Iterable[Any]) -> list[dict[str, Any]]:
    """One record per noisy sinogram of the given :class:`study_plan.Condition` objects."""
    records = []
    for c in conditions:
        cases = [("H0", None, None)] + [("H1", s, les.lesion_tag) for s, les in c.targets]
        for phi in c.phases:
            for label, site, tag in cases:
                for draw in range(c.n_draws):
                    args = (c.stage, c.phantom, c.protocol, phi, label, draw, site, tag)
                    records.append({
                        "stage": c.stage, "phantom": c.phantom, "protocol": c.protocol, "phi_idx": phi,
                        "class_label": label, "site_id": site or SHARED_H0, "lesion_tag": tag or NO_LESION,
                        "draw_idx": draw, "noise_family_id": noise_family_id(*args), "seed": noise_seed(*args),
                    })
    return records


def assert_registry(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Raise on any seed or family collision, inside the registry or with v1.2; return a summary."""
    owner: dict[int, str] = {}
    families: set[str] = set()
    reserved = v12_reserved_seeds()
    per_stage: dict[str, int] = {}
    for r in records:
        seed, fam = int(r["seed"]), r["noise_family_id"]
        if not 0 <= seed < 2 ** 64:
            raise ValueError(f"{fam}: seed is not an unsigned 64-bit integer")
        if seed in owner:
            raise ValueError(f"Seed collision between {owner[seed]} and {fam}")
        if fam in families:
            raise ValueError(f"Duplicate noise family {fam}")
        if seed in reserved:
            raise ValueError(f"{fam} reuses a v1.2 Block E seed")
        owner[seed] = fam
        families.add(fam)
        per_stage[r["stage"]] = per_stage.get(r["stage"], 0) + 1
    return {"n_seeds": len(owner), "per_stage": per_stage, "n_v12_reserved_checked": len(reserved), "collisions": 0}


def export_registry(records: list[dict[str, Any]], path: Path) -> dict[str, Any]:
    """Merge into an existing registry file, re-check the union, and write it atomically."""
    from .sites import write_json_atomic

    path = Path(path)
    merged = {r["noise_family_id"]: r for r in (json.loads(path.read_text())["records"] if path.exists() else [])}
    for r in records:
        old = merged.setdefault(r["noise_family_id"], r)
        if int(old["seed"]) != int(r["seed"]):
            raise ValueError(f"{r['noise_family_id']} is already registered with another seed")
    union = list(merged.values())
    summary = assert_registry(union)
    write_json_atomic(path, {"study_tag": STUDY_TAG, "summary": summary, "records": union})
    return summary


def main() -> None:
    from .study_plan import load_conditions

    ap = argparse.ArgumentParser(description="Generate and check the seed registry of a manifest")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--stage", choices=STAGES)
    ap.add_argument("--out", type=Path, help="registry JSON (merged if it exists); omit to check only")
    args = ap.parse_args()
    records = build_registry(load_conditions(args.manifest, args.stage))
    print(json.dumps(export_registry(records, args.out) if args.out else assert_registry(records), indent=2))


if __name__ == "__main__":
    main()
