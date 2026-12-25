"""Read a study manifest into validated conditions (one stage x phantom x protocol each).

Accepted layouts: the flat ``manifest_pilot.json`` form, or ``{"stages": {name: {...} | [{...}]}}``
whose entries inherit every top-level key. ``pilot_phases``/``pilot_sites`` and ``phases``/``sites``
are synonyms. A site lists its own ``lesions`` or inherits the condition's ``lesions``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import sites as S
from .seeds import STAGES

METHODS4: tuple[str, ...] = ("helical_wfbp", "helical_wfbp_ssp_matched", "exact_1pi_apodized", "fs_hybrid")


@dataclass(frozen=True)
class Condition:
    stage: str
    phantom: str
    protocol: str
    phases: tuple[int, ...]
    targets: tuple[tuple[str, S.Lesion], ...]  # (site_id, lesion)
    n_draws: int
    i0: float
    spot_checks: tuple[tuple[int, int, str | None, str | None], ...] = ()  # (phi, draw, site, tag)

    @property
    def directory(self) -> str:
        return f"{self.stage}/{self.phantom}_{self.protocol}"

    @property
    def site_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(s for s, _ in self.targets))

    def lesion(self, site_id: str, tag: str) -> S.Lesion:
        return next(les for s, les in self.targets if s == site_id and les.lesion_tag == tag)


def manifest_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _condition(d: dict[str, Any]) -> Condition:
    stage, phantom, protocol = d["stage"], d["phantom"], d["protocol"]
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; expected one of {STAGES}")
    if phantom not in S.PHANTOMS:
        raise ValueError(f"Unknown phantom {phantom!r}")
    if ":" in protocol or "/" in protocol:
        raise ValueError(f"Protocol name {protocol!r} must not contain ':' or '/'")
    S.protocol_spec(phantom, protocol)
    if "methods" in d and tuple(d["methods"]) != METHODS4:
        raise ValueError(f"Manifest methods {d['methods']} differ from {METHODS4}")

    phases = []
    for p in d.get("phases") or d.get("pilot_phases") or []:
        idx = int(p["phi_idx"]) if isinstance(p, dict) else int(p)
        if isinstance(p, dict) and float(p.get("phi0_deg", S.PHI0_DEGS[idx])) != S.PHI0_DEGS[idx]:
            raise ValueError(f"phi_idx {idx} is {S.PHI0_DEGS[idx]} deg, manifest says {p['phi0_deg']}")
        phases.append(idx)

    targets = []
    for s in d.get("sites") or d.get("pilot_sites") or []:
        s = {"site_id": s} if isinstance(s, str) else s
        site = S.SITES.get(s["site_id"])
        if site is None or site.phantom != phantom:
            raise ValueError(f"{s['site_id']!r} is not a prespecified {phantom} site")
        if "center_xyz_mm" in s and tuple(map(float, s["center_xyz_mm"])) != site.center_xyz_mm:
            raise ValueError(f"{site.site_id}: manifest centre {s['center_xyz_mm']} differs from {site.center_xyz_mm}")
        for les in s.get("lesions") or d["lesions"]:
            lesion = S.Lesion(float(les["diameter_mm"]), float(les["contrast_hu"]), les.get("lesion_tag", ""))
            if not (lesion.lesion_tag + "_").startswith(S.Lesion(lesion.diameter_mm, lesion.contrast_hu).lesion_tag + "_"):
                raise ValueError(f"lesion_tag {lesion.lesion_tag!r} disagrees with its diameter or contrast")
            targets.append((site.site_id, lesion))
    keys = [(s, les.lesion_tag) for s, les in targets]
    if not phases or not targets or len(set(phases)) != len(phases) or len(set(keys)) != len(keys):
        raise ValueError(f"{stage}: phases and (site, lesion_tag) targets must be non-empty and unique")

    checks = []
    if spot := d.get("full_volume_spot_check"):
        for case in spot["cases"]:
            site_id, tag = (case.split(":")[1:] if case != "H0" else (None, None))
            if site_id is not None and (site_id, tag) not in keys:
                raise ValueError(f"Spot check {case!r} is not a target of this condition")
            checks.append((int(spot["phi_idx"]), int(spot["draw_idx"]), site_id, tag))
    return Condition(stage, phantom, protocol, tuple(phases), tuple(targets),
                     int(d["draws_per_class_per_phase"]), float(d["i0_photons"]), tuple(checks))



def load_conditions(manifest_path: Path, stage: str | None = None) -> list[Condition]:
    """Conditions of a manifest, optionally restricted to one stage."""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if "stages" in raw:
        base = {k: v for k, v in raw.items() if k != "stages"}
        dicts = []
        for name, entries in raw["stages"].items():
            for e in entries if isinstance(entries, list) else [entries]:
                dicts.append({**base, **e, "stage": name})
    else:
        dicts = [raw]
    conditions = [_condition(d) for d in dicts if stage in (None, d["stage"])]
    if not conditions:
        raise ValueError(f"Stage {stage!r} is not in {manifest_path}")
    names = [c.directory for c in conditions]
    if len(set(names)) != len(names):
        raise ValueError("Two conditions share one cache directory; merge their sites in the manifest")
    return conditions
