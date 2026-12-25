"""Put the shared source trees on ``sys.path`` (read-only reuse; nothing is copied)."""

from __future__ import annotations

import sys
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = STUDY_ROOT.parents[1]
QC_DIR = STUDY_ROOT / "results" / "qc"

for _p in (REPO_ROOT / "src", REPO_ROOT / "src" / "external" / "katnet", STUDY_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
