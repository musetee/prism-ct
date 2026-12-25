"""Frequency-Split Helical Hybrid Reconstruction (Shechter et al., Med. Phys. 2004).

Fuses low-frequency exact 1-PI cone-beam geometry with high-frequency full-redundancy
WFBP noise efficiency via a radially symmetric 2D cosine-tapered frequency split:

    x_hyb = x_wfbp + L_2D(x_kat - x_wfbp)

Pure Seam-2 solver plugin: zero imports from src/research/, src/evaluation/,
tests_e2e/, or contract/.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

INTERFACE_VERSION = "1"

from KatNet.baseline.fs_hybrid import build_radial_cosine_lowpass_2d, fuse_frequency_split_2d  # noqa: F401


class FSHybridSpec:
    """Metadata descriptor for the Shechter (2004) FS-Hybrid analytical fusion method."""

    INTERFACE_VERSION = INTERFACE_VERSION
    name = "fs_hybrid"
    label = "FS-Hybrid (Shechter 2004)"
    citation = "Shechter et al., Med. Phys. 31(8):2230-2236, 2004 (doi:10.1118/1.1773622)"

    def __init__(
        self,
        *,
        fc_cyc_mm: float = 0.15,
        f_lo_cyc_mm: float = 0.10,
        f_hi_cyc_mm: float = 0.20,
    ) -> None:
        self.fc_cyc_mm = float(fc_cyc_mm)
        self.f_lo_cyc_mm = float(f_lo_cyc_mm)
        self.f_hi_cyc_mm = float(f_hi_cyc_mm)

    def code(self) -> str:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def params(self) -> dict[str, Any]:
        return {
            "fc_cyc_mm": self.fc_cyc_mm,
            "f_lo_cyc_mm": self.f_lo_cyc_mm,
            "f_hi_cyc_mm": self.f_hi_cyc_mm,
        }
