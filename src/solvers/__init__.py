"""Swappable CT reconstruction solver registry (Seam 2: Solver / Model contract)."""
from __future__ import annotations

from typing import Any, Callable

from .cgls_baseline import CGLSBaselinePlugin, reconstruct_cgls_diffct
from .fs_hybrid import FSHybridSpec, build_radial_cosine_lowpass_2d, fuse_frequency_split_2d
from .pwls_huber import (
    INTERFACE_VERSION,
    PWLSHuberPlugin,
    reconstruct_pwls_huber_diffct,
    solve_pwls_huber_numpy,
)

SOLVERS: dict[str, Any] = {
    "pwls_huber": PWLSHuberPlugin(),
    "cgls_baseline": CGLSBaselinePlugin(),
}


def load_solver(name: str, *, warn: Callable[[str], None] | None = None) -> Any:
    """Look up a registered solver plugin with soft major-version verification."""
    if name not in SOLVERS:
        raise KeyError(f"Unknown CT solver plugin: {name!r}")
    plug = SOLVERS[name]
    declared = getattr(plug, "INTERFACE_VERSION", None)
    if declared is None:
        if warn is not None:
            warn(f"plugin {name} declares no INTERFACE_VERSION; loaded as version {INTERFACE_VERSION}")
    elif str(declared).split(".", 1)[0] != INTERFACE_VERSION:
        raise RuntimeError(
            f"plugin {name} refused: declares INTERFACE_VERSION {declared}, base speaks {INTERFACE_VERSION}"
        )
    return plug


__all__ = [
    "CGLSBaselinePlugin",
    "FSHybridSpec",
    "INTERFACE_VERSION",
    "PWLSHuberPlugin",
    "SOLVERS",
    "build_radial_cosine_lowpass_2d",
    "fuse_frequency_split_2d",
    "load_solver",
    "reconstruct_cgls_diffct",
    "reconstruct_pwls_huber_diffct",
    "solve_pwls_huber_numpy",
]
