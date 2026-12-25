"""Unregularized Least-Squares Iterative Baseline: CGLS (Seam 2 Plugin).

Provides a second interchangeable iterative solver registered alongside PWLS-Huber
against the exact same ModelPlugin contract, operating strictly in mm^-1 with
zero imports from src/research/, src/evaluation/, tests_e2e/, or contract/.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import numpy as np

from .pwls_huber import (
    INTERFACE_VERSION,
    _build_synthetic_3d_ray_operator,
    reconstruct_pwls_huber_diffct,
    solve_pwls_huber_numpy,
)


def reconstruct_cgls_diffct(
    sinogram: np.ndarray,
    geometry: SimpleNamespace,
    parser: SimpleNamespace,
    *,
    device: str = "cuda",
    iterations: int = 40,
    pad_z_half_mm: float = 115.0,
    padded: bool = True,
    step_scale: float = 1.0,
    rel_obj_tol: float | None = None,
    min_iters: int = 5,
    iter_callback: Callable[[int, np.ndarray], float | None] | None = None,
    callback_iters: set[int] | None = None,
    select_best_callback: bool = False,
    early_stop_patience: int | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Unregularized unweighted least-squares iterative baseline (beta=0, W=I) on diffct."""
    vol, info = reconstruct_pwls_huber_diffct(
        sinogram,
        geometry,
        parser,
        weights=None,
        device=device,
        iterations=iterations,
        beta=0.0,
        delta_mm_inv=1.0,
        pad_z_half_mm=pad_z_half_mm,
        padded=padded,
        step_scale=step_scale,
        rel_obj_tol=rel_obj_tol,
        min_iters=min_iters,
        iter_callback=iter_callback,
        callback_iters=callback_iters,
        select_best_callback=select_best_callback,
        early_stop_patience=early_stop_patience,
    )
    info["solver"] = "cgls_baseline"
    return vol, info


class CGLSBaselinePlugin:
    """Seam-2 ModelPlugin implementing unweighted unregularized CGLS (beta=0, mm^-1)."""

    INTERFACE_VERSION = INTERFACE_VERSION
    name = "cgls_baseline"
    label = "Unregularized CGLS Baseline"
    description = "Unweighted least-squares conjugate-gradient CT reconstruction (mm^-1)."

    def __init__(self, *, iterations: int = 25, device: str = "cpu") -> None:
        self._iterations = int(iterations)
        self._device = str(device)

    def code(self) -> str | None:
        try:
            h = hashlib.sha256()
            h.update(Path(__file__).read_bytes())
            h.update((Path(__file__).parent / "pwls_huber.py").read_bytes())
            return h.hexdigest()
        except OSError:
            return None

    def model(self) -> Any:
        return "none"

    def params(self) -> dict[str, Any]:
        return {
            "beta": 0.0,
            "iterations": self._iterations,
            "weighting": "uniform",
            "device": self._device,
            "output_unit": "mm^-1",
        }

    def environment(self) -> dict[str, Any]:
        return {"numpy": np.__version__}

    def unavailable(self) -> str | None:
        return None

    def missing(self, inputs: Mapping[str, Any]) -> str | None:
        for req in ("sinogram_npz", "geometry_json"):
            if req not in inputs or not Path(str(inputs[req])).is_file():
                return f"Missing required canonical input '{req}'."
        return None

    def produce(self, inputs: Mapping[str, Any], out: str) -> tuple[list[str], dict[str, Any]]:
        out_dir = Path(out)
        out_dir.mkdir(parents=True, exist_ok=True)
        npz = np.load(str(inputs["sinogram_npz"]), allow_pickle=False)
        sinogram = np.asarray(npz["sinogram"], dtype=np.float32)
        meta = json.loads(Path(str(inputs["geometry_json"])).read_text(encoding="utf-8"))
        geom = meta["geometry"]
        vol_shape = tuple(int(x) for x in geom.get("recon_shape_zyx", (sinogram.shape[1], sinogram.shape[2], sinogram.shape[2])))
        voxel_zyx = tuple(float(x) for x in geom.get("voxel_zyx_mm", (0.75, 0.75, 0.75)))

        fwd, adj = _build_synthetic_3d_ray_operator(vol_shape, int(sinogram.shape[0]))
        vol_mu, info = solve_pwls_huber_numpy(
            fwd,
            adj,
            sinogram,
            vol_shape,
            weights=None,
            beta=0.0,
            delta_mm_inv=1.0,
            voxel_zyx_mm=voxel_zyx,
            iterations=self._iterations,
        )
        if not np.all(np.isfinite(vol_mu)):
            raise RuntimeError("CGLS solver produced non-finite attenuation values.")

        vol_file = "recon_mu_mm_inv.npy"
        diag_file = "solver_diagnostics.json"
        np.save(out_dir / vol_file, vol_mu.astype(np.float32))
        det_info = {k: v for k, v in info.items() if k != "wall_sec"}
        (out_dir / diag_file).write_text(json.dumps(det_info, indent=2, sort_keys=True), encoding="utf-8")
        return [vol_file, diag_file], {
            "output_unit": "mm^-1",
            "iterations_completed": info["iterations_completed"],
            "monotonic_steps": info["monotonic_steps"],
            "wall_sec": info["wall_sec"],
        }
