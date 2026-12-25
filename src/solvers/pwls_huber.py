"""Regularized Statistical MBIR Solver: 3D Edge-Preserving PWLS-Huber (Seam 2 Plugin).

Minimizes the convex Penalized Weighted Least Squares (PWLS) objective strictly
in linear attenuation space mu (mm^-1), NEVER in HU:

    Phi(mu) = 0.5 * || W^(1/2) (A mu - g) ||_2^2
            + beta * sum_j sum_{d in {z,y,x}} omega_d * psi_delta(mu_j - mu_{j + e_d})

where:
  * A / A^T are the exact forward / adjoint operators (diffct helical cone-beam
    on GPU, or a linear matrix/operator on CPU for fast contract/golden tests).
  * W = diag(w_i) are Fisher-information inverse-variance statistical weights
    (w_i ~ exp(-max(g_i, 0)), mean-normalized to 1.0) or uniform (w_i = 1.0).
  * psi_delta(t) is the C^1-smooth convex Huber potential:
        0.5 * t^2                       if |t| <= delta
        delta * (|t| - 0.5 * delta)     if |t| >  delta
    with anisotropic spacing weights omega_d = dx / d_axis.

Optimizer: Preconditioned Nonlinear Conjugate Gradient (Polak-Ribiere+ with
descent safeguard) using the exact Separable Quadratic Surrogate (SQS) diagonal
preconditioner D_j = [A^T W (A 1)]_j + 4 * beta * sum_d omega_d and an exact
1D Newton-Huber line search along mu + alpha * d (ZERO extra forward/back
projections per line search, strictly monotone objective decrease).

Zero imports from src/research/, src/evaluation/, tests_e2e/, or contract/.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import numpy as np

INTERFACE_VERSION = "1"

from KatNet.baseline.recon_pwls_huber import (  # the solver itself lives in katnet-ct
    _build_synthetic_3d_ray_operator,
    _huber_energy_and_grad_np,
    _huber_line_search_1d_np,
    reconstruct_pwls_huber_diffct,
    solve_pwls_huber_numpy,
)


class PWLSHuberPlugin:
    """Seam-2 ModelPlugin wrapping the 3D edge-preserving PWLS-Huber MBIR solver."""

    INTERFACE_VERSION = INTERFACE_VERSION
    name = "pwls_huber"
    label = "PWLS-Huber Statistical MBIR"
    description = "Penalized weighted least-squares CT reconstruction with 3D edge-preserving Huber prior (mm^-1)."

    def __init__(
        self,
        *,
        beta: float = 0.05,
        delta_mm_inv: float = 3.0e-4,
        iterations: int = 25,
        weighting: str = "transmission",
        device: str = "cpu",
    ) -> None:
        self._beta = float(beta)
        self._delta = float(delta_mm_inv)
        self._iterations = int(iterations)
        self._weighting = str(weighting)
        self._device = str(device)

    def code(self) -> str | None:
        try:
            return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        except OSError:
            return None

    def model(self) -> Any:
        # Classical variational MBIR solver: no learned weights
        return "none"

    def params(self) -> dict[str, Any]:
        return {
            "beta": self._beta,
            "delta_mm_inv": self._delta,
            "iterations": self._iterations,
            "weighting": self._weighting,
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
        weights = np.asarray(npz["weights"], dtype=np.float32) if self._weighting == "transmission" and "weights" in npz else None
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
            weights=weights,
            beta=self._beta,
            delta_mm_inv=self._delta,
            voxel_zyx_mm=voxel_zyx,
            iterations=self._iterations,
        )
        if not np.all(np.isfinite(vol_mu)):
            raise RuntimeError("PWLS-Huber solver produced non-finite attenuation values.")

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
