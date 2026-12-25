"""Torch (float64) versions of the v1.2 spectral model, matching ``PhysicsModel`` on the CPU."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from . import _paths  # noqa: F401
from .seeds import stream_seed

import research.head_cone_beam as H  # noqa: E402

_CACHE: dict[tuple[int, str], tuple[Any, SimpleNamespace]] = {}


def _tensors(physics: H.PhysicsModel, device: torch.device) -> SimpleNamespace:
    key = (id(physics), str(device))
    if key not in _CACHE:
        def t(a: Any) -> torch.Tensor:
            return torch.as_tensor(np.asarray(a, dtype=np.float64), device=device)

        sp = physics.water_wpc_spline
        x_max = float(sp.x[-1])
        _CACHE[key] = (physics, SimpleNamespace(
            knots=t(sp.x).contiguous(), coef=t(sp.c), x_max=x_max, y_max=float(sp(x_max)), slope=float(sp(x_max, 1)),
            lut=t(physics.bhc_delta_p_lut), energy_w=t(physics.energy_weights),
        ))
    return _CACHE[key][1]


def water_precorrect_gpu(p_poly: torch.Tensor, physics: H.PhysicsModel) -> torch.Tensor:
    """``PhysicsModel.water_precorrect``: piecewise cubic with a linear tail (float64 result)."""
    m = _tensors(physics, p_poly.device)
    p = p_poly.to(torch.float64)
    clipped = torch.clamp(p, 0.0, m.x_max)
    i = torch.clamp(torch.searchsorted(m.knots, clipped, right=True) - 1, 0, m.knots.numel() - 2)
    d = clipped - m.knots[i]
    out = ((m.coef[0][i] * d + m.coef[1][i]) * d + m.coef[2][i]) * d + m.coef[3][i]
    out = torch.where(p > m.x_max, m.y_max + m.slope * (p - m.x_max), out)
    return torch.clamp(out, min=0.0)


def lookup_bhc_delta_p_gpu(l_water_mm: torch.Tensor, l_bone_mm: torch.Tensor, physics: H.PhysicsModel) -> torch.Tensor:
    """``PhysicsModel.lookup_bhc_delta_p``: bilinear table lookup (float64 result)."""
    m = _tensors(physics, l_water_mm.device)
    gw, gb = physics.bhc_l_water_grid, physics.bhc_l_bone_grid
    iw = torch.clamp(l_water_mm.to(torch.float64), 0.0, float(gw[-1])) / float(gw[1] - gw[0])
    ib = torch.clamp(l_bone_mm.to(torch.float64), 0.0, float(gb[-1])) / float(gb[1] - gb[0])
    i0 = torch.clamp(torch.floor(iw).long(), 0, gw.size - 2)
    j0 = torch.clamp(torch.floor(ib).long(), 0, gb.size - 2)
    fw, fb = iw - i0, ib - j0
    lut = m.lut
    return ((1.0 - fw) * (1.0 - fb) * lut[i0, j0] + fw * (1.0 - fb) * lut[i0 + 1, j0]
            + (1.0 - fw) * fb * lut[i0, j0 + 1] + fw * fb * lut[i0 + 1, j0 + 1])


def forward_polychromatic_gpu(
    l_water_mm: torch.Tensor, l_bone_mm: torch.Tensor, physics: H.PhysicsModel, *, view_chunk: int = 64,
) -> torch.Tensor:
    """Noiseless 22-bin 120 kVp projection with water pre-correction (float32)."""
    m = _tensors(physics, l_water_mm.device)
    out = torch.empty_like(l_water_mm, dtype=torch.float32)
    for v0 in range(0, l_water_mm.shape[0], view_chunk):
        lw, lb = (a[v0:v0 + view_chunk].to(torch.float64) for a in (l_water_mm, l_bone_mm))
        trans = torch.zeros_like(lw)
        for k in range(physics.energies_kev.size):
            trans += m.energy_w[k] * torch.exp(-(float(physics.mu_water_e[k]) * lw + float(physics.mu_bone_e[k]) * lb))
        out[v0:v0 + view_chunk] = water_precorrect_gpu(-torch.log(torch.clamp(trans, 1e-30, 1.0)), physics).float()
    return out


def add_poisson_noise_poly_120kvp_gpu(
    l_water_mm: torch.Tensor, l_bone_mm: torch.Tensor, physics: H.PhysicsModel, *,
    i0: float, seed: int, sampler: str = "auto", view_chunk: int = 64,
) -> torch.Tensor:
    """Compound energy-integrating Poisson noise on 22 bins plus water pre-correction (float32).

    Same model as v1.2 ``add_poisson_noise_poly_120kvp``. ``sampler="torch"`` draws on the
    tensor's device with one reseeded generator per (view chunk, energy bin): the CUDA Poisson
    sampler uses a variable count of random numbers per sample, so consecutive calls on one
    generator could share part of a stream. ``"numpy"`` calls the v1.2 CPU function. ``"auto"``
    takes torch on CUDA and numpy on the CPU, whose torch generator keeps only 32 seed bits.
    The stream depends on ``view_chunk``; keep the default for production data.
    """
    dev = l_water_mm.device
    if sampler == "auto":
        sampler = "torch" if dev.type == "cuda" else "numpy"
    if sampler == "numpy":
        noisy = H.add_poisson_noise_poly_120kvp(l_water_mm.cpu().numpy(), l_bone_mm.cpu().numpy(), physics, i0=i0, seed=int(seed))
        return torch.as_tensor(noisy, device=dev)
    if sampler != "torch":
        raise ValueError(f"Unknown sampler {sampler!r}")
    e, pw = physics.energies_kev, physics.photon_weights
    denom = float(i0) * float(np.sum(pw * e))
    gen = torch.Generator(device=dev)
    out = torch.empty_like(l_water_mm, dtype=torch.float32)
    for c, v0 in enumerate(range(0, l_water_mm.shape[0], view_chunk)):
        lw, lb = (a[v0:v0 + view_chunk].to(torch.float64) for a in (l_water_mm, l_bone_mm))
        signal = torch.zeros_like(lw)
        for k in range(e.size):
            gen.manual_seed(stream_seed(seed, c, k))
            lam = float(i0) * float(pw[k]) * torch.exp(-(float(physics.mu_water_e[k]) * lw + float(physics.mu_bone_e[k]) * lb))
            signal += float(e[k]) * torch.poisson(lam, generator=gen)
        p = -torch.log(torch.clamp(signal, min=float(e[0])) / denom)
        out[v0:v0 + view_chunk] = water_precorrect_gpu(p, physics).float()
    return out


def bone_fraction_gpu(mu: torch.Tensor, physics: H.PhysicsModel, threshold_hu: float = 300.0, width_hu: float = 50.0) -> torch.Tensor:
    """``segment_water_displacement_bone_fraction`` (float32 result)."""
    mu64 = mu.to(torch.float64)
    hu = physics.mu_to_hu(mu64)
    sig = 1.0 / (1.0 + torch.exp(-torch.clamp((hu - threshold_hu) / width_hu, -40.0, 40.0)))
    frac = torch.clamp((mu64 - physics.mu_water_70) / (physics.mu_bone_70 - physics.mu_water_70), 0.0, 1.5)
    return (frac * sig).float()


def apply_bone_bhc_gpu(
    g_wpc: torch.Tensor, l_bone_mm: torch.Tensor, physics: H.PhysicsModel, *, view_chunk: int = 128,
) -> torch.Tensor:
    """Add the bone beam-hardening error to a water-precorrected sinogram (float32)."""
    out = torch.empty_like(g_wpc)
    for v0 in range(0, g_wpc.shape[0], view_chunk):
        g = g_wpc[v0:v0 + view_chunk]
        lb = l_bone_mm[v0:v0 + view_chunk].to(torch.float64)
        lw = torch.clamp((g.to(torch.float64) - physics.mu_bone_70 * lb) / physics.mu_water_70, 0.0, 350.0)
        out[v0:v0 + view_chunk] = g + lookup_bhc_delta_p_gpu(lw, lb, physics).float()
    return out
