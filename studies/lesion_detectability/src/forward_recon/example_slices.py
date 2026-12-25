"""Noiseless example slices with and without the 6 mm, +10 HU lesion at site S0 (CPU, about 10 minutes).

    python -m forward_recon.example_slices --out example_slices.npz

One 70 keV scan at a starting angle of 0 deg. WFBP has its darkest background of all 48 strata here. The slices show the
effect that the study measures over eight angles and 32 noise draws; they are an illustration, not a result.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from . import pipeline as P
from . import sites as S
from .end_to_end_check import CENTRAL, HEAD_RADIUS_MM, crop_views, project_needed_rays
import research.head_cone_beam as H  # noqa: E402

SITE, LESION = "S0_interpetrous_anchor", S.Lesion(6.0, 10.0)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    dev, physics, phantom = torch.device(args.device), H.build_physics_model(), S.PHANTOMS["closed_dome"]
    center = S.SITES[SITE].center_xyz_mm
    first = S.patch_index(center, "closed_dome").iz0
    scan = P.build_scan(S.protocol_spec("closed_dome", S.PROTOCOL_NAMES["C5"]), 0.0, phantom["vol_shape"],
                        phantom["pass1_xy"], slab=(first, first + S.PATCH_NZ))
    z = scan.recon.z_coord
    near = np.flatnonzero(np.abs(scan.physical.gantry_movements - float(z[CENTRAL]))
                          <= 0.8 * float(scan.physical.pitch_per_turn_orig))
    views = int(near[0]), int(near[-1]) + 1
    scan.physical, scan.recon = crop_views(scan.physical, *views), crop_views(scan.recon, *views)
    without = project_needed_rays(scan.physical, physics, (float(z[0]), float(z[-1])), HEAD_RADIUS_MM, dev)
    path = S.sphere_path_mm(center, LESION.diameter_mm, scan.physical, device=dev, view_chunk=8)
    lesion = np.float32(physics.mu_water_70 * LESION.delta_water_frac) * path
    _, y, x = S.volume_axes("closed_dome")
    out = {"x_mm": x, "y_mm": y, "z_mm": float(z[CENTRAL]), "center_xyz_mm": np.asarray(center)}
    for name, sinogram, target in (("h0", without, None), ("h1", without + lesion, LESION)):
        volumes = P.reconstruct_methods4(torch.as_tensor(sinogram, device=dev), scan, physics, bone_bhc=False)
        out[f"truth_{name}"] = S.ground_truth_hu("closed_dome", z[CENTRAL:CENTRAL + 1], y, x, physics,
                                                 center=center, lesion=target)[0]
        for method in ("helical_wfbp", "fs_hybrid"):
            out[f"{method}_{name}"] = volumes[P.METHODS4.index(method), CENTRAL]
        print(f"{name} reconstructed", flush=True)
    np.savez_compressed(args.out, **out)


if __name__ == "__main__":
    main()
