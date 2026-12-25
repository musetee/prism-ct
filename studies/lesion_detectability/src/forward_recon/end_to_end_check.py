"""End-to-end CPU check: phantom, projections, four reconstructions, published background errors.

    python -m forward_recon.end_to_end_check --angle-index 0

Repeats the noiseless 70 keV lesion-free scan of the primary geometry (Closed-Dome, 320 rows, 9.17 deg
half-cone angle) at one starting angle and compares the CT number error in the lesion region of sites S0 to
S3 with ``results/mechanism_h0_error.csv``, which was computed on a GPU. No cache or noise draw is needed.

Only rays that can reach the compared patches are projected; every other detector sample stays zero. The
saved values come from complete projections, so agreement also confirms that nothing needed was left out.
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import _paths
from . import pipeline as P
from . import sites as S
import research.head_cone_beam as H  # noqa: E402
from observer_stats.mechanism import h0_error_metrics  # noqa: E402
from observer_stats.observers import build_templates  # noqa: E402

SITES = ("S0_interpetrous_anchor", "S1_interpetrous_ant", "S2_lat_cereb_left", "S3_lat_cereb_right")
DIAMETER_MM = 6.0
CENTRAL = S.PATCH_NZ // 2
HEAD_RADIUS_MM = 95.0    # in-plane bound of the phantom (outer skull semi-axis 90 mm)
FILTER_ROW_MM = 24.0     # detector-row reach of the oblique filter lines, both sides
VIEW_CHUNK = 8


def saved_errors(csv_path: Path, phi_idx: int) -> dict[tuple[str, str], float]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        return {(r["site_id"], r["method"]): float(r["target_bias_hu"]) for r in csv.DictReader(handle)
                if (r["stage"], r["lesion_tag"], r["spectrum"], int(r["phi_idx"])) == ("eval_p0", "d6_c10", "mono70", phi_idx)
                and r["site_id"] in SITES}


def crop_views(geometry: SimpleNamespace, first: int, stop: int) -> SimpleNamespace:
    g = copy.copy(geometry)
    g.source_pos, g.gantry_movements = geometry.source_pos[first:stop], geometry.gantry_movements[first:stop]
    g.total_projs = stop - first
    return g


def project_needed_rays(
    geometry: SimpleNamespace, physics: H.PhysicsModel, z_mm: tuple[float, float], radius_mm: float, dev: torch.device,
) -> np.ndarray:
    """70 keV line integrals of the lesion-free head for rays that reach ``radius_mm`` at ``z_mm``."""
    sod, sdd = float(geometry.sod), float(geometry.sdd)
    rows, cols = np.asarray(geometry.row_coords), np.asarray(geometry.col_coords)
    out = np.zeros((int(geometry.total_projs), rows.size, cols.size), dtype=np.float32)
    in_head = np.flatnonzero(np.abs(cols) <= math.asin(HEAD_RADIUS_MM / sod))
    c0, c1 = int(in_head[0]), int(in_head[-1]) + 1
    components = S.closed_dome_h0()
    for v0 in range(0, out.shape[0], VIEW_CHUNK):
        g = crop_views(geometry, v0, min(v0 + VIEW_CHUNK, out.shape[0]))
        reach = [(z - zs) * sdd / (sod + r) for z in z_mm for zs in (g.gantry_movements.min(), g.gantry_movements.max())
                 for r in (-radius_mm, radius_mm)]
        keep = np.flatnonzero((rows >= min(reach) - FILTER_ROW_MM) & (rows <= max(reach) + FILTER_ROW_MM))
        if not keep.size:
            continue
        r0, r1 = int(keep[0]), int(keep[-1]) + 1
        g.row_coords, g.col_coords, g.detector_rows, g.detector_cols = rows[r0:r1], cols[c0:c1], r1 - r0, c1 - c0
        lw, lb = H.project_analytic_sinograms(components, g, sub_rays=2, device=dev, view_chunk=VIEW_CHUNK)
        out[v0:v0 + VIEW_CHUNK, r0:r1, c0:c1] = physics.mu_water_70 * lw + physics.mu_bone_70 * lb
    return out


def recompute(phi_idx: int, device: str = "cpu") -> dict[tuple[str, str], float]:
    dev, physics, phantom = torch.device(device), H.build_physics_model(), S.PHANTOMS["closed_dome"]
    patches = {s: S.patch_index(S.SITES[s].center_xyz_mm, "closed_dome") for s in SITES}
    first, stop = min(p.iz0 for p in patches.values()), max(p.iz0 + S.PATCH_NZ for p in patches.values())
    scan = P.build_scan(S.protocol_spec("closed_dome", S.PROTOCOL_NAMES["C5"]), S.PHI0_DEGS[phi_idx],
                        phantom["vol_shape"], phantom["pass1_xy"], slab=(first, stop))
    z_mm = float(scan.recon.z_coord[0]), float(scan.recon.z_coord[-1])
    radius = max(math.hypot(np.abs(p.x_mm).max(), np.abs(p.y_mm).max()) for p in patches.values())
    half_turn = 0.75 * float(scan.physical.pitch_per_turn_orig)  # one and a half turns around the slices
    near = np.flatnonzero((scan.physical.gantry_movements >= z_mm[0] - half_turn)
                          & (scan.physical.gantry_movements <= z_mm[1] + half_turn))
    views = int(near[0]), int(near[-1]) + 1
    t0 = time.perf_counter()
    sinogram = project_needed_rays(crop_views(scan.physical, *views), physics, z_mm, radius, dev)
    print(f"projected {views[1] - views[0]} views in {time.perf_counter() - t0:.0f} s", flush=True)
    scan.recon = crop_views(scan.recon, *views)
    t0 = time.perf_counter()
    volumes = P.reconstruct_methods4(torch.as_tensor(sinogram, device=dev), scan, physics, bone_bhc=False)
    print(f"reconstructed {volumes.shape[1]} slices with four methods in {time.perf_counter() - t0:.0f} s", flush=True)
    errors = {}
    for site, patch in patches.items():
        z = float(patch.z_mm[CENTRAL])
        truth = S.ground_truth_hu("closed_dome", patch.z_mm, patch.y_mm, patch.x_mm, physics)[CENTRAL]
        templates = build_templates(S.SITES[site].center_xyz_mm, DIAMETER_MM, patch.x_mm, patch.y_mm, z)
        for m, method in enumerate(P.METHODS4):
            image = patch.extract(volumes[m], scan.z0)[CENTRAL]
            errors[site, method] = h0_error_metrics(image, truth, templates, phantom["bg_hu"])["target_bias_hu"]
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--angle-index", type=int, default=0, choices=range(8), help="starting angle in steps of 45 deg")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tolerance-hu", type=float, default=0.02)
    args = ap.parse_args(argv)
    saved = saved_errors(_paths.STUDY_ROOT / "results" / "mechanism_h0_error.csv", args.angle_index)
    got = recompute(args.angle_index, args.device)
    print(f"{'site':<24}{'method':<28}{'saved HU':>10}{'now HU':>10}{'diff':>10}")
    for key, value in saved.items():
        print(f"{key[0]:<24}{key[1]:<28}{value:>10.4f}{got[key]:>10.4f}{got[key] - value:>10.4f}")
    worst = max(abs(got[k] - v) for k, v in saved.items())
    passed = len(saved) == len(got) and worst <= args.tolerance_hu
    print(f"{'PASSED' if passed else 'FAILED'}: largest difference {worst:.4f} HU, tolerance {args.tolerance_hu} HU")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
