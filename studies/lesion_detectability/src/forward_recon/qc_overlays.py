"""Three-plane anatomical QC overlays of all sites, drawn from analytic ground truth only.

    python -m forward_recon.qc_overlays
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from . import _paths  # noqa: E402
from . import sites as S  # noqa: E402

import research.head_cone_beam as H  # noqa: E402

BOX, TARGET, LINE, OTHER = "#ffb000", "#ff4d4d", "#4fd1ff", "#c8b06a"
TITLES = {"closed_dome": "Closed-Dome", "forbild": "FORBILD"}
PLANES = (("Axial", 0, 1, 2), ("Coronal", 0, 2, 1), ("Sagittal", 1, 2, 0))  # (name, horizontal, vertical, normal)
AXES = "xyz"


def _plane_gt(phantom: str, normal: int, value: float, physics: H.PhysicsModel) -> np.ndarray:
    """Ground truth of one full plane through ``value`` as ``(vertical, horizontal)``."""
    axes = dict(zip("zyx", S.volume_axes(phantom)))
    axes[AXES[normal]] = np.array([value])
    vol = S.ground_truth_hu(phantom, axes["z"], axes["y"], axes["x"], physics, sub=2)
    return np.take(vol, 0, axis=2 - normal)


def _nearest_bone_point(phantom: str, site: S.Site) -> tuple[str, np.ndarray, float]:
    p = np.asarray(site.center_xyz_mm)
    cavity, others = S.anatomy_solids(phantom)
    cands = [("skull", cavity.surface_point(p))] + [(s.name, s.surface_point(p)) for s in others if s.material == "bone"]
    name, q = min(cands, key=lambda c: float(np.linalg.norm(c[1] - p)))
    return name, q, float(np.linalg.norm(q - p))


def draw_phantom(phantom: str, out: Path, physics: H.PhysicsModel) -> Path:
    """One row per site, columns axial/coronal/sagittal through the site centre."""
    sites = [s for s in S.SITES.values() if s.phantom == phantom]
    bg = S.PHANTOMS[phantom]["bg_hu"]
    fig, grid = plt.subplots(len(sites), 3, figsize=(11.5, 3.75 * len(sites)), squeeze=False, layout="constrained")
    cache: dict[tuple[int, float], np.ndarray] = {}
    for row, site in zip(grid, sites):
        c = site.center_xyz_mm
        lo, hi = S.patch_index(c, phantom).box_mm()
        bone, q, dist = _nearest_bone_point(phantom, site)
        for ax, (plane, h, v, n) in zip(row, PLANES):
            key = (n, c[n])
            if key not in cache:
                cache[key] = _plane_gt(phantom, n, c[n], physics)
            half = 0.5 * S.VOXEL_MM
            za, ya, xa = S.volume_axes(phantom)
            ch, cv = (xa, ya, za)[h], (xa, ya, za)[v]
            ax.imshow(cache[key], cmap="gray", vmin=bg - 60, vmax=bg + 60, origin="lower", interpolation="nearest",
                      extent=(ch[0] - half, ch[-1] + half, cv[0] - half, cv[-1] + half))
            for s in sites:  # other sites whose centre is close to this plane
                if s is not site and abs(s.center_xyz_mm[n] - c[n]) <= 4.0:
                    ax.plot(s.center_xyz_mm[h], s.center_xyz_mm[v], "+", color=OTHER, ms=6, mew=1.0)
            ax.add_patch(Rectangle((lo[h], lo[v]), hi[h] - lo[h], hi[v] - lo[v], fill=False, ec=BOX, lw=1.3))
            for les in S.default_lesions(site):
                ax.add_patch(Circle((c[h], c[v]), 0.5 * les.diameter_mm, fill=False, ec=TARGET, lw=1.3,
                                    ls="-" if les.diameter_mm < 10 else "--"))
            ax.plot([c[h], q[h]], [c[v], q[v]], color=LINE, lw=1.2, marker="o", ms=2.5)
            ax.set_title(f"{plane}  {AXES[n]} = {c[n]:+.0f} mm", fontsize=9)
            ax.set_xlabel(f"{AXES[h]} (mm)", fontsize=8)
            ax.set_ylabel(f"{AXES[v]} (mm)", fontsize=8)
            ax.tick_params(labelsize=7)
        row[0].set_title(f"{site.site_id}\n{row[0].get_title()}", fontsize=9)
        row[1].set_title(f"nearest bone: {bone.replace('_', ' ')}, {dist:.1f} mm from centre (3D)\n{row[1].get_title()}", fontsize=9)
    fig.suptitle(f"{TITLES[phantom]} analytic ground truth, window {bg - 60:.0f} to {bg + 60:.0f} HU\n"
                 f"orange: 32 x 32 x 5 patch   red: 6 mm target (dashed 14 mm)   "
                 f"blue: shortest 3D line to bone, projected   +: other sites within 4 mm", fontsize=9)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, metadata={"Software": None})
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Draw anatomical QC overlays")
    ap.add_argument("--out-dir", type=Path, default=_paths.QC_DIR)
    args = ap.parse_args()
    physics = H.build_physics_model()
    for phantom in S.PHANTOMS:
        print(draw_phantom(phantom, args.out_dir / f"qc_{phantom}_three_plane.png", physics))


if __name__ == "__main__":
    main()
