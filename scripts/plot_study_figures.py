#!/usr/bin/env python3
"""Draw the README figures of the lesion study.

``study_mechanism.png`` and ``study_conditions.png`` are drawn from the released result tables. ``example_slices.png``
needs a slice file written by ``python -m forward_recon.example_slices`` and is drawn only with ``--slices``.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "studies" / "lesion_detectability" / "results"
WFBP, HYBRID = "helical_wfbp", "fs_hybrid"
NAME = {WFBP: "WFBP", HYBRID: "FS-Hybrid", "truth": "Ground truth"}
BG, PANEL, LINE, TEXT, MUTED = "#101112", "#161819", "#343739", "#f3f0e9", "#a6abad"
COLOR = {WFBP: "#acd2e6", HYBRID: "#eab574"}
MARKER = {WFBP: "o", HYBRID: "D"}
SITES = ("S0_interpetrous_anchor", "S1_interpetrous_ant", "S2_lat_cereb_left", "S3_lat_cereb_right", "S4_sup_pf_left", "S5_sup_pf_right")
INSTALLED = {font.name for font in font_manager.fontManager.ttflist}
SERIF = next(f for f in ("Times New Roman", "Liberation Serif", "STIXGeneral") if f in INSTALLED)
SANS = next(f for f in ("Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans") if f in INSTALLED)


def rows(file: str, **where: str) -> list[dict[str, str]]:
    with (RESULTS / f"{file}.csv").open(newline="", encoding="utf-8") as handle:
        return [r for r in csv.DictReader(handle) if all(r[k] == v for k, v in where.items())]


def one(file: str, **where: str) -> dict[str, str]:
    found = rows(file, **where)
    if len(found) != 1:
        raise ValueError(f"{file} {where}: {len(found)} rows")
    return found[0]


def style() -> None:
    plt.rcParams.update({
        "font.family": SANS, "font.size": 14, "text.color": TEXT,
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "axes.edgecolor": LINE,
        "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 1.0, "xtick.major.size": 0, "ytick.major.size": 0,
    })


def heading(ax: plt.Axes, letter: str, text: str, pad: float = 18) -> None:
    ax.set_title(f"({letter})  {text}" if letter else text, loc="left", fontfamily=SERIF, fontsize=20, color=TEXT, pad=pad)


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=200, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {path}")


def mechanism(out: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.22})
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.15)
    left.axhline(0, color=MUTED, lw=1)
    for method, shift in ((WFBP, -0.14), (HYBRID, 0.14)):
        for i, site in enumerate(SITES):
            y = [float(r["target_bias_hu"]) for r in rows("mechanism_h0_error", stage="eval_p0", lesion_tag="d6_c10",
                                                         spectrum="bhc120", site_id=site, method=method)]
            left.plot([i + shift] * len(y), y, MARKER[method], ms=8 if method == WFBP else 7, color=COLOR[method],
                      mec=BG, mew=1.2, clip_on=False)
    left.set_xticks(range(6), [f"S{i}" for i in range(6)], fontsize=15)
    left.set(xlim=(-0.6, 5.6), ylim=(-30, 30), xlabel="Lesion site, eight starting angles each")
    left.set_ylabel("Background error (HU)")
    left.grid(axis="y", color=LINE, lw=0.7, alpha=0.6)
    left.set_axisbelow(True)
    heading(left, "a", "Background error where the lesion would be")
    for x, method in ((0.02, WFBP), (0.17, HYBRID)):
        left.plot(x, 0.955, MARKER[method], ms=8, color=COLOR[method], transform=left.transAxes, clip_on=False)
        left.text(x + 0.02, 0.955, NAME[method], transform=left.transAxes, va="center", fontsize=14)

    for method in (WFBP, HYBRID):
        points = [one("pooled_dprime", method=method, scope=s) for s in ("pooled", "within")]
        y = np.array([float(p["estimate"]) for p in points])
        low, high = (np.array([float(p[k]) for p in points]) for k in ("ci95_lo", "ci95_hi"))
        right.plot([0, 1], y, color=COLOR[method], lw=2)
        right.errorbar([0, 1], y, [y - low, high - y], fmt="none", ecolor=COLOR[method], elinewidth=1.5, capsize=7, capthick=1.5)
        right.plot([0, 1], y, MARKER[method], ms=8, color=COLOR[method], mec=BG, mew=1.2)
        right.text(-0.09, y[0], f"{y[0]:.2f}", ha="right", va="center", fontsize=14)
        right.text(1.09, y[1], f"{y[1]:.2f}  {NAME[method]}", ha="left", va="center", fontsize=14)
    right.set_xticks([0, 1], ["All sites and\nangles pooled", "Same site\nand angle"], color=TEXT)
    right.set(xlim=(-0.4, 1.85), ylim=(0, 7))
    right.set_ylabel("Detectability d′ (NPW observer)")
    right.grid(axis="y", color=LINE, lw=0.7, alpha=0.6)
    right.set_axisbelow(True)
    heading(right, "b", "The order reverses")
    save(fig, out / "study_mechanism.png")


def conditions(out: Path) -> None:
    gain = f"{HYBRID} - {WFBP}"
    c5, r64, far = ("C5_320row_p1.00_120kVp_2passBHC", "R64_64row_p1.00_120kVp_2passBHC", "C5S5_320row_s5_p1.00_120kVp_2passBHC")
    settings = (("Closed-Dome, wide cone", "9.17°, 6 sites", "eval_p0", c5), ("FORBILD, wide cone", "9.17°, 2 sites", "eval_forbild", c5),
                ("Closed-Dome, 64 rows", "1.85°, 2 sites", "eval_64row", r64), ("Closed-Dome, 5× distance", "1.85°, 2 sites", "eval_64row", far))
    panels = (("score_npw", "Fixed brain reference (NPW)", (-0.06, 0.34), (0, 0.1, 0.2, 0.3)),
              ("score_cs", "Local background (CS)", (-0.042, 0.016), (-0.04, -0.02, 0)),
              ("score_npwe", "Eye filter (NPWE)", (-0.042, 0.016), (-0.04, -0.02, 0)))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True, gridspec_kw={"width_ratios": [1.15, 1, 1], "wspace": 0.14})
    fig.subplots_adjust(left=0.25, right=0.975, top=0.83, bottom=0.24)
    for ax, (observer, title, limits, ticks) in zip(axes, panels):
        ax.axvline(0, color=MUTED, lw=1)
        for i, (_, _, stage, protocol) in enumerate(settings):
            r = one("auc_details", stage=stage, protocol=protocol, lesion_tag="d6_c10", observer=observer, kind="contrast",
                    name=gain, statistic="pooled", level="all")
            value, low, high = (float(r[k]) for k in ("estimate", "ci95_lo", "ci95_hi"))
            favored = HYBRID if low > 0 else WFBP if high < 0 else None
            color = COLOR.get(favored, MUTED)
            ax.plot([low, high], [i, i], color=color, lw=2, solid_capstyle="butt", zorder=3)
            ax.plot(value, i, MARKER.get(favored, "s"), ms=8, color=color, mec=BG, mew=1.0)
            digits = 4 if abs(value) < 0.0005 else 3
            ax.annotate(f"{value:+.{digits}f}".replace("-", "−"), (value, i), (0, 11), textcoords="offset points", ha="center", fontsize=13)
        ax.set(xlim=limits, ylim=(3.5, -0.7))
        ax.set_xticks(ticks, [f"{t:+.2f}".replace("-", "−") if t else "0" for t in ticks])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=LINE, lw=0.7, alpha=0.6)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontfamily=SERIF, fontsize=16, pad=14)
    axes[0].set_yticks([])
    for i, (name, detail, _, _) in enumerate(settings):
        axes[0].text(-0.03, i - 0.13, name, transform=axes[0].get_yaxis_transform(), ha="right", va="center", fontsize=14)
        axes[0].text(-0.03, i + 0.2, detail, transform=axes[0].get_yaxis_transform(), ha="right", va="center", fontsize=12, color=MUTED)
    fig.text(0.25, 0.105, "Pooled AUC, FS-Hybrid minus WFBP. Horizontal scales differ.", fontsize=13, color=TEXT)
    for x, marker, color, label in ((0.255, MARKER[HYBRID], COLOR[HYBRID], "favors FS-Hybrid"), (0.445, MARKER[WFBP], COLOR[WFBP], "favors WFBP"),
                                    (0.595, "s", MUTED, "interval includes zero")):
        fig.add_artist(plt.Line2D([x], [0.045], marker=marker, color=color, ms=8, ls=""))
        fig.text(x + 0.012, 0.045, label, fontsize=13, va="center")
    save(fig, out / "study_conditions.png")


def example_slices(path: Path, out: Path) -> None:
    data = np.load(path)
    x, y, center = data["x_mm"], data["y_mm"], data["center_xyz_mm"]
    columns, half = ("truth", WFBP, HYBRID), (60.0, 30.0)
    ix = np.flatnonzero(np.abs(x - center[0]) <= half[0])
    iy = np.flatnonzero(np.abs(y - center[1]) <= half[1])
    extent = (x[ix[0]] - 0.375, x[ix[-1]] + 0.375, y[iy[0]] - 0.375, y[iy[-1]] + 0.375)
    fig, axes = plt.subplots(3, 3, figsize=(12, 5.55), gridspec_kw={"wspace": 0.03, "hspace": 0.06})
    fig.subplots_adjust(left=0.115, right=0.905, top=0.905, bottom=0.02)
    images = {}
    for row, label in enumerate(("Without\nlesion", "With\nlesion", "Lesion\nsignal")):
        for col, name in enumerate(columns):
            ax = axes[row, col]
            h0, h1 = (data[f"{name}_{h}"][np.ix_(iy, ix)].astype(float) for h in ("h0", "h1"))
            image, limits, cmap = (h1 - h0, (-15, 15), "gray") if row == 2 else ((h0, h1)[row], (-5, 75), "gray")
            images[row] = ax.imshow(image, cmap=cmap, vmin=limits[0], vmax=limits[1], extent=extent, origin="lower", interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row < 2:
                ax.add_patch(Circle(center[:2], 7.0, fill=False, color=COLOR[HYBRID], lw=1.3))
            if row == 0:
                ax.set_title(NAME[name], fontfamily=SERIF, fontsize=20, pad=10)
        box = axes[row, 0].get_position()
        fig.text(box.x0 - 0.012, (box.y0 + box.y1) / 2, label, ha="right", va="center", fontsize=15)
    ax = axes[0, 0]
    ax.plot([-10, 10], [y[iy[0]] + 4] * 2, color=TEXT, lw=2)
    ax.text(0, y[iy[0]] + 5.5, "20 mm", ha="center", va="bottom", fontsize=12)
    for row, (top, bottom, ticks) in enumerate(((0, 1, (0, 35, 70)), (2, 2, (-15, 0, 15)))):
        upper, lower = axes[top, 2].get_position(), axes[bottom, 2].get_position()
        cax = fig.add_axes((upper.x1 + 0.012, lower.y0 + 0.02, 0.011, upper.y1 - lower.y0 - 0.04))
        bar = fig.colorbar(images[top], cax=cax, ticks=ticks)
        bar.outline.set_visible(False)
        bar.set_label("CT number (HU)" if row == 0 else "Signal (HU)", fontsize=13)
        cax.yaxis.set_ticklabels([f"{t}".replace("-", "−") for t in ticks])
    save(fig, out / "example_slices.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "figures")
    ap.add_argument("--slices", type=Path, help="slice file written by forward_recon.example_slices")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    mechanism(args.out)
    conditions(args.out)
    if args.slices:
        example_slices(args.slices, args.out)


if __name__ == "__main__":
    main()
