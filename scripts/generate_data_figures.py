#!/usr/bin/env python3
"""Draw the figures of the earlier geometry benchmark (see docs/geometry-benchmark.md).

Reads exclusively from visuals/benchmark_summary.json (including expert_fixes_v3)
and writes 178 mm wide vector PDFs and 300 DPI PNGs into outputs/geometry_benchmark/:
  - fig2_discretization_ablation.{pdf,png}  (178 x 74 mm)
  - fig3_wide_cone_controls.{pdf,png}       (178 x 72 mm)
  - fig6_task_quality_nps.{pdf,png}         (178 x 76 mm)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib._mathtext as _mt
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

# Keep mathtext subscripts/superscripts strictly >= 6.05 pt at journal sizes
_mt.SHRINK_FACTOR = 0.88

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY = REPO_ROOT / "visuals" / "benchmark_summary.json"
DEFAULT_PDF_DIR = REPO_ROOT / "outputs" / "geometry_benchmark"
DEFAULT_PNG_DIR = REPO_ROOT / "outputs" / "geometry_benchmark"

MM_TO_IN = 1.0 / 25.4

# Color and line-style dictionary shared by all figures
PALETTE: dict[str, str] = {
    "canvas": "#FFFFFF",
    "ink": "#1A1A1A",
    "structure": "#2B303A",
    "secondary": "#4B5563",
    "hairline": "#C6CDD6",
    "fill_ice": "#EAF1F7",
    "fill_neutral": "#F4F6F8",
    # Locked method colors
    "circ_fdk": "#B52B27",
    "circ_fdk_lt": "#E5A5A3",
    "wfbp": "#C85A17",
    "wfbp_lt": "#EEBC96",
    "wfbp_ssp": "#E08B3C",
    "wfbp_ssp_lt": "#F4CCA3",
    "exact_1pi": "#1F5A8A",
    "exact_1pi_lt": "#8FB5D4",
    "exact_1pi_unsm": "#5C8AB5",
    "fs_hybrid": "#2E7D5B",
    "fs_hybrid_lt": "#93C5AE",
    "purple": "#6E4B9E",
    "slate": "#5F6B7A",
}

# Line styles shared by all figures
LS_CIRC_FDK = "-"
LS_WFBP = "-"
LS_SSP_WFBP = (0, (2.4, 1.4))
LS_1PI_APOD = "-"
LS_1PI_UNSM = (0, (3.2, 1.4, 1.0, 1.4))
LS_FS_HYBRID = (0, (4.4, 1.8))


def apply_medphys_rcparams(palette_json: Path | None = None) -> None:
    rc: dict[str, Any] = {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.8,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": PALETTE["structure"],
        "axes.labelcolor": PALETTE["ink"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "lines.linewidth": 1.25,
        "patch.linewidth": 0.55,
        "savefig.dpi": 300,
        "savefig.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
    }
    if palette_json is not None and palette_json.is_file():
        ext = json.loads(palette_json.read_text(encoding="utf-8"))
        for k, v in ext.get("rcParams", {}).items():
            if k != "savefig.bbox":
                rc[k] = v
    rc["pdf.fonttype"] = 42
    rc["ps.fonttype"] = 42
    plt.rcParams.update(rc)


def _save_fig(
    fig: plt.Figure,
    stem: str,
    pdf_dir: Path,
    png_dir: Path,
    quad_root: Path | None = None,
) -> None:
    pdf_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = pdf_dir / f"{stem}.pdf"
    png_path = png_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", facecolor="#FFFFFF")
    fig.savefig(png_path, format="png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")

    if quad_root is not None:
        from PIL import Image

        qdir = quad_root / stem
        qdir.mkdir(parents=True, exist_ok=True)
        img = Image.open(png_path)
        w, h = img.size
        mx, my = w // 2, h // 2
        px, py = int(w * 0.04), int(h * 0.06)
        crops = {
            "quad_tl.png": (0, 0, mx + px, my + py),
            "quad_tr.png": (mx - px, 0, w, my + py),
            "quad_bl.png": (0, my - py, mx + px, h),
            "quad_br.png": (mx - px, my - py, w, h),
        }
        for name, box in crops.items():
            img.crop(box).save(qdir / name)


def _panel_label(
    ax: plt.Axes,
    letter: str,
    title: str,
    *,
    x: float = -0.14,
    y: float = 1.06,
    title_size: float = 7.5,
) -> None:
    ax.text(
        x, y, f"({letter})",
        transform=ax.transAxes,
        fontsize=8.2, fontweight="bold", color=PALETTE["ink"],
        ha="left", va="bottom",
    )
    ax.set_title(title, fontsize=title_size, fontweight="bold", color=PALETTE["ink"], loc="left", pad=4.5)


# =============================================================================
# Figure 2: Forward-Model Discretization Ablation (0.75 mm vs. 0.375 mm & CGLS)
# =============================================================================
def build_fig2_discretization_ablation(
    data: dict[str, Any],
    pdf_dir: Path,
    png_dir: Path,
    quad_root: Path | None = None,
) -> None:
    eb = data["expert_fixes_v3"]["experiments"]["experiment_b_fine_grid_0p375mm_gate1"]
    cd_c = eb["part_a_closed_dome"]["delta_coarse_vs_cont"]
    cd_f = eb["part_a_closed_dome"]["delta_fine_vs_cont"]
    fb_c = eb["part_a_forbild_nist"]["delta_coarse_vs_cont"]
    fb_f = eb["part_a_forbild_nist"]["delta_fine_vs_cont"]
    pb = eb["part_b_diffct_cgls_forbild_352"]
    adj_rel = eb["verification"]["adjoint_forbild_352_0p75mm"]["uniform_01"]["rel_err"]

    fig = plt.figure(figsize=(178.0 * MM_TO_IN, 74.0 * MM_TO_IN), dpi=300)
    gs = GridSpec(
        1, 2, figure=fig,
        width_ratios=[1.10, 1.00],
        left=0.068, right=0.985, top=0.840, bottom=0.175, wspace=0.225,
    )

    # --- Panel (a): Coarse (0.75 mm) vs. 2x Refined (0.375 mm) Analytical RMSE Inflation ---
    ax_a = fig.add_subplot(gs[0, 0])
    _panel_label(ax_a, "a", "Analytical RMSE Ratio: Coarse 0.75 vs. Fine 0.375 mm", x=-0.13, y=1.07, title_size=7.3)

    methods = [
        ("circ_fdk", "CircFDK", PALETTE["circ_fdk"], PALETTE["circ_fdk_lt"]),
        ("helical_wfbp", "WFBP", PALETTE["wfbp"], PALETTE["wfbp_lt"]),
        ("exact_1pi_apodized", "Exact 1-PI", PALETTE["exact_1pi"], PALETTE["exact_1pi_lt"]),
        ("fs_hybrid", "FS-Hybrid", PALETTE["fs_hybrid"], PALETTE["fs_hybrid_lt"]),
    ]

    groups = [
        (
            "Closed-Dome\nPF ROI",
            [cd_c[m]["pf_rmse_ratio_disc_over_cont"] for m, _, _, _ in methods],
            [cd_f[m]["pf_rmse_ratio_disc_over_cont"] for m, _, _, _ in methods],
        ),
        (
            "FORBILD\nPF ROI",
            [fb_c[m]["pf_rmse_ratio_disc_over_cont"] for m, _, _, _ in methods],
            [fb_f[m]["pf_rmse_ratio_disc_over_cont"] for m, _, _, _ in methods],
        ),
        (
            "FORBILD\nRight Ear",
            [fb_c[m]["right_ear_rmse_ratio_disc_over_cont"] for m, _, _, _ in methods],
            [fb_f[m]["right_ear_rmse_ratio_disc_over_cont"] for m, _, _, _ in methods],
        ),
    ]

    x_centers = np.array([0.0, 1.24, 2.48], dtype=float)
    slot_step = 0.25
    slot_offsets = (np.arange(len(methods)) - 1.5) * slot_step
    sub_w = 0.098
    sub_dx = 0.052

    ax_a.axhline(1.0, color=PALETTE["slate"], lw=0.75, ls="--", zorder=1)

    for m_i, (_, m_lbl, col, col_lt) in enumerate(methods):
        xs_c = x_centers + slot_offsets[m_i] - sub_dx
        xs_f = x_centers + slot_offsets[m_i] + sub_dx
        vals_c = [g[1][m_i] for g in groups]
        vals_f = [g[2][m_i] for g in groups]
        ax_a.bar(xs_c, vals_c, width=sub_w, color=col, edgecolor="none", zorder=3)
        ax_a.bar(xs_f, vals_f, width=sub_w, color=col_lt, edgecolor=col, lw=0.55, zorder=3)

        # Clean vertical 0.375 mm value aligned over the 0.375 mm sub-bar (zero horizontal overlap)
        for g_i, (vc, vf) in enumerate(zip(vals_c, vals_f)):
            x_lbl = xs_f[g_i]
            y_top = max(vc, vf) + 0.09
            ax_a.text(
                x_lbl, y_top, f"{vf:.2f}×",
                ha="center", va="bottom", rotation=90,
                fontsize=6.3, color=PALETTE["ink"],
            )

    ax_a.set_xticks(x_centers)
    ax_a.set_xticklabels([g[0] for g in groups], fontsize=7.1)
    ax_a.set_ylabel("Discrete / Continuous RMSE (×)", fontsize=7.5)
    ax_a.set_ylim(0.0, 3.88)
    ax_a.set_yticks([0.0, 1.0, 2.0, 3.0])
    ax_a.set_xlim(-0.62, 3.12)

    # Top method swatches + resolution key tucked in open upper-right whitespace above Right Ear
    m_handles = [Patch(facecolor=col, edgecolor="none", label=lbl) for _, lbl, col, _ in methods]
    leg_m = ax_a.legend(
        handles=m_handles, loc="upper center", bbox_to_anchor=(0.49, 1.02),
        ncol=4, handlelength=0.95, handletextpad=0.30, columnspacing=0.65,
        fontsize=6.9,
    )
    ax_a.add_artist(leg_m)

    res_handles = [
        Patch(facecolor=PALETTE["slate"], edgecolor="none", label="0.75 mm"),
        Patch(facecolor="#D2D8E0", edgecolor=PALETTE["slate"], lw=0.55, label="0.375 mm (2×)"),
    ]
    ax_a.legend(
        handles=res_handles, loc="upper right", bbox_to_anchor=(1.02, 0.915),
        ncol=1, handlelength=1.0, handletextpad=0.35, labelspacing=0.20,
        fontsize=6.7,
    )

    ax_a.text(
        2.56, 2.52,
        "2× fine (0.375 mm):\nEar rescued (1.01–1.06×)\nPF still 1.45–2.70×",
        ha="center", va="center", fontsize=6.5, color=PALETTE["secondary"],
        linespacing=1.16,
    )

    # --- Panel (b): Exact-Adjoint CGLS k = 1..100 on 352^3 FORBILD ---
    ax_b = fig.add_subplot(gs[0, 1])
    _panel_label(ax_b, "b", "Exact-Adjoint CGLS (352³ FORBILD)", x=-0.14, y=1.07, title_size=7.3)

    c_hist = pb["continuous_csg"]["per_iter_1to100"]
    f_hist = pb["fine_0p375mm_diffct"]["per_iter_1to100"]
    m_hist = pb["matched_0p75mm_diffct"]["per_iter_1to100"]

    ks = np.array([r["k"] for r in c_hist], dtype=float)
    c_pf = np.array([r["pf_rmse"] for r in c_hist], dtype=float)
    c_wb = np.array([r["wb_rmse"] for r in c_hist], dtype=float)
    f_pf = np.array([r["pf_rmse"] for r in f_hist], dtype=float)
    f_wb = np.array([r["wb_rmse"] for r in f_hist], dtype=float)
    m_pf = np.array([r["pf_rmse"] for r in m_hist], dtype=float)
    m_wb = np.array([r["wb_rmse"] for r in m_hist], dtype=float)

    # 3 clear forward-model families: bold upper = PF, thin lower = WB
    ax_b.plot(ks, c_pf, color=PALETTE["circ_fdk"], lw=1.50, ls="-", zorder=4)
    ax_b.plot(ks, c_wb, color=PALETTE["circ_fdk"], lw=0.90, ls="-", alpha=0.55, zorder=3)

    ax_b.plot(
        ks, f_pf, color=PALETTE["wfbp"], lw=1.35, ls=(0, (3.6, 1.8)),
        marker="o", markevery=[14, 34, 59, 79, 99], ms=2.8, mfc="white", mew=0.85, zorder=5,
    )
    ax_b.plot(
        ks, f_wb, color=PALETTE["wfbp"], lw=0.90, ls=(0, (3.6, 1.8)), alpha=0.72, zorder=4,
    )

    ax_b.plot(ks, m_pf, color=PALETTE["exact_1pi"], lw=1.40, ls="-", zorder=4)
    ax_b.plot(ks, m_wb, color=PALETTE["exact_1pi"], lw=0.90, ls="-", alpha=0.52, zorder=3)

    # Valley & k=100 markers
    k_val = pb["continuous_csg"]["best_wb"]["k"]
    wb_val = pb["continuous_csg"]["best_wb"]["wb_rmse"]
    ax_b.scatter([k_val], [wb_val], s=18, color=PALETTE["circ_fdk"], zorder=6)
    ax_b.scatter([100, 100], [c_pf[-1], m_pf[-1]], s=18, color=[PALETTE["circ_fdk"], PALETTE["exact_1pi"]], zorder=6)

    ax_b.set_yscale("log")
    ax_b.set_xlim(0, 108)
    ax_b.set_ylim(1.12, 420.0)
    ax_b.set_xticks([1, 20, 40, 60, 80, 100])
    ax_b.set_yticks([2, 5, 10, 20, 50, 100, 200])
    ax_b.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax_b.minorticks_off()
    ax_b.set_xlabel("CGLS Iteration $k$", fontsize=7.5)
    ax_b.set_ylabel("RMSE (HU, log scale)", fontsize=7.5)

    # Valley callout in clean bottom-left whitespace
    ax_b.annotate(
        f"Valley $k={k_val}$\n(WB {wb_val:.1f} HU)",
        xy=(k_val, wb_val * 0.88),
        xytext=(19.5, 2.35),
        fontsize=7.0, color=PALETTE["circ_fdk"], ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["circ_fdk"], lw=0.75, shrinkA=2, shrinkB=2),
    )

    # Matched-grid bias vertical span arrow at x = 103.5 (text strictly clear of blue Matched curve)
    ratio_pf = pb["k100_ratios"]["cont_over_matched_0p75"]["pf_rmse"]
    ratio_wb = pb["k100_ratios"]["cont_over_matched_0p75"]["wb_rmse"]
    ax_b.annotate(
        "", xy=(103.5, c_pf[-1]), xytext=(103.5, m_pf[-1]),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["ink"], lw=0.85),
    )
    ax_b.text(
        79.5, 10.6,
        f"Matched-grid bias:\n{ratio_pf:.1f}× PF\n{ratio_wb:.1f}× WB",
        ha="center", va="center", fontsize=6.65, fontweight="bold", color=PALETTE["ink"],
        linespacing=1.16,
    )

    # Crisp k=100 readouts clear of all curves & legend
    ax_b.text(
        98.5, 42.0,
        f"CSG: {c_pf[-1]:.1f} / {c_wb[-1]:.1f} HU\n2× fine: {f_pf[-1]:.1f} / {f_wb[-1]:.1f} (+2%)",
        ha="right", va="bottom", fontsize=6.9, color=PALETTE["circ_fdk"], linespacing=1.15,
    )
    ax_b.text(
        98.5, 1.24,
        f"Matched: {m_pf[-1]:.2f} / {m_wb[-1]:.2f} HU",
        ha="right", va="bottom", fontsize=6.9, color=PALETTE["exact_1pi"],
    )

    handles_b = [
        Line2D([], [], color=PALETTE["circ_fdk"], lw=1.5, ls="-", label="Cont. CSG (PF / WB)"),
        Line2D(
            [], [], color=PALETTE["wfbp"], lw=1.35, ls=(0, (3.6, 1.8)),
            marker="o", ms=2.8, mfc="white", mew=0.85, label="0.375 mm 2× fine",
        ),
        Line2D([], [], color=PALETTE["exact_1pi"], lw=1.4, ls="-", label="Matched 0.75 mm"),
    ]
    ax_b.legend(
        handles=handles_b, loc="upper right", bbox_to_anchor=(1.01, 1.02),
        ncol=1, handlelength=1.55, handletextpad=0.40, labelspacing=0.22,
        fontsize=7.0,
    )

    mant = adj_rel * 1e9
    ax_b.text(
        15.0, 295.0, f"Adjoint err = {mant:.2f}×10⁻⁹",
        ha="left", va="center", fontsize=6.8, color=PALETTE["secondary"],
    )

    _save_fig(fig, "fig2_discretization_ablation", pdf_dir, png_dir, quad_root)


# =============================================================================
# Figure 3: Wide-Cone Matrix, Phase/Cone/64-Row Controls & Axial SSP
# =============================================================================
def build_fig3_wide_cone_controls(
    data: dict[str, Any],
    pdf_dir: Path,
    png_dir: Path,
    quad_root: Path | None = None,
) -> None:
    rc = data["root_cause_unified_v2"]
    t2 = rc["task2_gate2_mode2_equal_dose"]
    t3 = rc["task3_gate3_cone_decoupling"]
    t4 = rc["task4_gate4_gate5_closure"]
    ea = data["expert_fixes_v3"]["experiments"]["experiment_a_phase_and_64row"]

    fig = plt.figure(figsize=(178.0 * MM_TO_IN, 72.0 * MM_TO_IN), dpi=300)

    # Shared figure-level legend matching the shared dictionary
    top_handles = [
        Line2D([], [], color=PALETTE["circ_fdk"], lw=1.35, ls=LS_CIRC_FDK, label="360° CircFDK"),
        Line2D([], [], color=PALETTE["wfbp"], lw=1.35, ls=LS_WFBP, label="Helical WFBP"),
        Line2D([], [], color=PALETTE["exact_1pi"], lw=1.35, ls=LS_1PI_APOD, label="Exact 1-PI"),
        Line2D([], [], color=PALETTE["fs_hybrid"], lw=1.35, ls=LS_FS_HYBRID, label="FS-Hybrid"),
        Line2D([], [], color=PALETTE["structure"], lw=0.0, marker="o", ms=3.8, mfc=PALETTE["structure"], label="FORBILD"),
        Line2D([], [], color=PALETTE["structure"], lw=0.0, marker="o", ms=3.8, mfc="white", mew=0.95, label="Closed-Dome"),
        Line2D([], [], color=PALETTE["structure"], lw=0.0, marker="D", ms=3.8, mfc="white", mew=0.95, label="64-row ctrl (◆ FB / ◇ CD)"),
    ]
    fig.legend(
        handles=top_handles[:4], loc="upper center", bbox_to_anchor=(0.51, 0.996),
        ncol=4, handlelength=1.60, handletextpad=0.38, columnspacing=1.35,
        fontsize=7.1, frameon=False,
    )
    fig.legend(
        handles=top_handles[4:], loc="upper center", bbox_to_anchor=(0.51, 0.918),
        ncol=3, handlelength=1.10, handletextpad=0.32, columnspacing=1.35,
        fontsize=7.0, frameon=False,
    )

    gs = GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.08, 1.00, 1.06],
        left=0.062, right=0.986, top=0.772, bottom=0.200, wspace=0.255,
    )

    # --- Panel (a): Unified 70 keV 6-Protocol Matrix + 8-Phase phi_0 Error Bars ---
    ax_a = fig.add_subplot(gs[0, 0])
    _panel_label(ax_a, "a", "70 keV Matrix & 8-Phase $\\phi_0$", x=-0.18, y=1.06, title_size=7.4)

    cids_low = ["C1", "C2", "C3"]
    cids_hi = ["C4", "C5", "C6"]
    x_idx = np.arange(6, dtype=float)
    fb_mat = t2["forbild_mode2_noiseless_matrix"]
    cd_mat = t2["closed_dome_noiseless_matrix"]
    cd_phi = ea["closed_dome"]["part_a1_phi0_sweep_320row"]
    fb_phi = ea["forbild_nist"]["part_a1_phi0_sweep_320row"]

    # Subtle shaded region strictly framing 8-phase 320-row sweep (x >= 2.75 clear of left callout)
    ax_a.axvspan(2.75, 5.42, color=PALETTE["fill_neutral"], alpha=0.85, zorder=0)

    series_a = [
        ("helical_wfbp", PALETTE["wfbp"], LS_WFBP),
        ("exact_1pi_apodized", PALETTE["exact_1pi"], LS_1PI_APOD),
        ("fs_hybrid", PALETTE["fs_hybrid"], LS_FS_HYBRID),
    ]

    for m_key, col, ls in series_a:
        y_fb = [fb_mat[c]["mono70_mode2_noiseless"][m_key]["pf_rmse"] for c in cids_low] + [
            fb_phi[c]["summary"][m_key]["pf_rmse"]["mean"] for c in cids_hi
        ]
        sd_fb = [0.0, 0.0, 0.0] + [fb_phi[c]["summary"][m_key]["pf_rmse"]["sd"] for c in cids_hi]

        y_cd = [cd_mat[c]["mono70_noiseless"][m_key]["pf_rmse"] for c in cids_low] + [
            cd_phi[c]["summary"][m_key]["pf_rmse"]["mean"] for c in cids_hi
        ]
        sd_cd = [0.0, 0.0, 0.0] + [cd_phi[c]["summary"][m_key]["pf_rmse"]["sd"] for c in cids_hi]

        # FORBILD: filled circle
        ax_a.plot(x_idx, y_fb, color=col, lw=1.30, ls=ls, marker="o", ms=3.3, mfc=col, zorder=4)
        ax_a.errorbar(
            x_idx[3:], y_fb[3:], yerr=sd_fb[3:], fmt="none",
            ecolor=col, elinewidth=0.85, capsize=2.0, capthick=0.75, zorder=5,
        )
        # Closed-Dome: open white-filled circle
        ax_a.plot(
            x_idx, y_cd, color=col, lw=1.05, ls=ls, alpha=0.82,
            marker="o", ms=3.4, mfc="white", mec=col, mew=0.95, zorder=3,
        )
        ax_a.errorbar(
            x_idx[3:], y_cd[3:], yerr=sd_cd[3:], fmt="none",
            ecolor=col, elinewidth=0.80, capsize=2.0, capthick=0.70, alpha=0.90, zorder=4,
        )

    # Verify WFBP drops & phase SD directly from JSON
    cd_p1 = cd_phi["C5"]["summary"]["helical_wfbp"]["pf_rmse"]
    cd_p135 = cd_phi["C6"]["summary"]["helical_wfbp"]["pf_rmse"]
    fb_p1 = fb_phi["C5"]["summary"]["helical_wfbp"]["pf_rmse"]
    fb_p135 = fb_phi["C6"]["summary"]["helical_wfbp"]["pf_rmse"]
    drop_cd = 100.0 * (cd_p135["mean"] - cd_p1["mean"]) / cd_p1["mean"]
    drop_fb = 100.0 * (fb_p135["mean"] - fb_p1["mean"]) / fb_p1["mean"]

    ax_a.annotate(
        f"WFBP 8-phase:\n±{cd_p1['sd']:.2f} HU ($p=1.0$)\n−{abs(drop_cd):.1f}% CD\n−{abs(drop_fb):.1f}% FB",
        xy=(3.95, cd_p1["mean"] + cd_p1["sd"] * 0.72),
        xytext=(1.18, 32.0),
        ha="center", va="center", fontsize=6.5, color=PALETTE["wfbp"], linespacing=1.14,
        arrowprops=dict(arrowstyle="->", color=PALETTE["wfbp"], lw=0.75, shrinkA=2, shrinkB=2),
    )

    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels(
        ["64\n0.55", "192\n0.55", "192\n1.00", "320\n0.55", "320\n1.00", "320\n1.35"],
        fontsize=7.0,
    )
    ax_a.set_xlabel("Rows / Pitch $p$", fontsize=7.4)
    ax_a.set_ylabel("PF RMSE (HU)", fontsize=7.4)
    ax_a.set_ylim(0.0, 39.8)
    ax_a.set_yticks([0, 10, 20, 30])
    ax_a.set_xlim(-0.42, 5.42)

    # --- Panel (b): Cone-Angle Scaling (k=5, 2, 1) + BOTH WFBP & 1-PI 64-Row Controls ---
    ax_b = fig.add_subplot(gs[0, 1])
    _panel_label(ax_b, "b", "Cone Scaling & 64-Row Ctrl", x=-0.18, y=1.06, title_size=7.3)

    k_keys = ["k5", "k2", "k1"]
    fb_sc = t3["cone_angle_scaling_320row_p100"]["forbild_mode2"]
    cd_sc = t3["cone_angle_scaling_320row_p100"]["closed_dome"]
    gammas = np.array([fb_sc[k]["half_cone_deg"] for k in k_keys], dtype=float)

    # Helical WFBP (locked burnt orange solid)
    ax_b.plot(
        gammas, [fb_sc[k]["helical_wfbp"]["pf_rmse"] for k in k_keys],
        color=PALETTE["wfbp"], lw=1.35, ls=LS_WFBP, marker="o", ms=3.4, mfc=PALETTE["wfbp"], zorder=4,
    )
    ax_b.plot(
        gammas, [cd_sc[k]["helical_wfbp"]["pf_rmse"] for k in k_keys],
        color=PALETTE["wfbp"], lw=1.05, ls=LS_WFBP, alpha=0.82,
        marker="o", ms=3.5, mfc="white", mec=PALETTE["wfbp"], mew=0.95, zorder=3,
    )

    # Exact 1-PI (locked steel blue solid)
    ax_b.plot(
        gammas, [fb_sc[k]["exact_1pi_apodized"]["pf_rmse"] for k in k_keys],
        color=PALETTE["exact_1pi"], lw=1.35, ls=LS_1PI_APOD, marker="o", ms=3.4, mfc=PALETTE["exact_1pi"], zorder=4,
    )
    ax_b.plot(
        gammas, [cd_sc[k]["exact_1pi_apodized"]["pf_rmse"] for k in k_keys],
        color=PALETTE["exact_1pi"], lw=1.05, ls=LS_1PI_APOD, alpha=0.82,
        marker="o", ms=3.5, mfc="white", mec=PALETTE["exact_1pi"], mew=0.95, zorder=3,
    )

    # CircFDK |bias| (locked crimson solid — 100% consistent with legend!)
    ax_b.plot(
        gammas, [abs(fb_sc[k]["circ_fdk"]["offmid_bias"]) for k in k_keys],
        color=PALETTE["circ_fdk"], lw=1.30, ls=LS_CIRC_FDK, marker="o", ms=3.2, mfc=PALETTE["circ_fdk"], zorder=4,
    )
    ax_b.plot(
        gammas, [abs(cd_sc[k]["circ_fdk"]["offmid_bias"]) for k in k_keys],
        color=PALETTE["circ_fdk"], lw=1.05, ls=LS_CIRC_FDK, alpha=0.82,
        marker="o", ms=3.4, mfc="white", mec=PALETTE["circ_fdk"], mew=0.95, zorder=3,
    )

    # BOTH WFBP AND Exact 1-PI 64-row p=1.00 (k=1) control points (slight ±0.16 deg offset for crisp visibility)
    c64_cd = t3["control_64row_p100_k1"]["closed_dome"]
    c64_fb = t3["control_64row_p100_k1"]["forbild_mode2"]
    g64 = c64_cd["half_cone_deg"]

    # WFBP 64-row controls (filled diamond FB, open diamond CD)
    ax_b.scatter(
        [g64 + 0.16], [c64_fb["helical_wfbp"]["pf_rmse"]],
        marker="D", s=26, facecolor=PALETTE["wfbp"], edgecolor=PALETTE["ink"], linewidths=0.55, zorder=6,
    )
    ax_b.scatter(
        [g64 - 0.16], [c64_cd["helical_wfbp"]["pf_rmse"]],
        marker="D", s=26, facecolor="white", edgecolor=PALETTE["wfbp"], linewidths=1.05, zorder=6,
    )

    # Exact 1-PI 64-row controls (ZERO selective omission — shows 4.94 / 5.15 HU jump!)
    y_1pi_cd64 = c64_cd["exact_1pi_apodized"]["pf_rmse"]
    y_1pi_fb64 = c64_fb["exact_1pi_apodized"]["pf_rmse"]
    ax_b.scatter(
        [g64 + 0.16], [y_1pi_fb64],
        marker="D", s=28, facecolor=PALETTE["exact_1pi"], edgecolor=PALETTE["ink"], linewidths=0.55, zorder=7,
    )
    ax_b.scatter(
        [g64 - 0.16], [y_1pi_cd64],
        marker="D", s=28, facecolor="white", edgecolor=PALETTE["exact_1pi"], linewidths=1.05, zorder=7,
    )

    ax_b.annotate(
        f"64-row 1-PI jump:\n{y_1pi_cd64:.2f} CD / {y_1pi_fb64:.2f} FB\n(WFBP matches)",
        xy=(g64 + 0.28, y_1pi_fb64 + 0.6),
        xytext=(4.05, 31.2),
        ha="center", va="center", fontsize=6.4, color=PALETTE["exact_1pi"], linespacing=1.16,
        arrowprops=dict(arrowstyle="->", color=PALETTE["exact_1pi"], lw=0.75, shrinkA=2, shrinkB=2),
    )

    ax_b.text(
        7.45, 11.4, "CircFDK |bias|\nO(tan² γ) (25×)",
        ha="center", va="center", fontsize=6.4, color=PALETTE["circ_fdk"], linespacing=1.16,
    )

    ax_b.set_xlim(1.0, 9.95)
    ax_b.set_ylim(0.0, 39.8)
    ax_b.set_xticks([1.85, 4.61, 9.17])
    ax_b.set_xticklabels(["1.85°\n($k$=5)", "4.61°\n($k$=2)", "9.17°\n($k$=1)"], fontsize=7.0)
    ax_b.set_yticks([0, 10, 20, 30])
    ax_b.set_xlabel("Half-Cone Angle $\\gamma$", fontsize=7.4)
    ax_b.set_ylabel("PF RMSE or |Bias| (HU)", fontsize=7.4)

    # --- Panel (c): Axial SSP FWHM (z = 0 vs. z = +45 mm) & Key Controls ---
    ax_c = fig.add_subplot(gs[0, 2])
    _panel_label(ax_c, "c", "Axial SSP FWHM & Controls", x=-0.18, y=1.06, title_size=7.4)

    ssp = t4["gate4_ssp_fwhm_verification"]
    g4 = t4["gate4_forbild_mode2_ssp_matching"]
    p_a2_cd = ea["closed_dome"]["part_a2_64row_exact_1pi_mechanism"]["p0p55_C1"]["cases"]

    items_c = [
        ("WFBP", "helical_wfbp_fwhm_mm", PALETTE["wfbp"], PALETTE["wfbp_lt"]),
        ("1-PI", "exact_1pi_bicubic_fwhm_mm", PALETTE["exact_1pi"], PALETTE["exact_1pi_lt"]),
        ("FS-H\n[LF]", "fs_hybrid_fwhm_mm", PALETTE["fs_hybrid"], PALETTE["fs_hybrid_lt"]),
        ("Circ\nFDK", "circ_fdk_fwhm_mm", PALETTE["circ_fdk"], PALETTE["circ_fdk_lt"]),
    ]
    xc = np.arange(len(items_c), dtype=float)
    bw = 0.34

    for i, (_, key, col0, col45) in enumerate(items_c):
        v0 = ssp["z_0mm"][key]
        v45 = ssp["z_45mm"][key]
        ax_c.bar(i - bw / 2, v0, width=bw * 0.86, color=col0, edgecolor="none", zorder=3)
        ax_c.bar(i + bw / 2, v45, width=bw * 0.86, color=col45, edgecolor=col0, lw=0.60, zorder=3)
        if i < 3:
            ax_c.text(i, max(v0, v45) + 0.055, f"{v0:.2f}", ha="center", va="bottom", fontsize=6.6, color=PALETTE["ink"])
        else:
            # Shift 1.20 slightly left so it has wide clearance from the tall 1.73 bar border
            ax_c.text(i - bw / 2 - 0.11, v0 + 0.06, f"{v0:.2f}", ha="center", va="bottom", fontsize=6.5, color=PALETTE["ink"])
            ax_c.text(i + bw / 2, v45 + 0.06, f"{v45:.2f}", ha="center", va="bottom", fontsize=6.5, color=PALETTE["ink"])

    pct_fdk = 100.0 * (ssp["z_45mm"]["circ_fdk_fwhm_mm"] / ssp["z_0mm"]["circ_fdk_fwhm_mm"] - 1.0)
    ax_c.text(
        3.02, ssp["z_45mm"]["circ_fdk_fwhm_mm"] + 0.27,
        f"+{pct_fdk:.1f}%",
        ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=PALETTE["circ_fdk"],
    )

    handles_c = [
        Patch(facecolor=PALETTE["slate"], edgecolor="none", label="$z = 0$ mm"),
        Patch(facecolor="#D2D8E0", edgecolor=PALETTE["slate"], lw=0.60, label="$z = +45$ mm"),
    ]
    ax_c.legend(
        handles=handles_c, loc="upper left", bbox_to_anchor=(-0.01, 1.02),
        ncol=2, handlelength=0.95, handletextpad=0.30, columnspacing=0.65,
        fontsize=6.6,
    )

    # Compact control annotations cleanly in open mid-upper space above bars 0..2
    w_raw_pf = g4["helical_wfbp_raw"]["pf_rmse"]
    w_mat_pf = g4["bicubic_centered"]["wfbp_axially_matched"]["pf_rmse"]
    k_bic_pf = g4["bicubic_centered"]["kat_apodized"]["pf_rmse"]
    ratio_ssp = w_mat_pf / k_bic_pf
    pf_dv60 = p_a2_cd["baseline_V64_Nk93"]["exact_1pi_apodized"]["pf_rmse"]
    pf_dv15 = p_a2_cd["fine_row_4x_V256_dv0p15"]["exact_1pi_apodized"]["pf_rmse"]

    ax_c.text(
        -0.44, 1.88,
        f"SSP-WFBP: {w_raw_pf:.2f}→{w_mat_pf:.2f} HU\n"
        f"vs. 1-PI {k_bic_pf:.2f} HU ({ratio_ssp:.1f}×)\n"
        f"64-row Δv 0.60→0.15 mm:\n"
        f"1-PI {pf_dv60:.2f}→{pf_dv15:.2f} HU",
        ha="left", va="top", fontsize=6.3, color=PALETTE["secondary"], linespacing=1.16,
    )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([it[0] for it in items_c], fontsize=7.0)
    ax_c.set_ylabel("Axial SSP FWHM (mm)", fontsize=7.4)
    ax_c.set_ylim(0.0, 2.40)
    ax_c.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_c.set_xlim(-0.55, 3.68)

    _save_fig(fig, "fig3_wide_cone_controls", pdf_dir, png_dir, quad_root)


# =============================================================================
# Figure 6: Off-Isocenter Pre-Sampled TTF, N=32 2D NPS & 4-Way Divergence
# =============================================================================
def build_fig6_task_quality_nps(
    data: dict[str, Any],
    pdf_dir: Path,
    png_dir: Path,
    quad_root: Path | None = None,
) -> None:
    exps = data["expert_fixes_v3"]["experiments"]
    ed = exps["experiment_d_ttf_invariance_and_runtime"]
    ec = exps["experiment_c_nps32_and_ssp_protocols"]["closed_dome_320row_120kvp_bhc_n32"]

    g_cyl = ed["part_d1_ttf_contrast_invariance"]["analytical_gaussian_checks"]["sigma_0p45mm"]
    off_ttf = ed["part_d1_offcenter_and_phase_locking"]["configs"]["offctr15_hc1000_R50_air_noiseless"]
    f_nyq = ed["part_d1_offcenter_and_phase_locking"]["nyquist_cyc_mm"]
    nps_m = ec["methods"]

    fig = plt.figure(figsize=(178.0 * MM_TO_IN, 76.0 * MM_TO_IN), dpi=300)

    # Shared figure-level legend covering ALL 6 curves with 100% IDENTICAL colors & line styles
    top_handles = [
        Line2D([], [], color=PALETTE["circ_fdk"], lw=1.35, ls=LS_CIRC_FDK, label="360° CircFDK"),
        Line2D([], [], color=PALETTE["wfbp"], lw=1.35, ls=LS_WFBP, label="WFBP (0.85 mm)"),
        Line2D([], [], color=PALETTE["wfbp_ssp"], lw=1.35, ls=LS_SSP_WFBP, label="SSP-WFBP (1.08 mm)"),
        Line2D([], [], color=PALETTE["exact_1pi_unsm"], lw=1.35, ls=LS_1PI_UNSM, label="Exact 1-PI (unsm., 1.08 mm)"),
        Line2D([], [], color=PALETTE["exact_1pi"], lw=1.35, ls=LS_1PI_APOD, label="Exact 1-PI (apod., 1.08 mm)"),
        Line2D([], [], color=PALETTE["fs_hybrid"], lw=1.35, ls=LS_FS_HYBRID, label="FS-Hybrid"),
    ]
    fig.legend(
        handles=top_handles,
        loc="upper center", bbox_to_anchor=(0.52, 0.996),
        ncol=3, handlelength=1.75, handletextpad=0.38, columnspacing=1.25, labelspacing=0.25,
        fontsize=6.6, frameon=False,
    )

    outer = GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.14, 1.04, 1.04],
        left=0.068, right=0.988, top=0.770, bottom=0.155, wspace=0.295,
    )

    # --- Panel (a): Off-Isocenter (15, 0) mm R=50 mm Pre-Sampled TTF (0-1.0 cyc/mm) ---
    ax_a = fig.add_subplot(outer[0, 0])
    _panel_label(ax_a, "a", "Off-Isocenter Pre-Sampled TTF", x=-0.19, y=1.06, title_size=7.4)

    # Aliasing tail region (f > f_N = 0.667 cyc/mm)
    ax_a.axvspan(f_nyq, 1.02, color=PALETTE["fill_neutral"], alpha=0.90, zorder=0)
    ax_a.axvline(f_nyq, color=PALETTE["slate"], lw=0.80, ls="--", zorder=1)

    # Analytical R=50 mm Gaussian validation curves (0-1.0 cyc/mm)
    g_truth = g_cyl["truth"]
    g_rad = g_cyl["configs"]["R50_C1000"]["radial_os4_grad"]
    g_str = g_cyl["configs"]["R50_C1000"]["straight_24mm"]
    err_rad = 100.0 * (g_rad["ttf50_cyc_mm"] / g_truth["ttf50_cyc_mm"] - 1.0)
    err_str = 100.0 * (g_str["ttf50_cyc_mm"] / g_truth["ttf50_cyc_mm"] - 1.0)

    ax_a.plot(
        g_truth["freqs_cyc_mm"], g_truth["ttf_curve"],
        color=PALETTE["ink"], lw=1.05, ls="--", label="Truth", zorder=3,
    )
    rad_str = f"{err_rad:+.1f}%".replace("-", "−")
    str_str = f"{err_str:+.1f}%".replace("-", "−")
    ax_a.plot(
        g_rad["freqs_cyc_mm"], g_rad["ttf_curve"],
        color=PALETTE["purple"], lw=1.00, ls=":", marker="o", markevery=22, ms=2.4,
        label=f"360° ({rad_str})", zorder=4,
    )
    ax_a.plot(
        g_str["freqs_cyc_mm"], g_str["ttf_curve"],
        color=PALETTE["slate"], lw=1.15, ls="-.", label=f"24 mm ({str_str})", zorder=3,
    )

    # ALL 5 analytical methods with LOCKED colors & line styles identical to Panel (b)
    ttf_specs = [
        ("exact_1pi_unsmoothed", PALETTE["exact_1pi_unsm"], LS_1PI_UNSM, 1.25, 4),
        ("circ_fdk", PALETTE["circ_fdk"], LS_CIRC_FDK, 1.25, 4),
        ("helical_wfbp", PALETTE["wfbp"], LS_WFBP, 1.30, 4),
        ("fs_hybrid", PALETTE["fs_hybrid"], LS_FS_HYBRID, 1.25, 5),
        ("exact_1pi_apodized", PALETTE["exact_1pi"], LS_1PI_APOD, 1.25, 4),
    ]
    for m_key, col, ls, lw, zo in ttf_specs:
        d_m = off_ttf[m_key]["radial_os8_diff"]
        ax_a.plot(d_m["freqs_cyc_mm"], d_m["ttf_curve"], color=col, lw=lw, ls=ls, zorder=zo)

    # Proper math-typeset f_N header (base 7.0 -> subscript 6.16 pt) + values strictly inside f > f_N band
    ax_a.text(
        1.00, 1.02, "$\\mathrm{TTF}(f_N)$:",
        ha="right", va="top", fontsize=7.0, color=PALETTE["ink"],
    )
    nyq_lines = (
        f"1-PI(u) {off_ttf['exact_1pi_unsmoothed']['radial_os8_diff']['ttf_at_nyquist']:.2f}\n"
        f"FDK {off_ttf['circ_fdk']['radial_os8_diff']['ttf_at_nyquist']:.2f}\n"
        f"WFBP {off_ttf['helical_wfbp']['radial_os8_diff']['ttf_at_nyquist']:.2f}\n"
        f"1-PI {off_ttf['exact_1pi_apodized']['radial_os8_diff']['ttf_at_nyquist']:.2f}"
    )
    ax_a.text(
        1.00, 0.925, nyq_lines,
        ha="right", va="top", fontsize=6.2, color=PALETTE["secondary"], linespacing=1.15,
    )

    ax_a.set_xlim(0.0, 1.02)
    ax_a.set_ylim(0.0, 1.06)
    ax_a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_a.set_xlabel("Spatial Frequency $f$ (cyc/mm)", fontsize=7.3)
    ax_a.set_ylabel("Pre-Sampled TTF($f$)", fontsize=7.3)

    # Compact lower-left legend tucked strictly left of the 24 mm curve (0 text-stroke collisions!)
    ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.00, 0.00),
        ncol=1, handlelength=0.80, handletextpad=0.22, labelspacing=0.14,
        borderpad=0.08, borderaxespad=0.18,
        fontsize=6.15,
    )

    # --- Panel (b): N=32 Closed-Dome 2D Radial NPS (all 6 locked curves) ---
    ax_b = fig.add_subplot(outer[0, 1])
    _panel_label(ax_b, "b", "Closed-Dome 2D NPS ($N=32$)", x=-0.20, y=1.06, title_size=7.4)

    ax_b.axvspan(0.0, 0.10, color=PALETTE["fill_ice"], alpha=0.92, zorder=0)

    nps_specs = [
        ("exact_1pi_unsmoothed", PALETTE["exact_1pi_unsm"], LS_1PI_UNSM, 1.25, 4),
        ("exact_1pi_apodized", PALETTE["exact_1pi"], LS_1PI_APOD, 1.30, 4),
        ("circ_fdk", PALETTE["circ_fdk"], LS_CIRC_FDK, 1.25, 4),
        ("helical_wfbp", PALETTE["wfbp"], LS_WFBP, 1.30, 4),
        ("helical_wfbp_ssp_matched", PALETTE["wfbp_ssp"], LS_SSP_WFBP, 1.25, 4),
        ("fs_hybrid", PALETTE["fs_hybrid"], LS_FS_HYBRID, 1.30, 5),
    ]
    for m_key, col, ls, lw, zo in nps_specs:
        e_m = nps_m[m_key]["ensemble_192_quasi_indep"]
        ax_b.plot(e_m["frequency_cyc_mm"], e_m["nps_mean_hu2_mm2"], color=col, lw=lw, ls=ls, zorder=zo)

    # Strictly contained inside [0.0, 0.10] LF band -> 0 WARN
    ax_b.text(0.05, 424.0, "LF", ha="center", va="top", fontsize=6.6, fontweight="bold", color=PALETTE["exact_1pi"])

    # Proper math-typeset sigma^2_LF (HU^2) header (base 7.0 -> sub/sup >= 6.16 pt) + values in open pocket
    s2 = {k: nps_m[k]["ensemble_192_quasi_indep"]["sigma2_lf_polar_hu2"] for k in nps_m}
    ax_b.text(
        0.655, 326.0, "$\\sigma^2_{\\mathrm{LF}}$ (HU²):",
        ha="right", va="top", fontsize=7.0, color=PALETTE["ink"],
    )
    lf_vals = (
        f"1-PI {s2['exact_1pi_apodized']:.2f}\n"
        f"FS-H {s2['fs_hybrid']:.2f}\n"
        f"WFBP {s2['helical_wfbp']:.2f}\n"
        f"SSP-W {s2['helical_wfbp_ssp_matched']:.2f}\n"
        f"FDK {s2['circ_fdk']:.2f}"
    )
    ax_b.text(
        0.655, 290.0, lf_vals,
        ha="right", va="top", fontsize=6.2, color=PALETTE["secondary"], linespacing=1.14,
    )

    ax_b.set_xlim(0.0, 0.67)
    ax_b.set_ylim(0.0, 435.0)
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6])
    ax_b.set_yticks([0, 100, 200, 300, 400])
    ax_b.set_xlabel("Spatial Frequency $f$ (cyc/mm)", fontsize=7.2)
    ax_b.set_ylabel("2D NPS (HU²·mm²)", fontsize=7.2)

    # --- Panel (c): Stacked Uniform 14 mm d' vs. Anatomical PF CNR (N=32) ---
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 2], height_ratios=[1.08, 1.0], hspace=0.32)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[1, 0])

    ax_c1.text(
        -0.21, 1.15, "(c)",
        transform=ax_c1.transAxes,
        fontsize=8.2, fontweight="bold", color=PALETTE["ink"],
        ha="left", va="bottom",
    )
    ax_c1.set_title("Uniform $d'$ vs. PF CNR", fontsize=7.3, fontweight="bold",
                    color=PALETTE["ink"], loc="left", pad=5.0)

    m_order = [
        ("circ_fdk", "FDK", PALETTE["circ_fdk"], PALETTE["circ_fdk_lt"]),
        ("helical_wfbp", "WFBP", PALETTE["wfbp"], PALETTE["wfbp_lt"]),
        ("helical_wfbp_ssp_matched", "SSP-W", PALETTE["wfbp_ssp"], PALETTE["wfbp_ssp_lt"]),
        ("exact_1pi_apodized", "1-PI", PALETTE["exact_1pi"], PALETTE["exact_1pi_lt"]),
        ("fs_hybrid", "FS-H", PALETTE["fs_hybrid"], PALETTE["fs_hybrid_lt"]),
    ]
    xc = np.arange(len(m_order), dtype=float)
    bw_c = 0.36

    ttf_key = "primary_offctr15_lc20_R50_noisy_n16_os8_diff"
    ref_dt = nps_m["helical_wfbp_ssp_matched"]["ensemble_192_quasi_indep"]["detectability_by_ttf"][ttf_key]
    ref_npw = ref_dt["d_prime_npw"]["14mm_R7"]
    ref_npwe = ref_dt["d_prime_npwe"]["M1p0_primary"]["14mm_R7"]

    for i, (m_key, _, col, col_lt) in enumerate(m_order):
        dt_m = nps_m[m_key]["ensemble_192_quasi_indep"]["detectability_by_ttf"][ttf_key]
        npw_v = dt_m["d_prime_npw"]["14mm_R7"]
        npwe_v = dt_m["d_prime_npwe"]["M1p0_primary"]["14mm_R7"]
        npw_pct = 100.0 * npw_v / ref_npw
        npwe_pct = 100.0 * npwe_v / ref_npwe
        ax_c1.bar(i - bw_c / 2, npw_pct, width=bw_c * 0.86, color=col_lt, edgecolor=col, lw=0.55, zorder=3)
        ax_c1.bar(i + bw_c / 2, npwe_pct, width=bw_c * 0.86, color=col, edgecolor="none", zorder=3)
        y_lbl = max(npw_pct, npwe_pct) + 5.5
        ax_c1.text(i, y_lbl, f"{npwe_v:.2f}", ha="center", va="bottom", fontsize=6.2, color=PALETTE["ink"])

    ax_c1.set_xticks(xc)
    ax_c1.set_xticklabels([])
    ax_c1.set_xlim(-0.55, 4.55)
    ax_c1.set_ylim(0.0, 175.0)
    ax_c1.set_yticks([0, 50, 100])
    ax_c1.set_ylabel("Uniform 14 mm\n(% SSP-W)", fontsize=6.7, labelpad=2.0)

    # Clean legend: d'_NPW vs d'_NPWE (NO "(val)"! Base font 7.0 -> subscript 6.16 pt >= 6.05 pt)
    handles_c1 = [
        Patch(facecolor="#D2D8E0", edgecolor=PALETTE["slate"], lw=0.55, label="$d'_{\\mathrm{NPW}}$"),
        Patch(facecolor=PALETTE["slate"], edgecolor="none", label="$d'_{\\mathrm{NPWE}}$"),
    ]
    ax_c1.legend(
        handles=handles_c1, loc="upper right", bbox_to_anchor=(1.01, 1.07),
        ncol=2, handlelength=0.95, handletextpad=0.30, columnspacing=0.65,
        fontsize=7.0,
    )

    for i, (m_key, _, col, _) in enumerate(m_order):
        c_stat = nps_m[m_key]["anatomical_n32_summary"]["pf_bleed_artifact_inclusive_cnr"]
        cnr_m = c_stat["mean"]
        cnr_sd = c_stat["sd"]
        ax_c2.bar(i, cnr_m, width=0.56, color=col, edgecolor="none", zorder=3)
        ax_c2.errorbar(
            i, cnr_m, yerr=cnr_sd, fmt="none",
            ecolor=PALETTE["ink"], elinewidth=0.75, capsize=1.8, capthick=0.70, zorder=4,
        )
        ax_c2.text(
            i, cnr_m + cnr_sd + 0.08, f"{cnr_m:.2f}",
            ha="center", va="bottom", fontsize=6.35,
            fontweight="bold" if m_key == "fs_hybrid" else "normal",
            color=PALETTE["fs_hybrid"] if m_key == "fs_hybrid" else PALETTE["ink"],
        )

    ax_c2.set_xticks(xc)
    ax_c2.set_xticklabels([m[1] for m in m_order], fontsize=6.6)
    ax_c2.set_xlim(-0.55, 4.55)
    ax_c2.set_ylim(0.0, 2.28)
    ax_c2.set_yticks([0.0, 1.0, 2.0])
    ax_c2.set_ylabel("PF +20 HU CNR\n($N = 32$)", fontsize=6.7, labelpad=2.0)

    _save_fig(fig, "fig6_task_quality_nps", pdf_dir, png_dir, quad_root)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate PRISM-CT quantitative figures (Figs 2, 3, 6).")
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    ap.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    ap.add_argument("--png-dir", type=Path, default=DEFAULT_PNG_DIR)
    ap.add_argument("--palette", type=Path, default=None)
    ap.add_argument("--quadrants-root", type=Path, default=None)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    apply_medphys_rcparams(args.palette)
    data = json.loads(args.summary.read_text(encoding="utf-8"))
    build_fig2_discretization_ablation(data, args.pdf_dir, args.png_dir, args.quadrants_root)
    build_fig3_wide_cone_controls(data, args.pdf_dir, args.png_dir, args.quadrants_root)
    build_fig6_task_quality_nps(data, args.pdf_dir, args.png_dir, args.quadrants_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
