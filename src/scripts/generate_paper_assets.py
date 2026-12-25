"""Generate all publication figures (Figs 2-6, Appendix Fig A1) and exact LaTeX tables
(Tables 2-4) directly from unified `run_head_ct_benchmark.py` JSON + NPZ outputs.

Guarantees zero hand-transcription typos and zero internal codenames in any public figure.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "circ_fdk": "#7A5195",
    "helical_wfbp": "#C44E52",
    "exact_1pi": "#1F77B4",
    "fs_hybrid": "#17BECF",
    "cgls": "#DD8452",
    "pwls_gentle": "#55A868",
    "pwls_clinical": "#2B6E3E",
}

CELL_ORDER = ("C1", "C2", "C3", "C4", "C5", "C6")
CELL_LABELS = {
    "C1": "64r\np=0.55",
    "C2": "192r\np=0.55",
    "C3": "192r\np=1.00*",
    "C4": "320r\np=0.55",
    "C5": "320r\np=1.00*",
    "C6": "320r\np=1.35*",
}
CELL_TEX = {
    "C1": r"64-row, $p=0.55$ (routine)",
    "C2": r"192-row, $p=0.55$",
    "C3": r"192-row, $p=1.00^*$",
    "C4": r"320-row, $p=0.55$",
    "C5": r"320-row, $p=1.00^*$",
    "C6": r"320-row, $p=1.35^*$",
}
CELL_ANGLE = {
    "C1": r"$1.85^\circ$",
    "C2": r"$5.53^\circ$",
    "C3": r"$5.53^\circ$",
    "C4": r"$9.17^\circ$",
    "C5": r"$9.17^\circ$",
    "C6": r"$9.17^\circ$",
}


def _load(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(val: float | None, nd: int = 2) -> str:
    if val is None or not math.isfinite(float(val)):
        return "---"
    return f"{float(val):.{nd}f}"


def _fmt_signed(val: float | None, nd: int = 2) -> str:
    if val is None or not math.isfinite(float(val)):
        return "---"
    return f"{float(val):+.{nd}f}"


def _bold_min(vals: list[float | None], nd: int = 2) -> list[str]:
    finite = [v for v in vals if v is not None and math.isfinite(v)]
    best = min(finite) if finite else None
    out = []
    for v in vals:
        s = _fmt(v, nd)
        if best is not None and v is not None and abs(v - best) <= 1e-9:
            out.append(rf"\textbf{{{s}}}")
        else:
            out.append(s)
    return out


# ---------------------------------------------------------------------------
# Figure 2: Stage I Helical Operating Envelope, BHC Decoupling, & Noise Ratio
# ---------------------------------------------------------------------------
def make_fig2(in_dir: Path, out_dir: Path) -> None:
    fb = {c: _load(in_dir / f"stage1_forbild_{c}.json") for c in CELL_ORDER}
    cd = {c: _load(in_dir / f"stage1_closed_dome_{c}.json") for c in CELL_ORDER}
    avail_fb = [c for c in CELL_ORDER if fb[c] is not None]
    if not avail_fb:
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.85), dpi=300)

    # Panel A: 70 keV Noiseless PF RMSE across helical protocols (FORBILD solid, Closed-Dome dashed)
    ax = axes[0]
    xs = np.arange(len(avail_fb))
    methods = [
        ("helical_wfbp", "Helical WFBP", COLORS["helical_wfbp"], "o"),
        ("exact_1pi_wfbp_matched", "Exact 1-PI", COLORS["exact_1pi"], "s"),
        ("fs_hybrid", "FS-Hybrid", COLORS["fs_hybrid"], "^"),
        ("cgls_converged", "CGLS (100)", COLORS["cgls"], "D"),
        ("pwls_huber_clinical", "PWLS-Huber", COLORS["pwls_clinical"], "v"),
    ]
    for mkey, lbl, col, mk in methods:
        ys_fb = [fb[c]["mono70_noiseless"][mkey]["pf_rmse"] for c in avail_fb]
        ax.plot(xs, ys_fb, marker=mk, color=col, lw=1.7, ms=5.0, label=lbl)
        if all(cd[c] is not None for c in avail_fb):
            ys_cd = [cd[c]["mono70_noiseless"][mkey]["pf_rmse"] for c in avail_fb]
            ax.plot(xs, ys_cd, marker=mk, color=col, lw=1.0, ms=3.5, ls="--", alpha=0.55)
    from matplotlib.lines import Line2D
    ax.set_xticks(xs)
    ax.set_xticklabels([CELL_LABELS[c] for c in avail_fb])
    ax.set_ylabel("70 keV PF RMSE (HU)")
    ax.set_title("(A) Helical Cone-Angle Scaling (70 keV)")
    ax.set_ylim(0, 43.0)
    ax.grid(axis="y", alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    if all(cd[c] is not None for c in avail_fb):
        handles.extend([
            Line2D([0], [0], color="#444444", lw=1.7, ls="-", label="FORBILD (solid)"),
            Line2D([0], [0], color="#444444", lw=1.1, ls="--", alpha=0.65, label="Closed-Dome (dashed)"),
        ])
    ax.legend(handles=handles, frameon=False, ncol=2, loc="upper left", fontsize=6.6)

    # Panel B: 120 kVp WPC vs 2-Pass BHC vs Oracle BHC vs Noisy BHC strictly at 320-row p=1.00 (C5)
    ax = axes[1]
    c5 = fb.get("C5")
    if c5 is None:
        ax.set_visible(False)
    else:
        regimes = [
            ("120 kVp WPC\n(CGLS k=40)", [c5["poly120_wpc_noiseless"][k]["pf_rmse"] for k, *_ in methods]),
            ("2-Pass BHC\n(CGLS k=100)", [c5["poly120_bhc_noiseless"][k]["pf_rmse"] for k, *_ in methods]),
        ]
        if c5.get("poly120_oracle_noiseless"):
            regimes.append(("Oracle BHC\n(CGLS k=100)", [c5["poly120_oracle_noiseless"][k]["pf_rmse"] for k, *_ in methods]))
        noisy_keys = ["helical_wfbp", "exact_1pi_wfbp_matched", "fs_hybrid", "cgls_optimal_k", "pwls_huber_clinical"]
        regimes.append(("Noisy BHC\n(n=8, oracle k*)", [c5["poly120_bhc_noisy_summary"][k]["pf_rmse"]["mean"] for k in noisy_keys]))

        gx = np.arange(len(regimes))
        bw = 0.15
        for m_i, (_, lbl, col, _) in enumerate(methods):
            offs = (m_i - 2.0) * bw
            vals = [r[1][m_i] for r in regimes]
            ax.bar(gx + offs, vals, width=bw * 0.92, color=col, label=lbl, alpha=0.9)
        ax.set_xticks(gx)
        ax.set_xticklabels([r[0] for r in regimes], fontsize=7.0)
        ax.set_ylabel("PF RMSE (HU)")
        ax.set_title("(B) 120 kVp Spectral Decoupling (320-row, p=1.00)")
        ax.grid(axis="y", alpha=0.25)

    # Panel C: Pitch-dependent 1-PI vs FS-Hybrid Noise SD Ratio (relative to WFBP)
    ax = axes[2]
    r_kat = [fb[c]["noise_sd_ratio_vs_wfbp"]["exact_1pi_pf_ratio_mean"] for c in avail_fb]
    r_fsh = [fb[c]["noise_sd_ratio_vs_wfbp"]["fs_hybrid_pf_ratio_mean"] for c in avail_fb]
    ax.plot(xs, r_kat, marker="s", color=COLORS["exact_1pi"], lw=1.8, ms=5.5, label="Exact 1-PI / WFBP (FORBILD)")
    ax.plot(xs, r_fsh, marker="^", color=COLORS["fs_hybrid"], lw=1.8, ms=5.5, label="FS-Hybrid / WFBP (FORBILD)")
    if all(cd[c] is not None for c in avail_fb):
        rc_kat = [cd[c]["noise_sd_ratio_vs_wfbp"]["exact_1pi_pf_ratio_mean"] for c in avail_fb]
        rc_fsh = [cd[c]["noise_sd_ratio_vs_wfbp"]["fs_hybrid_pf_ratio_mean"] for c in avail_fb]
        ax.plot(xs, rc_kat, marker="s", color=COLORS["exact_1pi"], lw=1.1, ms=4.0, ls="--", alpha=0.6, label="Exact 1-PI (Closed-Dome)")
        ax.plot(xs, rc_fsh, marker="^", color=COLORS["fs_hybrid"], lw=1.1, ms=4.0, ls="--", alpha=0.6, label="FS-Hybrid (Closed-Dome)")
    ax.axhline(1.0, color="#555555", ls=":", lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([CELL_LABELS[c] for c in avail_fb])
    ax.set_ylim(0.95, 2.08)
    ax.set_ylabel("Quantum Noise SD Ratio (vs. WFBP)")
    ax.set_title("(C) 1-PI Noise Decay & FS-Hybrid Recovery")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2, fontsize=6.2, loc="upper center")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig2_helical_envelope_bhc.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Axial SSP Shift Invariance & Bicubic Rebinning Ablation
# ---------------------------------------------------------------------------
def make_fig3(in_dir: Path, out_dir: Path) -> None:
    ssp = _load(in_dir / "stage1_ssp_ablation.json")
    if ssp is None:
        return
    z0 = ssp["ssp_fwhm_mm"]["z_0mm"]
    z45 = ssp["ssp_fwhm_mm"]["z_45mm"]
    abl = ssp["forbild_320row_rebinning_ablation"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.65), dpi=300)

    # Panel A: SSP FWHM at z=0 vs z=+45 mm
    def _pick_ssp_key(d: dict[str, Any], preferred: str, kind: str) -> str:
        if preferred in d:
            return preferred
        # Backward-compatible lookup for archived JSON keys
        bilin = sorted(k for k in d if k.startswith("kat_") and k.endswith("_bilinear_fwhm_mm"))
        bicub = sorted(k for k in d if k.startswith("kat_") and k.endswith("_bicubic_fwhm_mm"))
        if kind == "bilinear_precenter" and len(bilin) >= 2:
            return bilin[0]
        if kind == "bilinear_centered" and len(bilin) >= 2:
            return bilin[-1]
        if kind == "bicubic_centered" and bicub:
            return bicub[0]
        return preferred

    def _pick_abl_key(d: dict[str, Any], preferred: str, kind: str) -> str:
        if preferred in d:
            return preferred
        bilin = sorted(k for k in d if k.endswith("_bilinear"))
        bicub = sorted(k for k in d if k.endswith("_bicubic"))
        if kind == "bilinear_precenter" and len(bilin) >= 2:
            return bilin[0]
        if kind == "bilinear_centered" and len(bilin) >= 2:
            return bilin[-1]
        if kind == "bicubic_centered" and bicub:
            return bicub[0]
        return preferred

    ax = axes[0]
    cats = [
        ("Helical\nWFBP", "helical_wfbp_fwhm_mm"),
        ("Exact 1-PI\n(Bilin. pre)", _pick_ssp_key(z0, "kat_bilinear_precenter_fwhm_mm", "bilinear_precenter")),
        ("Exact 1-PI\n(Bilin. ctr)", _pick_ssp_key(z0, "kat_bilinear_centered_fwhm_mm", "bilinear_centered")),
        ("Exact 1-PI\n(Bicubic)", _pick_ssp_key(z0, "kat_bicubic_centered_fwhm_mm", "bicubic_centered")),
        ("FS-Hybrid", "fs_hybrid_fwhm_mm"),
        ("360° Circ.\nFDK", "circ_fdk_fwhm_mm"),
    ]
    x = np.arange(len(cats))
    bw = 0.34
    v0 = [z0[k] for _, k in cats]
    v45 = [z45[k] for _, k in cats]
    b1 = ax.bar(x - bw / 2, v0, width=bw, color="#2B5C8F", label="Mid-plane (z = 0 mm)")
    b2 = ax.bar(x + bw / 2, v45, width=bw, color="#E07B39", label="Off-midplane (z = +45 mm)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=7.2)
    ax.set_ylabel("Local Axial SSP FWHM (mm)")
    ax.set_title("(A) Axial SSP Shift Invariance (320-row)")
    ax.set_ylim(0, max(v0 + v45) * 1.20)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Raw vs Axially-Matched FORBILD PF RMSE
    ax = axes[1]
    arm_list = [
        ("Bilinear\n(pre-center)", _pick_abl_key(abl, "bilinear_precenter", "bilinear_precenter")),
        ("Bilinear\n(centered)", _pick_abl_key(abl, "bilinear_centered", "bilinear_centered")),
        ("Bicubic\n(Catmull-Rom)", _pick_abl_key(abl, "bicubic_centered", "bicubic_centered")),
    ]
    x2 = np.arange(len(arm_list))
    w_raw = [abl["helical_wfbp_raw"]["pf_rmse"]] * len(arm_list)
    w_mat = [abl[k]["wfbp_axially_matched"]["pf_rmse"] for _, k in arm_list]
    k_raw = [abl[k]["kat_raw"]["pf_rmse"] for _, k in arm_list]
    bw2 = 0.25
    ax.bar(x2 - bw2, w_raw, width=bw2, color=COLORS["helical_wfbp"], alpha=0.85, label="WFBP (raw SSP)")
    ax.bar(x2, w_mat, width=bw2, color="#E2878A", label="WFBP (axially SSP-matched)")
    ax.bar(x2 + bw2, k_raw, width=bw2, color=COLORS["exact_1pi"], label="Exact 1-PI (raw SSP)")
    for i in range(len(arm_list)):
        ax.text(x2[i] - bw2, w_raw[i] + 0.18, f"{w_raw[i]:.2f}", ha="center", va="bottom", fontsize=6.5, color="#6B1E1E")
        ax.text(x2[i], w_mat[i] + 0.18, f"{w_mat[i]:.2f}", ha="center", va="bottom", fontsize=6.5, color="#8B3A3A")
        ax.text(x2[i] + bw2, k_raw[i] + 0.18, f"{k_raw[i]:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F4C81")
    ax.set_xticks(x2)
    ax.set_xticklabels([a[0] for a in arm_list])
    ax.set_ylabel("3D FORBILD 70 keV PF RMSE (HU)")
    ax.set_title("(B) Geometry Independence of Axial SSP Matching")
    ax.set_ylim(0, max(w_raw + w_mat) * 1.34)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.8)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig3_axial_ssp_ablation.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figures 4 & 5: Qualitative 6-Method Visual Grids (FORBILD & Closed-Dome)
# ---------------------------------------------------------------------------
def _plot_qual_grid(
    npz_path: Path,
    out_stem: Path,
    *,
    phantom: str,
    window: tuple[float, float],
    rows_spec: list[tuple[str, str, str]],
) -> None:
    if not npz_path.is_file():
        return
    data = np.load(npz_path)
    cols = [
        ("GT", "gt_mono70", False),
        ("360° Circ. FDK", "mono70__circ_fdk", True),
        ("Helical WFBP", "mono70__helical_wfbp", True),
        ("Exact 1-PI", "mono70__exact_1pi_wfbp_mat", True),
        ("FS-Hybrid", "mono70__fs_hybrid", True),
        ("CGLS (100)", "mono70__cgls_100", True),
        ("PWLS-Huber", "mono70__pwls_clinical", True),
    ]
    n_rows = len(rows_spec)
    n_cols = len(cols)
    vmin, vmax = window
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.6, 2.05 * n_rows), dpi=250, facecolor="white")
    if n_rows == 1:
        axes = axes[None, :]

    for r_i, (r_lbl, slice_key, mode_kind) in enumerate(rows_spec):
        gt_key = "gt_poly120" if mode_kind == "noisy" else "gt_mono70"
        gt_img = data[f"{gt_key}__{slice_key}"]
        for c_i, (c_lbl, pref, is_method) in enumerate(cols):
            ax = axes[r_i, c_i]
            if not is_method:
                img = gt_img
                cmap, lo, hi = "gray", vmin, vmax
            else:
                if mode_kind == "noisy":
                    tag = pref.replace("mono70__", "poly120_noisy_s0__").replace("cgls_100", "cgls_kstar")
                    img = data[f"{tag}__{slice_key}"]
                    cmap, lo, hi = "gray", vmin, vmax
                elif mode_kind == "err":
                    img = np.array(data[f"{pref}__{slice_key}"] - gt_img, dtype=np.float32, copy=True)
                    if slice_key.startswith("ax_"):
                        hh, ww = img.shape
                        yy, xx = np.ogrid[:hh, :ww]
                        r2 = (yy - 0.5 * (hh - 1)) ** 2 + (xx - 0.5 * (ww - 1)) ** 2
                        img[r2 > (0.485 * min(hh, ww)) ** 2] = 0.0
                    cmap, lo, hi = "bwr", -30.0, 30.0
                else:
                    img = data[f"{pref}__{slice_key}"]
                    cmap, lo, hi = "gray", vmin, vmax
            aspect = "auto" if slice_key.startswith(("cor_", "sag_")) else "equal"
            im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, origin="lower", aspect=aspect)
            if mode_kind == "err" and is_method:
                err_im = im
            if not is_method and mode_kind == "err":
                ax.text(0.05, 0.93, "GT Ref.", transform=ax.transAxes, color="white",
                        fontsize=6.5, fontweight="bold", va="top",
                        bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.55))
            ax.set_xticks([])
            ax.set_yticks([])
            if r_i == 0:
                ax.set_title(c_lbl, fontsize=8.3, fontweight="bold")
            if c_i == 0:
                ax.set_ylabel(r_lbl, fontsize=7.5, fontweight="bold")

    fig.subplots_adjust(wspace=0.04, hspace=0.06, right=0.945)
    err_rows = [i for i, (_, _, mk) in enumerate(rows_spec) if mk == "err"]
    if err_rows and "err_im" in locals():
        pos_top = axes[min(err_rows), -1].get_position()
        pos_bot = axes[max(err_rows), -1].get_position()
        cax = fig.add_axes([0.955, pos_bot.y0, 0.011, pos_top.y1 - pos_bot.y0])
        cbar = fig.colorbar(err_im, cax=cax)
        cbar.set_label("Recon − GT (HU)", fontsize=7.5)
        cbar.ax.tick_params(labelsize=7.0)
    for ext in ("pdf", "png"):
        fig.savefig(out_stem.with_suffix(f".{ext}"), dpi=250, bbox_inches="tight")
    plt.close(fig)


def make_fig4_and_fig5(in_dir: Path, out_dir: Path) -> None:
    _plot_qual_grid(
        in_dir / "stage2_forbild_slices.npz",
        out_dir / "fig4_forbild_6method_qual",
        phantom="forbild",
        window=(0.0, 100.0),
        rows_spec=[
            ("70 keV\nz = 0 mm", "ax_z0", "img"),
            ("70 keV\nz = +36 mm", "ax_zoff", "img"),
            ("70 keV Err\nz = +36 (±30)", "ax_zoff", "err"),
            ("70 keV Err\nCoronal (±30)", "cor_y0", "err"),
            ("120 kVp BHC\nNoisy z = 0", "ax_z0", "noisy"),
        ],
    )
    _plot_qual_grid(
        in_dir / "stage2_closed_dome_slices.npz",
        out_dir / "fig5_closed_dome_6method_qual",
        phantom="closed_dome",
        window=(-20.0, 100.0),
        rows_spec=[
            ("70 keV\nz = -10 mm", "ax_zm10", "img"),
            ("70 keV\nz = +46 mm", "ax_zp46", "img"),
            ("70 keV Err\nz = +46 (±30)", "ax_zp46", "err"),
            ("70 keV Err\nSagittal (±30)", "sag_x0", "err"),
            ("120 kVp BHC\nNoisy z = -10", "ax_zm10", "noisy"),
        ],
    )


# ---------------------------------------------------------------------------
# Figure 6: Clinical Accuracy-Noise-Runtime-VRAM Pareto Frontier
# ---------------------------------------------------------------------------
def make_fig6(in_dir: Path, out_dir: Path) -> None:
    st3 = _load(in_dir / "stage3_throughput.json")
    st2 = _load(in_dir / "stage2_forbild.json")
    if st3 is None or st2 is None:
        return
    recs = st3["records"]
    m1 = st2["mono70_noiseless"]
    n2 = st2["poly120_bhc_noisy_summary"]

    from matplotlib.ticker import FixedLocator, FixedFormatter

    cc = st2["convergence_curves"]
    cgls_k15_noisy = float(np.mean([float(d["15"]) for d in cc["poly120_noisy_cgls_wb_rmse_by_seed"]]))
    pwls_k25_noisy_s0 = float(cc["poly120_noisy_pwls_clinical_seed0"]["wb_rmse"]["25"])
    pwls_k25_mono70 = float(cc["mono70_pwls_clinical_wb_rmse"]["25"])

    pts_det = [
        ("360° Circ. FDK", recs["circ_fdk"]["median_wall_sec"], m1["circ_fdk"]["wb_rmse"], recs["circ_fdk"]["peak_nvml_vram_gb"], COLORS["circ_fdk"], "o", (8, -6), True),
        ("Helical WFBP", recs["helical_wfbp"]["median_wall_sec"], m1["helical_wfbp"]["wb_rmse"], recs["helical_wfbp"]["peak_nvml_vram_gb"], COLORS["helical_wfbp"], "s", (10, -8), True),
        ("Exact 1-PI", recs["exact_1pi"]["median_wall_sec"], m1["exact_1pi_wfbp_matched"]["wb_rmse"], recs["exact_1pi"]["peak_nvml_vram_gb"], COLORS["exact_1pi"], "*", (8, 4), True),
        ("FS-Hybrid", recs["fs_hybrid"]["median_wall_sec"], m1["fs_hybrid"]["wb_rmse"], recs["fs_hybrid"]["peak_nvml_vram_gb"], COLORS["fs_hybrid"], "^", (8, -14), True),
        ("CGLS (100)", recs["cgls_100"]["median_wall_sec"], m1["cgls_converged"]["wb_rmse"], recs["cgls_100"]["peak_nvml_vram_gb"], COLORS["cgls"], "D", (-82, 10), True),
        ("PWLS-Huber (25)", recs["pwls_huber"]["median_wall_sec"], pwls_k25_mono70, recs["pwls_huber"]["peak_nvml_vram_gb"], COLORS["pwls_clinical"], "P", (8, 6), True),
    ]
    pts_noisy = [
        ("360° Circ. FDK", recs["circ_fdk"]["median_wall_sec"], n2["circ_fdk"]["wb_rmse"]["mean"], recs["circ_fdk"]["peak_nvml_vram_gb"], COLORS["circ_fdk"], "o", (8, -10), True),
        ("Helical WFBP", recs["helical_wfbp"]["median_wall_sec"], n2["helical_wfbp"]["wb_rmse"]["mean"], recs["helical_wfbp"]["peak_nvml_vram_gb"], COLORS["helical_wfbp"], "s", (8, 4), True),
        ("Exact 1-PI", recs["exact_1pi"]["median_wall_sec"], n2["exact_1pi_wfbp_matched"]["wb_rmse"]["mean"], recs["exact_1pi"]["peak_nvml_vram_gb"], COLORS["exact_1pi"], "*", (-22, -26), True),
        ("FS-Hybrid", recs["fs_hybrid"]["median_wall_sec"], n2["fs_hybrid"]["wb_rmse"]["mean"], recs["fs_hybrid"]["peak_nvml_vram_gb"], COLORS["fs_hybrid"], "^", (8, 4), True),
        ("CGLS (15 iters)", recs["cgls_kstar"]["median_wall_sec"], cgls_k15_noisy, recs["cgls_kstar"]["peak_nvml_vram_gb"], COLORS["cgls"], "D", (8, -6), True),
        ("PWLS-Huber (25)", recs["pwls_huber"]["median_wall_sec"], pwls_k25_noisy_s0, recs["pwls_huber"]["peak_nvml_vram_gb"], COLORS["pwls_clinical"], "P", (-96, 8), True),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0), dpi=300)
    panel_cfgs = (
        (axes[0], pts_det, "(A) Deterministic Geometry vs. GPU Runtime (70 keV)", "3D FORBILD Whole-Brain RMSE (HU)",
         (10.0, 680.0), (0.9, 9.6), [10, 20, 50, 100, 200, 500]),
        (axes[1], pts_noisy, "(B) Clinical Noisy 120 kVp BHC (Matched Iter. Budgets)", "3D FORBILD Noisy Whole-Brain RMSE (HU)",
         (10.0, 210.0), (8.0, 25.8), [10, 20, 30, 50, 100, 150]),
    )
    for ax, pts, title, ylabel, xlim, ylim, xticks in panel_cfgs:
        for lbl, t_s, rmse, vram, col, mk, offset, is_measured in pts:
            sz = 130 if mk == "*" else 70
            fc = col if is_measured else "white"
            ec = "#222222" if is_measured else col
            lw = 0.6 if is_measured else 1.5
            ax.scatter([t_s], [rmse], s=sz, facecolors=fc, edgecolors=ec, marker=mk, zorder=4, linewidths=lw)
            tag_t = f"~{t_s:.0f}s*" if not is_measured else f"{t_s:.1f}s"
            ax.annotate(f"{lbl}\n({tag_t}, {vram:.1f}G)", (t_s, rmse), textcoords="offset points",
                        xytext=offset, fontsize=6.8, color="#222222")
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(FixedLocator(xticks))
        ax.xaxis.set_major_formatter(FixedFormatter([str(v) for v in xticks]))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.set_xlabel("Full-Head 200×512×512 GPU Wall Time (s, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, which="major", alpha=0.25)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig6_pareto_throughput.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Appendix Figure A1: Iterative Solver Convergence & Semi-Convergence Curves
# ---------------------------------------------------------------------------
def make_figA1(in_dir: Path, out_dir: Path) -> None:
    st2 = _load(in_dir / "stage2_forbild.json")
    if st2 is None:
        return
    cc = st2["convergence_curves"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.65), dpi=300)

    from matplotlib.ticker import FixedLocator, FixedFormatter

    # Panel A: Noiseless 70 keV CGLS 1..100 vs Exact 1-PI asymptote (log y for plateau clarity)
    ax = axes[0]
    c_nl = {int(k): float(v) for k, v in cc["mono70_cgls_wb_rmse"].items()}
    ks = sorted(c_nl.keys())
    ax.plot(ks, [c_nl[k] for k in ks], color=COLORS["cgls"], marker="o", ms=3.5, lw=1.7, label="CGLS (70 keV noiseless)")
    kat_ref = st2["mono70_noiseless"]["exact_1pi_wfbp_matched"]["wb_rmse"]
    ax.axhline(kat_ref, color=COLORS["exact_1pi"], ls="--", lw=1.4, label=f"Exact 1-PI ({kat_ref:.2f} HU)")
    ax.set_yscale("log")
    ax.set_ylim(1.0, 450.0)
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100, 300]))
    ax.yaxis.set_major_formatter(FixedFormatter(["1", "2", "5", "10", "20", "50", "100", "300"]))
    ax.set_xlabel("Iteration k")
    ax.set_ylabel("Whole-Brain RMSE (HU, log scale)")
    ax.set_title("(A) Noiseless CGLS Convergence (k = 1..100)")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    # Panel B: Noisy 120 kVp BHC CGLS Semi-Convergence U-Curve (n=8 mean +/- SD, log y)
    ax = axes[1]
    seed_curves = [{int(k): float(v) for k, v in d.items()} for d in cc["poly120_noisy_cgls_wb_rmse_by_seed"]]
    ks_n = sorted(set.intersection(*(set(d.keys()) for d in seed_curves))) if seed_curves else []
    if ks_n:
        mat = np.array([[d[k] for k in ks_n] for d in seed_curves], dtype=np.float64)
        mu = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros_like(mu)
        ax.plot(ks_n, mu, color=COLORS["cgls"], lw=1.8, label="CGLS (n=8 mean)")
        ax.fill_between(ks_n, np.maximum(mu - sd, 1.0), mu + sd, color=COLORS["cgls"], alpha=0.22, label="±1 SD")
        k_best_idx = int(np.argmin(mu))
        ax.scatter([ks_n[k_best_idx]], [mu[k_best_idx]], color="#A62B2B", s=55, zorder=5,
                   label=f"Mean min k* = {ks_n[k_best_idx]} ({mu[k_best_idx]:.2f} HU)")
    ax.set_yscale("log")
    ax.set_ylim(5.0, 420.0)
    ax.yaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100, 300]))
    ax.yaxis.set_major_formatter(FixedFormatter(["5", "10", "20", "50", "100", "300"]))
    ax.set_xlabel("Iteration k")
    ax.set_ylabel("Noisy Whole-Brain RMSE (HU, log scale)")
    ax.set_title("(B) Noisy CGLS Semi-Convergence U-Curve")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    # Panel C: PWLS-Huber Monotonic Objective Descent & RMSE Plateau (seed 0)
    ax = axes[2]
    ax_r = ax.twinx()
    for tag, lbl, col in (
        ("poly120_noisy_pwls_gentle_seed0", "Gentle (2e-4)", COLORS["pwls_gentle"]),
        ("poly120_noisy_pwls_clinical_seed0", "Clinical (1e-3)", COLORS["pwls_clinical"]),
    ):
        d = cc.get(tag, {})
        rm = {int(k): float(v) for k, v in d.get("wb_rmse", {}).items()}
        obj = d.get("objective", [])
        if rm:
            kr = sorted(rm.keys())
            ax.plot(kr, [rm[k] for k in kr], color=col, lw=1.8, label=f"RMSE: {lbl}")
        if len(obj) > 1:
            rel_o = [abs(obj[i - 1] - obj[i]) / max(abs(obj[i - 1]), 1e-30) for i in range(1, len(obj))]
            ax_r.semilogy(range(1, len(obj)), rel_o, color=col, ls=":", lw=1.3, alpha=0.85)
    ax_r.axhline(1e-4, color="#555555", ls="--", lw=0.9)
    ax_r.text(2.0, 1.3e-4, r"tol = $10^{-4}$", fontsize=6.6, color="#555555", va="bottom")
    ax_r.set_ylim(2e-5, 3.0)
    ax_r.set_ylabel(r"Relative $|\Delta\Phi|/\Phi$ (dotted)", color="#555555")
    ax_r.spines["top"].set_visible(False)
    ax.set_ylim(6.8, 31.0)
    ax.set_xlabel("Iteration k")
    ax.set_ylabel("Noisy Whole-Brain RMSE (HU)")
    ax.set_title("(C) PWLS-Huber Convergence & Objective Descent")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"figA1_iterative_convergence.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Auto-Generated LaTeX Tables 2, 3, 4 (zero manual transcription!)
# ---------------------------------------------------------------------------
def build_latex_tables(in_dir: Path, out_tex: Path) -> None:
    lines: list[str] = ["% Auto-generated by generate_paper_assets.py — DO NOT hand-edit numbers\n"]

    # --- Table 2 (Stage I) ---
    lines.append("% === TABLE 2 ROWS ===")
    for p_key, p_hdr in (
        ("forbild", r"\textbf{\textit{Block A --- Standard 3D FORBILD Head Phantom ($128\times 352^2$, $|z|\le 42\text{ mm}$)}}"),
        ("closed_dome", r"\textbf{\textit{Block B --- Closed-Dome Adult Neurocranium ($224\times 320^2$, $|z|\le 58\text{ mm}$)}}"),
    ):
        lines.append(rf"\multicolumn{{12}}{{@{{}}l}}{{{p_hdr}}} \\")
        for c in CELL_ORDER:
            d = _load(in_dir / f"stage1_{p_key}_{c}.json")
            if d is None:
                lines.append(f"{CELL_TEX[c]} & {CELL_ANGLE[c]} " + " & ---" * 10 + r" \\")
                continue
            m1 = d["mono70_noiseless"]
            n2 = d["poly120_bhc_noisy_summary"]
            v_m1 = [m1[k]["pf_rmse"] for k in ("helical_wfbp", "exact_1pi_wfbp_matched", "fs_hybrid", "cgls_converged", "pwls_huber_clinical")]
            v_n2 = [n2[k]["pf_rmse"]["mean"] for k in ("helical_wfbp", "exact_1pi_wfbp_matched", "fs_hybrid", "cgls_optimal_k", "pwls_huber_clinical")]
            row = [CELL_TEX[c], CELL_ANGLE[c]] + _bold_min(v_m1, 2) + _bold_min(v_n2, 2)
            lines.append(" & ".join(row) + r" \\")
        if p_key == "forbild":
            lines.append(r"\midrule")

    # --- Table 3 (Stage II) ---
    lines.append("\n% === TABLE 3 ROWS ===")
    cols_m = ["circ_fdk", "exact_1pi_fdk_matched", "helical_wfbp", "exact_1pi_wfbp_matched", "fs_hybrid", "cgls_converged", "pwls_huber_gentle", "pwls_huber_clinical"]
    cols_n = ["circ_fdk", "exact_1pi_fdk_matched", "helical_wfbp", "exact_1pi_wfbp_matched", "fs_hybrid", "cgls_optimal_k", "pwls_huber_gentle", "pwls_huber_clinical"]

    d_fb = _load(in_dir / "stage2_forbild.json")
    if d_fb:
        m1, b2, o2, n2 = d_fb["mono70_noiseless"], d_fb["poly120_bhc_noiseless"], d_fb["poly120_oracle_noiseless"], d_fb["poly120_bhc_noisy_summary"]
        lines.append(r"\multicolumn{9}{@{}l}{\textbf{\textit{Block A --- Standard 3D FORBILD Head Phantom ($128\times 352^2$, $|z|\le 42\text{ mm}$, $\sigma_{\text{GT}}=0.000\text{ HU}$)}}} \\")
        lines.append("70 keV Whole-Brain RMSE (HU) & " + " & ".join(_bold_min([m1[k]["wb_rmse"] for k in cols_m], 2)) + r" \\")
        lines.append("70 keV Off-Midplane RMSE (Bias, HU) & " + " & ".join(
            f"{_fmt(m1[k]['offmid_rmse'], 2)} ({_fmt_signed(m1[k]['offmid_bias'], 2)})" for k in cols_m
        ) + r" \\")
        lines.append("70 keV Skull-Base PF RMSE (HU) & " + " & ".join(_bold_min([m1[k]["pf_rmse"] for k in cols_m], 2)) + r" \\")
        lines.append(r"70 keV $+5\text{ HU}$ Subdural Err / Inner-Ear $r$ & " + " & ".join(
            f"{_fmt_signed(m1[k]['Subdural13_contrast_err_hu'], 2)} / {_fmt(m1[k]['RightEar_pearson_r'], 4)}" for k in cols_m
        ) + r" \\")
        lines.append("120 kVp Noiseless Est. / Oracle BHC WB (HU) & " + " & ".join(
            f"{_fmt(b2[k]['wb_rmse'], 2)} / {_fmt(o2[k]['wb_rmse'], 2)}" for k in cols_m
        ) + r" \\")
        lines.append("120 kVp Noisy BHC WB / PF ($n=8$, HU) & " + " & ".join(
            f"{_fmt(n2[k]['wb_rmse']['mean'], 2)} / {_fmt(n2[k]['pf_rmse']['mean'], 2)}" for k in cols_n
        ) + r" \\")
        lines.append("120 kVp Noisy BHC Subdural Err / CNR & " + " & ".join(
            f"{_fmt_signed(n2[k]['Subdural13_contrast_err_hu']['mean'], 2)} / {_fmt(n2[k]['Subdural13_cnr']['mean'], 2)}" for k in cols_n
        ) + r" \\")
        lines.append(r"\midrule")

    d_cd = _load(in_dir / "stage2_closed_dome.json")
    if d_cd:
        m1, b2, o2, n2 = d_cd["mono70_noiseless"], d_cd["poly120_bhc_noiseless"], d_cd["poly120_oracle_noiseless"], d_cd["poly120_bhc_noisy_summary"]
        lines.append(r"\multicolumn{9}{@{}l}{\textbf{\textit{Block B --- Closed-Dome Adult Neurocranium ($224\times 320^2$, $|z|\le 58\text{ mm}$, Zero Circular Truncation)}}} \\")
        lines.append("70 keV Whole-Brain RMSE (HU) & " + " & ".join(_bold_min([m1[k]["wb_rmse"] for k in cols_m], 2)) + r" \\")
        lines.append("70 keV Cranial-Dome RMSE (Bias, HU) & " + " & ".join(
            f"{_fmt(m1[k]['dome_rmse'], 2)} ({_fmt_signed(m1[k]['dome_bias'], 2)})" for k in cols_m
        ) + r" \\")
        lines.append("70 keV Posterior-Fossa RMSE (HU) & " + " & ".join(_bold_min([m1[k]["pf_rmse"] for k in cols_m], 2)) + r" \\")
        lines.append("120 kVp Noiseless Est. / Oracle BHC PF (HU) & " + " & ".join(
            f"{_fmt(b2[k]['pf_rmse'], 2)} / {_fmt(o2[k]['pf_rmse'], 2)}" for k in cols_m
        ) + r" \\")
        lines.append("120 kVp Noisy BHC WB / Dome ($n=8$, HU) & " + " & ".join(
            f"{_fmt(n2[k]['wb_rmse']['mean'], 2)} / {_fmt(n2[k]['dome_rmse']['mean'], 2)}" for k in cols_n
        ) + r" \\")
        lines.append("120 kVp Noisy BHC PF / Dome Bleed CNR & " + " & ".join(
            f"{_fmt(n2[k]['pf_bleed_cnr']['mean'], 2)} / {_fmt(n2[k]['dome_bleed_cnr']['mean'], 2)}" for k in cols_n
        ) + r" \\")

    # --- Table 4 (Stage III) ---
    lines.append("\n% === TABLE 4 ROWS ===")
    st3 = _load(in_dir / "stage3_throughput.json")
    if st3:
        recs = st3["records"]
        t4_spec = [
            ("circ_fdk", r"$360^\circ$ Circular FDK (320-row)", "PyTorch/CUDA"),
            ("helical_wfbp", r"Helical WFBP (320-row, $p=1.00$)", "PyTorch/CUDA"),
            ("exact_1pi", r"Exact 1-PI Katsevich (320-row, $p=1.00$)", "PyTorch/CUDA"),
            ("fs_hybrid", r"FS-Hybrid (WFBP + Exact 1-PI + 2D FFT)", "PyTorch/CUDA"),
            ("cgls_kstar", r"CGLS ($k=15$ iters, 320-row)", r"\texttt{diffct v2.4.2}"),
            ("cgls_50", r"CGLS ($k=50$ iters, med.\ $k^*$, 320-row)", r"\texttt{diffct v2.4.2}"),
            ("cgls_100", r"CGLS (converged $k=100$, 320-row)", r"\texttt{diffct v2.4.2}"),
            ("pwls_huber", r"PWLS-Huber MBIR (25 iters, 320-row)", r"\texttt{diffct v2.4.2}"),
            ("pwls_huber_50", r"PWLS-Huber MBIR (50 iters, 320-row)", r"\texttt{diffct v2.4.2}"),
        ]
        for key, lbl, backend in t4_spec:
            if key not in recs:
                continue
            r = recs[key]
            lines.append(
                f"{lbl} & {backend} & {_fmt(r['median_wall_sec'], 2)} & {_fmt(r['sec_per_slice'], 3)} & "
                f"{_fmt(r['peak_torch_vram_gb'], 2)} & {_fmt(r['peak_nvml_vram_gb'], 2)} " + r"\\"
            )

    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate publication figures and LaTeX tables from unified benchmark.")
    ap.add_argument("--in-dir", type=Path, required=True)
    ap.add_argument("--fig-dir", type=Path, required=True)
    ap.add_argument("--out-tex", type=Path, required=True)
    args = ap.parse_args()

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    make_fig2(args.in_dir, args.fig_dir)
    make_fig3(args.in_dir, args.fig_dir)
    make_fig4_and_fig5(args.in_dir, args.fig_dir)
    make_fig6(args.in_dir, args.fig_dir)
    make_figA1(args.in_dir, args.fig_dir)
    build_latex_tables(args.in_dir, args.out_tex)
    print(f"Generated figures in {args.fig_dir} and LaTeX tables in {args.out_tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
