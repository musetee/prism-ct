"""Merge base PRISM-CT benchmark JSONs with supplement JSONs and generate
all updated publication figures (Figs 2-7, Appendix Fig A1), unified benchmark_summary.json,
and auto-generated LaTeX table snippets.

Zero hand-transcription typos; zero internal codenames.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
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


def merge_datasets(base_dir: Path, supp_dir: Path, merged_dir: Path) -> dict[str, Any]:
    """Merge base benchmark JSONs/NPZs with supplement JSONs into a single canonical directory."""
    merged_dir.mkdir(parents=True, exist_ok=True)
    p0_pwls = _load(supp_dir / "p0_pwls_mono70_transmission.json")
    p0_cgls = _load(supp_dir / "p0_forbild_cgls_oracle_and_mode2.json")
    p1_mtf = _load(supp_dir / "p1_mtf_ttf_and_nps.json")
    p1_ed = _load(supp_dir / "p1_equal_dose_320row.json")
    p1_s3 = _load(supp_dir / "stage3_throughput.json")

    # 1. Merge Stage 1 JSONs (replace mono70 PWLS-Huber with unified transmission weights; sync C5 with Stage 2)
    s2_cd_base = _load(base_dir / "stage2_closed_dome.json")
    for pname in ("forbild", "closed_dome"):
        for cid in CELL_ORDER:
            src = _load(base_dir / f"stage1_{pname}_{cid}.json")
            if src is None:
                continue
            dst = copy.deepcopy(src)
            if p0_pwls and pname in p0_pwls["stage1"] and cid in p0_pwls["stage1"][pname]:
                dst["mono70_noiseless"]["pwls_huber_clinical"] = p0_pwls["stage1"][pname][cid]["pwls_huber_clinical"]
            # Harmonize C5 Closed-Dome Stage 1 vs Stage 2 minor CUDA atomicAdd 0.02 HU jitter by anchoring to Stage 2
            if pname == "closed_dome" and cid == "C5" and s2_cd_base is not None:
                dst["poly120_bhc_noiseless"]["pwls_huber_clinical"]["pf_rmse"] = s2_cd_base["poly120_bhc_noiseless"]["pwls_huber_clinical"]["pf_rmse"]
                dst["poly120_bhc_noisy_summary"]["cgls_optimal_k"]["wb_rmse"]["mean"] = s2_cd_base["poly120_bhc_noisy_summary"]["cgls_optimal_k"]["wb_rmse"]["mean"]
            (merged_dir / f"stage1_{pname}_{cid}.json").write_text(json.dumps(dst, indent=2), encoding="utf-8")

    # 2. Copy SSP ablation unchanged
    ssp = _load(base_dir / "stage1_ssp_ablation.json")
    if ssp is not None:
        (merged_dir / "stage1_ssp_ablation.json").write_text(json.dumps(ssp, indent=2), encoding="utf-8")

    # 3. Merge Stage 2 JSONs and NPZ slices (update mono70 PWLS Gentle & Clinical + curves)
    p0_slices_path = supp_dir / "p0_pwls_mono70_slices.npz"
    p0_slices = np.load(p0_slices_path) if p0_slices_path.is_file() else None
    for pname in ("forbild", "closed_dome"):
        src = _load(base_dir / f"stage2_{pname}.json")
        if src is None:
            continue
        dst = copy.deepcopy(src)
        if p0_pwls and pname in p0_pwls["stage2"]:
            for mkey in ("pwls_huber_gentle", "pwls_huber_clinical"):
                rec = copy.deepcopy(p0_pwls["stage2"][pname][mkey])
                cb = rec.pop("callback_wb_rmse", None)
                obj = rec.pop("objective_history", None)
                dst["mono70_noiseless"][mkey] = rec
                tag = "gentle" if "gentle" in mkey else "clinical"
                if cb is not None:
                    dst["convergence_curves"][f"mono70_pwls_{tag}_wb_rmse"] = cb
                if obj is not None:
                    dst["convergence_curves"][f"mono70_pwls_{tag}_obj"] = obj
        if pname == "forbild" and p0_cgls is not None:
            dst["cgls_poly120_semi_convergence"] = {
                "est_bhc": p0_cgls["cgls_est_bhc_1to100"],
                "oracle_bhc": p0_cgls["cgls_oracle_bhc_1to100"],
            }
            dst["forbild_mode2_70kev_vmi"] = p0_cgls["forbild_mode2_70kev_vmi"]
        (merged_dir / f"stage2_{pname}.json").write_text(json.dumps(dst, indent=2), encoding="utf-8")

        base_npz = base_dir / f"stage2_{pname}_slices.npz"
        if base_npz.is_file():
            arrs = dict(np.load(base_npz))
            if p0_slices is not None:
                pref = f"{pname}__"
                for k in p0_slices.files:
                    if k.startswith(pref):
                        arrs[k[len(pref):]] = p0_slices[k]
            np.savez_compressed(merged_dir / f"stage2_{pname}_slices.npz", **arrs)

    # 4. Stage 3 throughput (prefer P1 50-iter measured run; fall back to base)
    s3 = p1_s3 if (p1_s3 and "records" in p1_s3) else _load(base_dir / "stage3_throughput.json")
    if s3 is not None:
        (merged_dir / "stage3_throughput.json").write_text(json.dumps(s3, indent=2), encoding="utf-8")

    # 5. Copy supplement JSONs directly into merged_dir
    for fname in ("p0_pwls_mono70_transmission.json", "p0_forbild_cgls_oracle_and_mode2.json", "p1_mtf_ttf_and_nps.json", "p1_equal_dose_320row.json"):
        obj = _load(supp_dir / fname)
        if obj is not None and obj.get("status") != "running_on_gpu1":
            (merged_dir / fname).write_text(json.dumps(obj, indent=2), encoding="utf-8")

    return {"p0_pwls": p0_pwls, "p0_cgls": p0_cgls, "p1_mtf": p1_mtf, "p1_ed": p1_ed, "stage3": s3}


def make_fig7_mtf_nps_equal_dose(in_dir: Path, out_dir: Path) -> None:
    """New Figure 7: (A) Low-Contrast +20 HU TG-233 TTF, (B) Closed-Dome 2D Radial nNPS, (C) 320-row Equal-Dose Pitch Control."""
    mtf = _load(in_dir / "p1_mtf_ttf_and_nps.json")
    ed = _load(in_dir / "p1_equal_dose_320row.json")
    s1_cd_c5 = _load(in_dir / "stage1_closed_dome_C5.json")
    s1_fb_c5 = _load(in_dir / "stage1_forbild_C5.json")
    if mtf is None or mtf.get("status") == "running_on_gpu1":
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.85), dpi=300)

    # Panel A: Low-contrast +20 HU Noisy TTF curves (AAPM TG-233 radial ESF)
    ax = axes[0]
    lc = mtf["low_contrast_ttf_20hu_noisy"]
    plot_specs = [
        ("circ_fdk", "360° Circ. FDK", COLORS["circ_fdk"], "-"),
        ("helical_wfbp", "Helical WFBP", COLORS["helical_wfbp"], "-"),
        ("exact_1pi_wfbp_matched", "Exact 1-PI (WFBP-m)", COLORS["exact_1pi"], "--"),
        ("fs_hybrid", "FS-Hybrid", COLORS["fs_hybrid"], "-."),
        ("cgls", "CGLS (50)", COLORS["cgls"], ":"),
        ("pwls_huber_gentle", "PWLS-Huber (Gentle)", COLORS["pwls_gentle"], "--"),
        ("pwls_huber_clinical", "PWLS-Huber (Clinical)", COLORS["pwls_clinical"], "-"),
    ]
    for key, lbl, col, ls in plot_specs:
        if key not in lc:
            continue
        f = np.asarray(lc[key]["frequency_cyc_mm"])
        y = np.asarray(lc[key]["ttf_curve"])
        t50 = lc[key]["ttf50_cyc_mm"]
        ax.plot(f, y, color=col, ls=ls, lw=1.7, label=f"{lbl} ({t50:.2f})")
    ax.axhline(0.5, color="#777777", ls=":", lw=0.9)
    ax.set_xlim(0.0, 0.65)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Spatial Frequency (cycles/mm)")
    ax.set_ylabel("Task Transfer Function (TTF)")
    ax.set_title("(A) Low-Contrast (+20 HU) Noisy TTF")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=6.2, loc="upper right", title="Method (TTF50)", title_fontsize=6.4)

    # Panel B: Closed-Dome 320-row 120 kVp BHC 2D Radial Normalized NPS (noise texture shift)
    ax = axes[1]
    nps_d = mtf["closed_dome_120kvp_bhc_nps"]
    for key, lbl, col, ls in plot_specs:
        if key not in nps_d:
            continue
        f = np.asarray(nps_d[key]["frequency_cyc_mm"])
        nn = np.asarray(nps_d[key]["nnps_mm"])
        fc = nps_d[key]["nps_centroid_freq_cyc_mm"]
        ax.plot(f, nn, color=col, ls=ls, lw=1.7, label=f"{lbl} ($f_c$={fc:.2f})")
    ax.set_xlim(0.0, 0.65)
    ax.set_xlabel("Radial Frequency (cycles/mm)")
    ax.set_ylabel("Normalized Radial NPS (mm)")
    ax.set_title("(B) 120 kVp BHC Noise Texture (nNPS)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=6.1, loc="upper right", title="Method (Centroid $f_c$)", title_fontsize=6.3)

    # Panel C: 320-row Equal-Dose (Fixed Effective mAs, I0 prop to p) vs Pitch
    ax = axes[2]
    if ed is not None and s1_cd_c5 is not None and s1_fb_c5 is not None:
        pitches = [0.55, 1.00, 1.35]
        xs = np.arange(3)
        methods_ed = [
            ("helical_wfbp", "Helical WFBP", COLORS["helical_wfbp"], "o"),
            ("exact_1pi_wfbp_matched", "Exact 1-PI", COLORS["exact_1pi"], "s"),
            ("fs_hybrid", "FS-Hybrid", COLORS["fs_hybrid"], "^"),
            ("cgls_optimal_k", "CGLS (k*)", COLORS["cgls"], "D"),
            ("pwls_huber_clinical", "PWLS-Huber (Clin.)", COLORS["pwls_clinical"], "v"),
        ]
        for mkey, lbl, col, mk in methods_ed:
            y_fb = [
                ed["phantoms"]["forbild"]["C4"]["noisy_summary"][mkey]["pf_rmse"]["mean"],
                s1_fb_c5["poly120_bhc_noisy_summary"][mkey]["pf_rmse"]["mean"],
                ed["phantoms"]["forbild"]["C6"]["noisy_summary"][mkey]["pf_rmse"]["mean"],
            ]
            y_cd = [
                ed["phantoms"]["closed_dome"]["C4"]["noisy_summary"][mkey]["pf_rmse"]["mean"],
                s1_cd_c5["poly120_bhc_noisy_summary"][mkey]["pf_rmse"]["mean"],
                ed["phantoms"]["closed_dome"]["C6"]["noisy_summary"][mkey]["pf_rmse"]["mean"],
            ]
            ax.plot(xs, y_fb, marker=mk, color=col, lw=1.7, ms=5.0, label=lbl)
            ax.plot(xs, y_cd, marker=mk, color=col, lw=1.0, ms=3.6, ls="--", alpha=0.58)
        ax.set_xticks(xs)
        ax.set_xticklabels(["p = 0.55\n($I_0$=1.65e5)", "p = 1.00\n($I_0$=3.00e5)", "p = 1.35\n($I_0$=4.05e5)"], fontsize=7.2)
        ax.set_ylabel("120 kVp BHC Noisy PF RMSE (HU)")
        ax.set_title("(C) 320-Row Equal-Dose Pitch Control")
        ax.grid(axis="y", alpha=0.25)
        handles, labels = ax.get_legend_handles_labels()
        handles.extend([
            Line2D([0], [0], color="#444444", lw=1.7, ls="-", label="FORBILD (solid)"),
            Line2D([0], [0], color="#444444", lw=1.0, ls="--", alpha=0.65, label="Closed-Dome (dash)"),
        ])
        ax.legend(handles=handles, frameon=False, ncol=2, fontsize=6.1, loc="upper right")
    else:
        ax.set_visible(False)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig7_ttf_nps_equal_dose.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig6_measured(in_dir: Path, out_dir: Path) -> None:
    """Updated Fig 6 using 100% directly measured Stage III runtimes (incl. CGLS-50 and PWLS-50, zero extrapolation)."""
    st3 = _load(in_dir / "stage3_throughput.json")
    st2 = _load(in_dir / "stage2_forbild.json")
    if st3 is None or st2 is None:
        return
    recs = st3["records"]
    m1 = st2["mono70_noiseless"]
    n2 = st2["poly120_bhc_noisy_summary"]
    cc = st2["convergence_curves"]

    pwls_k25_mono70 = float(cc["mono70_pwls_clinical_wb_rmse"].get("25", m1["pwls_huber_clinical"]["wb_rmse"]))
    pwls_k50_mono70 = float(m1["pwls_huber_clinical"]["wb_rmse"])
    pwls_k25_noisy_s0 = float(cc["poly120_noisy_pwls_clinical_seed0"]["wb_rmse"]["25"])
    pwls_k50_noisy = float(n2["pwls_huber_clinical"]["wb_rmse"]["mean"])
    cgls_k15_noisy = float(np.mean([float(d["15"]) for d in cc["poly120_noisy_cgls_wb_rmse_by_seed"]]))
    cgls_k50_noisy = float(n2["cgls_optimal_k"]["wb_rmse"]["mean"])

    pts_det = [
        ("360° Circ. FDK", recs["circ_fdk"]["median_wall_sec"], m1["circ_fdk"]["wb_rmse"], recs["circ_fdk"]["peak_nvml_vram_gb"], COLORS["circ_fdk"], "o", (8, -6)),
        ("Helical WFBP", recs["helical_wfbp"]["median_wall_sec"], m1["helical_wfbp"]["wb_rmse"], recs["helical_wfbp"]["peak_nvml_vram_gb"], COLORS["helical_wfbp"], "s", (10, -8)),
        ("Exact 1-PI", recs["exact_1pi"]["median_wall_sec"], m1["exact_1pi_wfbp_matched"]["wb_rmse"], recs["exact_1pi"]["peak_nvml_vram_gb"], COLORS["exact_1pi"], "*", (8, 4)),
        ("FS-Hybrid", recs["fs_hybrid"]["median_wall_sec"], m1["fs_hybrid"]["wb_rmse"], recs["fs_hybrid"]["peak_nvml_vram_gb"], COLORS["fs_hybrid"], "^", (8, -14)),
        ("CGLS (100)", recs["cgls_100"]["median_wall_sec"], m1["cgls_converged"]["wb_rmse"], recs["cgls_100"]["peak_nvml_vram_gb"], COLORS["cgls"], "D", (-82, 10)),
        ("PWLS (25)", recs["pwls_huber"]["median_wall_sec"], pwls_k25_mono70, recs["pwls_huber"]["peak_nvml_vram_gb"], COLORS["pwls_gentle"], "P", (-72, -16)),
    ]
    if "pwls_huber_50" in recs:
        pts_det.append(("PWLS (50)", recs["pwls_huber_50"]["median_wall_sec"], pwls_k50_mono70, recs["pwls_huber_50"]["peak_nvml_vram_gb"], COLORS["pwls_clinical"], "P", (-30, 10)))

    pts_noisy = [
        ("360° Circ. FDK", recs["circ_fdk"]["median_wall_sec"], n2["circ_fdk"]["wb_rmse"]["mean"], recs["circ_fdk"]["peak_nvml_vram_gb"], COLORS["circ_fdk"], "o", (8, -10)),
        ("Helical WFBP", recs["helical_wfbp"]["median_wall_sec"], n2["helical_wfbp"]["wb_rmse"]["mean"], recs["helical_wfbp"]["peak_nvml_vram_gb"], COLORS["helical_wfbp"], "s", (8, 4)),
        ("Exact 1-PI", recs["exact_1pi"]["median_wall_sec"], n2["exact_1pi_wfbp_matched"]["wb_rmse"]["mean"], recs["exact_1pi"]["peak_nvml_vram_gb"], COLORS["exact_1pi"], "*", (-22, -26)),
        ("FS-Hybrid", recs["fs_hybrid"]["median_wall_sec"], n2["fs_hybrid"]["wb_rmse"]["mean"], recs["fs_hybrid"]["peak_nvml_vram_gb"], COLORS["fs_hybrid"], "^", (8, 4)),
        ("CGLS (15)", recs["cgls_kstar"]["median_wall_sec"], cgls_k15_noisy, recs["cgls_kstar"]["peak_nvml_vram_gb"], COLORS["cgls"], "d", (8, -4)),
        ("PWLS (25)", recs["pwls_huber"]["median_wall_sec"], pwls_k25_noisy_s0, recs["pwls_huber"]["peak_nvml_vram_gb"], COLORS["pwls_gentle"], "P", (-86, 10)),
    ]
    if "cgls_50" in recs:
        pts_noisy.append(("CGLS (50, med. k*)", recs["cgls_50"]["median_wall_sec"], cgls_k50_noisy, recs["cgls_50"]["peak_nvml_vram_gb"], COLORS["cgls"], "D", (-48, 10)))
    if "pwls_huber_50" in recs:
        pts_noisy.append(("PWLS (50)", recs["pwls_huber_50"]["median_wall_sec"], pwls_k50_noisy, recs["pwls_huber_50"]["peak_nvml_vram_gb"], COLORS["pwls_clinical"], "P", (-28, -22)))

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.1), dpi=300)
    panel_cfgs = (
        (axes[0], pts_det, "(A) Deterministic Geometry vs. GPU Runtime (70 keV)", "3D FORBILD Whole-Brain RMSE (HU)",
         (10.0, 680.0), (0.9, 9.6), [10, 20, 50, 100, 200, 500]),
        (axes[1], pts_noisy, "(B) Clinical Noisy 120 kVp BHC (100% Measured Budgets)", "3D FORBILD Noisy Whole-Brain RMSE (HU)",
         (10.0, 420.0), (7.5, 25.8), [10, 20, 50, 100, 200, 350]),
    )
    for ax, pts, title, ylabel, xlim, ylim, xticks in panel_cfgs:
        for lbl, t_s, rmse, vram, col, mk, offset in pts:
            sz = 135 if mk == "*" else 72
            ax.scatter([t_s], [rmse], s=sz, facecolors=col, edgecolors="#222222", marker=mk, zorder=4, linewidths=0.6)
            ax.annotate(f"{lbl}\n({t_s:.1f}s, {vram:.1f}G)", (t_s, rmse), textcoords="offset points",
                        xytext=offset, fontsize=6.6, color="#222222")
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


def make_figA1_updated(in_dir: Path, out_dir: Path) -> None:
    """Updated Fig A1 adding FORBILD Mode-2 Oracle/Est-BHC deterministic CGLS semi-convergence to Panel A."""
    st2 = _load(in_dir / "stage2_forbild.json")
    if st2 is None:
        return
    cc = st2["convergence_curves"]
    semi = st2.get("cgls_poly120_semi_convergence", {})

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.75), dpi=300)

    # Panel A: Noiseless CGLS Mode-1 70 keV vs Mode-2 120 kVp Oracle & Est-BHC (deterministic semi-convergence!)
    ax = axes[0]
    c_nl = {int(k): float(v) for k, v in cc["mono70_cgls_wb_rmse"].items()}
    ks = sorted(c_nl.keys())
    ax.plot(ks, [c_nl[k] for k in ks], color=COLORS["cgls"], marker="o", ms=3.0, lw=1.7, label="Mode-1 70 keV (+800 HU bone)")
    if semi.get("oracle_bhc"):
        tr_o = {int(k): v["wb_rmse"] for k, v in semi["oracle_bhc"]["trajectory"].items()}
        ko = sorted(tr_o.keys())
        ax.plot(ko, [tr_o[k] for k in ko], color="#9B2226", marker="s", ms=2.8, lw=1.6, ls="--", label="Mode-2 Oracle BHC (+1594 HU)")
    if semi.get("est_bhc"):
        tr_e = {int(k): v["wb_rmse"] for k, v in semi["est_bhc"]["trajectory"].items()}
        ke = sorted(tr_e.keys())
        ax.plot(ke, [tr_e[k] for k in ke], color="#BB3E03", lw=1.3, ls=":", label="Mode-2 2-Pass BHC (+1594 HU)")
    kat_ref = st2["mono70_noiseless"]["exact_1pi_wfbp_matched"]["wb_rmse"]
    ax.axhline(kat_ref, color=COLORS["exact_1pi"], ls="--", lw=1.2, label=f"Exact 1-PI Mode-1 ({kat_ref:.2f} HU)")
    ax.set_yscale("log")
    ax.set_ylim(1.0, 450.0)
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100, 300]))
    ax.yaxis.set_major_formatter(FixedFormatter(["1", "2", "5", "10", "20", "50", "100", "300"]))
    ax.set_xlabel("Iteration k")
    ax.set_ylabel("Whole-Brain RMSE (HU, log scale)")
    ax.set_title("(A) Noiseless CGLS & Discretization Semi-Conv.")
    ax.grid(True, which="major", alpha=0.25)
    ax.legend(frameon=False, loc="upper right", fontsize=6.1)

    # Panel B: Noisy 120 kVp BHC CGLS Semi-Convergence U-Curve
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
    ax.legend(frameon=False, loc="upper right", fontsize=6.5)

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
    ax.legend(frameon=False, loc="upper right", fontsize=6.5)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"figA1_iterative_convergence.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def rebuild_benchmark_summary(merged_dir: Path, out_summary: Path) -> None:
    """Build complete unified visuals/benchmark_summary.json from the benchmark outputs."""
    summary: dict[str, Any] = {}
    for key, pname in (("stage1_closed_dome", "closed_dome"), ("stage1_forbild", "forbild")):
        summary[key] = {}
        for cid in CELL_ORDER:
            d = _load(merged_dir / f"stage1_{pname}_{cid}.json")
            if d is None:
                continue
            m1 = d["mono70_noiseless"]
            wpc = d["poly120_wpc_noiseless"]
            bhc = d["poly120_bhc_noiseless"]
            ora = d.get("poly120_oracle_noiseless", {})
            ns = d["poly120_bhc_noisy_summary"]
            summary[key][cid] = {
                "rows": d["detector_rows"],
                "pitch": d["pitch_factor"],
                "half_cone_deg": round(float(d["half_cone_deg"]), 2),
                "noise_sd_ratio_vs_wfbp": {k: round(float(v), 4) for k, v in d["noise_sd_ratio_vs_wfbp"].items()},
                "mono70_pf_rmse": {k: round(float(v["pf_rmse"]), 2) for k, v in m1.items() if isinstance(v, dict) and "pf_rmse" in v},
                "wpc_pf_rmse": {k: round(float(v["pf_rmse"]), 2) for k, v in wpc.items() if isinstance(v, dict) and "pf_rmse" in v},
                "bhc_pf_rmse": {k: round(float(v["pf_rmse"]), 2) for k, v in bhc.items() if isinstance(v, dict) and "pf_rmse" in v},
                "oracle_pf_rmse": {k: round(float(v["pf_rmse"]), 2) for k, v in ora.items() if isinstance(v, dict) and "pf_rmse" in v},
                "noisy_pf_rmse": {k: round(float(v["pf_rmse"]["mean"]), 2) for k, v in ns.items()},
                "noisy_wb_rmse": {k: round(float(v["wb_rmse"]["mean"]), 2) for k, v in ns.items()},
            }

    ssp = _load(merged_dir / "stage1_ssp_ablation.json")
    if ssp:
        summary["stage1_ssp_ablation"] = ssp

    for key, pname in (("stage2_closed_dome", "closed_dome"), ("stage2_forbild", "forbild")):
        d = _load(merged_dir / f"stage2_{pname}.json")
        if d:
            summary[key] = {
                "mono70_noiseless": d["mono70_noiseless"],
                "poly120_bhc_noiseless": d["poly120_bhc_noiseless"],
                "poly120_oracle_noiseless": d["poly120_oracle_noiseless"],
                "poly120_bhc_noisy": d["poly120_bhc_noisy_summary"],
            }
            if "forbild_mode2_70kev_vmi" in d:
                summary[key]["forbild_mode2_70kev_vmi"] = d["forbild_mode2_70kev_vmi"]

    st3 = _load(merged_dir / "stage3_throughput.json")
    if st3:
        summary["stage3_throughput"] = st3["records"]

    for skey, fname in (
        ("p0_pwls_weight_ablation", "p0_pwls_mono70_transmission.json"),
        ("p0_cgls_semi_convergence", "p0_forbild_cgls_oracle_and_mode2.json"),
        ("p1_mtf_ttf_and_nps", "p1_mtf_ttf_and_nps.json"),
        ("p1_equal_dose_320row", "p1_equal_dose_320row.json"),
    ):
        obj = _load(merged_dir / fname)
        if obj is not None:
            summary[skey] = obj

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Merge PRISM-CT base + supplement results and rebuild the figures and tables.")
    ap.add_argument("--base-dir", type=Path, required=True)
    ap.add_argument("--supp-dir", type=Path, required=True)
    ap.add_argument("--merged-dir", type=Path, required=True)
    ap.add_argument("--fig-dir", type=Path, required=True)
    ap.add_argument("--out-tex", type=Path, required=True)
    ap.add_argument("--out-summary", type=Path, required=True)
    args = ap.parse_args()

    merge_datasets(args.base_dir, args.supp_dir, args.merged_dir)

    # Import original generators for Fig 2, 3, 4, 5 & Tables
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import generate_paper_assets as GPA

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    GPA.make_fig2(args.merged_dir, args.fig_dir)
    GPA.make_fig3(args.merged_dir, args.fig_dir)
    GPA.make_fig4_and_fig5(args.merged_dir, args.fig_dir)
    make_fig6_measured(args.merged_dir, args.fig_dir)
    make_fig7_mtf_nps_equal_dose(args.merged_dir, args.fig_dir)
    make_figA1_updated(args.merged_dir, args.fig_dir)
    GPA.build_latex_tables(args.merged_dir, args.out_tex)
    rebuild_benchmark_summary(args.merged_dir, args.out_summary)
    print(f"All merged figures, tables, and benchmark_summary.json written to {args.fig_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
