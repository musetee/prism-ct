"""Vector PDF and 300 DPI PNG generators for Figures 1-3, drawn from summary JSON only."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter  # noqa: E402

from .inference import contrast_name  # noqa: E402
from .observers import METHODS4, parse_lesion_tag  # noqa: E402

FIGURE_STEMS = ("fig1_geometry_bias_signal", "fig2_noise_texture_variance", "fig3_detection_auc_decomposition")

# Okabe-Ito hues in fixed method order; every method also has its own marker.
COLORS = dict(zip(METHODS4, ("#D55E00", "#E69F00", "#009E73", "#0072B2")))
MARKERS = dict(zip(METHODS4, ("o", "s", "^", "D")))
LABELS = dict(zip(METHODS4, ("WFBP", "SSP-matched WFBP", "Exact 1-PI apodized", "FS-Hybrid")))
INK, MUTED, GRID, DIVIDER = "#222222", "#6B6B6B", "#E4E4E4", "#C4C4C4"
SITE_LABELS = {
    "S0_interpetrous_anchor": "Inter-petrous, posterior", "S1_interpetrous_ant": "Inter-petrous, anterior",
    "S2_lat_cereb_left": "Lateral cerebellar, left", "S3_lat_cereb_right": "Lateral cerebellar, right",
    "S4_sup_pf_left": "Superior fossa, left", "S5_sup_pf_right": "Superior fossa, right",
}
# Rows of the paired-difference panel: (observer, method, reference, label).
PAIRED_ROWS = (
    ("score_npw", "fs_hybrid", "helical_wfbp", "FS-Hybrid − WFBP\n(NPW)"),
    ("score_npw", "fs_hybrid", "helical_wfbp_ssp_matched", "FS-Hybrid − SSP-WFBP\n(NPW)"),
    ("score_npw", "exact_1pi_apodized", "helical_wfbp", "Exact 1-PI − WFBP\n(NPW)"),
    ("score_cs", "fs_hybrid", "helical_wfbp", "FS-Hybrid − WFBP\n(Center-surr.)"),
    ("score_npwe", "fs_hybrid", "helical_wfbp", "FS-Hybrid − WFBP\n(NPWE)"),
)
WIDE_SPAN = 20.0  # plotted variances spanning more than this factor switch to a log axis
SYMLOG_LINTHRESH = 10.0
PRIMARY_CONTRAST = contrast_name("fs_hybrid", "helical_wfbp")
MM = 1 / 25.4


def _style() -> dict[str, Any]:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = [f for f in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans") if f in installed][:1]
    return {
        "font.family": "sans-serif", "font.sans-serif": family, "font.size": 6.5,
        "axes.titlesize": 7, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "legend.fontsize": 6, "legend.frameon": False, "axes.linewidth": 0.5, "axes.edgecolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.2, "ytick.major.size": 2.2, "lines.linewidth": 1.1, "pdf.fonttype": 42,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    }


class _Layout:
    """Panels on a fixed millimetre grid, so long row labels never change the panel geometry."""

    TITLE_MM, XLABEL_MM, RIGHT_MM = 7.0, 9.0, 4.0

    def __init__(self, widths_mm: Sequence[float], row_mm: float, header_mm: float = 0.0, legend_mm: float = 4.5) -> None:
        self.legend_mm = legend_mm
        self.widths, self.row_mm = widths_mm, row_mm
        self.width, self.height = sum(widths_mm), 2 * row_mm + header_mm
        self.header_mm = header_mm
        self.fig = plt.figure(figsize=(self.width * MM, self.height * MM))

    def _xy(self, x_mm: float, top_mm: float) -> tuple[float, float]:
        return x_mm / self.width, 1 - top_mm / self.height

    def panel(self, row: int, column: int, title: str, label_mm: float, *, grid: str | None = "x",
              legend: list[Line2D] | None = None) -> Axes:
        """Add one panel whose tick and axis labels occupy ``label_mm`` left of the axes."""
        x0 = sum(self.widths[:column])
        top = self.header_mm + row * self.row_mm
        bottom = top + self.row_mm - self.XLABEL_MM - self.legend_mm
        left, low = self._xy(x0 + label_mm, bottom)
        ax = self.fig.add_axes((left, low, (self.widths[column] - label_mm - self.RIGHT_MM) / self.width,
                                (bottom - top - self.TITLE_MM) / self.height))
        self.fig.text(*self._xy(x0 + 1, top + 4.5), "abcdef"[row * 3 + column], fontsize=8, fontweight="bold")
        self.fig.text(*self._xy(x0 + 5, top + 4.5), title, fontsize=7)
        if grid:
            ax.grid(True, axis=grid)
            (ax.xaxis if grid == "x" else ax.yaxis).set_major_locator(MaxNLocator(5 if grid == "x" else 6, steps=[1, 2, 5, 10]))
        if legend:
            self.fig.legend(handles=legend, loc="center left", ncol=2, columnspacing=1.2, handletextpad=0.4,
                            bbox_to_anchor=self._xy(x0 + 4, bottom + self.XLABEL_MM + 1.2), borderaxespad=0)
        return ax

    def header(self, handles: list[Line2D]) -> None:
        self.fig.legend(handles=handles, loc="center", bbox_to_anchor=self._xy(self.width / 2, self.header_mm / 2),
                        ncol=4)


def _reference(ax: Axes, value: float, axis: str = "x") -> None:
    (ax.axvline if axis == "x" else ax.axhline)(value, color=MUTED, lw=0.7, zorder=1)


def _method_handles(methods: Sequence[str] = METHODS4) -> list[Line2D]:
    return [Line2D([], [], color=COLORS[m], marker=MARKERS[m], ms=3.6, lw=1.1, label=LABELS[m]) for m in methods]


def _fill_handles(filled: str, opened: str) -> list[Line2D]:
    return [Line2D([], [], color=INK, marker="o", ms=3.6, lw=0, label=filled),
            Line2D([], [], color=INK, marker="o", ms=3.6, lw=0, mfc="white", label=opened)]


def _center(value: dict[str, Any]) -> float:
    """Plotted estimate: bias-corrected for cross-fitted exchange statistics, plain otherwise."""
    return value.get("estimate_bias_corrected", value["estimate"])


def _interval(ax: Axes, value: dict[str, Any], y: float, color: str, marker: str = "o", opened: bool = False) -> None:
    if value["ci95_lo"] is not None:
        ax.plot([value["ci95_lo"], value["ci95_hi"]], [y, y], color=color, lw=1.1, solid_capstyle="butt", zorder=2)
    ax.plot(_center(value), y, marker, color=color, ms=3.4, mfc="white" if opened else color, mew=0.9, zorder=3)


def _rows(ax: Axes, labels: Sequence[str]) -> None:
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0)


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf, png = out_dir / f"{stem}.pdf", out_dir / f"{stem}.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "Creator": None, "Producer": None})
    fig.savefig(png, dpi=300, metadata={"Software": None})
    plt.close(fig)
    return [pdf, png]


def _site_label(site: str) -> str:
    return SITE_LABELS.get(site, site.replace("_", " "))


# ---------------------------------------------------------------------------
# Figure 1
# ---------------------------------------------------------------------------

# SSP-matched WFBP nearly repeats WFBP, and FS-Hybrid nearly repeats Exact 1-PI, in noiseless
# data: the first method of each pair is drawn larger underneath so both stay visible.
_UNDER = {"helical_wfbp", "exact_1pi_apodized"}


def _by_site(ax: Axes, rows: list[dict[str, Any]], spectrum: str, metric: str, sites: Sequence[str]) -> None:
    offsets = np.linspace(-0.27, 0.27, len(METHODS4))
    lookup = {(r["spectrum"], r["method"], r["site_id"]): r for r in rows}
    for method, dy in zip(METHODS4, offsets):
        for i, site in enumerate(sites):
            v = lookup[spectrum, method, site][metric]
            ax.plot([v["min"], v["max"]], [i + dy] * 2, color=COLORS[method], lw=0.9, solid_capstyle="butt")
            ax.plot(v["mean"], i + dy, MARKERS[method], color=COLORS[method], ms=2.6)


def _by_phase(ax: Axes, rows: list[dict[str, Any]], metric: str) -> None:
    for method in METHODS4:
        group = [r for r in rows if r["spectrum"] == "bhc120" and r["method"] == method]
        phases = sorted({r["phi_idx"] for r in group})
        under = method in _UNDER
        ax.plot([45 * p for p in phases], [np.mean([r[metric] for r in group if r["phi_idx"] == p]) for p in phases],
                marker=MARKERS[method], color=COLORS[method], ms=5.0 if under else 2.4, lw=2.4 if under else 0.9)
    ax.set_xticks([0, 90, 180, 270])
    ax.set_xlabel("Starting gantry angle (°)")


def figure1(mechanism: dict[str, Any], out_dir: Path) -> list[Path]:
    """Noiseless H0 background error and recovered H1 - H0 signal by site and phase."""
    geometry, sites = mechanism["geometry"], mechanism["sites"]
    labels = [_site_label(s) for s in sites]
    truth = {s: np.mean([r["truth_target_mean_hu"] for r in geometry["signal_rows"] if r["site_id"] == s])
             for s in sites}
    with plt.rc_context(_style()):
        layout = _Layout((73, 51, 56), 59, header_mm=7, legend_mm=1)
        for row, (title, metric, rows, xlabel) in enumerate((
            ("Background error", "target_bias_hu", geometry["h0_by_site"], "Lesion-free error at target (HU)"),
            ("Recovered signal", "target_mean_hu", geometry["signal_by_site"], "Recovered contrast (HU); tick: truth"),
        )):
            pair = []
            for column, (spectrum, name) in enumerate((("mono70", "70 keV"), ("bhc120", "120 kVp with BHC"))):
                ax = layout.panel(row, column, f"{title}, {name}", 27 if column == 0 else 5)
                _by_site(ax, rows, spectrum, metric, sites)
                if row == 0:
                    _reference(ax, 0.0)
                else:
                    for i, site in enumerate(sites):
                        ax.plot([truth[site]] * 2, [i - 0.4, i + 0.4], color=INK, lw=0.9, zorder=1)
                _rows(ax, labels if column == 0 else [""] * len(sites))
                ax.set_xlabel(xlabel)
                pair.append(ax)
            lo, hi = min(a.get_xlim()[0] for a in pair), max(a.get_xlim()[1] for a in pair)
            for ax in pair:
                ax.set_xlim(min(0.0, lo), hi)
        ax = layout.panel(0, 2, "Background error by start angle", 11, grid="y")
        _by_phase(ax, geometry["h0_rows"], "rmse_hu")
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Local RMSE, site mean (HU)")
        ax = layout.panel(1, 2, "Recovered signal by start angle", 11, grid="y")
        _by_phase(ax, geometry["signal_rows"], "target_mean_hu")
        level = float(np.mean(list(truth.values())))
        _reference(ax, level, "y")
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(0.0, lo), 1.15 * max(level, hi))
        ax.annotate("Truth", (1.0, level), xycoords=("axes fraction", "data"), xytext=(0, 4),
                    textcoords="offset points", color=MUTED, fontsize=6, ha="right")
        ax.set_ylabel("Recovered contrast, site mean (HU)")
        layout.header(_method_handles())
        return _save(layout.fig, out_dir, FIGURE_STEMS[0])


# ---------------------------------------------------------------------------
# Figure 2
# ---------------------------------------------------------------------------

def _nps_panel(ax: Axes, spectra: dict[str, Any], top: float) -> None:
    ax.axvspan(0, 0.10, color="#F0F0F0", lw=0, zorder=0)
    for method in METHODS4:
        s = spectra[method]
        f = np.array(s["frequency_cyc_mm"], float)
        v = np.array([np.nan if x is None else x for x in s["nps_hu2_mm2"]], float)
        keep = f <= 0.667
        ax.plot(f[keep], v[keep], color=COLORS[method], marker=MARKERS[method], ms=2.2, markevery=max(1, len(f) // 10))
    ax.set(xlim=(0, 0.667), ylim=(0, top), xlabel="Spatial frequency (cyc/mm)", ylabel="NPS (HU² mm²)")
    ax.annotate("≤0.10", (0.05, 0.99), xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=5.5, color=MUTED)


def _variance_axis(ax: Axes, values: Sequence[float]) -> None:
    """Linear axis from zero, or a log axis (symlog with nonpositive values) when values span >20x."""
    values = np.asarray(values, float)
    positive = values[values > 0]
    if not positive.size or np.abs(values).max() <= WIDE_SPAN * positive.min():
        ax.set_xlim(left=min(0.0, ax.get_xlim()[0]))
        ax.set_xlabel("Variance (HU²)")
        return
    if positive.size == values.size:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(10, numticks=8))
        ax.xaxis.set_minor_locator(LogLocator(10, subs=range(2, 10), numticks=8))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", which="minor", length=1.2, width=0.4)
    else:
        ax.set_xscale("symlog", linthresh=SYMLOG_LINTHRESH)
    scale = ax.xaxis.get_transform()
    lo, hi = scale.transform(np.array([values.min(), values.max()]))
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    if positive.size == values.size and np.floor(hi) - np.ceil(lo) < 1:  # keep two labelled decades
        lo, hi = np.floor(lo), np.ceil(hi)
    ax.set_xlim(*scale.inverted().transform(np.array([lo, hi])))
    ax.set_xlabel("Variance (HU², log scale)")


def figure2(mechanism: dict[str, Any], out_dir: Path) -> list[Path]:
    """Noise texture, template variance, and their change after local pixel-SD matching."""
    noise, stats = mechanism["noise"], mechanism["exchange"]["statistics"]
    spectra = noise["spectra"]
    regions = [("uniform_64", "Uniform brain, 48 mm window"), ("pf_h0", "Posterior fossa, 24 mm window")]
    available = [r for r, _ in regions if r in spectra]
    top = 1.08 * max(v for r in available for m in METHODS4 for v in spectra[r][m]["nps_hu2_mm2"] if v is not None)
    before, after = MUTED, COLORS["fs_hybrid"]
    methods = [LABELS[m] for m in METHODS4]
    matching = [Line2D([], [], color=before, marker="o", mfc="white", ms=3.4, lw=1.1, label="Original"),
                Line2D([], [], color=after, marker="o", ms=3.4, lw=1.1, label="SD-matched")]
    with plt.rc_context(_style()):
        layout = _Layout((58, 58, 64), 64, header_mm=7)
        for column, (region, title) in enumerate(regions):
            ax = layout.panel(0, column, title, 12, grid="y")
            if region in spectra:
                _nps_panel(ax, spectra[region], top)
            else:
                ax.text(0.5, 0.5, "Not cached", ha="center", va="center", color=MUTED, transform=ax.transAxes)

        ax = layout.panel(0, 2, "Pixel noise SD", 24, legend=_fill_handles("Posterior fossa", "Uniform brain"))
        for i, method in enumerate(METHODS4):
            sd = noise["noise_sd"][method]
            ax.plot([sd["pf_h0_sd_min"], sd["pf_h0_sd_max"]], [i - 0.13] * 2, color=COLORS[method], lw=0.9)
            ax.plot(sd["pf_h0_sd_hu"], i - 0.13, MARKERS[method], color=COLORS[method], ms=3.4)
            if sd["uniform_sd_hu"] is not None:
                ax.plot(sd["uniform_sd_hu"], i + 0.13, MARKERS[method], color=COLORS[method], ms=3.4, mfc="white", mew=0.9)
        _rows(ax, methods)
        ax.set_xlabel("SD (HU); line: stratum range")

        ax = layout.panel(1, 0, "Effect of pixel-SD matching", 27, legend=matching)
        lf = mechanism["matched_lf_power"]["H0"]["sigma2_lf_polar_hu2"]
        rows = [
            ("Pixel SD", stats["pixel_sd_ratio_H_over_W|H0"], stats["matched_sd_ratio_H_over_W|H0"]),
            ("Power ≤0.10 cyc/mm", *({"estimate": lf[k], "ci95_lo": None, "ci95_hi": None}
                                     for k in ("ratio_before", "ratio_after"))),
            ("Template variance", stats["template_variance_ratio|H0|before"],
             stats["template_variance_ratio|H0|after_H_to_W"]),
        ]
        for i, (_, raw, matched) in enumerate(rows):
            _interval(ax, raw, i - 0.13, before, opened=True)
            _interval(ax, matched, i + 0.13, after)
        _reference(ax, 1.0)
        _rows(ax, [r[0] for r in rows])
        ax.set_xlabel("FS-Hybrid / WFBP ratio")

        ax = layout.panel(1, 1, "Lesion-free score variance", 24,
                          legend=_fill_handles("Within strata", "Between strata"))
        variance = {r["method"]: r for r in noise["variance_rows"]
                    if r["class_label"] == "H0" and r["observer"] == "score_npw"}
        for i, method in enumerate(METHODS4):
            ax.plot(variance[method]["within"], i - 0.13, MARKERS[method], color=COLORS[method], ms=3.4)
            ax.plot(variance[method]["between_corrected_linked"], i + 0.13, MARKERS[method], color=COLORS[method],
                    ms=3.4, mfc="white", mew=0.9)
        _rows(ax, methods)
        _variance_axis(ax, [variance[m][k] for m in METHODS4 for k in ("within", "between_corrected_linked")])

        ax = layout.panel(1, 2, "AUC change from noise source", 24, legend=matching)
        for i, mean in enumerate("WH"):
            _interval(ax, stats[f"auc_pooled|residual_effect_at_M_{mean}"], i - 0.13, before, opened=True)
            _interval(ax, stats[f"auc_pooled|residual_effect_at_M_{mean}_both_at_W_sd"], i + 0.13, after)
        _reference(ax, 0.0)
        _rows(ax, ["WFBP mean", "FS-Hybrid mean"])
        ax.set_xlabel("AUC, FS-Hybrid − WFBP noise")
        layout.header(_method_handles())
        return _save(layout.fig, out_dir, FIGURE_STEMS[1])


# ---------------------------------------------------------------------------
# Figure 3
# ---------------------------------------------------------------------------

def _is_anchor(condition: dict[str, str]) -> bool:
    return condition["stage"] == "eval_anchor" or "anchor" in condition["lesion_tag"]


def _condition_label(condition: dict[str, str]) -> str:
    stage, protocol = condition["stage"], condition["protocol"]
    diameter, contrast = parse_lesion_tag(condition["lesion_tag"])
    lesion = f"{diameter:g} mm, {contrast:+g} HU"
    if stage == "eval_64row":
        if protocol.startswith("R64"):
            return "64-row (1.85° cone)"
        if protocol.startswith("C5S5"):
            return "320-row small cone (1.85°)"
        return protocol.replace("_", " ")
    if _is_anchor(condition):
        return f"Anchor ({lesion}, S0)" if stage == "eval_p0" else f"Anchor ({lesion})"
    name = {"eval_p0": "Primary", "eval_forbild": "FORBILD head", "eval_factorial": "Factorial"}.get(stage, stage)
    return f"{name} ({lesion})"


def _transfer_order(reports: Sequence[dict[str, Any]], primary: dict[str, Any]) -> list[dict[str, Any]]:
    """Primary, anchors, FORBILD, 64-row, 320-row small cone, then factorial cells by size and contrast."""
    def key(report: dict[str, Any]) -> tuple[Any, ...]:
        c = report["condition"]
        if c == primary["condition"]:
            rank = 0
        elif _is_anchor(c):
            rank = 2
        elif c["stage"] == "eval_64row":
            rank = 4 if c["protocol"].startswith("R64") else 5
        else:
            rank = {"eval_p0": 1, "eval_forbild": 3}.get(c["stage"], 6)
        return rank, *parse_lesion_tag(c["lesion_tag"]), c["protocol"], c["phantom"], c["lesion_tag"]

    return sorted(reports, key=key)


TransferRow = tuple[str, dict[str, Any]]


def _transfer_groups(reports: Sequence[dict[str, Any]], primary: dict[str, Any],
                     posthoc: dict[str, list[dict[str, Any]]]) -> tuple[list[TransferRow], list[TransferRow]]:
    """Pooled NPW ``FS-Hybrid - WFBP`` rows as (geometry and phantom rows, size-by-contrast rows).

    Every row except the six-site primary and FORBILD refers to the same two lesion sites, so
    differences between rows never reflect a change of sites.  The factorial rows come from the
    joint bootstrap, whose cells always contain both sites.
    """
    def lesion(diameter: float, contrast: float) -> str:
        return f"{diameter:g} mm, {contrast:+g} HU"

    def pooled(report: dict[str, Any]) -> TransferRow:
        condition = report["condition"]
        name = {"eval_p0": "Primary", "eval_forbild": "FORBILD head"}[condition["stage"]]
        n = len(report["sites"])
        label = f"{name} ({n} site{'s' if n > 1 else ''}, {lesion(*parse_lesion_tag(condition['lesion_tag']))})"
        return label, report["observers"]["score_npw"]["contrasts"][PRIMARY_CONTRAST]["pooled"]

    cone = [r for r in posthoc.get("posthoc_matched_cone", ())
            if r["observer"] == "score_npw" and r["contrast_name"] == PRIMARY_CONTRAST]

    def matched(prefix: str, label: str) -> list[TransferRow]:
        return [(label, {k: r[f"pooled_{k}"] for k in ("estimate", "ci95_lo", "ci95_hi")})
                for r in cone if r["protocol"].startswith(prefix)]

    geometry = [
        pooled(primary),
        *matched("C5_", f"Primary (S0 & S2, {lesion(*parse_lesion_tag(primary['condition']['lesion_tag']))})"),
        *(pooled(r) for r in reports if r["condition"]["stage"] == "eval_forbild"),
        *matched("R64_", "64-row (1.85° cone, S0 & S2)"),
        *matched("C5S5_", "320-row small cone (1.85°, S0 & S2)"),
    ]
    cells = {(r["diameter_mm"], r["contrast_hu"]): r for r in posthoc.get("posthoc_factorial_joint", ())
             if r["observer"] == "score_npw" and r["scope"] == "pooled_sites" and r["quantity"] == "cell"}
    reference = parse_lesion_tag(primary["condition"]["lesion_tag"])  # already shown as the matched primary row
    factorial = [(f"Factorial (S0 & S2, {lesion(*cell)})", cells[cell]) for cell in sorted(cells) if cell != reference]
    return geometry, factorial


def figure3(reports: Sequence[dict[str, Any]], primary: dict[str, Any], mechanism: dict[str, Any], out_dir: Path,
            posthoc: dict[str, list[dict[str, Any]]] | None = None) -> list[Path]:
    """AUC, paired contrasts, site dependence, the 2x2 exchange, and transfer controls.

    With ``posthoc`` tables, panel f uses site-consistent rows; without them it lists every
    report under its own sites.
    """
    block = primary["observers"]["score_npw"]
    stats = mechanism["exchange"]["statistics"]
    scope = _fill_handles("Pooled", "Within stratum")
    if posthoc is None:
        transfer = [(_condition_label(r["condition"]), r["observers"]["score_npw"]["contrasts"][PRIMARY_CONTRAST]["pooled"])
                    for r in _transfer_order(reports, primary)]
        divider = None
    else:
        geometry, factorial = _transfer_groups(reports, primary, posthoc)
        transfer, divider = geometry + factorial, len(geometry) - 0.5 if factorial else None
    crowded = len(transfer) > 6
    with plt.rc_context(_style()):
        layout = _Layout((55, 57, 68), 70 if crowded else 66)
        ax = layout.panel(0, 0, "Detection performance (NPW)", 24, legend=scope)
        for i, method in enumerate(METHODS4):
            _interval(ax, block["methods"][method]["pooled"], i - 0.13, COLORS[method], MARKERS[method])
            _interval(ax, block["methods"][method]["within_mean"], i + 0.13, COLORS[method], MARKERS[method], True)
        _rows(ax, [LABELS[m] for m in METHODS4])
        ax.set_xlabel("AUC (95% CI)")

        ax = layout.panel(0, 1, "Paired differences & observers", 27, legend=scope)
        for i, (observer, a, b, _) in enumerate(PAIRED_ROWS):
            entry = primary["observers"][observer]["contrasts"][contrast_name(a, b)]
            _interval(ax, entry["pooled"], i - 0.13, INK)
            _interval(ax, entry["within_mean"], i + 0.13, INK, opened=True)
        _reference(ax, 0.0)
        _rows(ax, [r[3] for r in PAIRED_ROWS])
        ax.set_xlabel("AUC difference (95% CI)")

        site_marks = (("score_npw", "NPW", COLORS["fs_hybrid"], "o", False, -0.14),
                      ("score_cs", "Center-surround", INK, "s", True, 0.14))
        ax = layout.panel(0, 2, "By lesion site", 31, legend=[
            Line2D([], [], color=color, marker=marker, ms=3.4, lw=0, mew=0.9, mfc="white" if opened else color, label=label)
            for _, label, color, marker, opened, _ in site_marks])
        sites = primary["sites"]
        for observer, _, color, marker, opened, dy in site_marks:
            entry = primary["observers"][observer]["contrasts"][PRIMARY_CONTRAST]
            for i, value in enumerate([entry["per_site"][s] for s in sites] + [entry["pooled"]]):
                _interval(ax, value, i + dy, color, marker, opened)
                if observer == "score_cs":  # its sign changes between sites but is small on the NPW scale
                    right = max(value["estimate"], value["ci95_hi"] or 0.0, 0.0)
                    ax.annotate(f"{value['estimate']:+.3f}".replace("-", "−"), (right, i + dy), xytext=(3.5, 0),
                                textcoords="offset points", va="center_baseline", fontsize=5, color=INK)
        _reference(ax, 0.0)
        _rows(ax, [_site_label(s) for s in sites] + ["All sites"])
        ax.set_xlabel("AUC, FS-Hybrid − WFBP")

        handles = [Line2D([], [], color=COLORS[m], marker=MARKERS[m], ms=3.4, lw=1.1, label=f"{LABELS[m]} mean")
                   for m in ("helical_wfbp", "fs_hybrid")]
        ax = layout.panel(1, 0, "Exchange of mean and noise (NPW)", 11, grid="y", legend=handles)
        for mean, method, dx in (("W", "helical_wfbp", -0.03), ("H", "fs_hybrid", 0.03)):
            values = [stats[f"auc_pooled|M_{mean}+R_{r}"] for r in "WH"]
            for x, v in zip((dx, 1 + dx), values):
                ax.plot([x, x], [v["ci95_lo"], v["ci95_hi"]], color=COLORS[method], lw=1.1, solid_capstyle="butt")
            ax.plot((dx, 1 + dx), [_center(v) for v in values], color=COLORS[method], marker=MARKERS[method], ms=3.4)
        ax.set_xticks([0, 1], ["WFBP noise", "FS-Hybrid noise"])
        ax.set_xlim(-0.4, 1.4)
        ax.set_ylabel("Pooled AUC (95% CI)")

        ax = layout.panel(1, 1, "Contributions to pooled AUC (NPW)", 27)
        effects = (("Mean, WFBP noise", "mean_effect_at_R_W"), ("Mean, FS-Hybrid noise", "mean_effect_at_R_H"),
                   ("Noise, WFBP mean", "residual_effect_at_M_W"), ("Noise, FS-Hybrid mean", "residual_effect_at_M_H"),
                   ("Interaction", "interaction"), ("Total", "total_difference"))
        for i, (_, key) in enumerate(effects):
            _interval(ax, stats[f"auc_pooled|{key}"], i, INK)
        _reference(ax, 0.0)
        _rows(ax, [e[0] for e in effects])
        ax.set_xlabel("AUC, FS-Hybrid − WFBP")

        title = "Transfer across conditions (NPW)" if posthoc is None else "Transfer & factorial controls (NPW)"
        label_mm = 35 if posthoc is None else 41
        ax = layout.panel(1, 2, title, label_mm)
        for i, (_, entry) in enumerate(transfer):
            _interval(ax, entry, i, COLORS["fs_hybrid"])
        _reference(ax, 0.0)
        _rows(ax, [label for label, _ in transfer])
        if divider is not None:  # spans the row labels as well as the axes
            left = -(label_mm - 2) / (layout.widths[2] - label_mm - layout.RIGHT_MM)
            ax.plot([left, 1], [divider] * 2, transform=ax.get_yaxis_transform(), color=DIVIDER, lw=0.6,
                    clip_on=False, zorder=1, gid="group-divider")
        if crowded:
            ax.tick_params(axis="y", labelsize=5.6)
        ax.set_xlabel("AUC, FS-Hybrid − WFBP")
        return _save(layout.fig, out_dir, FIGURE_STEMS[2])


def select_primary(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The primary-stage challenge condition; an anchor is used only when no other target exists.

    Several challenge conditions are ranked by site count, then ``d6_c10``, then name.
    """
    candidates = [item for item in items if item["condition"]["stage"] == "eval_p0"]
    if not candidates:
        raise ValueError("No eval_p0 condition available for the figures")

    def key(item: dict[str, Any]) -> tuple[Any, ...]:
        tag = item["condition"]["lesion_tag"]
        return "anchor" in tag, -len(item["sites"]), tag != "d6_c10", tag

    return min(candidates, key=key)


def make_figures(reports: Sequence[dict[str, Any]], mechanisms: Sequence[dict[str, Any]], out_dir: Path,
                 posthoc: dict[str, list[dict[str, Any]]] | None = None) -> list[Path]:
    out_dir = Path(out_dir)
    primary = select_primary(reports)
    matching = [m for m in mechanisms if m["condition"] == primary["condition"]]
    if len(matching) != 1:
        raise ValueError(f"Expected one mechanism result for {primary['condition']}, found {len(matching)}")
    return [*figure1(matching[0], out_dir), *figure2(matching[0], out_dir),
            *figure3(reports, primary, matching[0], out_dir, posthoc)]
