"""CPU tests of the FP32 verification module: ROIs, metrics, bookkeeping, figures and command line.

    pytest -q studies/lesion_detectability/tests/test_fp32_verification_and_qual.py

``test_gpu_parts_on_reduced_grid`` runs the GPU code paths on a 3 mm grid; the diffct bone
projection is replaced by the identity there, because diffct is only installed on the cluster.
"""

from __future__ import annotations

import csv
import dataclasses
import functools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))

from forward_recon import fp32_verification_and_qual as V  # noqa: E402
from forward_recon import pipeline as P  # noqa: E402
from forward_recon import sites as S  # noqa: E402
from forward_recon.study_plan import METHODS4  # noqa: E402

import research.head_cone_beam as H  # noqa: E402


@pytest.fixture(scope="module")
def physics() -> H.PhysicsModel:
    return H.build_physics_model()


@pytest.fixture(scope="module")
def rois(physics) -> V.HemorrhageRois:
    return V.hemorrhage_rois(physics)


def block_axes(rois: V.HemorrhageRois) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    first, shape = (rois.z0, rois.y0, rois.x0), rois.masks["core"].shape
    z, y, x = (a[i:i + n] for a, i, n in zip(S.volume_axes("closed_dome"), first, shape))
    return np.meshgrid(z, y, x, indexing="ij")


# ---------------------------------------------------------------------------
# Shell against ring
# ---------------------------------------------------------------------------


def test_roi_geometry_matches_v12_and_avoids_bone(rois):
    core, shell, ring = (rois.masks[k] for k in ("core", "background_shell", "background_ring"))
    assert (int(core.sum()), int(shell.sum())) == (836, 32026)
    assert not (core & shell).any() and not (core & ring).any()
    zz, yy, xx = block_axes(rois)
    r = np.sqrt(xx ** 2 + (yy + 34) ** 2 + (zz + 10) ** 2)
    assert r[core].max() <= 4.5 and 9.5 <= r[shell].min() and r[shell].max() <= 16.0
    assert np.unique(zz[ring]).tolist() == [-10.125]
    r_plane = np.hypot(xx, yy + 34)[ring]
    assert 9.0 <= r_plane.min() and r_plane.max() <= 12.0
    assert abs(ring.sum() * 0.75 ** 2 - np.pi * (12 ** 2 - 9 ** 2)) < 5.0  # complete annulus, nothing cut away
    # voxel centres against the analytic bone, air and lesion ellipsoids
    for c in S.closed_dome_h0() + [S.closed_dome_hemorrhage()]:
        if c.name in ("skull_outer", "brain_cavity"):
            continue
        p = np.stack([xx, yy, zz], axis=-1)[shell | ring] - np.asarray(c.center_mm)
        q = p @ np.asarray(c.rot_world_to_local).T / np.asarray(c.radii_mm)
        assert (q ** 2).sum(axis=1).min() > 1.0, c.name


def test_reference_metrics_share_the_core_and_see_their_own_background(rois):
    core, shell, ring = (rois.masks[k] for k in ("core", "background_shell", "background_ring"))
    image = np.random.default_rng(1).normal(35.0, 5.0, core.shape)
    image[core] += 20.0
    base = V.reference_metrics(image, rois.masks)
    for ref, mask in (("shell_3d", shell), ("ring_2d", ring)):
        want = image[core].mean() - image[mask].mean()
        assert base[ref]["contrast_hu"] == pytest.approx(want)
        assert base[ref]["cnr"] == pytest.approx(want / image[mask].std(ddof=1))
    shifted = V.reference_metrics(image + 40.0, rois.masks)
    assert shifted["ring_2d"]["contrast_hu"] == pytest.approx(base["ring_2d"]["contrast_hu"])
    streak = image.copy()
    streak[shell & ~ring] += 30.0  # an artifact the ring does not cover
    moved = V.reference_metrics(streak, rois.masks)
    assert moved["ring_2d"] == base["ring_2d"]
    assert moved["shell_3d"]["contrast_hu"] < -5.0 and moved["shell_3d"]["cnr"] > 0.0


def test_crop_follows_the_slab_offset(rois):
    full = np.arange(224 * 4, dtype=np.float32).reshape(224, 4)[:, :, None, None] * np.ones((1, 1, 1, 1), np.float32)
    full = np.broadcast_to(full[:, :1], (224, 1, 320, 320))[:, 0]
    a, b = P.slab_bounds(rois.z0, rois.z0 + rois.masks["core"].shape[0], 224)
    assert np.array_equal(rois.crop(full), rois.crop(full[a:b], a))
    with pytest.raises(IndexError):
        rois.crop(full[:rois.z0 + 5])


def hemorrhage_rows(phi: int, draws=(0, 1, 2, 3)) -> list[dict]:
    return [{"phi_idx": phi, "draw_idx": d, "method": m,
             "shell_3d": {"contrast_hu": 10.0 * phi + d, "cnr": 1.0, "reference_sd_hu": 10.0},
             "ring_2d": {"contrast_hu": 10.0 * phi + d + 2.0, "cnr": 1.5, "reference_sd_hu": 9.0}} for d in draws for m in METHODS4]


def test_hemorrhage_summary_averages_draws_before_angles():
    out = V.summarize_hemorrhage([r for phi in range(8) for r in hemorrhage_rows(phi)])
    shell = out["fs_hybrid"]["shell_3d"]["contrast_hu"]
    assert shell["per_phase"] == [10.0 * p + 1.5 for p in range(8)]
    assert shell["sd"] == pytest.approx(np.std(shell["per_phase"], ddof=1))
    assert (shell["mean"], shell["min"], shell["max"]) == (36.5, 1.5, 71.5)
    gap = out["helical_wfbp"]["ring_minus_shell"]
    assert gap["contrast_hu"]["mean"] == pytest.approx(2.0) and gap["contrast_hu"]["sd"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Cache comparison, resumable parts
# ---------------------------------------------------------------------------


def test_cache_comparison_reports_draws_methods_and_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "provenance", lambda: {"gpu_name": "NVIDIA A100-PCIE-40GB"})
    path = tmp_path / "eval_p0" / "cond" / "noisy.npz"
    cached = np.zeros((8, 4, 5, 3, 3), np.float32)
    P.save_npz_atomic(path, {"patch": cached}, {"gpu_name": "NVIDIA A100 80GB PCIe"})
    got = cached[:4].copy()
    got[3, 2, 0, 0, 0] = 0.5
    out = V.compare_with_cache(path, {"patch": got})
    assert out["max_abs_diff_hu"]["patch"] == [0.0, 0.0, 0.5, 0.0] and not out["cross_gpu_family"]
    P.save_npz_atomic(path, {"patch": cached}, {"gpu_name": "NVIDIA H100"})
    assert V.compare_with_cache(path, {"patch": got})["cross_gpu_family"]
    assert not V.compare_with_cache(tmp_path / "none.npz", {})["available"]


def fake_part(study, name: str):
    prov = {**P.provenance(), "manifest_sha256": "x"}
    if name == "ssp":
        return {"ssp_fwhm_mm": {"z_0mm": dict.fromkeys(METHODS4, 1.0)}, **prov}, {}
    phantom, phi = name.rsplit("_phi", 1)
    values = {f"{roi}_rmse_hu": float(phi) for roi in V.RMSE_ROIS[phantom]}
    part = {"rmse": {sp: {m: values for m in METHODS4} for sp in V.SPECTRA}, "cache_checks": {}, **prov}
    if phantom == "closed_dome":
        rows = hemorrhage_rows(int(phi))
        part |= {"hemorrhage_runs": rows, "noiseless_hemorrhage": {r["method"]: r for r in rows[:4]}, "slab_vs_full": {"passed": True}}
    return part, {f"{name}__probe": np.zeros((2, 2), np.float32)}


def test_parts_resume_and_assemble(tmp_path, monkeypatch):
    calls = []

    def part(study, name):
        calls.append(name)
        return fake_part(study, name)

    monkeypatch.setattr(V, "PARTS", {n: functools.partial(part, name=n) for n in V.PARTS})
    monkeypatch.setattr(V, "truth_slices", lambda phantom, physics: {f"{phantom}__x_mm": np.arange(3.0)})
    base = ["fp32-qual-and-legacy", "--out-dir", str(tmp_path), "--cache-root", str(tmp_path / "cache"), "--device", "cpu"]
    run = lambda *extra: V.run_fp32_recheck(V.build_parser().parse_args([*base, *extra]))  # noqa: E731
    assert run("--parts", "closed_dome_phi[0-3]", "ssp") is None
    assert calls == [f"closed_dome_phi{p}" for p in range(4)] + ["ssp"]
    assert not (tmp_path / "fp32_legacy_recheck.json").exists()
    report = run()
    assert len(calls) == len(set(calls)) == len(V.PARTS) == 17
    on_disk = json.loads((tmp_path / "fp32_legacy_recheck.json").read_text())
    assert on_disk == json.loads(json.dumps(report))
    cell = on_disk["noiseless_rmse"]["forbild"]["bhc120"]["fs_hybrid"]["whole_brain_rmse_hu"]
    assert (cell["phi0_0deg"], cell["mean"], cell["max"]) == (0.0, 3.5, 7.0)
    assert len(on_disk["hemorrhage_shell_vs_ring"]["noisy_runs"]) == 8 * 4 * 4
    assert on_disk["provenance"]["ssp"]["cudnn_allow_tf32"] is False
    with np.load(tmp_path / "qualitative_slices_fp32.npz") as data:
        assert "forbild_phi7__probe" in data.files and tuple(data["methods"]) == METHODS4
    monkeypatch.setattr(V, "code_fingerprint", lambda manifest: "new code")
    assert run("--parts", "ssp") is None and calls[-1] == "ssp" and len(calls) == 18  # stale parts are not mixed in


# ---------------------------------------------------------------------------
# GPU code paths on a small grid
# ---------------------------------------------------------------------------


@pytest.fixture
def small_grid(monkeypatch):
    """The whole head at 3 mm on a coarse detector, with the bone projection left out."""
    original, k = S.protocol_spec, 8

    def coarse(phantom, protocol):
        c5 = original(phantom, "C5")
        return dataclasses.replace(c5, detector_rows=c5.detector_rows // k, detector_cols=c5.detector_cols // k,
                                   views_per_turn=c5.views_per_turn // k, du_iso_mm=c5.du_iso_mm * k, dv_iso_mm=c5.dv_iso_mm * k)

    for name, value in (("VOXEL_MM", 3.0), ("PATCH_N", 8), ("NPS_N", 16), ("NPS_Z_MM", (10.5, 13.5, 16.5, 19.5, 22.5, 25.5)),
                        ("protocol_spec", coarse)):
        monkeypatch.setattr(S, name, value)
    monkeypatch.setitem(S.PHANTOMS, "closed_dome", {"vol_shape": (56, 80, 80), "pass1_xy": (40, 40), "bg_hu": 35.0})
    monkeypatch.setitem(S.PHANTOMS, "forbild", {"vol_shape": (32, 88, 88), "pass1_xy": (44, 44), "bg_hu": 50.0})
    monkeypatch.setattr(P, "build_scan", functools.partial(P.build_scan, voxel_mm=3.0, pass1_voxel_mm=6.0))
    monkeypatch.setattr(P, "bone_corrected_sinogram", lambda g, *_: g)
    monkeypatch.setattr(V, "check_voxels", lambda *_: None)
    masks = {roi: np.ones((32, 88, 88), bool) for roi in V.RMSE_ROIS["forbild"]}
    monkeypatch.setattr(V.Study, "forbild_rmse", (np.full((32, 88, 88), 50.0, np.float32), masks))


def test_gpu_parts_on_reduced_grid(small_grid, tmp_path, monkeypatch):
    common = ["--out-dir", str(tmp_path), "--cache-root", str(tmp_path / "cache"), "--v12-root", str(tmp_path / "v12"), "--device", "cpu"]
    with pytest.raises(SystemExit, match="H100"):
        V.main(["h100-parity", *common])
    slabs = {ph: P.slab_bounds(*S.required_slices(ph, [s.site_id for s in S.SITES.values() if s.phantom == ph]), S.PHANTOMS[ph]["vol_shape"][0])
             for ph in V.STAGE_OF}
    monkeypatch.setattr(V, "PARITY_SLABS", slabs)
    V.main(["h100-parity", *common, "--allow-other-gpu"])
    parity = json.loads((tmp_path / "h100_phi6_parity.json").read_text())
    assert parity["passed"] and parity["phi0_deg"] == 270.0 and parity["cudnn_allow_tf32"] is False
    closed = parity["phantoms"]["closed_dome"]["slab_vs_full"]
    assert set(closed["roi_max_abs_diff_hu"]) == {s.site_id for s in S.CLOSED_DOME_SITES} | {"uniform_brain"}

    study = V.Study(V.build_parser().parse_args(["fp32-qual-and-legacy", *common]))
    part, arrays = V.closed_dome_part(study, 0)
    json.dumps(part)
    assert part["slab_vs_full"]["passed"] and [r["draw_idx"] for r in part["hemorrhage_runs"][::4]] == [0, 1, 2, 3]
    assert len({r["seed"] for r in part["hemorrhage_runs"]}) == 4
    frozen = {r["noise_family_id"]: r["seed"] for r in json.loads((STUDY / "seed_registry.json").read_text())["records"]}
    family = f"eval_p0:closed_dome:{S.PROTOCOL_NAMES['C5']}:phi0:H1:S0_interpetrous_anchor:d14_c20_anchor:d0000"
    assert part["hemorrhage_runs"][0]["seed"] == frozen[family]
    errors = part["rmse"]["mono70"]
    assert all(0.0 < errors[m]["posterior_fossa_rmse_hu"] < 500.0 for m in METHODS4)
    key = "closed_dome__phi000"
    assert arrays[f"{key}__noiseless_h0"].shape == arrays[f"{key}__noisy_h0__d0000"].shape == (4, 2, 80, 80)
    assert arrays[f"{key}__noiseless_h1__S5_sup_pf_right__d6_c10"].shape == (4, 80, 80)
    assert not np.array_equal(arrays[f"{key}__noisy_h0__d0000"], arrays[f"{key}__noiseless_h0"])

    part, arrays = V.forbild_part(study, 0)
    json.dumps(part)
    assert {k: v.shape for k, v in arrays.items()} == {
        "forbild__phi000__noiseless_h0": (4, 1, 88, 88), "forbild__phi000__noisy_h0__d0000": (4, 1, 88, 88),
        "forbild__phi000__noiseless_h1__F0_skullbase_left__d6_c10": (4, 88, 88),
        "forbild__phi000__noiseless_h1__F1_skullbase_right__d6_c10": (4, 88, 88)}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def gallery_arrays() -> dict[str, np.ndarray]:
    """Elliptic heads on the real grids with streaks for WFBP, method-dependent noise and matched lesion patches."""
    rng, arrays = np.random.default_rng(0), {"methods": np.asarray(METHODS4)}
    for phantom, radii in (("closed_dome", (80, 90)), ("forbild", (96, 120))):
        z, y, x = S.volume_axes(phantom)
        z = z[V.qual_rows(phantom)]
        yy, xx = np.meshgrid(y, x, indexing="ij")
        r = np.hypot(xx / radii[0], yy / radii[1])
        truth = np.where(r > 1, -1000.0, np.where(r > 0.9, 1500.0, S.PHANTOMS[phantom]["bg_hu"])).astype(np.float32)
        truth = np.stack([truth] * z.size)
        streak = 40.0 * np.sin(xx / 7 + yy / 9)
        clean = np.stack([truth + w * streak for w in (1.0, 0.9, 0.1, 0.1)]).astype(np.float32)
        key = V.phase_key(phantom, 0)
        arrays |= {f"{phantom}__x_mm": x, f"{phantom}__y_mm": y, f"{phantom}__z_mm": z, f"{phantom}__truth_h0": truth,
                   f"{key}__noiseless_h0": clean, f"{key}__noisy_h0__d0000": clean + rng.normal(0, 15, clean.shape).astype(np.float32)}
        for site in V.PATCH_SITES[phantom]:
            (cx, cy, _), p = S.SITES[site].center_xyz_mm, S.patch_index(S.SITES[site].center_xyz_mm, phantom)
            rows, cols = slice(p.iy0, p.iy0 + p.y_mm.size), slice(p.ix0, p.ix0 + p.x_mm.size)
            target = 10.0 * (np.hypot(*np.meshgrid(p.x_mm - cx, p.y_mm - cy)) <= 3.0).astype(np.float32)
            head, body, tag = f"{phantom}__patch__{site}__", f"{key}__patch__{site}__noiseless_", V.QUAL_TAG
            arrays |= {f"{head}x_mm": p.x_mm, f"{head}y_mm": p.y_mm, f"{head}z_mm": z[:1],
                       f"{head}truth_h0": truth[0, rows, cols], f"{head}truth_h1__{tag}": truth[0, rows, cols] + target,
                       f"{body}h0": clean[:, 0, rows, cols], f"{body}h1__{tag}": clean[:, 0, rows, cols] + 0.95 * target}
    return arrays


@pytest.fixture(scope="module")
def synthetic_npz(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("npz") / "qualitative_slices_fp32_v21.npz"
    V.save_npz(path, gallery_arrays())
    return path


@pytest.fixture(scope="module")
def old_npz(tmp_path_factory) -> Path:
    """The same reconstructions with a truth that differs in 200 pixels of the first and 50 of the second slice."""
    arrays = gallery_arrays()
    arrays["closed_dome__truth_h0"] = arrays["closed_dome__truth_h0"].copy()
    arrays["closed_dome__truth_h0"][0, 150:160, 150:170] -= 500.0
    arrays["closed_dome__truth_h0"][1, 150:155, 150:160] += 250.0
    path = tmp_path_factory.mktemp("npz") / "qualitative_slices_fp32.npz"
    V.save_npz(path, arrays)
    return path


@pytest.fixture(scope="module")
def figures(synthetic_npz, old_npz) -> dict[str, object]:
    """All figures as open matplotlib objects."""
    from observer_stats import figures as F

    kept = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(F, "_save", lambda fig, out_dir, stem: kept.update({stem: fig}) or [])
        V.render_qual_figures(synthetic_npz, Path("unused"))
        V.render_truth_comparison(old_npz, synthetic_npz, Path("unused"))
    for fig in kept.values():
        fig.canvas.draw()
    return kept


def all_axes(fig) -> list:
    return [*fig.axes, *(c for a in fig.axes for c in a.child_axes)]


def test_render_is_complete_deterministic_and_sized_for_print(synthetic_npz, old_npz, tmp_path):
    from PIL import Image

    for folder in ("a", "b"):
        V.main(["render-qual-figures", "--npz", str(synthetic_npz), "--out-dir", str(tmp_path / folder)])
        V.main(["render-truth-comparison", "--old", str(old_npz), "--new", str(synthetic_npz), "--out-dir", str(tmp_path / folder)])
    names = sorted(p.name for p in (tmp_path / "a").iterdir())
    assert names == sorted(f"{stem}.{ext}" for stem in ("fig0_closed_dome_qualitative", "figS1_forbild_qualitative", "figS2_lesion_crops_noiseless",
                                                        "fig_v20_vs_v21_gt_comparison") for ext in ("pdf", "png"))
    for name in names:
        data = (tmp_path / "a" / name).read_bytes()
        assert data == (tmp_path / "b" / name).read_bytes()
        assert b"CreationDate" not in data and b"matplotlib" not in data.lower()[:2000]
        if name.endswith("png"):
            with Image.open(tmp_path / "a" / name) as im:
                assert im.size[0] / 300 * 25.4 < 180.2 and im.size[1] / 300 * 25.4 < 230  # mm, one journal page
                assert round(im.info["dpi"][0]) == 300


def test_figure_text_does_not_overlap(figures):
    for fig in figures.values():
        renderer = fig.canvas.get_renderer()
        texts = [t for a in all_axes(fig) for t in [*a.texts, *a.get_yticklabels(), a.yaxis.label]] + fig.texts
        texts += [t for legend in fig.legends for t in legend.get_texts()]
        boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts if t.get_text() and t.get_visible()]
        assert len(boxes) > 20
        for i, (name, a) in enumerate(boxes):
            assert fig.bbox.x0 <= a.x0 and a.x1 <= fig.bbox.x1 and fig.bbox.y0 <= a.y0 and a.y1 <= fig.bbox.y1, name
            for other, b in boxes[i + 1:]:
                assert not a.overlaps(b), (name, other)


def test_labels_state_the_stored_slice_height_and_the_lesion_status(figures):
    text = {stem: " | ".join(t.get_text() for t in fig.texts) for stem, fig in figures.items()}
    m = V.MINUS
    closed, forbild, crops = (text[V.FIGURE_STEMS[k]] for k in ("closed_dome", "forbild", "crops"))
    assert closed.count(f"lesion absent\nz = {m}10.125 mm") == 3 and closed.count("lesion absent\nz = +1.875 mm") == 1
    assert forbild.count("lesion absent\nz = +11.625 mm") == 3
    assert all(f"{s}: lesion present\nz = +11.625 mm" in forbild for s in ("F0", "F1"))
    assert all(s in crops for s in (f"S0, Closed-Dome\nz = {m}10.125 mm", "F0, FORBILD\nz = +11.625 mm", "F1, FORBILD\nz = +11.625 mm"))
    assert [crops.count(k) for k in ("Lesion\nabsent", "Lesion\npresent", "Present\nminus absent")] == [3, 3, 3]
    assert "200 of 102,400 pixels changed, largest change 500.0 HU" in text[V.COMPARISON_STEM]
    assert "50 of 102,400 pixels changed, largest change 250.0 HU" in text[V.COMPARISON_STEM]


def test_off_plane_sites_are_dashed(figures):
    from matplotlib.patches import Circle

    solid = lambda site, z: V.on_plane(next(s for s in S.SITES if s.startswith(site)), z)  # noqa: E731
    assert [solid(s, -10.125) for s in ("S0", "S1", "S2", "S3")] == [True, False, False, False]
    assert solid("S4", 1.875) and solid("S5", 1.875) and solid("F0", 11.625) and solid("F1", 11.625)
    drawn = {}
    for stem in (V.FIGURE_STEMS["closed_dome"], V.FIGURE_STEMS["forbild"]):
        for ax in figures[stem].axes:
            for c in (p for p in ax.patches if isinstance(p, Circle)):
                drawn.setdefault((stem[:4], *c.center), set()).add(c.get_linestyle() in ("-", "solid"))
    assert drawn == {("fig0", *S.SITES[s].center_xyz_mm[:2]): {s[:2] in ("S0", "S4", "S5")} for s in (*V.FAVORS_WFBP, *V.FAVORS_HYBRID)} | {
        ("figS", *s.center_xyz_mm[:2]): {True} for s in S.FORBILD_SITES}


def test_panels_show_the_unmodified_arrays_on_shared_scales(figures, synthetic_npz):
    """Image data, orientation, crop and limits of every panel, read back from the figures."""
    with np.load(synthetic_npz) as npz:
        a = {k: npz[k] for k in npz.files}
    truth, clean = a["closed_dome__truth_h0"], a["closed_dome__phi000__noiseless_h0"]
    big = [ax for ax in figures[V.FIGURE_STEMS["closed_dome"]].axes if ax.images and ax.images[0].get_array().shape == (320, 320)]
    assert len(big) == 20 and {ax.images[0].origin for ax in big} == {"lower"}
    want = [truth[0], *clean[:, 0], truth[0], *(clean[:, 0] - truth[0]), truth[1], *(clean[:, 1] - truth[1])]
    for i, (ax, image) in enumerate(zip(big, want)):
        im, error = ax.images[0], i >= 5 and i % 5 > 0
        assert np.array_equal(im.get_array(), image) and im.get_clim() == (V.ERROR_HU if error else V.WINDOW_HU)
        assert im.get_extent() == pytest.approx([-120, 120, -120, 120])
    assert len({(ax.get_xlim(), ax.get_ylim()) for i, ax in enumerate(big) if i != 5}) == 1  # panel 5 is the enlarged truth
    insets = [c for ax in big for c in ax.child_axes]
    assert len(insets) == 5 and {(*c.get_xlim(), *c.get_ylim()) for c in insets} == {(-18.0, 18.0, -52.0, -16.0)}

    tiles = [ax.images[0] for ax in figures[V.FIGURE_STEMS["crops"]].axes if ax.images and ax.images[0].get_array().shape == (32, 32)]
    assert len(tiles) == 45
    for b, (phantom, site) in enumerate((p, s) for p, names in V.PATCH_SITES.items() for s in names):
        crops = V.lesion_crops(a, phantom, site)
        assert (crops["signal"].max(axis=(1, 2)) > 9.0).all()
        for r, kind in enumerate(("absent", "present", "signal")):
            for im, image in zip(tiles[15 * b + 5 * r:], crops[kind]):
                assert np.array_equal(im.get_array(), image) and im.get_clim() == (V.SIGNAL_HU if kind == "signal" else V.WINDOW_HU)


def test_labels_and_ticks_stay_clear_of_the_lesion(figures):
    """Nothing but the image lies within 6 mm of the centre of a lesion crop."""
    for stem in (V.FIGURE_STEMS["forbild"], V.FIGURE_STEMS["crops"]):
        for ax in (a for a in figures[stem].axes if a.images and a.images[0].get_array().shape == (32, 32)):
            cx, cy = np.mean(ax.get_xlim()), np.mean(ax.get_ylim())
            for line in ax.lines:
                assert np.hypot(line.get_xdata() - cx, line.get_ydata() - cy).min() > 9.0
            for t in ax.texts:
                box = t.get_window_extent().transformed(ax.transData.inverted())
                assert box.y1 < cy - 6.0


def test_wrong_source_files_are_refused(synthetic_npz, old_npz, tmp_path):
    with np.load(synthetic_npz) as npz:
        arrays = {k: npz[k] for k in npz.files}
    site, key = "F1_skullbase_right", "forbild__phi000__patch__F1_skullbase_right__noiseless_"
    with pytest.raises(ValueError, match="rebuild-qual-truth"):
        V.lesion_crops({k: v for k, v in arrays.items() if "__patch__" not in k}, "forbild", site)
    with pytest.raises(ValueError, match="cut-out"):
        V.lesion_crops(arrays | {f"{key}h0": arrays[f"{key}h0"] + 1}, "forbild", site)
    h1 = f"{key}h1__{V.QUAL_TAG}"
    with pytest.raises(ValueError, match="not centred"):
        V.lesion_crops(arrays | {h1: np.roll(arrays[h1] - arrays[f"{key}h0"], 6, axis=2) + arrays[f"{key}h0"]}, "forbild", site)
    other = arrays | {"closed_dome__phi000__noiseless_h0": arrays["closed_dome__phi000__noiseless_h0"] + 1}
    V.save_npz(tmp_path / "other.npz", other)
    with pytest.raises(ValueError, match="only the truth may change"):
        V.render_truth_comparison(old_npz, tmp_path / "other.npz", tmp_path)


def test_site_colours_agree_with_the_frozen_center_surround_results():
    with (STUDY / "results" / "auc_details.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r["stage"], r["lesion_tag"], r["observer"], r["kind"], r["name"], r["statistic"]) ==
                ("eval_p0", "d6_c10", "score_cs", "contrast", "fs_hybrid - helical_wfbp", "per_site")]
    assert {r["level"] for r in rows if float(r["ci95_lo"]) > 0} == set(V.FAVORS_HYBRID)
    assert {r["level"] for r in rows if float(r["ci95_hi"]) < 0} == set(V.FAVORS_WFBP)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def test_command_line_of_the_subcommands(tmp_path):
    parse = V.build_parser().parse_args
    a = parse(["h100-parity", "--out-dir", "o"])
    assert (a.cache_root, a.v12_root) == (Path(V.DEFAULT_CACHE_ROOT), Path(P.DEFAULT_V12_ROOT))
    assert a.manifest == STUDY / "manifest_frozen.json" and a.device == "cuda" and not a.allow_other_gpu
    b = parse(["fp32-qual-and-legacy", "--out-dir", "o", "--parts", "forbild_*", "ssp"])
    assert b.parts == ["forbild_*", "ssp"] and parse(["fp32-qual-and-legacy", "--out-dir", "o"]).parts == ["*"]
    c = parse(["render-qual-figures", "--npz", "q.npz", "--out-dir", "f"])
    assert (c.npz, c.out_dir) == (Path("q.npz"), Path("f"))
    d = parse(["render-truth-comparison", "--old", "o.npz", "--new", "n.npz", "--out-dir", "f"])
    assert (d.old, d.new, d.out_dir) == (Path("o.npz"), Path("n.npz"), Path("f"))
    for bad in ([], ["h100-parity"], ["render-truth-comparison", "--old", "o.npz", "--out-dir", "f"], ["render-qual-figures", "--out-dir", "f"], ["unknown"]):
        with pytest.raises(SystemExit):
            parse(bad)
    with pytest.raises(SystemExit, match="matches none"):
        V.main(["fp32-qual-and-legacy", "--out-dir", str(tmp_path), "--parts", "typo"])
