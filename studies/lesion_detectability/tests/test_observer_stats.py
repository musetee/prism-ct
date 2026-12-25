"""CPU tests for ``observer_stats`` on synthetic data with known ground truth."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter

STUDY = Path(__file__).resolve().parents[1]
REPO = STUDY.parents[1]
for entry in (STUDY / "src", REPO / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from observer_stats import figures, inference, mechanism, observers, pilot_power, posthoc, reproduce  # noqa: E402
from observer_stats.observers import METHODS4, CacheIntegrityError  # noqa: E402

DX = 0.75
SITES = {"S0_interpetrous_anchor": (0.0, -34.0, -10.0), "S2_lat_cereb_left": (-26.0, -46.0, -12.0)}
TAG = "d6_c10_default"
PROTOCOL = "C5_320row_p1.00_120kVp_2passBHC"


def axes_for(center):
    """Patch axes on the Closed-Dome grid."""
    x = DX * (np.arange(320) - 159.5)
    z = DX * (np.arange(224) - 111.5)
    ix, iy = (int(round((c - x[0]) / DX - 15.5)) for c in center[:2])
    iz = int(np.argmin(np.abs(z - center[2])))
    return x[ix:ix + 32], x[iy:iy + 32], z[iz - 2:iz + 3]


def templates_for(center=SITES["S0_interpetrous_anchor"], diameter=6.0):
    x, y, z = axes_for(center)
    return observers.build_templates(center, diameter, x, y, z[2])


def correlated_noise(rng, shape, sigma_px, sd):
    noise = rng.standard_normal(shape)
    if sigma_px:
        noise = gaussian_filter(noise, sigma=(0,) * (len(shape) - 2) + (sigma_px, sigma_px), mode="wrap")
    return noise * sd / noise.std()


def make_cache(root: Path, stage: str, *, phantom="closed_dome", protocol=PROTOCOL, sites=SITES, tag=TAG,
               phases=(0, 2), n_draws=12, seed=1, uniform=True, lesions=None) -> Path:
    """Write a layout-conformant synthetic ROI cache with method-specific bias, transfer, and texture.

    ``lesions`` maps each site to its lesion tags; by default every site carries ``tag``.
    """
    rng = np.random.default_rng(seed)
    bg = observers.NOMINAL_BG_HU[phantom]
    directory = root / stage / f"{phantom}_{protocol}"
    directory.mkdir(parents=True)
    transfer = np.array([0.6, 0.6, 1.0, 1.0])[:, None, None, None]
    smooth = (0.8, 0.8, 1.6, 1.6)
    noise_sd = (12.0, 11.0, 14.0, 12.0)
    prefix = f"{stage}:{phantom}:{protocol}"

    def seed_of(family):
        return int.from_bytes(hashlib.sha256(family.encode()).digest()[:8], "big")

    def save(name, cls, families, arrays, meta):
        np.savez(directory / f"{name}.npz", draw_indices=np.arange(n_draws, dtype=np.int32),
                 seeds=np.array([seed_of(f) for f in families], dtype=np.uint64),
                 noise_family_ids=np.array(families), **arrays)
        (directory / f"{name}.meta.json").write_text(json.dumps({
            "methods": list(METHODS4), "nominal_bg_hu": bg, "is_shared_h0": cls == "H0", **meta}))

    def noise(size, nz):
        base = rng.standard_normal((n_draws, nz, size, size))
        out = np.empty((n_draws, 4, nz, size, size), dtype=np.float32)
        for m in range(4):
            g = gaussian_filter(base, (0, 0, smooth[m], smooth[m]), mode="wrap")
            out[:, m] = g * noise_sd[m] / g.std()
        return out

    for phi in phases:
        bundle, h0 = {}, {}
        for j, (site, center) in enumerate(sites.items()):
            x, y, z = axes_for(center)
            bias = np.array([6.0, 6.0, 0.8, 0.8]) * math.cos(math.radians(45 * phi) + j)
            gt0 = np.full((5, 32, 32), bg)
            clean0 = gt0 + bias[:, None, None, None]
            for name, value in (("gt_h0", gt0), ("mono70_h0", gt0 + 0.5 * bias[:, None, None, None]), ("bhc120_h0", clean0)):
                bundle[f"{name}__{site}"] = value.astype(np.float32)
            for name, value in (("x_patch_mm", x), ("y_patch_mm", y), ("z_patch_mm", z)):
                bundle[f"{name}__{site}"] = value
            h0[f"patch__{site}"] = (clean0 + noise(32, 5)).astype(np.float32)
            for lesion in (lesions[site] if lesions else (tag,)):
                diameter, contrast = observers.parse_lesion_tag(lesion)
                signal = contrast * np.stack([observers.area_weighted_annulus(
                    x, y, *center[:2], max(observers.slice_radius_mm(diameter / 2, zz, center[2]), 1e-9)) for zz in z])
                clean1 = clean0 + transfer * signal
                for name, value in (("gt_h1", gt0 + signal), ("bhc120_h1", clean1),
                                    ("mono70_h1", gt0 + 0.5 * bias[:, None, None, None] + transfer * signal)):
                    bundle[f"{name}__{site}__{lesion}"] = value.astype(np.float32)
                families = [f"{prefix}:phi{phi}:H1:{site}:{lesion}:d{d:04d}" for d in range(n_draws)]
                save(f"noisy_H1_{site}_{lesion}_phi{phi}_d0000_{n_draws - 1:04d}", "H1", families,
                     {"patch": (clean1 + noise(32, 5)).astype(np.float32), "x_patch_mm": x, "y_patch_mm": y,
                      "z_patch_mm": z, "center_xyz_mm": np.array(center)},
                     {"center_xyz_mm": list(center), "diameter_mm": diameter, "contrast_hu": contrast})
        if uniform:
            h0["uniform_brain"] = bg + noise(64, 6)
            bundle["bhc120_h0__uniform_brain"] = np.full((4, 6, 64, 64), bg, dtype=np.float32)
        families = [f"{prefix}:phi{phi}:H0:d{d:04d}" for d in range(n_draws)]
        save(f"noisy_H0_phi{phi}_d0000_{n_draws - 1:04d}", "H0", families, h0, {})
        np.savez(directory / f"noiseless_phi{phi}.npz", **bundle)
    return directory


# ---------------------------------------------------------------------------
# Observers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("radius", [3.0, 7.0])
@pytest.mark.parametrize("offset", [(0.0, 0.0), (0.13, -0.31), (0.375, 0.25), (-0.21, 0.07)])
def test_subpixel_disk_area(radius, offset):
    axis = DX * (np.arange(32) - 15.5)
    disk = observers.area_weighted_annulus(axis, axis, *offset, radius)
    assert disk.min() >= 0 and disk.max() <= 1
    assert abs(disk.sum() * DX**2 / (math.pi * radius**2) - 1) < 2e-3


@pytest.mark.parametrize("diameter", [6.0, 14.0])
@pytest.mark.parametrize("center", list(SITES.values()))
def test_template_definitions(center, diameter):
    t = templates_for(center, diameter)
    # z = -10 mm lies 0.125 mm from its slice; z = -12 mm falls midway between two slices (0.375 mm).
    dz = 0.125 if center[2] == -10.0 else 0.375
    assert t.slice_radius_mm == pytest.approx(math.sqrt((diameter / 2) ** 2 - dz**2))
    for w in (t.npw, t.cs, t.npwe):
        assert np.linalg.norm(w) == pytest.approx(1.0, abs=1e-12)
        assert np.sum(w * t.disk) > 0
    assert t.npw.min() >= 0
    assert abs(t.cs.sum()) < 1e-12 and np.all(t.cs[t.core_mask] > 0) and np.all(t.cs[t.ring_mask] <= 0)
    assert t.ring_support_fraction > 0.97
    assert t.core_mask.sum() > 10 and t.ring_mask.sum() > 100


def test_eye_filter_matches_published_definition():
    f = np.linspace(0, 0.65, 2000)
    rho = f * 500 * math.pi / 180
    np.testing.assert_allclose(observers.eye_filter(f), rho**1.3 * np.exp(-0.040625 * rho**2))
    assert observers.eye_filter(np.zeros(1))[0] == 0
    assert rho[np.argmax(observers.eye_filter(f))] == pytest.approx(4.0, abs=0.01)


@pytest.mark.parametrize("diameter", [6.0, 14.0])
def test_npwe_template_matches_published_equation(diameter):
    """Eq. dnpwe: ``V**2`` in the signal term and ``V**4`` in the noise term."""
    disk = templates_for(diameter=diameter).disk
    raw = observers.eye_filtered_template(disk, DX)
    n = 64
    freq = np.fft.fftfreq(n, d=DX)
    f = np.hypot(freq[:, None], freq[None, :])
    rho = f * 500 * math.pi / 180
    v = rho**1.3 * np.exp(-0.040625 * rho**2)

    def spectrum(image):
        return np.fft.fft2(image, s=(n, n))

    # Filtering both image and template with V equals applying the V**2 template to the raw image.
    image = np.random.default_rng(3).normal(0.0, 12.0, (32, 32))
    both = np.sum(np.fft.ifft2(v * spectrum(image)).real * np.fft.ifft2(v * spectrum(disk)).real)
    assert np.sum(raw * image) == pytest.approx(both, rel=1e-10)

    s = np.abs(spectrum(disk)) ** 2
    assert np.sum(raw * disk) == pytest.approx(np.sum(v**2 * s) / n**2, rel=1e-10)
    for nps in (np.ones_like(f), np.exp(-0.5 * (f / 0.15) ** 2)):
        equation = np.sum(v**2 * s) / math.sqrt(np.sum(v**4 * nps * s))
        w = np.abs(spectrum(raw)) ** 2
        observer = np.sum(raw * disk) * n**2 / math.sqrt(np.sum(nps * w))
        assert observer == pytest.approx(equation, rel=1e-4)  # only the patch crop differs


def test_npwe_padding_avoids_wraparound(monkeypatch):
    t = templates_for(diameter=14.0)
    monkeypatch.setattr(observers, "EYE_FFT_N", 512)
    reference = observers._unit(observers.eye_filtered_template(t.disk, DX))
    assert np.sum(reference * t.npwe) > 0.999


def test_hyperdense_scores_above_background_and_hypodense():
    t = templates_for()
    images = 35.0 + np.array([-10.0, 0.0, 10.0])[:, None, None] * t.disk
    metrics = observers.measure_patches(images, t, 35.0)
    for name in observers.OBSERVER_COLUMNS:
        s = metrics[name]
        assert s[0] < s[1] < s[2], name
        assert s[1] == pytest.approx(0.0, abs=1e-10)
    assert metrics["target_core_mean_hu"][2] == pytest.approx(45.0)
    # A uniform offset moves NPW but never the zero-sum observer.
    shifted = observers.measure_patches(images + 7.0, t, 35.0)
    assert np.all(shifted["score_npw"] > metrics["score_npw"])
    np.testing.assert_allclose(shifted["score_cs"], metrics["score_cs"], atol=1e-10)


def test_measured_metrics_follow_definitions():
    rng = np.random.default_rng(0)
    t = templates_for()
    image = rng.normal(35, 12, (32, 32))
    m = observers.measure_patches(image, t, 35.0)
    ring = image[t.ring_mask]
    assert m["bg_ring_sd_hu"] == pytest.approx(ring.std(ddof=1))
    assert m["cnr_signed"] == pytest.approx((image[t.core_mask].mean() - ring.mean()) / ring.std(ddof=1))
    assert m["score_npw"] == pytest.approx(np.sum(t.npw * (image - 35.0)))


# ---------------------------------------------------------------------------
# Cache and score table
# ---------------------------------------------------------------------------

def test_score_table_roundtrip_and_direct_agreement(tmp_path):
    directory = make_cache(tmp_path, "eval_p0", n_draws=4)
    table = observers.score_stage(tmp_path, "eval_p0")
    assert table["stage"].size == 2 * 2 * 2 * 4 * 4  # class, phase, site, draw, method
    path = observers.write_score_table(tmp_path / "scores_eval_p0.csv", table)
    loaded = observers.read_score_table(path)
    for column in observers.SCORE_COLUMNS:
        np.testing.assert_array_equal(table[column], loaded[column])
    site = "S2_lat_cereb_left"
    with np.load(directory / "noisy_H0_phi2_d0000_0003.npz") as data:
        patch = data[f"patch__{site}"][3, 2, 2].astype(float)
    row = ((table["class_label"] == "H0") & (table["site_id"] == site) & (table["phi_idx"] == 2)
           & (table["draw_idx"] == 3) & (table["method"] == METHODS4[2]))
    expected = np.sum(templates_for(SITES[site]).npw * (patch - 35.0))
    assert table["score_npw"][row] == pytest.approx([expected], abs=1e-10)


def _edit_npz(path: Path, **changes):
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    for key, function in changes.items():
        arrays[key] = function(arrays[key])
    np.savez(path, **arrays)


def _nan(a):
    a = a.copy()
    a[0, 0, 2, 5, 5] = np.nan
    return a


@pytest.mark.parametrize("key, change, message", [
    ("patch", _nan, "non-finite"),
    ("patch", lambda a: a[:, :3], "shape"),
    ("noise_family_ids", lambda a: np.array([f.replace("eval_p0", "pilot") for f in a]), "inconsistent"),
    ("noise_family_ids", lambda a: np.array([f.replace(":H1:", ":H9:") for f in a]), "Malformed"),
    ("draw_indices", lambda a: a[::-1], "inconsistent"),
    ("seeds", lambda a: np.full_like(a, a[0]), "reused"),
    ("x_patch_mm", lambda a: a + 0.75, "differs|off-centre"),
])
def test_cache_integrity_failures(tmp_path, key, change, message):
    directory = make_cache(tmp_path, "eval_p0", n_draws=4, uniform=False)
    _edit_npz(next(directory.glob("noisy_H1_S0*phi0*.npz")), **{key: change})
    with pytest.raises(CacheIntegrityError, match=message):
        observers.score_stage(tmp_path, "eval_p0")


def test_wrong_methods_and_pilot_mixing_are_rejected(tmp_path):
    make_cache(tmp_path, "pilot", n_draws=4, uniform=False)
    directory = make_cache(tmp_path, "eval_p0", n_draws=4, uniform=False)
    pilot, evaluation = (observers.score_stage(tmp_path, s) for s in ("pilot", "eval_p0"))
    with pytest.raises(CacheIntegrityError, match="Pilot"):
        observers.concat_tables([pilot, evaluation])
    with pytest.raises(ValueError, match="Pilot"):
        inference.run_inference(pilot, inference.list_conditions(pilot)[0], n_boot=10)
    with pytest.raises(ValueError, match="pilot rows only"):
        pilot_power.pilot_cube(evaluation)
    meta = next(directory.glob("noisy_H1_*.meta.json"))
    meta.write_text(meta.read_text().replace('"fs_hybrid"', '"other"'))
    with pytest.raises(CacheIntegrityError, match="methods"):
        observers.score_stage(tmp_path, "eval_p0")


# ---------------------------------------------------------------------------
# ROC inference
# ---------------------------------------------------------------------------

def test_auc_implementations_agree_with_ties():
    rng = np.random.default_rng(2)
    for _ in range(20):
        h1, h0 = rng.integers(0, 8, 37).astype(float), rng.integers(-1, 7, 23).astype(float)
        reference = inference.auc_bruteforce(h1, h0)
        assert inference.auc_rank(h1, h0) == pytest.approx(reference, abs=1e-12)
        assert inference.weighted_auc(h1, np.ones(37), h0, np.ones(23)) == pytest.approx(reference, abs=1e-12)
        v1, v0 = inference.placements(h1, h0)
        assert v1.mean() == pytest.approx(reference) and v0.mean() == pytest.approx(reference)
        w1, w0 = rng.integers(0, 4, 37), rng.integers(0, 4, 23)
        repeated = inference.auc_bruteforce(np.repeat(h1, w1), np.repeat(h0, w0))
        assert inference.weighted_auc(h1, w1.astype(float), h0, w0.astype(float)) == pytest.approx(repeated, abs=1e-12)


def test_auc_is_half_without_signal():
    rng = np.random.default_rng(3)
    assert abs(inference.auc_rank(rng.standard_normal(4000), rng.standard_normal(4000)) - 0.5) < 0.05
    same = rng.standard_normal(500)
    assert inference.auc_rank(same, same) == 0.5
    assert inference.auc_rank(np.ones(5), np.ones(7)) == 0.5


def synthetic_cube(rng, *, n=40, phases=3, sites=3, shift=1.0, site_corr=0.0, method_corr=0.0, stratum_sd=0.0,
                   gain=(1.0, 1.0)):
    """Two-method Gaussian cube with known cross-method and shared-H0 cross-site correlation."""
    def noise(linked):
        common = rng.standard_normal((phases, 1 if linked else sites, n, 2))
        own = rng.standard_normal((phases, sites, n, 2))
        z = math.sqrt(site_corr) * common + math.sqrt(1 - site_corr) * own if linked else own
        shared = z[..., :1]
        return np.concatenate([shared, method_corr * shared + math.sqrt(1 - method_corr**2) * z[..., 1:]], axis=-1)
    offsets = stratum_sd * rng.standard_normal((phases, sites, 1, 1)) * np.array([1.0, 0.0])
    ok = np.ones((phases, sites, n), dtype=bool)
    return inference.ScoreCube(
        {"s": noise(True) + offsets}, {"s": noise(False) + offsets + shift * np.array(gain)}, ok, ok.copy(),
        list(range(phases)), [f"s{i}" for i in range(sites)], methods=("a", "b"))


def test_auc_matrix_summaries_match_direct_computation():
    cube = synthetic_cube(np.random.default_rng(4), stratum_sd=1.0, n=11)
    point, _ = inference.bootstrap_statistics(cube, ("s",), 2, 0)
    for m, method in enumerate(("a", "b")):
        h0, h1, got = cube.h0["s"][..., m], cube.h1["s"][..., m], point["s"][method]
        assert got["pooled"] == pytest.approx(inference.auc_bruteforce(h1, h0))
        within = [inference.auc_rank(h1[p, s], h0[p, s]) for p in range(3) for s in range(3)]
        assert got["within_mean"] == pytest.approx(np.mean(within))
        assert got["per_site"][1] == pytest.approx(inference.auc_rank(h1[:, 1], h0[:, 1]))
        assert got["per_phase"][2] == pytest.approx(inference.auc_rank(h1[2], h0[2]))
        assert got["leave_one_site_out"][0] == pytest.approx(inference.auc_rank(h1[:, 1:], h0[:, 1:]))
        assert got["leave_one_phase_out"][1] == pytest.approx(inference.auc_rank(h1[[0, 2]], h0[[0, 2]]))
        assert got["mean_difference"] == pytest.approx(h1.mean() - h0.mean())


def test_stratum_shifts_lower_pooled_but_not_within_auc():
    cube = synthetic_cube(np.random.default_rng(5), n=100, stratum_sd=3.0, shift=1.5)
    point, _ = inference.bootstrap_statistics(cube, ("s",), 2, 0)
    expected = 0.5 * (1 + math.erf(1.5 / 2))
    a, b = point["s"]["a"], point["s"]["b"]
    assert a["within_mean"] == pytest.approx(expected, abs=0.03)
    assert b["within_mean"] == pytest.approx(expected, abs=0.03) and b["pooled"] == pytest.approx(expected, abs=0.03)
    assert a["pooled"] < a["within_mean"] - 0.1


def test_bootstrap_weights_keep_shared_negatives_linked():
    cube = synthetic_cube(np.random.default_rng(6), n=10)
    w0 = inference.resample_weights(np.random.default_rng(0), cube.v0, True, 50).reshape(50, 3, 3, 10)
    w1 = inference.resample_weights(np.random.default_rng(0), cube.v1, False, 50).reshape(50, 3, 3, 10)
    assert np.all(w0 == w0[:, :, :1]) and not np.all(w0[:, 0] == w0[:, 1])
    assert not np.all(w1 == w1[:, :, :1])
    assert np.all(w0.sum(axis=3) == 10) and np.all(w1.sum(axis=3) == 10)


def test_bootstrap_se_matches_sampling_sd_for_correlated_gaussians():
    """The paired bootstrap must reproduce the true SD with linked negatives and correlated methods."""
    settings = dict(n=30, phases=2, sites=4, shift=1.0, site_corr=0.8, method_corr=0.9, gain=(1.0, 1.2))
    rng = np.random.default_rng(7)
    replicate_auc, boot_se, unlinked_se, paired_se, linear_se = [], [], [], [], []
    for i in range(250):
        cube = synthetic_cube(rng, **settings)
        replicate_auc.append([inference.auc_rank(cube.h1["s"][..., m], cube.h0["s"][..., m]) for m in (0, 1)])
        linear_se.append(inference.linearized_se_difference(cube, "s", "b", "a"))
        if i < 12:
            _, boot = inference.bootstrap_statistics(cube, ("s",), 400, i)
            boot_se.append(boot["s"]["a"]["pooled"].std())
            paired_se.append((boot["s"]["b"]["pooled"] - boot["s"]["a"]["pooled"]).std())
            cube.h0_linked = False
            _, boot = inference.bootstrap_statistics(cube, ("s",), 400, i)
            unlinked_se.append(boot["s"]["a"]["pooled"].std())
    auc = np.array(replicate_auc)
    true_sd, true_paired = auc[:, 0].std(ddof=1), (auc[:, 1] - auc[:, 0]).std(ddof=1)
    assert np.mean(boot_se) == pytest.approx(true_sd, rel=0.15)
    assert np.mean(paired_se) == pytest.approx(true_paired, rel=0.15)
    assert np.mean(linear_se) == pytest.approx(true_paired, rel=0.12)
    assert np.mean(unlinked_se) < 0.8 * np.mean(boot_se)  # breaking the link understates uncertainty
    assert true_paired < 0.5 * math.sqrt(2) * true_sd  # pairing matters in this setting


def test_missing_images_are_counted_and_excluded_for_all_methods(tmp_path):
    make_cache(tmp_path, "eval_p0", n_draws=6, uniform=False)
    table = observers.score_stage(tmp_path, "eval_p0")
    drop = ((table["class_label"] == "H1") & (table["phi_idx"] == 0) & (table["draw_idx"] == 5)
            & (table["method"] == "fs_hybrid") & (table["site_id"] == "S0_interpetrous_anchor"))
    table = {k: v[~drop] for k, v in table.items()}
    report = inference.run_inference(table, inference.list_conditions(table)[0], n_boot=50, expected_draws=7)
    d = report["denominators"]
    assert (d["n_expected"], d["n_complete"], d["n_missing"]) == (56, 47, 9)
    row = next(r for r in d["rows"] if r["n_partial_methods"])
    assert row["missing_draws"] == "5 6" and row["n_complete"] == 5
    cube = inference.build_cube(table, inference.list_conditions(table)[0])
    assert np.all(np.isnan(cube.h1["score_npw"][0, 0, 5]))
    primary = report["observers"]["score_npw"]["contrasts"]["fs_hybrid - helical_wfbp"]
    assert primary["role"] == "primary" and primary["pooled"]["n_valid_replicates"] == 50


def test_between_stratum_variance_correction_is_unbiased():
    rng = np.random.default_rng(8)
    phases, sites, n, rho, sd = 4, 3, 5, 0.6, 2.0
    offsets = rng.normal(0, 0.7, (phases, sites))
    truth = offsets.var(ddof=1)
    independent, linked = [], []
    for _ in range(1500):
        own = rng.standard_normal((phases, sites, n))
        common = rng.standard_normal((phases, 1, n))
        ok = np.ones_like(own, dtype=bool)
        independent.append(list(inference.variance_decomposition(offsets[..., None] + sd * own, ok, linked=False).values())[:4])
        shared = math.sqrt(rho) * common + math.sqrt(1 - rho) * own
        linked.append(list(inference.variance_decomposition(offsets[..., None] + sd * shared, ok, linked=True).values())[:4])
    within, raw, corrected, _ = np.mean(independent, axis=0)
    assert within == pytest.approx(sd**2, rel=0.02)
    assert raw == pytest.approx(truth + sd**2 / n, rel=0.03)
    assert corrected == pytest.approx(truth, abs=0.04)
    _, _, naive, aware = np.mean(linked, axis=0)
    assert aware == pytest.approx(truth, abs=0.04)
    assert naive < truth - 0.05  # ignoring shared negatives over-corrects


# ---------------------------------------------------------------------------
# Mechanism
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", [32, 64])
@pytest.mark.parametrize("sigma_px", [0.0, 1.2])
def test_nps_parseval_and_agreement_with_v1_2(size, sigma_px):
    from evaluation.nps import compute_nps

    frames = correlated_noise(np.random.default_rng(9), (3000 if size == 32 else 800, size, size), sigma_px, 12.0)
    summary = mechanism.spectrum_summary(frames)
    assert summary["delta_f_cyc_mm"] == pytest.approx(1 / (size * DX))
    for check in (summary["parseval"], summary["parseval_no_detrend"]):
        assert check["integrated_over_pixel_variance"] == pytest.approx(1.0, abs=0.02)
        assert check["integrated_over_tapered_variance"] == pytest.approx(1.0, abs=1e-12)
    assert summary["parseval_no_detrend"]["pixel_variance_hu2"] == pytest.approx(144.0, rel=1e-6)
    reference = compute_nps(frames[:20], (DX, DX), (0, 0, size, size))
    nps, _ = mechanism.noise_power_spectrum(frames[:20])
    np.testing.assert_allclose(nps, reference["nps_2d"], rtol=1e-10)
    frequency, radial = mechanism.radial_average(nps, DX)
    np.testing.assert_allclose(frequency, reference["frequency"])
    np.testing.assert_allclose(radial, reference["nps"], rtol=1e-10)


def test_white_noise_nps_level_and_directional_sectors():
    rng = np.random.default_rng(10)
    white = mechanism.spectrum_summary(correlated_noise(rng, (3000, 32, 32), 0, 10.0))
    assert np.nanmean(white["nps_hu2_mm2"][3:]) == pytest.approx(100 * DX**2, rel=0.02)
    assert len({round(s["variance_hu2"], -1) for s in white["sectors"]}) <= 2
    smeared = gaussian_filter(rng.standard_normal((800, 32, 32)), (0, 2.0, 0), mode="wrap")  # power along fx
    variance = [s["variance_hu2"] for s in mechanism.spectrum_summary(smeared)["sectors"]]
    assert variance[0] > 3 * variance[2]


def test_lf_band_variance_reproduces_published_v1_2_values():
    payload = json.loads((REPO / "visuals" / "benchmark_summary.json").read_text())
    methods = payload["expert_fixes_v3"]["experiments"]["experiment_c_nps32_and_ssp_protocols"][
        "closed_dome_320row_120kvp_bhc_n32"]["methods"]
    for method in METHODS4:
        saved = methods[method]["ensemble_192_quasi_indep"]
        value = mechanism.lf_variance_polar(
            np.array(saved["frequency_cyc_mm"]), np.array(saved["nps_mean_hu2_mm2"]))
        assert value == pytest.approx(saved["sigma2_lf_polar_hu2"], rel=2e-3)


def test_radial_fwhm_recovers_disk_diameter():
    axis = DX * (np.arange(32) - 15.5)
    r = np.hypot(axis[:, None], axis[None, :])
    for radius in (3.0, 7.0):
        disk = 10 * observers.area_weighted_annulus(axis, axis, 0, 0, radius)
        assert mechanism.radial_fwhm(disk, r, 0.5 * radius, radius + 3) == pytest.approx(2 * radius, abs=0.4)
    assert math.isnan(mechanism.radial_fwhm(-disk, r, 3.5, 10.0))


def exchange_stack(rng, *, n=60, phases=2, sites=3, stratum_bias=(0.0, 0.0), signal=(10.0, 10.0), sigma=(0.8, 0.8),
                   sd=(12.0, 12.0)):
    """Stack whose WFBP and hybrid entries differ in exactly the specified mean or residual properties."""
    template = templates_for()
    shape = (phases, sites, n)
    images = {c: np.zeros((*shape, 4, 32, 32), dtype=np.float32) for c in ("H0", "H1")}
    pattern = np.linspace(-1, 1, phases * sites).reshape(phases, sites, 1, 1, 1)
    for cls in images:
        for k, m in enumerate((0, 3)):
            residual = correlated_noise(rng, (*shape, 32, 32), sigma[k], sd[k])
            mean = 35.0 + stratum_bias[k] * pattern + (signal[k] * template.disk if cls == "H1" else 0.0)
            images[cls][:, :, :, m] = residual + mean
    ok = np.ones(shape, dtype=bool)
    return mechanism.PatchStack(images["H0"], images["H1"], ok, ok.copy(), list(range(phases)),
                                [f"s{i}" for i in range(sites)], [template] * sites, 35.0)


def estimates(result):
    return {k: v["estimate"] for k, v in result["statistics"].items()}


def test_exchange_diagonal_is_exact():
    stack = exchange_stack(np.random.default_rng(11), n=12, stratum_bias=(8.0, 1.0), sigma=(0.8, 1.6))
    result = mechanism.analyse_exchange(stack, n_boot=3)
    assert result["verification"]["max_abs_diagonal_error"] < 1e-10
    assert result["verification"]["max_abs_image_vs_score_level_error"] < 1e-10
    e = estimates(result)
    for name, m in (("W", 0), ("H", 3)):
        native = inference.auc_rank(stack.scores("H1")[..., m], stack.scores("H0")[..., m])
        assert e[f"auc_pooled|M_{name}+R_{name}"] == pytest.approx(native, abs=1e-12)
    assert e["auc_pooled|interaction"] == pytest.approx(
        e["auc_pooled|mean_effect_at_R_H"] - e["auc_pooled|mean_effect_at_R_W"], abs=1e-12)


def test_exchange_recovers_mean_only_effect():
    stack = exchange_stack(np.random.default_rng(12), n=160, stratum_bias=(12.0, 0.0), signal=(4.0, 10.0))
    e = estimates(mechanism.analyse_exchange(stack, n_boot=2))
    assert e["auc_pooled|mean_effect_at_R_W"] > 0.1 and e["auc_pooled|mean_effect_at_R_H"] > 0.1
    assert abs(e["auc_pooled|residual_effect_at_M_W"]) < 0.04
    assert abs(e["auc_pooled|residual_effect_at_M_H"]) < 0.04
    assert e["auc_pooled|mean_effect_at_R_W"] == pytest.approx(e["auc_pooled|total_difference"], abs=0.04)


def test_exchange_recovers_residual_only_effect_at_matched_sd():
    """Equal pixel SD but broader correlation: the loss must be attributed to the residual source."""
    stack = exchange_stack(np.random.default_rng(13), n=160, sigma=(0.0, 1.5))
    e = estimates(mechanism.analyse_exchange(stack, n_boot=2))
    for m in "WH":
        assert e[f"auc_pooled|residual_effect_at_M_{m}"] < -0.05
        assert abs(e[f"auc_pooled|mean_effect_at_R_{m}"]) < 0.04
    expected = {}
    w = templates_for().npw
    for name, sigma in (("W", 0.0), ("H", 1.5)):
        impulse = np.zeros((32, 32))
        impulse[16, 16] = 1.0
        kernel = gaussian_filter(impulse, sigma, mode="wrap") if sigma else impulse
        expected[name] = np.sum(gaussian_filter(w, sigma, mode="wrap") ** 2 if sigma else w**2) / np.sum(kernel**2)
    assert e["template_variance_ratio|H0|before"] == pytest.approx(expected["H"] / expected["W"], rel=0.15)


def test_sd_matching_removes_amplitude_but_keeps_texture():
    stack = exchange_stack(np.random.default_rng(14), n=160, sigma=(0.0, 1.5), sd=(10.0, 15.0))
    e = estimates(mechanism.analyse_exchange(stack, n_boot=2))
    for cls in ("H0", "H1"):
        assert e[f"pixel_sd_ratio_H_over_W|{cls}"] == pytest.approx(1.5, rel=0.02)
        assert e[f"matched_sd_ratio_H_over_W|{cls}"] == pytest.approx(1.0, abs=0.01)
        before, after = (e[f"template_variance_ratio|{cls}|{k}"] for k in ("before", "after_H_to_W"))
        assert after == pytest.approx(before / 2.25, rel=0.03)
        assert after > 5.0
        assert e[f"template_variance_ratio|{cls}|after_W_to_H"] == pytest.approx(after, rel=0.03)
    power = mechanism.matched_lf_power(stack)["H0"]["sigma2_lf_polar_hu2"]
    assert power["ratio_after"] == pytest.approx(power["ratio_before"] / 2.25, rel=0.03)
    assert power["ratio_after"] > 5.0
    # The same texture on both sides leaves nothing after matching.
    same = exchange_stack(np.random.default_rng(15), n=160, sigma=(1.0, 1.0), sd=(10.0, 15.0))
    f = estimates(mechanism.analyse_exchange(same, n_boot=2))
    assert f["template_variance_ratio|H0|before"] == pytest.approx(2.25, rel=0.15)
    assert f["template_variance_ratio|H0|after_H_to_W"] == pytest.approx(1.0, rel=0.15)
    assert abs(f["auc_pooled|residual_effect_at_M_W_both_at_W_sd"]) < 0.04


def test_exchange_interval_corrects_cross_fitting_bias():
    """Fold-mean error biases off-diagonal AUCs; percentile intervals double it, basic ones remove it."""
    rng = np.random.default_rng(18)
    phases, sites, pixels = 2, 3, 6
    g, w = phases * sites, np.full(pixels, pixels**-0.5)
    key = "auc_pooled|residual_effect_at_M_H"

    def data(n):
        out = mechanism.ExchangeData({}, {}, {}, {}, {"H0": True, "H1": False})
        for cls, signal in (("H0", (0.0, 0.0)), ("H1", (0.5, 0.7))):
            a, b = rng.standard_normal((2, g, n, pixels))
            x = np.stack([a + signal[0] + np.linspace(-1, 1, g)[:, None, None],
                          0.5 * (a + b) + 0.7 * rng.standard_normal((g, n, 1)) + signal[1]], axis=1)
            out.scores[cls], out.gram[cls] = x @ w, x @ x.transpose(0, 1, 3, 2) / pixels
            out.valid[cls] = np.ones((phases, sites, n), dtype=bool)
            out.folds[cls] = mechanism.half_split(out.valid[cls], out.linked[cls]).reshape(g, n)
        return out

    def weights(d, cls, n):
        folds = d.folds[cls].reshape(phases, sites, n)
        return sum(inference.resample_weights(rng, folds == f, d.linked[cls], 1)[0].astype(float) for f in (0, 1))

    ones = np.ones((g, 1200))
    truth = np.mean([mechanism.exchange_statistics(data(1200), ones, ones)[key] for _ in range(4)])
    results, n = [], 24
    for _ in range(40):
        d = data(n)
        point = mechanism.exchange_statistics(d, np.ones((g, n)), np.ones((g, n)))[key]
        boot = np.array([mechanism.exchange_statistics(d, weights(d, "H0", n), weights(d, "H1", n))[key]
                         for _ in range(80)])
        results.append(mechanism.exchange_interval(point, boot))

    def mean_error(name):
        return abs(np.mean([r[name] for r in results]) - truth)

    def coverage(lo, hi):
        return np.mean([r[lo] <= truth <= r[hi] for r in results])

    assert mean_error("estimate_bias_corrected") < 0.5 * mean_error("estimate")
    assert coverage("ci95_lo", "ci95_hi") > 0.8 > coverage("percentile95_lo", "percentile95_hi")


def test_exchange_folds_do_not_leak():
    ok = np.ones((2, 3, 9), dtype=bool)
    ok[0, 1, 4] = False
    linked = mechanism.half_split(ok, True)
    assert np.all(linked[1, 0] == linked[1, 2]) and linked[0, 1, 4] == -1
    assert linked[0, 0, 4] == 0 and linked[0, 1, 5] == linked[0, 0, 5]
    stack = exchange_stack(np.random.default_rng(16), n=6)
    with pytest.raises(ValueError, match="at least 4 draws"):
        mechanism.prepare_exchange(stack)


def test_geometry_separates_background_bias_from_signal_attenuation(tmp_path):
    make_cache(tmp_path, "eval_p0", n_draws=2, uniform=False)
    cache = observers.open_stage(tmp_path, "eval_p0")[0]
    result = mechanism.analyse_geometry(cache, TAG)
    for row in result["h0_rows"]:
        j = list(SITES).index(row["site_id"])
        scale = (6.0 if row["method"].startswith("helical") else 0.8) * (0.5 if row["spectrum"] == "mono70" else 1.0)
        bias = scale * math.cos(math.radians(45 * row["phi_idx"]) + j)
        assert row["bias_hu"] == pytest.approx(bias, abs=1e-4)
        assert row["rmse_hu"] == pytest.approx(abs(bias), abs=1e-4)
        w = templates_for(SITES[row["site_id"]]).npw
        assert row["score_npw_error"] == pytest.approx(bias * w.sum(), abs=1e-3)
    for row in result["signal_rows"]:
        ratio = 0.6 if row["method"].startswith("helical") else 1.0
        assert row["target_mean_ratio"] == pytest.approx(ratio, abs=1e-4)
        assert row["template_signal_ratio"] == pytest.approx(ratio, abs=1e-4)
        assert row["fwhm_mm"] == pytest.approx(row["truth_fwhm_mm"], abs=1e-3)


# ---------------------------------------------------------------------------
# Pilot
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("auc, contrast", [(0.96, 5.0), (0.95, 10.0), (0.7, 10.0), (0.55, 10.0), (0.54, 15.0)])
def test_contrast_rule(auc, contrast):
    assert pilot_power.recommend_contrast(auc) == contrast


def test_pilot_model_recovers_known_covariance():
    truth = pilot_power.PilotModel(
        np.array([0.0, 0, 0, 0, 6, 6, 9, 9]), np.zeros((8, 8)), np.diag([4.0, 4, 1, 1, 0, 0, 0, 0]),
        9.0 * (0.7 * np.ones((4, 4)) + 0.3 * np.eye(4)), 2.0 * np.ones((4, 4)),
        9.0 * (0.7 * np.ones((4, 4)) + 0.3 * np.eye(4)), 8, 4)
    cube = pilot_power.simulate_cube(truth, 200, np.random.default_rng(17), n_sites=6, n_phases=40)
    model = pilot_power.fit_pilot_model(cube, "score")
    np.testing.assert_allclose(model.h0_within, truth.h0_within, atol=0.5)
    np.testing.assert_allclose(model.h0_cross, truth.h0_cross, atol=0.4)
    np.testing.assert_allclose(np.diag(model.phase_cov)[:4], [4, 4, 1, 1], rtol=0.3)
    np.testing.assert_allclose(model.grand[4:], truth.grand[4:], atol=0.2)
    report = pilot_power.project_precision(truth, n_sim=12, n_boot_check=600)
    widths = [r["half_width_median"] for r in report["rows"]]
    assert widths[0] / widths[1] == pytest.approx(math.sqrt(2), rel=0.1)
    assert widths[1] / widths[2] == pytest.approx(math.sqrt(2), rel=0.1)
    for row in report["rows"]:
        check = row["bootstrap_check"]
        assert check["bootstrap_half_width"] == pytest.approx(check["linearized_half_width"], rel=0.15)


def test_pilot_site_covariance_excludes_shared_h0_noise():
    """Subtracting all H0 noise would bias the H0 and signal blocks by 6 / (8 * 2) = 0.375."""
    eye, zero = np.eye(4), np.zeros((4, 4))
    truth = pilot_power.PilotModel(
        np.zeros(8), np.block([[0.25 * eye, zero], [zero, 0.1 * eye]]), np.zeros((8, 8)),
        9.0 * eye, 6.0 * eye, 9.0 * eye, 8, 12)
    rng = np.random.default_rng(18)
    fits = [pilot_power.fit_pilot_model(
        pilot_power.simulate_cube(truth, 8, rng, n_sites=6, n_phases=2), "score").site_cov for _ in range(2000)]
    np.testing.assert_allclose(np.mean(fits, axis=0), truth.site_cov, atol=0.1)


def test_pilot_report_is_blinded(tmp_path):
    make_cache(tmp_path / "cache", "pilot", n_draws=8)
    out = tmp_path / "out"
    assert pilot_power.main(["--cache-root", str(tmp_path / "cache"), "--out", str(out),
                             "--n-sim", "5", "--n-boot-check", "100"]) == 0
    report = json.loads((out / "pilot_power.json").read_text())
    assert [r["n_draws_per_class_per_phase"] for r in report["precision"]["rows"]] == [32, 64, 128]
    assert not any(method in json.dumps(report["difficulty"]) for method in METHODS4)
    assert "estimate" not in json.dumps(report)
    assert report["difficulty"]["n_h1_complete"] == 32


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

S0, S2 = SITES
SITES6 = (S0, "S1_interpetrous_ant", S2, "S3_lat_cereb_right", "S4_sup_pf_left", "S5_sup_pf_right")
R64, C5S5 = "R64_64row_p1.00_120kVp_2passBHC", "C5S5_320row_s5_p1.00_120kVp_2passBHC"


def fake_report(stage, tag, sites=(S0, S2), protocol=PROTOCOL, phantom="closed_dome"):
    """Report skeleton holding every field that Figure 3 reads."""
    def value(x):
        return {"estimate": x, "ci95_lo": x - 0.004, "ci95_hi": x + 0.004}

    def entry(x):
        return {"pooled": value(x), "within_mean": value(x / 10), "per_site": {s: value(x - 0.01 * i) for i, s in enumerate(sites)}}

    blocks = {}
    for observer, x in (("score_npw", 0.29), ("score_cs", 0.02), ("score_npwe", -0.003)):
        blocks[observer] = {"methods": {m: entry(0.7 + 0.1 * i) for i, m in enumerate(METHODS4)},
                            "contrasts": {inference.contrast_name(a, b): entry(x) for a, b, _ in inference.CONTRASTS}}
    return {"condition": {"stage": stage, "phantom": phantom, "protocol": protocol, "lesion_tag": tag},
            "sites": list(sites), "observers": blocks}


def all_reports():
    """The eight frozen conditions in the order ``list_conditions`` yields them per stage."""
    return [fake_report("eval_p0", "d14_c20_anchor", (S0,)), fake_report("eval_p0", "d6_c10", SITES6),
            fake_report("eval_forbild", "d6_c10", ("F0", "F1"), phantom="forbild"),
            fake_report("eval_64row", "d6_c10", protocol=C5S5), fake_report("eval_64row", "d6_c10", protocol=R64),
            fake_report("eval_factorial", "d14_c10"), fake_report("eval_factorial", "d14_c20", (S2,)),
            fake_report("eval_factorial", "d6_c20")]


EXPECTED_TRANSFER = [
    "Primary (6 mm, +10 HU)", "Anchor (14 mm, +20 HU, S0)", "FORBILD head (6 mm, +10 HU)", "64-row (1.85° cone)",
    "320-row small cone (1.85°)", "Factorial (6 mm, +20 HU)", "Factorial (14 mm, +10 HU)", "Factorial (14 mm, +20 HU)"]


def test_select_primary_prefers_challenge_over_anchor():
    reports = all_reports()
    for order in (reports, reports[::-1]):
        assert figures.select_primary(order)["condition"]["lesion_tag"] == "d6_c10"
    few, many = fake_report("eval_p0", "d5_c10"), fake_report("eval_p0", "d8_c10", SITES6)
    assert figures.select_primary([reports[0], few, many]) is many
    assert figures.select_primary([few, fake_report("eval_p0", "d6_c10")])["condition"]["lesion_tag"] == "d6_c10"
    assert figures.select_primary([fake_report("eval_p0", "d7_c10"), few]) is few
    assert figures.select_primary(reports[:1]) is reports[0]
    with pytest.raises(ValueError, match="eval_p0"):
        figures.select_primary(reports[2:])


def test_condition_labels_and_order():
    reports = all_reports()
    for order in (reports, reports[::-1]):
        ordered = figures._transfer_order(order, reports[1])
        assert [figures._condition_label(r["condition"]) for r in ordered] == EXPECTED_TRANSFER


@pytest.mark.parametrize("values, scale", [
    ((118.6, 9289.0, 107.1, 9246.1, 231.6, 133.5, 195.8, 132.9), "log"),
    ((3.0, 70.0), "log"), ((118.6, 9289.0, -4.0, 133.0), "symlog"),
    ((119.0, 196.0, 133.0), "linear"), ((119.0, 196.0, -4.0), "linear"), ((-4.0, 0.0), "linear")])
def test_variance_axis_scale(values, scale):
    fig, ax = plt.subplots(figsize=(1.4, 1.8))
    ax.plot(values, range(len(values)), "o")
    figures._variance_axis(ax, values)
    fig.canvas.draw()
    assert ax.get_xscale() == scale
    assert ("log scale" in ax.get_xlabel()) == (scale != "linear")
    lo, hi = ax.get_xlim()
    assert lo < min(values) and hi > max(values)
    if scale == "log":
        decades = [t for t in ax.get_xticks() if lo <= t <= hi]
        assert len(decades) >= 2
        assert all(math.log10(t) == pytest.approx(round(math.log10(t))) for t in decades)
        if max(values) > 9000:
            np.testing.assert_allclose(decades, [1e2, 1e3, 1e4])
    plt.close(fig)


def capture(monkeypatch, draw):
    """Figure object that ``draw`` would have saved, rendered once."""
    kept = []
    monkeypatch.setattr(figures, "_save", lambda fig, *_: kept.append(fig) or [])
    draw()
    kept[0].canvas.draw()
    return kept[0]


def assert_text_clear(fig):
    """No visible text leaves the canvas or overlaps other text."""
    renderer = fig.canvas.get_renderer()
    texts = list(fig.texts) + [t for legend in fig.legends for t in legend.get_texts()]
    for ax in fig.axes:
        texts += [ax.xaxis.label, ax.yaxis.label, *ax.texts]
        for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            texts += [t.label1 for t in axis.get_major_ticks() if lo <= t.get_loc() <= hi]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts if t.get_text().strip()]
    for i, (name, box) in enumerate(boxes):
        assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.x1 and box.y1 <= fig.bbox.y1, f"{name!r} is clipped"
        for other, b in boxes[i + 1:]:
            apart = min(box.x1, b.x1) - max(box.x0, b.x0) <= 0.5 or min(box.y1, b.y1) - max(box.y0, b.y0) <= 0.5
            assert apart, f"{name!r} overlaps {other!r}"


EXCHANGE = {f"auc_pooled|{k}": {"estimate": x, "ci95_lo": x - 0.002, "ci95_hi": x + 0.002} for k, x in (
    ("M_W+R_W", 0.70), ("M_W+R_H", 0.70), ("M_H+R_W", 0.999), ("M_H+R_H", 0.995), ("mean_effect_at_R_W", 0.298),
    ("mean_effect_at_R_H", 0.295), ("residual_effect_at_M_W", -0.002), ("residual_effect_at_M_H", -0.004),
    ("interaction", -0.003), ("total_difference", 0.293))}


@pytest.mark.parametrize("n_conditions", [2, 5, 8])
def test_figure3_rows_and_clear_text(monkeypatch, n_conditions):
    reports = all_reports()[:n_conditions]
    fig = capture(monkeypatch, lambda: figures.figure3(
        reports, figures.select_primary(reports), {"exchange": {"statistics": EXCHANGE}}, Path()))
    assert_text_clear(fig)
    _, b, c, _, _, f = fig.axes
    assert [t.get_text().replace("\n", " ") for t in b.get_yticklabels()] == [
        "FS-Hybrid − WFBP (NPW)", "FS-Hybrid − SSP-WFBP (NPW)", "Exact 1-PI − WFBP (NPW)",
        "FS-Hybrid − WFBP (Center-surr.)", "FS-Hybrid − WFBP (NPWE)"]
    assert len(c.get_yticklabels()) == 7
    markers = [line.get_marker() for line in c.lines]
    assert markers.count("o") == markers.count("s") == 7
    labels = [t.get_text() for t in f.get_yticklabels()]
    assert labels == (EXPECTED_TRANSFER if n_conditions == 8 else [x for x in EXPECTED_TRANSFER if x in labels])
    assert len(labels) == n_conditions


def fake_posthoc():
    """Post hoc rows holding every field that panel f reads, plus rows it must ignore."""
    def value(x, prefix=""):
        return {f"{prefix}{k}": v for k, v in (("estimate", x), ("ci95_lo", x - 0.004), ("ci95_hi", x + 0.004))}

    cone = [{"protocol": p, "observer": o, "contrast_name": inference.contrast_name("fs_hybrid", ref), **value(x + dx, "pooled_")}
            for p, x in ((PROTOCOL, 0.267), (C5S5, 0.004), (R64, 0.002)) for o, dx in (("score_npw", 0.0), ("score_cs", 0.5))
            for ref in ("helical_wfbp", "helical_wfbp_ssp_matched")]
    cells = {(6.0, 10.0): 0.267, (6.0, 20.0): 0.100, (14.0, 10.0): 0.248, (14.0, 20.0): 0.084}
    joint = [{"observer": "score_npw", "scope": scope, "quantity": "cell", "diameter_mm": d, "contrast_hu": c, **value(x + dx)}
             for scope, dx in (("site_mean", 0.5), ("pooled_sites", 0.0)) for (d, c), x in cells.items()]
    joint.append({"observer": "score_npw", "scope": "pooled_sites", "quantity": "contrast_main_effect",
                  "diameter_mm": None, "contrast_hu": None, **value(-0.16)})
    return {"posthoc_matched_cone": cone, "posthoc_factorial_joint": joint}


def test_figure3_transfer_panel_uses_consistent_sites(monkeypatch):
    for reports in (all_reports(), all_reports()[::-1]):
        fig = capture(monkeypatch, lambda: figures.figure3(
            reports, figures.select_primary(reports), {"exchange": {"statistics": EXCHANGE}}, Path(), fake_posthoc()))
        assert_text_clear(fig)
        ax = fig.axes[5]
        assert "Transfer & factorial controls (NPW)" in [t.get_text() for t in fig.texts]
        assert [t.get_text() for t in ax.get_yticklabels()] == [
            "Primary (6 sites, 6 mm, +10 HU)", "Primary (S0 & S2, 6 mm, +10 HU)", "FORBILD head (2 sites, 6 mm, +10 HU)",
            "64-row (1.85° cone, S0 & S2)", "320-row small cone (1.85°, S0 & S2)", "Factorial (S0 & S2, 6 mm, +20 HU)",
            "Factorial (S0 & S2, 14 mm, +10 HU)", "Factorial (S0 & S2, 14 mm, +20 HU)"]
        points = sorted((line.get_ydata()[0], line.get_xdata()[0]) for line in ax.lines if line.get_marker() == "o")
        np.testing.assert_allclose(points, list(enumerate((0.29, 0.267, 0.29, 0.002, 0.004, 0.100, 0.248, 0.084))))
        divider, = [line for line in ax.lines if line.get_gid() == "group-divider"]
        assert list(divider.get_ydata()) == [4.5, 4.5]


# ---------------------------------------------------------------------------
# Post hoc score analyses
# ---------------------------------------------------------------------------

FINAL = STUDY / "results"


def posthoc_inputs(root, n_boot, n_draws=10):
    """Reports and mechanism tables of a synthetic study with the frozen factorial layout."""
    make_cache(root, "eval_p0", n_draws=n_draws, uniform=False,
               sites={**SITES, "S1_interpetrous_ant": (8.0, -30.0, -10.0)},
               lesions={S0: ("d6_c10", "d14_c20_anchor"), S2: ("d6_c10",), "S1_interpetrous_ant": ("d6_c10",)})
    make_cache(root, "eval_64row", n_draws=n_draws, seed=3, uniform=False, protocol=R64, tag="d6_c10")
    make_cache(root, "eval_factorial", n_draws=n_draws, seed=2, uniform=False,
               lesions={S0: ("d6_c20", "d14_c10"), S2: ("d6_c20", "d14_c10", "d14_c20")})
    pairs, results = [], []
    for stage in ("eval_p0", "eval_64row", "eval_factorial"):
        table = observers.score_stage(root, stage)
        pairs += [(table, inference.run_inference(table, c, n_boot=n_boot)) for c in inference.list_conditions(table)]
        results += [{"condition": {"stage": stage, "phantom": cache.phantom, "protocol": cache.protocol, "lesion_tag": tag},
                     "geometry": mechanism.analyse_geometry(cache, tag)}
                    for cache in observers.open_stage(root, stage) for tag in cache.targets]
    return pairs, results


@pytest.fixture(scope="module")
def posthoc_study(tmp_path_factory):
    pairs, results = posthoc_inputs(tmp_path_factory.mktemp("posthoc"), n_boot=80)
    return pairs, results, posthoc.run_posthoc(pairs, results)


def test_counterfactual_shifts_both_classes_by_the_noiseless_offset(posthoc_study):
    pairs, results, tables = posthoc_study
    rows = {r["variant"]: r for r in tables["posthoc_h0_counterfactual"]}
    assert list(rows) == ["native_wfbp", "native_fshybrid", "wfbp_with_fshybrid_h0_offset", "wfbp_self_centered",
                          "fshybrid_self_centered"]
    table, report = next((t, r) for t, r in pairs if r["condition"]["lesion_tag"] == "d6_c10")
    cube = inference.build_cube(table, report["condition"])
    result = next(r for r in results if r["condition"] == report["condition"])
    # Synthetic backgrounds are uniform, so the offset is bias * sum(w).
    offset = {}
    for method, amplitude in (("helical_wfbp", 6.0), ("fs_hybrid", 0.8)):
        expected = [amplitude * math.cos(math.radians(45 * p) + list((S0, S2, "S1_interpetrous_ant")).index(s))
                    * templates_for({**SITES, "S1_interpetrous_ant": (8.0, -30.0, -10.0)}[s]).npw.sum()
                    for p in cube.phases for s in cube.sites]
        offset[method] = posthoc.noiseless_h0_scores(result, cube, method)
        np.testing.assert_allclose(offset[method], expected, rtol=1e-5, atol=1e-5)

    def auc(method, shift):
        return inference.auc_bruteforce(*(cube.flat(c, "score_npw", method) + shift[:, None] for c in ("H1", "H0")))

    w, h = offset["helical_wfbp"], offset["fs_hybrid"]
    for name, expected in (("native_wfbp", auc("helical_wfbp", 0 * w)), ("wfbp_with_fshybrid_h0_offset", auc("helical_wfbp", h - w)),
                           ("wfbp_self_centered", auc("helical_wfbp", -w)), ("fshybrid_self_centered", auc("fs_hybrid", -h))):
        assert rows[name]["auc_pooled_estimate"] == pytest.approx(expected, abs=1e-12)
    # Native rows repeat the main report, including its interval and the paired difference.
    block = report["observers"]["score_npw"]
    for key in ("estimate", "ci95_lo", "ci95_hi"):
        assert rows["native_wfbp"][f"auc_pooled_{key}"] == block["methods"]["helical_wfbp"]["pooled"][key]
        assert rows["native_fshybrid"][f"minus_native_wfbp_{key}"] == pytest.approx(
            block["contrasts"]["fs_hybrid - helical_wfbp"]["pooled"][key], abs=1e-12)
        assert rows["native_wfbp"][f"minus_native_wfbp_{key}"] == 0
    impure = json.loads(json.dumps(result))
    impure["geometry"]["h0_rows"] = [{**r, "pure_background_fraction": 0.9} for r in impure["geometry"]["h0_rows"]]
    with pytest.raises(ValueError, match="pure background"):
        posthoc.noiseless_h0_scores(impure, cube, "fs_hybrid")


def test_weighted_moments_equal_repeated_samples():
    rng = np.random.default_rng(4)
    scores, weights = rng.normal(-400, 10, (3, 9)), rng.integers(0, 4, (5, 3, 9)).astype(np.float32)
    scores[1, 2], weights[:, 1, 2] = np.nan, 0  # missing image
    weights[0, 0] = 0
    weights[0, 0, 4] = 1  # a single draw has no variance
    mean, variance = posthoc.weighted_moments(scores, weights)
    assert np.isnan(mean[0, 0]) and np.isnan(variance[0, 0])
    for b, g in np.argwhere(weights.sum(axis=2) > 1):
        sample = np.repeat(np.nan_to_num(scores[g]), weights[b, g].astype(int))
        assert mean[b, g] == pytest.approx(sample.mean(), rel=1e-12)
        assert variance[b, g] == pytest.approx(sample.var(ddof=1), rel=1e-9)


def test_dprime_is_shift_invariant_and_does_not_saturate():
    rng = np.random.default_rng(5)
    s0, shift = rng.normal(0, 2, (20, 200)), rng.normal(0, 100, (20, 1))
    ones = np.ones((1, 20, 200), dtype=np.float32)
    for separation in (3.0, 12.0):
        s1 = rng.normal(2 * separation, 2, (20, 200))
        d = posthoc.dprime_within(s0, ones, s1, ones)["dprime"][0]
        assert d == pytest.approx(separation, rel=0.05)
        assert posthoc.dprime_within(s0 + shift, ones, s1 + shift, ones)["dprime"][0] == pytest.approx(d, rel=1e-10)
        expected = (s1.mean(1) - s0.mean(1)).mean() / math.sqrt(np.mean((s1.var(1, ddof=1) + s0.var(1, ddof=1)) / 2))
        assert d == pytest.approx(expected, rel=1e-12)


def test_dprime_table_covers_all_conditions_and_pairs(posthoc_study):
    pairs, _, tables = posthoc_study
    rows = tables["posthoc_dprime_within"]
    assert len(rows) == len(pairs) * 3 * (4 + 2)
    for i in range(0, len(rows), 6):
        *methods, difference, ratio = rows[i:i + 6]
        value = {r["name"]: r["estimate"] for r in methods}
        assert tuple(value) == METHODS4
        assert (difference["kind"], ratio["kind"]) == ("difference", "ratio")
        assert difference["estimate"] == pytest.approx(value["fs_hybrid"] - value["helical_wfbp"], rel=1e-12)
        assert ratio["estimate"] == pytest.approx(value["fs_hybrid"] / value["helical_wfbp"], rel=1e-12)
        assert all(r["ci95_lo"] < r["ci95_hi"] and r["n_valid_replicates"] == 80 for r in rows[i:i + 6])
        assert all(r["estimate"] == pytest.approx(r["mean_signal"] / r["rms_within_sd"]) for r in methods)


def test_matched_cone_compares_the_same_sites(posthoc_study):
    pairs, results, tables = posthoc_study
    rows = tables["posthoc_matched_cone"]
    assert [(r["stage"], r["cone_angle_deg"]) for r in rows[::6]] == [("eval_p0", 9.17), ("eval_64row", 1.85)]
    assert len(rows) == 12
    for row in rows:
        table, report = next((t, r) for t, r in pairs if all(r["condition"][k] == row[k] for k in r["condition"]))
        cube = inference.build_cube({c: v[np.isin(table["site_id"], (S0, S2))] for c, v in table.items()}, report["condition"])
        assert cube.sites == [S0, S2]
        reference = row["contrast_name"].split(" - ")[1]
        aucs = []
        for label, method in (("fshybrid", "fs_hybrid"), ("reference", reference)):
            scores = {c: cube.flat(c, row["observer"], method) for c in ("H0", "H1")}
            aucs.append(inference.auc_rank(scores["H1"], scores["H0"]))
            assert row[f"{label}_pooled_auc"] == pytest.approx(aucs[-1], abs=1e-12)
            expected = inference.variance_decomposition(
                scores["H0"].reshape(cube.v0.shape), cube.v0, linked=True)["between_corrected_linked"]
            assert row[f"{label}_h0_var_between_corrected_linked"] == pytest.approx(expected, rel=1e-12)
        assert row["pooled_estimate"] == pytest.approx(aucs[0] - aucs[1], abs=1e-12)
        assert row["pooled_ci95_lo"] <= row["pooled_ci95_hi"]
    wide_only = [p for p in pairs if p[1]["condition"]["stage"] != "eval_64row"]
    assert "posthoc_matched_cone" not in posthoc.run_posthoc(wide_only, results)


def test_factorial_joint_shares_families_and_joins_both_sites(posthoc_study):
    pairs, results, tables = posthoc_study
    cubes, families = posthoc.factorial_cubes(pairs)
    assert list(cubes) == [(6.0, 10.0), (6.0, 20.0), (14.0, 10.0), (14.0, 20.0)]
    assert cubes[14.0, 20.0].condition == {S0: "eval_p0:d14_c20_anchor", S2: "eval_factorial:d14_c20"}
    weights = next(posthoc.joint_weights(cubes, families, 40, seed=1))
    by_site = {(cell, s, c): weights[cell][c].reshape(40, 2, 2, 10)[:, :, s] for cell in cubes for s in (0, 1) for c in (0, 1)}
    assert all(np.all(w.sum(axis=2) == 10) for w in by_site.values())
    same = [(a, b) for a in by_site for b in by_site if a < b and np.array_equal(by_site[a], by_site[b])]
    # Lesion-free scans are shared by all strata of one stage and by nothing else.
    stage = {key: cubes[key[0]].condition[(S0, S2)[key[1]]].split(":")[0] for key in by_site}
    assert same == [(a, b) for a in by_site for b in by_site
                    if a < b and a[2] == b[2] == 0 and stage[a] == stage[b]]

    rows = tables["posthoc_factorial_joint"]
    assert len(rows) == 3 * 2 * (4 + 3)
    per_site = {(r["site_id"], r["diameter_mm"], r["contrast_hu"], r["observer"]): r for r in reproduce.factorial_rows(pairs)}
    for i in range(0, len(rows), 7):
        *cells, contrast, diameter, interaction = rows[i:i + 7]
        value = {(r["diameter_mm"], r["contrast_hu"]): r["estimate"] for r in cells}
        low, high = value[6, 20] - value[6, 10], value[14, 20] - value[14, 10]
        assert contrast["estimate"] == pytest.approx((low + high) / 2, abs=1e-12)
        assert diameter["estimate"] == pytest.approx(
            (value[14, 10] - value[6, 10] + value[14, 20] - value[6, 20]) / 2, abs=1e-12)
        assert interaction["estimate"] == pytest.approx(high - low, abs=1e-12)
        assert all(r["ci95_lo"] <= r["ci95_hi"] for r in rows[i:i + 7])
        for row in cells:
            cell = row["diameter_mm"], row["contrast_hu"]
            if row["scope"] == "site_mean":
                expected = np.mean([per_site[(s, *cell, row["observer"])]["pooled_estimate"] for s in (S0, S2)])
            else:
                expected = np.subtract(*(inference.auc_rank(*(cubes[cell].flat(c, row["observer"], m) for c in ("H1", "H0")))
                                         for m in ("fs_hybrid", "helical_wfbp")))
            assert row["estimate"] == pytest.approx(expected, abs=1e-12)
    # An incomplete design yields no table instead of a site-inconsistent one.
    partial = [p for p in pairs if p[1]["condition"]["lesion_tag"] != "d14_c20_anchor"]
    partial = [({c: v[t["lesion_tag"] != "d14_c20_anchor"] for c, v in t.items()}, r) for t, r in partial]
    assert posthoc.factorial_joint_rows(partial) == []


def test_posthoc_point_estimates_on_frozen_scores():
    """Independently computed reference values."""
    pairs = []
    for stage in ("eval_p0", "eval_forbild", "eval_64row", "eval_factorial"):
        table = observers.read_score_table(FINAL / "scores" / f"scores_{stage}.csv")
        pairs += [(table, inference.run_inference(table, c, n_boot=2)) for c in inference.list_conditions(table)]
    tables = posthoc.run_posthoc(pairs, json.loads((FINAL / "mechanism_summary.json").read_text())["conditions"])
    auc = {(r["stage"], r["variant"]): round(r["auc_pooled_estimate"], 4) for r in tables["posthoc_h0_counterfactual"]}
    assert [auc["eval_p0", k] for k in ("native_wfbp", "wfbp_with_fshybrid_h0_offset", "wfbp_self_centered",
                                        "fshybrid_self_centered")] == [0.7011, 0.9987, 0.9999, 0.9992]
    assert [auc["eval_forbild", k] for k in ("native_wfbp", "wfbp_with_fshybrid_h0_offset")] == [0.7292, 0.9949]
    dprime = {(r["stage"], r["protocol"], r["name"]): r["estimate"] for r in tables["posthoc_dprime_within"]
              if r["observer"] == "score_npw" and r["lesion_tag"] == "d6_c10"}
    for stage, protocol, wfbp, hybrid in (("eval_p0", PROTOCOL, 5.90, 4.69), ("eval_forbild", PROTOCOL, 3.77, 2.95),
                                          ("eval_64row", R64, 5.74, 4.51), ("eval_64row", C5S5, 5.45, 4.38)):
        assert round(dprime[stage, protocol, "helical_wfbp"], 2) == wfbp
        assert round(dprime[stage, protocol, "fs_hybrid"], 2) == hybrid
    cone = {r["protocol"]: r for r in tables["posthoc_matched_cone"]
            if r["observer"] == "score_npw" and r["contrast_name"] == "fs_hybrid - helical_wfbp"}
    assert [round(cone[p]["pooled_estimate"], 4) for p in (PROTOCOL, R64, C5S5)] == [0.2669, 0.0021, 0.0039]
    assert [round(cone[p]["reference_h0_var_between_corrected_linked"]) for p in (PROTOCOL, R64, C5S5)] == [4986, 130, 184]
    effects = {r["quantity"]: round(r["estimate"], 4) for r in tables["posthoc_factorial_joint"]
               if r["observer"] == "score_npw" and r["scope"] == "site_mean" and r["quantity"] != "cell"}
    assert effects == {"contrast_main_effect": -0.1643, "diameter_main_effect": -0.0174, "size_by_contrast_interaction": 0.0036}


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

def test_factorial_summary_is_matched_and_reproducible(tmp_path):
    cache = tmp_path / "cache"
    make_cache(cache, "eval_p0", n_draws=10, lesions={S0: ("d6_c10", "d14_c20_anchor"), S2: ("d6_c10",)})
    make_cache(cache, "eval_factorial", n_draws=10, seed=2, uniform=False,
               lesions={S0: ("d6_c20", "d14_c10"), S2: ("d6_c20", "d14_c10", "d14_c20")})
    make_cache(cache, "eval_64row", n_draws=10, seed=3, uniform=False, protocol=R64, tag="d6_c10")
    args = ["--cache-root", str(cache), "--n-boot", "60", "--n-boot-exchange", "4"]
    first, second = tmp_path / "a", tmp_path / "b"
    assert reproduce.main([*args, "--out", str(first)]) == 0
    files = json.loads((first / reproduce.MANIFEST).read_text())["files"]
    assert {"factorial_summary.csv", "posthoc_h0_counterfactual.csv", "posthoc_dprime_within.csv",
            "posthoc_matched_cone.csv", "posthoc_factorial_joint.csv"} <= set(files)
    with (first / "factorial_summary.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == reproduce.FACTORIAL_COLUMNS
    source = {(S0, 6, 10): ("eval_p0", "d6_c10"), (S0, 6, 20): ("eval_factorial", "d6_c20"),
              (S0, 14, 10): ("eval_factorial", "d14_c10"), (S0, 14, 20): ("eval_p0", "d14_c20_anchor"),
              (S2, 6, 10): ("eval_p0", "d6_c10"), (S2, 6, 20): ("eval_factorial", "d6_c20"),
              (S2, 14, 10): ("eval_factorial", "d14_c10"), (S2, 14, 20): ("eval_factorial", "d14_c20")}
    assert [((r["site_id"], float(r["diameter_mm"]), float(r["contrast_hu"])), r["observer"]) for r in rows] == [
        (cell, o) for cell in source for o in ("score_npw", "score_cs", "score_npwe")]
    reports = {(r["condition"]["stage"], r["condition"]["lesion_tag"]): r
               for r in json.loads((first / "inference_summary.json").read_text())["conditions"]}
    name = "fs_hybrid - helical_wfbp"
    for row in rows:
        key = (row["source_stage"], row["lesion_tag"])
        assert key == source[row["site_id"], float(row["diameter_mm"]), float(row["contrast_hu"])]
        report, site = reports[key], row["site_id"]
        block = report["observers"][row["observer"]]
        assert row["contrast_name"] == name
        for k in ("estimate", "ci95_lo", "ci95_hi"):
            assert float(row[f"pooled_{k}"]) == block["contrasts"][name]["per_site"][site][k]
            if len(report["sites"]) == 1:  # the report's own within-stratum interval covers the same strata
                assert float(row[f"within_{k}"]) == pytest.approx(block["contrasts"][name]["within_mean"][k], abs=1e-12)
        aucs = {m: np.mean([s["auc"] for s in block["methods"][m]["within_per_stratum"] if s["site_id"] == site])
                for m in ("fs_hybrid", "helical_wfbp")}
        assert float(row["within_estimate"]) == pytest.approx(aucs["fs_hybrid"] - aucs["helical_wfbp"], abs=1e-12)
        assert float(row["within_ci95_lo"]) <= float(row["within_ci95_hi"])
        assert float(row["fshybrid_pooled_auc"]) - float(row["wfbp_pooled_auc"]) == pytest.approx(
            float(row["pooled_estimate"]), abs=1e-12)
    # Cached scores alone, given in any order, reproduce the same bytes.
    scores = [str(p) for p in sorted((first / "scores").glob("*.csv"))[::-1]]
    assert reproduce.main(["--scores", *scores, "--mechanism-json", str(first / "mechanism_summary.json"),
                           "--n-boot", "60", "--out", str(second), "--verify-against", str(first)]) == 0
    assert (second / "factorial_summary.csv").read_bytes() == (first / "factorial_summary.csv").read_bytes()
    # Without the factorial stage there is nothing to join.
    p0 = [s for s in scores if "eval_p0" in s]
    assert reproduce.main(["--scores", *p0, "--n-boot", "20", "--out", str(tmp_path / "c")]) == 0
    assert not (tmp_path / "c" / "factorial_summary.csv").exists()


def test_reproduce_end_to_end_is_deterministic(tmp_path):
    cache = tmp_path / "cache"
    make_cache(cache, "eval_p0", n_draws=10)
    make_cache(cache, "eval_forbild", phantom="forbild", sites={"F0": (0.0, -34.0, -10.0)}, n_draws=10, uniform=False)
    args = ["--cache-root", str(cache), "--n-boot", "60", "--n-boot-exchange", "6"]
    first, second, third = (tmp_path / n for n in ("a", "b", "c"))
    assert reproduce.main([*args, "--out", str(first)]) == 0
    for stem in figures.FIGURE_STEMS:
        assert (first / "figures" / f"{stem}.pdf").read_bytes()[:5] == b"%PDF-"
        assert (first / "figures" / f"{stem}.png").stat().st_size > 20_000
    # A second run from raw caches must match the first run's hashes.
    assert reproduce.main([*args, "--out", str(second), "--verify-against", str(first)]) == 0
    # So must a run that only sees the cached scores and mechanism summary.
    scores = [str(p) for p in sorted((first / "scores").glob("*.csv"))]
    assert reproduce.main(["--scores", *scores, "--mechanism-json", str(first / "mechanism_summary.json"),
                           "--n-boot", "60", "--out", str(third), "--verify-against", str(first)]) == 0
    manifest = json.loads((second / "reproduce_manifest.json").read_text())
    (first / "inference_summary.json").write_text("{}")
    manifest["files"]["inference_summary.json"] = "0" * 64
    (first / "reproduce_manifest.json").write_text(json.dumps(manifest))
    assert reproduce.main([*args, "--out", str(tmp_path / "d"), "--verify-against", str(first)]) == 1
