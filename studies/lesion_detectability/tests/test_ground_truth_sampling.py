"""Ground truth of selected slices against the contiguous grid and against independent anatomy.

    pytest -q -s studies/lesion_detectability/tests/test_ground_truth_sampling.py

An early figure file sampled two Closed-Dome slices in one call, and their 12 mm separation became
the averaging depth. The landmark positions below are typed in from the phantom definition and from the
original ``HeadPhantom.pha`` (cm there, mm here); they do not read the phantom objects under test.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))

from forward_recon import fp32_verification_and_qual as V  # noqa: E402
from forward_recon import sites as S  # noqa: E402

import research.forbild_head_3d as F3D  # noqa: E402
import research.head_cone_beam as H  # noqa: E402

# Two displayed or otherwise separated planes of each phantom
PLANES = {"closed_dome": (-10.125, 1.875), "forbild": (11.625, -12.375)}
BRAIN, AIR, BONE = {"closed_dome": 35.0, "forbild": 50.0}, -1000.0, 1593.5442
# The same voxel gets the same 64 sample points in every mode, so nothing but the batch layout differs.
TOL_HU = 0.0


@pytest.fixture(scope="module")
def physics() -> H.PhysicsModel:
    return H.build_physics_model()


def thinned_axes(phantom: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All slices and every fourth row and column: the whole head at a sixteenth of the cost."""
    z, y, x = S.volume_axes(phantom)
    return z, y[1::4], x[1::4]


def at(image: np.ndarray, y: np.ndarray, x: np.ndarray, x_mm: float, y_mm: float) -> float:
    """HU of the voxel nearest to a point."""
    return float(image[np.argmin(np.abs(y - y_mm)), np.argmin(np.abs(x - x_mm))])


# ---------------------------------------------------------------------------
# Same planes, four ways of asking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phantom", list(PLANES))
def test_selected_planes_equal_the_contiguous_grid(phantom, physics):
    z, y, x = thinned_axes(phantom)
    a, b = (int(np.flatnonzero(z == v)[0]) for v in PLANES[phantom])  # both are voxel centres
    gt = lambda rows: S.ground_truth_hu(phantom, z[rows], y, x, physics)  # noqa: E731
    lo, hi = min(a, b), max(a, b)
    slab = gt(np.arange(lo, hi + 1))
    modes = {"contiguous": slab[[a - lo, b - lo]], "separately": np.concatenate([gt([a]), gt([b])]),
             "together": gt([a, b]), "reversed": gt([b, a])[::-1]}
    worst = {name: float(np.abs(v.astype(np.float64) - modes["contiguous"]).max()) for name, v in modes.items()}
    print(f"\n{phantom} z={PLANES[phantom]} slab of {len(slab)} slices, max |dHU|: {worst}")
    assert max(worst.values()) <= TOL_HU
    assert np.abs(modes["together"][0] - modes["together"][1]).max() > 100.0  # the planes do differ


@pytest.mark.parametrize("phantom", list(PLANES))
def test_selected_rows_and_columns_equal_a_contiguous_block(phantom, physics):
    z, y, x = S.volume_axes(phantom)
    first_row = {"closed_dome": 90, "forbild": 220}[phantom]  # left petrous bone; left eye and orbital bone
    iz, iy, ix = np.flatnonzero(z == PLANES[phantom][0]), np.arange(first_row, first_row + 50), np.arange(100, 150)
    block = S.ground_truth_hu(phantom, z[iz], y[iy], x[ix], physics)
    picked = S.ground_truth_hu(phantom, z[iz], y[iy[::7]], x[ix[[3, 40]]], physics)
    assert np.ptp(block) > 0.0 and np.array_equal(picked, block[:, ::7][:, :, [3, 40]])


def test_forbild_agrees_with_the_full_grid_evaluator(physics):
    """``eval_forbild_ground_truth`` builds its own contiguous grid from an explicit spacing."""
    z, y, x = S.volume_axes("forbild")
    full = F3D.eval_forbild_ground_truth(S.forbild_h0(), physics, volume_shape=(34, 352, 352), voxel_spacing_zyx=(0.75,) * 3, sub=1)[1]
    z34 = 0.75 * (np.arange(34) - 16.5)
    rows = [int(np.flatnonzero(z34 == v)[0]) for v in PLANES["forbild"]]
    assert np.array_equal(S.ground_truth_hu("forbild", np.array(PLANES["forbild"]), y, x, physics, sub=1), full[rows])


def test_lesion_contrast_of_selected_planes(physics):
    """Target minus background is the analytic sphere on its own slices and nothing elsewhere."""
    for site_id in ("S0_interpetrous_anchor", "F0_skullbase_left", "F1_skullbase_right"):
        site = S.SITES[site_id]
        p = S.patch_index(site.center_xyz_mm, site.phantom)
        z = np.array([p.z_mm[2], p.z_mm[2] + 12.0])
        h0 = S.ground_truth_hu(site.phantom, z, p.y_mm, p.x_mm, physics)
        h1 = S.ground_truth_hu(site.phantom, z, p.y_mm, p.x_mm, physics, center=site.center_xyz_mm, lesion=S.Lesion(6.0, 10.0))
        diff = h1.astype(np.float64) - h0
        c, r = site.center_xyz_mm[2], 3.0
        slab = lambda t: math.pi * (r * r * t - t ** 3 / 3)  # noqa: E731 - sphere volume below height t
        want = 10.0 * (slab(z[0] + 0.375 - c) - slab(z[0] - 0.375 - c))
        assert diff[0].sum() * 0.75 ** 3 == pytest.approx(want, rel=0.02)
        assert diff[0].max() == pytest.approx(10.0, abs=1e-2) and np.all(h0[0] == h0[0, 0, 0])
        assert not diff[1].any()


# ---------------------------------------------------------------------------
# Closed-Dome landmarks
# ---------------------------------------------------------------------------


def closed_dome_planes(physics, *z_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _, y, x = S.volume_axes("closed_dome")
    return S.ground_truth_hu("closed_dome", np.array(z_mm), y, x, physics), y, x


def test_closed_dome_sinus_and_petrous_bone_by_height(physics):
    (low, minus10, plus2), y, x = closed_dome_planes(physics, -19.875, -10.125, 1.875)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    inside = lambda z, m: (xx / (73 - m)) ** 2 + (yy / (83 - m)) ** 2 + (z / 65) ** 2 < 1.0  # noqa: E731 - brain cavity

    # Sphenoid sinus: centre (0, 36, -20), semi-axes (12, 8.5, 8.5), top at z = -11.5 mm
    sinus = (xx / 12) ** 2 + ((yy - 36) / 8.5) ** 2 < 1.5
    assert at(low, y, x, 0, 36) == AIR
    air_mm2 = ((BRAIN["closed_dome"] - low[sinus]) / (BRAIN["closed_dome"] - AIR)).sum() * 0.75 ** 2
    assert air_mm2 == pytest.approx(math.pi * 12 * 8.5 * (1 - (0.125 / 8.5) ** 2), rel=0.01)
    assert -10.125 - 0.375 > -20 + 8.5
    assert np.abs(minus10[sinus] - 35.0).max() < 1e-3  # plain brain, no sinus air
    assert (minus10[inside(-10.125, 1)] > 34.9).all()  # and no air anywhere in the brain

    # Petrous bones: centres (+-36, -14, -12), semi-axes (26, 10.5, 11.5), yaw +-28, pitch +-18 degrees
    assert at(minus10, y, x, -36, -14) == pytest.approx(BONE, abs=1e-3) == at(minus10, y, x, 36, -14)
    p = math.radians(18.0)
    top = -12 + math.hypot(10.5 * math.sin(p), 11.5 * math.cos(p))  # the long axis stays in the axial plane
    assert top == pytest.approx(-0.592, abs=1e-3) and top < 1.875 - 0.375
    assert np.abs(plus2[inside(1.875, 1)] - 35.0).max() < 1e-3  # only brain inside the skull


def test_closed_dome_skull_cross_sections(physics):
    """Outer and inner skull outlines at both displayed heights from the ellipse area formula."""
    planes, _, _ = closed_dome_planes(physics, *PLANES["closed_dome"])
    vault = float(planes[1].max())  # full vault voxels, the only bone at z = +2 mm
    for z, image in zip(PLANES["closed_dome"], planes):
        area = lambda a, b, c: math.pi * a * b * (1 - (z * z + 0.75 ** 2 / 12) / c ** 2)  # noqa: E731,B023 - mean over the voxel depth
        head = image.astype(np.float64) + 1000.0
        if z == PLANES["closed_dome"][1]:
            mass = area(73, 83, 65) * 1035.0 + (area(80, 90, 72) - area(73, 83, 65)) * (vault + 1000.0)
            assert head.sum() * 0.75 ** 2 == pytest.approx(mass, rel=2e-4)
        assert (head > 0).sum() * 0.75 ** 2 == pytest.approx(area(80, 90, 72), rel=0.02)


def test_twelve_mm_depth_is_what_the_v20_file_contains(physics):
    """The defect itself, as a fixed reference: only the averaging depth separates it from the truth."""
    _, y, x = S.volume_axes("closed_dome")
    z = np.array(PLANES["closed_dome"])
    thick = H.eval_phantom_ground_truth(S.closed_dome_h0(), z, y, x, physics, voxel_spacing_zyx=(12.0, 0.75, 0.75))[1]
    thin = S.ground_truth_hu("closed_dome", z, y, x, physics)
    assert at(thick[0], y, x, 0, 36) == pytest.approx(-482.5, abs=0.01) and at(thin[0], y, x, 0, 36) == pytest.approx(35.0, abs=1e-3)
    assert at(thick[1], y, x, 36, -14) == pytest.approx(424.636, abs=0.01) and at(thin[1], y, x, 36, -14) == pytest.approx(35.0, abs=1e-3)
    gray = [np.round(255 * np.clip((v + 20) / 120, 0, 1)) for v in (thick, thin)]
    assert (gray[0] != gray[1]).sum() > 3000


def test_uniform_brain_region_is_flat(physics):
    """Noise-power slices are 3 mm apart; each is one 0.75 mm voxel thick."""
    z, y, x = S.volume_axes("closed_dome")
    ub = S.uniform_brain_index()
    yy, xx = y[ub.iy0:ub.iy0 + S.NPS_N], x[ub.ix0:ub.ix0 + S.NPS_N]
    gapped = S.ground_truth_hu("closed_dome", z[list(ub.iz)], yy, xx, physics)
    slab = S.ground_truth_hu("closed_dome", z[ub.iz[0]:ub.iz[-1] + 1], yy, xx, physics)
    assert np.diff(z[list(ub.iz)]).tolist() == [3.0] * 5
    assert np.array_equal(gapped, slab[[i - ub.iz[0] for i in ub.iz]])
    # 1.035 is not a binary fraction: the flat value is 34.999966 HU in float32
    assert np.unique(gapped).size == 1 and abs(float(gapped.flat[0]) - 35.0) < 1e-4


# ---------------------------------------------------------------------------
# FORBILD landmarks (HeadPhantom.pha)
# ---------------------------------------------------------------------------


def test_forbild_landmarks_by_height(physics):
    _, y, x = S.volume_axes("forbild")
    z = np.array([11.625, 0.375, -12.375])
    high, mid, low = S.ground_truth_hu("forbild", z, y, x, physics)
    hu = lambda image, px, py: at(image, y, x, px, py)  # noqa: E731
    flat = lambda v: pytest.approx(v, abs=1e-3)  # noqa: E731

    for image in (high, low):
        assert hu(image, -10, 84) == hu(image, 10, 84) == AIR  # "7" frontal sinus, centre (0, 84, 0): +y is anterior
        assert hu(image, 0, -36) == flat(45.0)  # "12" ventricle, density 1.045
        assert hu(image, 0, -108) == flat(50.0)  # above and below the protuberance: brain
        assert hu(image, -10.8, -90) == hu(image, 10.8, -90) == flat(50.0)  # 4 mm spheres end at |z| = 4 mm
        assert hu(image, 93, 0) == flat(BONE)  # skull "5" minus "6", between x = 90 and 96 mm
        assert hu(image, 130, 0) == AIR
    # "15" midline bone plate in the sinus, |x| <= 2 mm, centre y = 96, tilted backwards with height
    assert hu(high, 0, 90) == flat(BONE) and hu(low, 0, 90) == AIR
    for sx in (-1, 1):
        # "1", "2" eyes: centre z = +8.72, r = 20, lower edge at -11.28 mm
        assert hu(high, 47 * sx, 43) == flat(60.0) and hu(low, 47 * sx, 43) == flat(50.0)
        # "10", "11" orbital bones: -30 <= z <= +10 mm
        assert hu(low, 43 * sx, 68) == flat(BONE) and hu(high, 43 * sx, 68) != flat(BONE)
        # "8", "9" skull-base bones, centre (+-19, 54, 0)
        assert hu(mid, 19 * sx, 54) == flat(BONE)
    assert (hu(mid, -10.8, -90), hu(mid, 10.8, -90)) == (flat(52.5), flat(47.5))  # "3", "4": left and right differ
    assert hu(mid, 0, -108) == flat(BONE)  # "16", "17" internal occipital protuberance, |z| <= 7 mm
    assert hu(mid, 63.9, -63.9) == flat(55.0) and hu(mid, -63.9, -63.9) == flat(50.0)  # "13" subdural, +x side only
    # Temporal bone for x > 0 only: centre (91, 0, 0), semi-axes (42, 18, 18). (85, 12) lies between the air bubbles
    # of the inner ear; the bubble layer centred at z = 10.4 mm cuts the voxel at (75, 0) on the upper slice.
    for image in (high, low):
        assert hu(image, 85, 12) == flat(BONE) and hu(image, -60, 0) == hu(image, -85, 12) == flat(50.0)
    assert -900.0 < hu(high, 75, 0) < 1500.0 and hu(low, 75, 0) == flat(BONE)


# ---------------------------------------------------------------------------
# The figure file
# ---------------------------------------------------------------------------


def test_figure_truth_uses_one_voxel_depth(physics):
    """``truth_slices`` is the call that wrote the Figure 1 and Figure S1 ground truth."""
    site, lesion = S.ANCHOR
    out = V.truth_slices("closed_dome", physics)
    z, y, x = (out[f"closed_dome__{a}_mm"] for a in "zyx")
    assert z.tolist() == list(PLANES["closed_dome"])
    for i in range(2):
        assert np.array_equal(out["closed_dome__truth_h0"][i], S.ground_truth_hu("closed_dome", z[i:i + 1], y, x, physics)[0])
    diff = out[f"closed_dome__truth_h1__{site.site_id}__{lesion.lesion_tag}"] - out["closed_dome__truth_h0"]
    assert at(diff[0], y, x, 0, -34) == pytest.approx(20.0, abs=1e-2) and not diff[1].any()


def test_rebuild_keeps_reconstructions_and_adds_matched_patches(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    monkeypatch.setattr(S, "ground_truth_hu", lambda phantom, z, y, x, physics, *, center=None, lesion=None, sub=4:
                        np.full((len(z), len(y), len(x)), 35.0 if lesion is None else 45.0, np.float32))
    manifest, arrays = STUDY / "manifest_frozen.json", {"methods": np.asarray(V.METHODS4)}
    for phantom, stage in V.STAGE_OF.items():
        key, rows = V.phase_key(phantom, 0), V.qual_rows(phantom)
        arrays |= V.truth_slices(phantom, None)
        n = arrays[f"{phantom}__x_mm"].size
        arrays[f"{phantom}__truth_h0"] = np.full((len(rows), n, n), -5.0, np.float32)  # a wrong truth to replace
        full = arrays[f"{key}__noiseless_h0"] = rng.normal(size=(4, len(rows), n, n)).astype(np.float32)
        cache = {}
        for s in V.PATCH_SITES[phantom]:
            p = S.patch_index(S.SITES[s].center_xyz_mm, phantom)
            h0 = np.repeat(full[:, :1, p.iy0:p.iy0 + 32, p.ix0:p.ix0 + 32], 5, axis=1)
            cache |= {f"bhc120_h0__{s}": h0, f"bhc120_h1__{s}__d6_c10": h0 + 10, f"x_patch_mm__{s}": p.x_mm,
                      f"y_patch_mm__{s}": p.y_mm, f"z_patch_mm__{s}": p.z_mm}
        V.save_npz(tmp_path / "cache" / V.load_conditions(manifest, stage)[0].directory / "noiseless_phi0.npz", cache)
    V.save_npz(tmp_path / "old.npz", arrays)
    before = (tmp_path / "old.npz").read_bytes()
    part = {"forbild__phi000__noiseless_h0": arrays["forbild__phi000__noiseless_h0"], "forbild__phi000__noiseless_h1__F0": np.ones((4, 2, 2), np.float32)}
    V.save_npz(tmp_path / "part.npz", part)
    command = ["rebuild-qual-truth", "--npz", str(tmp_path / "old.npz"), "--cache-root", str(tmp_path / "cache"), "--out", str(tmp_path / "new.npz")]
    V.main([*command, "--extra-part", str(tmp_path / "part.npz")])
    assert (tmp_path / "old.npz").read_bytes() == before
    with np.load(tmp_path / "new.npz") as new:
        assert set(arrays) < set(new.files) and "forbild__phi000__noiseless_h1__F0" in new.files
        assert all(np.array_equal(new[k], arrays[k]) for k in arrays if not k.endswith("__truth_h0"))
        assert np.all(new["closed_dome__truth_h0"] == 35.0) and np.all(new["forbild__truth_h0"] == 35.0)
        for phantom, s in (("closed_dome", "S0_interpetrous_anchor"), ("forbild", "F0_skullbase_left"), ("forbild", "F1_skullbase_right")):
            h0, h1 = (new[f"{phantom}__phi000__patch__{s}__noiseless_{n}"] for n in ("h0", "h1__d6_c10"))
            assert h0.shape == (4, 32, 32) and np.allclose(h1 - h0, 10.0, atol=1e-5)
            assert new[f"{phantom}__patch__{s}__truth_h1__d6_c10"].shape == (32, 32)
    with pytest.raises(SystemExit, match="never replaced"):
        V.main(command)
    V.save_npz(tmp_path / "part.npz", {"forbild__phi000__noiseless_h0": part["forbild__phi000__noiseless_h0"] + 1})
    with pytest.raises(ValueError, match="differs from the existing"):
        V.main([*command[:-1], str(tmp_path / "other.npz"), "--extra-part", str(tmp_path / "part.npz")])
