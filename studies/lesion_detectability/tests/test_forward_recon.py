"""CPU tests of the forward and reconstruction package.

    pytest studies/lesion_detectability/tests/test_forward_recon.py -v

``test_end_to_end_on_reduced_grid`` needs diffct for the bone projection and is skipped without it.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY / "src"))

from forward_recon import pipeline as P  # noqa: E402
from forward_recon import queue_runner as Q  # noqa: E402
from forward_recon import seeds as R  # noqa: E402
from forward_recon import sites as S  # noqa: E402
from forward_recon.physics_gpu import (  # noqa: E402
    add_poisson_noise_poly_120kvp_gpu, apply_bone_bhc_gpu, bone_fraction_gpu, forward_polychromatic_gpu,
    lookup_bhc_delta_p_gpu, water_precorrect_gpu,
)
from forward_recon.study_plan import METHODS4, load_conditions  # noqa: E402

import research.forbild_head_3d as F3D  # noqa: E402
import research.head_cb_closeout as C  # noqa: E402
import research.head_cone_beam as H  # noqa: E402

MANIFEST = STUDY / "manifest_pilot.json"
C5 = S.PROTOCOL_NAMES["C5"]
protocol_spec = S.protocol_spec  # the original; ``small_grid`` patches the module attribute


@pytest.fixture(scope="module")
def physics() -> H.PhysicsModel:
    return H.build_physics_model()


@pytest.fixture(scope="module")
def pilot():
    return load_conditions(MANIFEST)[0]


def tiny_spec(phantom: str = "closed_dome") -> H.CellSpec:
    """C5 geometry (same cone, fan and pitch) on a coarse detector."""
    c5 = protocol_spec(phantom, "C5")
    k = 8
    return dataclasses.replace(c5, detector_rows=c5.detector_rows // k, detector_cols=c5.detector_cols // k,
                               views_per_turn=c5.views_per_turn // k, du_iso_mm=c5.du_iso_mm * k, dv_iso_mm=c5.dv_iso_mm * k)


def tiny_geometry(phantom: str = "closed_dome"):
    return H.build_scan_geometry(tiny_spec(phantom), volume_shape=(8, 16, 16))[0]


# ---------------------------------------------------------------------------
# Sites, patches and protocols
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("site_id", list(S.SITES))
def test_site_clearance_homogeneity_precedence_confinement(site_id, physics):
    site = S.SITES[site_id]
    rep = S.verify_site(site, S.default_lesions(site), physics)
    assert rep["passed"], rep
    assert rep["h0_patch_homogeneous"] and rep["h0_patch_min_hu"] == rep["h0_patch_max_hu"]
    assert abs(rep["h0_patch_min_hu"] - S.PHANTOMS[site.phantom]["bg_hu"]) < 1e-3
    assert rep["clearance"]["patch_box_clearance_mm"] > 0
    for les in rep["lesions"].values():
        assert les["sphere_surface_clearance_mm"] > 0 and les["material_precedence_ok"]
        assert les["confinement"]["max_abs_diff_outside_hu"] == 0.0
        assert abs(les["confinement"]["sampled_volume_over_sphere_volume"] - 1.0) < 0.02


def test_clearance_check_rejects_a_site_at_the_petrous_bone(physics):
    c = next(c for c in S.closed_dome_h0() if c.name == "petrous_left").center_mm
    xyz = tuple(0.75 * round(v / 0.75) for v in c)
    assert not S.verify_site(S.Site("bad", "closed_dome", "x", xyz), [S.Lesion(6.0, 10.0)], physics)["passed"]


def test_prespecified_coordinates():
    assert {s.site_id: s.center_xyz_mm for s in S.CLOSED_DOME_SITES} == {
        d["site_id"]: tuple(d["center_xyz_mm"]) for d in json.loads(MANIFEST.read_text())["all_six_prespecified_sites"]}
    for s in S.FORBILD_SITES:
        x, y, z = s.center_xyz_mm
        assert y >= 15.0 and abs(z) <= 12.0  # v1.2 Brain_PF_Base block
    left, right = (np.array(s.center_xyz_mm) for s in S.FORBILD_SITES)
    assert np.array_equal(right, left * [-1, 1, 1])


def test_patch_coordinates_and_mirror_symmetry():
    for site in S.SITES.values():
        p = S.patch_index(site.center_xyz_mm, site.phantom)
        z, y, x = S.volume_axes(site.phantom)
        assert (p.z_mm.size, p.y_mm.size, p.x_mm.size) == (5, 32, 32)
        assert p.ix0 == int(round((site.center_xyz_mm[0] - x[0]) / 0.75 - 15.5))
        assert p.iy0 == int(round((site.center_xyz_mm[1] - y[0]) / 0.75 - 15.5))
        assert abs(p.x_mm.mean() - site.center_xyz_mm[0]) <= 0.375 and abs(p.y_mm.mean() - site.center_xyz_mm[1]) <= 0.375
        assert abs(p.z_mm[2] - site.center_xyz_mm[2]) <= 0.375
        if site.mirror_of:
            m = S.patch_index(S.SITES[site.mirror_of].center_xyz_mm, site.phantom)
            assert p.ix0 == x.size - 32 - m.ix0 and (p.iy0, p.iz0) == (m.iy0, m.iz0)
            assert np.array_equal(p.x_mm, -m.x_mm[::-1])
    # S0 by hand: x starts at pixel 144 (-11.625 mm); crop of a slab equals crop of the volume.
    p = S.patch_index((0.0, -34.0, -10.0), "closed_dome")
    assert p.ix0 == 144 and p.x_mm[0] == -11.625
    vol = np.arange(224 * 4 * 320, dtype=np.float32).reshape(224, 4, 320).repeat(80, axis=1)
    assert np.array_equal(p.extract(vol), p.extract(vol[64:176], 64))
    with pytest.raises(IndexError):
        p.extract(vol[p.iz0 + 1:], p.iz0 + 1)


def test_uniform_brain_region_matches_v12():
    z, y, x = S.volume_axes("closed_dome")
    ub = S.uniform_brain_index()
    assert np.allclose(z[list(ub.iz)], S.NPS_Z_MM) and (ub.iy0, ub.ix0) == (128, 128)


def test_protocol_geometries():
    c5, r64, far = (S.protocol_spec("closed_dome", k) for k in ("C5", "R64", "C5S5"))
    assert (c5.detector_rows, c5.n_turns, c5.views_per_turn, c5.pitch_factor) == (320, 2.5, 1152, 1.0)
    assert math.isclose(c5.pitch_mm_per_turn, 192.0) and math.isclose(c5.half_cone_deg, 9.17, abs_tol=0.01)
    assert r64.detector_rows == 64 and math.isclose(r64.pitch_mm_per_turn, 38.4, abs_tol=1e-9)
    assert (r64.dv_iso_mm, r64.sod_mm, r64.sdd_mm) == (c5.dv_iso_mm, c5.sod_mm, c5.sdd_mm)
    assert math.isclose(r64.half_cone_deg, 1.85, abs_tol=0.02)
    # Isolated cone angle: same rows, sampling and table feed, 5x smaller obliquity.
    assert (far.detector_rows, far.n_turns, far.dv_iso_mm) == (c5.detector_rows, c5.n_turns, c5.dv_iso_mm)
    assert math.isclose(far.pitch_mm_per_turn, c5.pitch_mm_per_turn)
    assert math.isclose(math.tan(math.radians(c5.half_cone_deg)) / math.tan(math.radians(far.half_cone_deg)), 5.0, rel_tol=1e-3)
    for phantom, key in (("closed_dome", "C5"), ("closed_dome", "R64"), ("closed_dome", "C5S5"), ("forbild", "C5")):
        assert S.helix_coverage(phantom, key)["covered"], (phantom, key)
    with pytest.raises(ValueError):
        S.protocol_spec("forbild", "R64")


def test_phase_shift_moves_angle_and_height_together():
    geom = tiny_geometry()
    recorded = {0: 0, 45: 24, 90: 48, 135: 72, 180: 96, 225: -72, 270: -48, 315: -24}  # v1.2 z_offset_mm
    for deg, offset in recorded.items():
        phys, rec, z = S.make_phase_shifted_geometries(geom, float(deg))
        assert math.isclose(z, offset, abs_tol=1e-4)
        shift = phys.source_pos.astype(np.float64) - geom.source_pos
        assert np.allclose(shift, shift[0], atol=1e-6)
        assert math.isclose(math.cos(shift[0]), math.cos(math.radians(deg)), abs_tol=1e-6)
        assert math.isclose(z, 192.0 * shift[0] / (2 * math.pi), abs_tol=1e-4)
        assert np.allclose(rec.z_coord - z, geom.z_coord, atol=1e-4) and np.array_equal(phys.z_coord, geom.z_coord)
        assert np.allclose(rec.gantry_movements - z, geom.gantry_movements, atol=1e-4)
        assert np.array_equal(phys.gantry_movements, geom.gantry_movements)


@pytest.mark.parametrize("deg", S.PHI0_DEGS)
def test_phase_shift_is_bit_identical_to_v12(deg):
    """Reference: ``make_phase_shifted_geometries`` of the v1.2 phase sweep."""
    geom = H.build_scan_geometry(protocol_spec("closed_dome", "C5"), volume_shape=(224, 320, 320))[0]
    wrapped = ((deg + 180.0) % 360.0) - 180.0
    if abs(wrapped + 180.0) < 1e-9:
        wrapped = 180.0
    phi0_rad = math.radians(wrapped)
    z_off = float(geom.pitch_per_turn_orig) / (2.0 * math.pi) * phi0_rad

    def shifted(a, offset):
        return (np.asarray(a, dtype=np.float64) + offset).astype(np.float32)

    phys, rec, z = S.make_phase_shifted_geometries(geom, deg)
    assert z == z_off
    for g in (phys, rec):
        assert g.source_pos.dtype == np.float32 and np.array_equal(g.source_pos, shifted(geom.source_pos, phi0_rad))
        assert g.lambda_0 == 0.0 and g.gantry_begin_z == 0.0
    assert rec.gantry_movements.dtype == np.float32
    assert np.array_equal(rec.gantry_movements, shifted(geom.gantry_movements, z_off))
    assert np.array_equal(rec.z_coord, shifted(geom.z_coord, z_off))
    assert np.array_equal(phys.gantry_movements, geom.gantry_movements) and np.array_equal(phys.z_coord, geom.z_coord)


# ---------------------------------------------------------------------------
# Forward projection
# ---------------------------------------------------------------------------


def test_closed_dome_h0_h1_paths():
    """Anchor H1 equals v1.2; removing the hemorrhage from its paths gives H0."""
    geom = S.make_phase_shifted_geometries(tiny_geometry(), 90.0)[0]
    v12_w, v12_b = H.project_analytic_sinograms(C.build_spherical_head_phantom(), geom, sub_rays=2)
    site, lesion = S.ANCHOR
    h1_w, h1_b = H.project_analytic_sinograms(S.closed_dome_h1(site.center_xyz_mm, lesion), geom, sub_rays=2)
    assert np.abs(h1_w.astype(np.float64) - v12_w).max() < 2e-5 and np.array_equal(h1_b, v12_b)
    h0_w, h0_b = P.project_h0("closed_dome", geom, torch.device("cpu"))
    derived = P.subtract_hemorrhage(v12_w, geom, torch.device("cpu"))
    rep = P.verify_h0_subtraction(derived, v12_b, geom, H.build_physics_model(), torch.device("cpu"))
    assert rep["passed"] and np.abs(derived.astype(np.float64) - h0_w).max() < 4e-5 and np.array_equal(h0_b, v12_b)
    assert np.abs(v12_w - h0_w).max() > 0.2  # 14 mm x 0.02


def test_forbild_lesion_path_matches_augmented_csg():
    """Adding contrast x chord equals projecting the model with the inserted sphere."""
    geom = tiny_geometry("forbild")
    site, lesion = S.FORBILD_SITES[0], S.Lesion(6.0, 10.0)
    w0, b0 = P.project_h0("forbild", geom, torch.device("cpu"))
    w1, b1 = S.project_forbild_h1_sinograms(site.center_xyz_mm, lesion, geom, sub_rays=2)
    path = S.sphere_path_mm(site.center_xyz_mm, 6.0, geom)
    assert path.max() > 3.0
    assert np.abs(P.add_water_path(w0, path, lesion.delta_water_frac).astype(np.float64) - w1).max() < 4e-5
    assert np.abs(b1 - b0).max() < 2e-5
    assert len(S.forbild_h0().macro_primitives) == len(F3D.load_forbild_head_model().macro_primitives)


# ---------------------------------------------------------------------------
# Torch physics versus the v1.2 CPU model
# ---------------------------------------------------------------------------


def test_water_precorrect_parity(physics):
    x_max = float(physics.water_wpc_spline.x[-1])
    p = np.concatenate([[-0.5, 0.0, x_max, x_max + 3.0], np.asarray(physics.water_wpc_spline.x), np.random.default_rng(0).uniform(-0.2, 1.2 * x_max, 50_000)])
    err = np.abs(water_precorrect_gpu(torch.as_tensor(p), physics).numpy() - physics.water_precorrect(p))
    assert err.max() < 1e-6


def test_bhc_lookup_parity(physics):
    rng = np.random.default_rng(1)
    lw, lb = rng.uniform(-20, 400, 50_000), rng.uniform(-10, 170, 50_000)
    lw[:3], lb[:3] = [0.0, float(physics.bhc_l_water_grid[-1]), 1e4], [0.0, float(physics.bhc_l_bone_grid[-1]), 1e4]
    got = lookup_bhc_delta_p_gpu(torch.as_tensor(lw), torch.as_tensor(lb), physics).numpy()
    ref = physics.lookup_bhc_delta_p(lw, lb)
    assert np.abs(got - ref).max() < 1e-6 and np.abs(ref).max() > 0.01


def test_forward_and_bone_segmentation_parity(physics):
    rng = np.random.default_rng(2)
    lw, lb = (rng.uniform(0, m, (70, 8, 9)).astype(np.float32) for m in (250.0, 60.0))
    got = forward_polychromatic_gpu(torch.as_tensor(lw), torch.as_tensor(lb), physics).numpy()
    e = np.exp(-(physics.mu_water_e[:, None, None, None] * lw.astype(np.float64) + physics.mu_bone_e[:, None, None, None] * lb))
    ref = physics.water_precorrect(-np.log(np.tensordot(physics.energy_weights, e, axes=1)))
    assert np.abs(got - ref).max() < 1e-5
    mu = torch.as_tensor(rng.uniform(0.0, 0.06, (20, 20)).astype(np.float32))
    frac = bone_fraction_gpu(mu, physics).numpy()
    assert np.abs(frac - H.segment_water_displacement_bone_fraction(mu.numpy(), physics)).max() < 1e-5
    g = torch.as_tensor(ref.astype(np.float32))
    zero = apply_bone_bhc_gpu(g, torch.zeros_like(g), physics)
    assert (zero - g).abs().max() < 1e-4  # no bone, no correction


@pytest.mark.parametrize("lw_mm,lb_mm", [(150.0, 10.0), (200.0, 30.0)])
def test_poisson_mean_and_variance_parity(physics, lw_mm, lb_mm):
    shape = (64, 50, 50)  # 160 000 rays with one common path
    lw, lb = np.full(shape, lw_mm, np.float32), np.full(shape, lb_mm, np.float32)
    ref = H.add_poisson_noise_poly_120kvp(lw, lb, physics, i0=3e5, seed=7).astype(np.float64)
    got = add_poisson_noise_poly_120kvp_gpu(torch.as_tensor(lw), torch.as_tensor(lb), physics, i0=3e5, seed=7, sampler="torch").numpy().astype(np.float64)
    n = ref.size
    assert abs(got.mean() - ref.mean()) < 4.0 * ref.std() * math.sqrt(2.0 / n)
    assert abs(got.var() / ref.var() - 1.0) < 4.0 * math.sqrt(4.0 / n)
    clean = float(forward_polychromatic_gpu(torch.as_tensor(lw[:1, :1, :1]), torch.as_tensor(lb[:1, :1, :1]), physics))
    assert abs(got.mean() - clean) < 1e-3


def test_noise_is_reproducible_and_uncorrelated(physics, pilot):
    shape = (130, 40, 40)  # three view chunks
    lw, lb = torch.full(shape, 160.0), torch.full(shape, 12.0)

    def draw(seed, sampler="torch"):
        x = add_poisson_noise_poly_120kvp_gpu(lw, lb, physics, i0=3e5, seed=seed, sampler=sampler).double()
        return (x - x.mean()) / x.std()

    seeds = [R.noise_seed("pilot", "closed_dome", C5, 0, "H0", 0), R.noise_seed("pilot", "closed_dome", C5, 0, "H0", 1),
             R.noise_seed("pilot", "closed_dome", C5, 0, "H1", 0, "S0_interpetrous_anchor", "d6_c10_default")]
    maps = [draw(s) for s in seeds]
    assert torch.equal(maps[0], draw(seeds[0]))
    bound = 4.0 / math.sqrt(maps[0].numel())
    for i, j in ((0, 1), (0, 2), (1, 2)):
        assert abs(float((maps[i] * maps[j]).mean())) < bound
    a, b = maps[0][:64], maps[0][64:128]  # view chunks of one sinogram
    assert abs(float((a * b).mean())) < 4.0 / math.sqrt(a.numel())
    ref = H.add_poisson_noise_poly_120kvp(lw.numpy(), lb.numpy(), physics, i0=3e5, seed=seeds[0])
    assert np.array_equal(add_poisson_noise_poly_120kvp_gpu(lw, lb, physics, i0=3e5, seed=seeds[0]).numpy(), ref)  # CPU default


# ---------------------------------------------------------------------------
# Seeds, manifest and queue
# ---------------------------------------------------------------------------


def test_seed_registry_unique_deterministic_and_disjoint(pilot, tmp_path):
    all_targets = tuple((s.site_id, S.Lesion(6.0, 10.0)) for s in S.CLOSED_DOME_SITES)
    conds = [pilot] + [dataclasses.replace(pilot, stage=st, phases=tuple(range(8)), targets=all_targets, n_draws=64, spot_checks=())
                       for st in ("eval_p0", "eval_anchor")]
    records = R.build_registry(conds)
    summary = R.assert_registry(records)
    assert summary["n_seeds"] == len(records) == 2 * 4 * 8 + 2 * 8 * 7 * 64 and summary["collisions"] == 0
    assert not {r["seed"] for r in records} & R.v12_reserved_seeds()
    assert records == R.build_registry(conds)
    # Pinned value: a change of the derivation would orphan every cached draw.
    text = f'["pf_mechanism_v1","pilot","closed_dome","{C5}",0,"H0","SHARED_H0","NONE",0]'
    assert R.noise_seed("pilot", "closed_dome", C5, 0, "H0", 0) == int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    out = tmp_path / "seeds.json"
    R.export_registry(records[:10], out)
    assert R.export_registry(records[5:20], out)["n_seeds"] == 20
    assert all(isinstance(r["seed"], int) for r in json.loads(out.read_text())["records"])
    with pytest.raises(ValueError, match="collision"):
        R.assert_registry([records[0], {**records[1], "seed": records[0]["seed"]}])
    with pytest.raises(ValueError, match="v1.2"):
        R.assert_registry([{**records[0], "seed": next(iter(R.v12_reserved_seeds()))}])
    with pytest.raises(ValueError):
        R.noise_seed("pilot", "closed_dome", C5, 0, "H0", 0, "S0_interpetrous_anchor", "d6_c10_default")


def test_manifest_parsing(pilot, tmp_path):
    assert pilot.phases == (0, 2) and pilot.n_draws == 8 and len(pilot.targets) == 3 and len(pilot.spot_checks) == 3
    raw = json.loads(MANIFEST.read_text())
    raw["pilot_sites"][0]["center_xyz_mm"][1] = -33.0
    bad = tmp_path / "m.json"
    bad.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="differs"):
        load_conditions(bad)


def fake_shard(root: Path, cond, unit: P.Unit, rng) -> Path:
    ids = [P.unit_seed(cond, unit, d) for d in unit.draws]
    arrays = {"draw_indices": np.asarray(unit.draws, np.int32), "seeds": np.asarray([i[0] for i in ids], np.uint64),
              "noise_family_ids": np.asarray([i[1] for i in ids])}
    for key in ["patch"] if unit.site_id else [f"patch__{s}" for s in cond.site_ids]:
        arrays[key] = rng.normal(size=(len(ids), 4, 5, 32, 32)).astype(np.float32)
    if not unit.site_id:
        arrays["uniform_brain"] = np.zeros((len(ids), 4, 6, 64, 64), np.float32)
    path = root / cond.directory / unit.file_name()
    P.save_npz_atomic(path, arrays, {"methods": list(METHODS4), "i0_photons": cond.i0, "wall_sec": 40.0, "n_draws": len(ids)})
    return path


def test_npz_round_trip_and_resume(pilot, tmp_path):
    rng = np.random.default_rng(3)
    everything = Q.missing_units(pilot, tmp_path)
    assert sum(len(u.draws) for u in everything if u.kind in ("H0", "H1")) == 64
    unit = P.Unit("H1", 0, (0, 1, 2), "S0_interpetrous_anchor", "d6_c10_default")
    path = fake_shard(tmp_path, pilot, unit, rng)
    assert path.name == "noisy_H1_S0_interpetrous_anchor_d6_c10_default_phi0_d0000_0002.npz"
    with np.load(path, allow_pickle=False) as d:
        assert d["seeds"].dtype == np.uint64 and d["patch"].shape == (3, 4, 5, 32, 32) and d["patch"].dtype == np.float32
        assert int(d["seeds"][1]) == P.unit_seed(pilot, unit, 1)[0]
        assert str(d["noise_family_ids"][0]) == f"pilot:closed_dome:{C5}:phi0:H1:S0_interpetrous_anchor:d6_c10_default:d0000"
    assert not list(path.parent.glob(".*tmp"))
    left = [u for u in Q.missing_units(pilot, tmp_path) if (u.kind, u.phi_idx, u.site_id, u.lesion_tag) == ("H1", 0, unit.site_id, unit.lesion_tag)]
    assert [u.draws for u in left] == [(3, 4, 5, 6, 7)]
    # A shard whose seeds disagree with the manifest stops planning instead of being reused.
    fake_shard(tmp_path, dataclasses.replace(pilot, i0=1e5), P.Unit("H0", 0, tuple(range(8))), rng)
    with pytest.raises(RuntimeError, match="does not match"):
        Q.missing_units(pilot, tmp_path)


def test_claims_block_overlapping_jobs(pilot, tmp_path):
    a, b = Q.Claims(tmp_path, pilot, 30), Q.Claims(tmp_path, pilot, 30)
    assert a.acquire(P.Unit("H0", 0, (0, 1, 2, 3)))
    assert not b.acquire(P.Unit("H0", 0, (3, 4)))
    assert b.acquire(P.Unit("H0", 0, (4, 5))) and b.acquire(P.Unit("H0", 2, (0,)))  # a failed claim leaves nothing behind
    a.release()
    assert b.acquire(P.Unit("H0", 0, (3,)))
    stale = Q.Claims(tmp_path, pilot, -100)  # expired
    assert stale.acquire(P.Unit("H0", 4, (0,))) and Q.Claims(tmp_path, pilot, 30).acquire(P.Unit("H0", 4, (0,)))


def test_sbatch_dry_run(pilot, tmp_path, monkeypatch):
    trap = tmp_path / "bin" / "sbatch"  # first on PATH: leaves a trace if anything submits
    trap.parent.mkdir()
    trap.write_text(f"#!/bin/sh\ntouch {tmp_path}/submitted\n")
    trap.chmod(0o755)
    monkeypatch.setenv("PATH", str(trap.parent), prepend=":")
    result = Q.plan([pilot], tmp_path / "cache")
    planned = [Q.Unit(**{**u, "draws": tuple(u["draws"])}) for j in result["jobs"] for u in j["units"]]
    assert sorted(map(str, planned)) == sorted(map(str, Q.missing_units(pilot, tmp_path / "cache")))
    assert all(len({u["phi_idx"] for u in j["units"]}) == 1 for j in result["jobs"])
    scripts = Q.write_sbatch(result, tmp_path / "jobs", "pilot", MANIFEST, cache_root=tmp_path / "cache", repo=Path("/repo with space"), git_sha="abc1234")
    assert (tmp_path / "cache" / "_logs").is_dir()  # Slurm does not create the log folder
    n = 0
    for s in scripts:
        text = s.read_text()
        assert text.startswith("#!/bin/bash\n#SBATCH") and "--gres=gpu:1" in text and "'/repo with space'" in text
        assert "export PF_GIT_SHA=abc1234\n" in text and f"export NUMBA_CACHE_DIR={Q.NUMBA_CACHE}\n" in text
        line = next(x for x in text.splitlines() if x.startswith("#SBATCH --array="))
        n += len(line.split("=")[1].split("%")[0].split(","))
        minutes = next(x for x in text.splitlines() if x.startswith("#SBATCH --time="))
        assert (Q.SHORT_PARTITIONS in text) == (minutes <= "#SBATCH --time=00:30:00")
    assert n == len(result["jobs"]) > 0
    assert json.loads((tmp_path / "jobs" / "pilot_jobs.json").read_text())["manifest_sha256"] == Q.manifest_sha256(MANIFEST)
    for s in scripts:
        subprocess.run(["bash", "-n", str(s)], check=True)
    assert not (tmp_path / "submitted").exists()


def test_sbatch_command_passes_git_sha(tmp_path, monkeypatch):
    def scripts(name, *extra):
        monkeypatch.setattr(sys, "argv", ["queue_runner", "sbatch", "--manifest", str(MANIFEST), "--cache-root", str(tmp_path / name),
                                          "--out-dir", str(tmp_path / f"{name}_jobs"), *extra])
        Q.main()
        assert (tmp_path / name / "_logs").is_dir()
        return [p.read_text() for p in (tmp_path / f"{name}_jobs").glob("*.sbatch")]

    given, default = scripts("a", "--git-sha", "abc1234"), scripts("b")
    assert given and all("export PF_GIT_SHA=abc1234\n" in t for t in given)
    assert default and all(f"export PF_GIT_SHA={P.provenance()['git_sha']}\n" in t for t in default)


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------


def test_tf32_is_off_and_recorded():
    assert torch.backends.cudnn.allow_tf32 is False and torch.backends.cuda.matmul.allow_tf32 is False
    assert P.provenance()["cudnn_allow_tf32"] is False and P.provenance()["cuda_matmul_allow_tf32"] is False


def test_slab_bounds():
    assert P.slab_bounds(95, 146, 224) == (80, 160)
    for first in range(6, 100, 7):
        a, b = P.slab_bounds(first, first + 30, 224)
        assert a % 16 == 0 and first - a >= 6 and b - (first + 30) >= 6 and (b % 16 == 0 or b == 224)
    with pytest.raises(ValueError):
        P.slab_bounds(3, 10, 224)


@pytest.fixture
def small_grid(monkeypatch):
    """Whole head at 3 mm: every production code path, seconds instead of minutes."""
    monkeypatch.setattr(S, "VOXEL_MM", 3.0)
    monkeypatch.setattr(S, "PATCH_N", 8)
    monkeypatch.setattr(S, "NPS_N", 16)
    monkeypatch.setattr(S, "NPS_Z_MM", (10.5, 13.5, 16.5, 19.5, 22.5, 25.5))
    monkeypatch.setitem(S.PHANTOMS, "closed_dome", {"vol_shape": (56, 80, 80), "pass1_xy": (40, 40), "bg_hu": 35.0})
    monkeypatch.setattr(S, "protocol_spec", lambda phantom, protocol: tiny_spec(phantom))
    monkeypatch.setattr(P, "build_scan", functools.partial(P.build_scan, voxel_mm=3.0, pass1_voxel_mm=6.0))


def test_starting_angle_convention_in_reconstruction(small_grid, physics):
    """One object, several starting angles: both algorithms must put it in the same place."""
    ball = [c for c in S.closed_dome_h0() if c.name in ("skull_outer", "brain_cavity")] + [
        S.target_component((30.0, -24.0, 9.0), S.Lesion(24.0, 400.0))]
    for deg in (0.0, 90.0, 225.0):
        scan = P.build_scan(tiny_spec(), deg, (56, 80, 80), (40, 40), slab=(16, 48))
        lw, lb = H.project_analytic_sinograms(ball, scan.physical, sub_rays=1)
        g = torch.as_tensor((physics.mu_water_70 * lw + physics.mu_bone_70 * lb).astype(np.float32))
        for fn in (P._wfbp, P._katsevich):
            hu = physics.mu_to_hu(fn(g, scan.recon))
            z, y, x = (3.0 * (np.arange(n) - 0.5 * (n - 1)) for n in (56, 80, 80))
            zz, yy, xx = np.meshgrid(z[16:48], y, x, indexing="ij")
            near = (xx - 30) ** 2 + (yy + 24) ** 2 + (zz - 9) ** 2 < 18 ** 2
            w = np.clip(hu - 235.0, 0.0, None) * near
            com = [float((w * a).sum() / w.sum()) for a in (xx, yy, zz)]
            assert np.allclose(com, (30.0, -24.0, 9.0), atol=1.5), (deg, fn.__name__, com)
            assert abs(float(hu[(near) & ((xx - 30) ** 2 + (yy + 24) ** 2 + (zz - 9) ** 2 < 36)].mean()) - 435.0) < 60.0


@pytest.mark.skipif(importlib.util.find_spec("diffct") is None, reason="diffct is not installed")
def test_end_to_end_on_reduced_grid(small_grid, pilot, tmp_path):
    cond = dataclasses.replace(pilot, phases=(2,), targets=pilot.targets[:1], n_draws=2, spot_checks=((2, 0, None, None),))
    cfg = P.Config(tmp_path, v12_root=None, device="cpu")
    jobs = Q.pack_jobs(cond, Q.missing_units(cond, tmp_path), 1.0, 60.0)
    assert len(jobs) == 1
    written = Q.run_job(jobs[0], [cond], cfg, minutes=600.0)
    assert len(written) == 4 and Q.missing_units(cond, tmp_path) == []
    parity = json.loads(next((tmp_path / "_setup").glob("slab_vs_full*.json")).read_text())
    assert parity["passed"] and max(parity["max_abs_diff_hu"]) < 1e-4
    folder = tmp_path / cond.directory
    with np.load(folder / "noisy_H0_phi2_d0000_0001.npz") as h0, np.load(folder / "noiseless_phi2.npz") as clean, \
            np.load(folder / "fullvol_H0_phi2_d0000.npz") as full:
        p = S.patch_index(S.SITES["S0_interpetrous_anchor"].center_xyz_mm, "closed_dome")
        noisy = h0["patch__S0_interpetrous_anchor"]
        assert noisy.shape == (2, 4, 5, 8, 8) and h0["uniform_brain"].shape == (2, 4, 6, 16, 16)
        assert np.abs(p.extract(full["volumes_hu"]) - noisy[0]).max() < 1e-4
        assert not np.array_equal(noisy[0], noisy[1])
        gt = clean["gt_h1__S0_interpetrous_anchor__d14_c20_anchor"] - clean["gt_h0__S0_interpetrous_anchor"]
        sig = clean["bhc120_h1__S0_interpetrous_anchor__d14_c20_anchor"] - clean["bhc120_h0__S0_interpetrous_anchor"]
        for m in range(4):  # the lesion appears with roughly its true total contrast
            assert 0.6 < sig[m][gt > 10].mean() / gt[gt > 10].mean() < 1.4
    meta = json.loads((folder / "noisy_H0_phi2_d0000_0001.meta.json").read_text())
    assert meta["is_shared_h0"] and meta["methods"] == list(METHODS4) and meta["phi0_deg"] == 90.0
