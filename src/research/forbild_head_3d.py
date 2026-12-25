"""3D FORBILD head phantom: parser, exact ray integration and ground truth.

Modular extension layered on top of ``src/research/head_cone_beam.py``
and ``src/research/head_cb_closeout.py``.

Implements:
  1. Parser for the 3D FORBILD head phantom (Lauritsch and Bruder), RTK Consortium copy,
     ``configs/phantoms/forbild/HeadPhantom.pha`` (479 CSG primitives:
     18 macro convex shapes + 317 right inner-ear air bubbles + 144 left
     inner-ear 3D resolution ellipsoids; coordinates converted cm -> mm).
  2. Exact analytic ray-interval intersection for all 5 FORBILD convex primitive
     types (``Sphere``, ``Ellipsoid`` with optional half-space clip ``x < x_clip``,
     ``Ellipsoid_free``, ``Ellipt_Cyl``, ``Cone_y``).
  3. Exact priority-override CSG line integration (painter's order, zero voxelization,
     zero inverse crime) with two cross-verifiable implementations:
       - ``trace_forbild_bruteforce_cpu``: full 479-primitive interval-sweep reference
       - ``project_forbild_sinograms``: fast GPU/CPU decomposed evaluator
         (exact 18-primitive macro CSG interval sweep + mathematically asserted
         pairwise-disjoint additive micro-deltas for 317 right-ear air spheres
         and 144 left-ear bone ellipsoids).
  4. Analytical 3D ground-truth supersampled evaluator (sub=4, 64 sub-voxels/voxel),
     strictly eroded homogeneous parenchyma ROIs (GT_SD == 0.000 HU), low-contrast
     lesion ROIs (``Subdural_13``, ``LowContrast_3_4``), and right inner-ear structural
     evaluation metrics.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from scipy.ndimage import binary_erosion

import research.head_cone_beam as H
import research.head_cb_closeout as C

# ---------------------------------------------------------------------------
# 1. Constants, Scanner Specs & Deterministic Seed Policies (FORBILD 3D)
# ---------------------------------------------------------------------------

EXPECTED_PHA_SHA256 = "9ab48f726db9a9a8aaf128e86f0e11724bf0a942b974271c6ca87668c425822d"
FORBILD_BONE_RHO = 1.800
FORBILD_BRAIN_RHO = 1.050

C5_FORBILD_SPEC: H.CellSpec = H.CellSpec(
    cell_id="C5_FORBILD",
    cell_idx=17,
    detector_rows=320,
    pitch_factor=1.00,
    n_turns=2.0,
    hypothetical_design_point=True,
    pass1_z_half_mm=96.0,
    detector_cols=512,
    views_per_turn=1152,
    sod_mm=595.0,
    sdd_mm=1085.6,
    du_iso_mm=0.55,
    dv_iso_mm=0.60,
)

CIRC320_FORBILD_SPEC: H.CellSpec = C.CIRC320_SPEC


def forbild_helical_poly_seed(seed_idx: int) -> int:
    return 20261203 + 41000 + 10 * int(seed_idx)


def forbild_helical_mono_seed(seed_idx: int) -> int:
    return 20261203 + 42000 + 10 * int(seed_idx)


def forbild_circular_mono_seed(seed_idx: int) -> int:
    return 20261203 + 43000 + 10 * int(seed_idx)


# ---------------------------------------------------------------------------
# 2. Data Structures & HeadPhantom.pha Parser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForbildPrimitive:
    """Single convex primitive from FORBILD HeadPhantom.pha in millimeter units."""

    index: int
    name: str
    kind: str  # "Sphere", "Ellipsoid", "Ellipsoid_free", "Ellipt_Cyl", "Cone_y"
    center_mm: tuple[float, float, float]
    axes_mm: tuple[float, float, float]  # (a,b,c) for ell/sphere; (dx,dy,l) for cyl; (r1,r2,l) for cone
    rot: np.ndarray  # (3, 3) orthonormal columns [a_x, a_y, a_z]
    rho: float
    is_bone: bool
    clip_axis: int | None = None  # 0=x, 1=y, 2=z
    clip_sign: float = 0.0  # +1 for coord <= val, -1 for coord >= val
    clip_val_mm: float = 0.0


@dataclass
class ForbildHeadModel:
    """Parsed 479-primitive FORBILD 3D Head Phantom split into macro + verified disjoint micro groups."""

    source_path: str
    sha256: str
    all_primitives: list[ForbildPrimitive]
    macro_primitives: list[ForbildPrimitive]  # 18 macro CSG primitives (indices 0..17)
    right_ear_spheres: np.ndarray  # (317, 4) [x, y, z, r] in mm (air inside temporal bone #17)
    left_ear_ellipsoids: np.ndarray  # (144, 6) [x, y, z, dx, dy, dz] in mm (bone inside brain #1)
    disjoint_checks: dict[str, Any]


def _orthonormal_frame(
    ax: np.ndarray | None,
    ay: np.ndarray | None,
    az: np.ndarray | None,
) -> np.ndarray:
    """Build right-handed 3x3 rotation matrix matching rtkForbildPhantomFileReader.cxx."""
    vx = None if ax is None else ax / float(np.linalg.norm(ax))
    vy = None if ay is None else ay / float(np.linalg.norm(ay))
    vz = None if az is None else az / float(np.linalg.norm(az))
    if vx is None:
        assert vy is not None and vz is not None
        vx = np.cross(vy, vz)
        vx = vx / float(np.linalg.norm(vx))
    if vy is None:
        assert vx is not None and vz is not None
        vy = np.cross(vz, vx)
        vy = vy / float(np.linalg.norm(vy))
    if vz is None:
        assert vx is not None and vy is not None
        vz = np.cross(vx, vy)
        vz = vz / float(np.linalg.norm(vz))
    return np.column_stack([vx, vy, vz]).astype(np.float64)


def _eval_expr(expr: str, env: dict[str, Any]) -> float:
    return float(eval(expr.strip(), {"__builtins__": {}}, env))


def _parse_vec(key: str, block: str, env: dict[str, Any]) -> np.ndarray | None:
    m = re.search(rf"\b{key}\s*\(", block)
    if not m:
        return None
    depth = 1
    i = m.end()
    while i < len(block) and depth > 0:
        if block[i] == "(":
            depth += 1
        elif block[i] == ")":
            depth -= 1
        i += 1
    inner = block[m.end() : i - 1]
    parts = [p.strip() for p in inner.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 components for {key} in {block}")
    return np.array([_eval_expr(p, env) for p in parts], dtype=np.float64)


def _parse_scalar(key: str, block: str, env: dict[str, Any], default: float = 0.0) -> float:
    m = re.search(rf"(?<![A-Za-z0-9_]){key}\s*=\s*([^\s\]]+)", block)
    if not m:
        return float(default)
    return _eval_expr(m.group(1), env)


def load_forbild_head_model(
    pha_path: str | Path | None = None,
    *,
    verify_sha256: bool = True,
) -> ForbildHeadModel:
    """Parse the FORBILD HeadPhantom.pha and verify micro-primitive disjointness."""
    if pha_path is None:
        pha_path = Path(__file__).resolve().parents[2] / "configs" / "phantoms" / "forbild" / "HeadPhantom.pha"
    path = Path(pha_path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run `python scripts/fetch_forbild.py` to download it.")
    raw_bytes = path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    if verify_sha256 and sha != EXPECTED_PHA_SHA256:
        raise ValueError(f"HeadPhantom.pha sha256 mismatch: got {sha}, expected {EXPECTED_PHA_SHA256}")

    txt = raw_bytes.decode("utf-8")
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    txt = re.sub(r"//.*", "", txt)

    env: dict[str, Any] = {
        "sqrt": math.sqrt,
        "cos": lambda deg: math.cos(math.radians(deg)),
        "sin": lambda deg: math.sin(math.radians(deg)),
    }
    clean_lines: list[str] = []
    for line in txt.splitlines():
        s = line.strip()
        if not s or s.startswith("#include"):
            continue
        if s.startswith("#define"):
            parts = s.split(None, 2)
            if len(parts) == 3 and "(" not in parts[1]:
                env[parts[1]] = _eval_expr(parts[2], env)
            continue
        clean_lines.append(s)

    joined = " ".join(clean_lines)
    blocks = re.findall(r"\{[^{}]+\}", joined)
    if len(blocks) != 479:
        raise ValueError(f"Expected 479 FORBILD Head primitives, parsed {len(blocks)}")

    primitives: list[ForbildPrimitive] = []
    for idx, blk in enumerate(blocks):
        m_kind = re.search(r"\[([A-Za-z_]+)\s*:", blk)
        if not m_kind:
            raise ValueError(f"Cannot parse primitive kind in block {idx}: {blk}")
        kind = m_kind.group(1)
        m_name = re.search(r'"([^"]+)"', blk)
        name = m_name.group(1) if m_name else f"obj_{idx}"

        m_rho = re.search(r"DTMAT\s*\(\s*([^)]+)\s*\)", blk)
        if not m_rho:
            m_rho = re.search(r"rho\s*=\s*([^\s\}]+)", blk)
        if not m_rho:
            raise ValueError(f"Cannot parse density in block {idx}: {blk}")
        rho = _eval_expr(m_rho.group(1), env)
        is_bone = abs(rho - FORBILD_BONE_RHO) < 1e-6

        # All coordinates in HeadPhantom.pha are in cm -> convert to mm (*10.0)
        cx = _parse_scalar("x", blk, env, 0.0) * 10.0
        cy = _parse_scalar("y", blk, env, 0.0) * 10.0
        cz = _parse_scalar("z", blk, env, 0.0) * 10.0

        rot = np.eye(3, dtype=np.float64)
        clip_axis: int | None = None
        clip_sign = 0.0
        clip_val_mm = 0.0

        if kind == "Sphere":
            r = _parse_scalar("r", blk, env) * 10.0
            axes = (r, r, r)
        elif kind == "Ellipsoid":
            dx = _parse_scalar("dx", blk, env) * 10.0
            dy = _parse_scalar("dy", blk, env) * 10.0
            dz = _parse_scalar("dz", blk, env) * 10.0
            axes = (dx, dy, dz)
            m_clip = re.search(r"\b([xyz])\s*([<>])\s*([^\s\]]+)", blk)
            if m_clip:
                clip_axis = {"x": 0, "y": 1, "z": 2}[m_clip.group(1)]
                clip_sign = 1.0 if m_clip.group(2) == "<" else -1.0
                clip_val_mm = _eval_expr(m_clip.group(3), env) * 10.0
        elif kind == "Ellipsoid_free":
            dx = _parse_scalar("dx", blk, env) * 10.0
            dy = _parse_scalar("dy", blk, env) * 10.0
            dz = _parse_scalar("dz", blk, env) * 10.0
            axes = (dx, dy, dz)
            rot = _orthonormal_frame(
                _parse_vec("a_x", blk, env),
                _parse_vec("a_y", blk, env),
                _parse_vec("a_z", blk, env),
            )
        elif kind == "Ellipt_Cyl":
            dx = _parse_scalar("dx", blk, env) * 10.0
            dy = _parse_scalar("dy", blk, env) * 10.0
            length = _parse_scalar("l", blk, env) * 10.0
            axes = (dx, dy, length)
            rot = _orthonormal_frame(
                _parse_vec("a_x", blk, env),
                _parse_vec("a_y", blk, env),
                _parse_vec("axis", blk, env),
            )
        elif kind == "Cone_y":
            r1 = _parse_scalar("r1", blk, env) * 10.0
            r2 = _parse_scalar("r2", blk, env) * 10.0
            length = _parse_scalar("l", blk, env) * 10.0
            axes = (r1, r2, length)
        else:
            raise ValueError(f"Unsupported FORBILD primitive kind '{kind}' at index {idx}")

        primitives.append(
            ForbildPrimitive(
                index=idx,
                name=name,
                kind=kind,
                center_mm=(cx, cy, cz),
                axes_mm=axes,
                rot=rot,
                rho=rho,
                is_bone=is_bone,
                clip_axis=clip_axis,
                clip_sign=clip_sign,
                clip_val_mm=clip_val_mm,
            )
        )

    macro = primitives[:18]
    right_ear_list = primitives[18 : 18 + 317]
    left_ear_list = primitives[18 + 317 :]
    assert len(right_ear_list) == 317 and all(p.kind == "Sphere" and p.rho == 0.0 for p in right_ear_list)
    assert len(left_ear_list) == 144 and all(p.kind == "Ellipsoid" and p.is_bone for p in left_ear_list)

    right_arr = np.array(
        [[p.center_mm[0], p.center_mm[1], p.center_mm[2], p.axes_mm[0]] for p in right_ear_list],
        dtype=np.float64,
    )
    left_arr = np.array(
        [
            [p.center_mm[0], p.center_mm[1], p.center_mm[2], p.axes_mm[0], p.axes_mm[1], p.axes_mm[2]]
            for p in left_ear_list
        ],
        dtype=np.float64,
    )

    checks = _verify_forbild_micro_disjointness(macro, right_arr, left_arr)
    return ForbildHeadModel(
        source_path=str(path),
        sha256=sha,
        all_primitives=primitives,
        macro_primitives=macro,
        right_ear_spheres=right_arr,
        left_ear_ellipsoids=left_arr,
        disjoint_checks=checks,
    )


def _point_inside_primitive_np(pts_mm: np.ndarray, prim: ForbildPrimitive) -> np.ndarray:
    """Vectorized exact point-in-primitive test for pts_mm shape (..., 3)."""
    c = np.asarray(prim.center_mm, dtype=np.float64)
    d = pts_mm - c
    if prim.kind in ("Sphere", "Ellipsoid"):
        a, b, cz = prim.axes_mm
        inside = (d[..., 0] / a) ** 2 + (d[..., 1] / b) ** 2 + (d[..., 2] / cz) ** 2 <= 1.0
        if prim.clip_axis is not None:
            coord = pts_mm[..., prim.clip_axis]
            if prim.clip_sign > 0:
                inside = inside & (coord <= prim.clip_val_mm)
            else:
                inside = inside & (coord >= prim.clip_val_mm)
        return inside
    if prim.kind == "Ellipsoid_free":
        loc = d @ prim.rot
        a, b, cz = prim.axes_mm
        return (loc[..., 0] / a) ** 2 + (loc[..., 1] / b) ** 2 + (loc[..., 2] / cz) ** 2 <= 1.0
    if prim.kind == "Ellipt_Cyl":
        loc = d @ prim.rot
        a, b, length = prim.axes_mm
        return ((loc[..., 0] / a) ** 2 + (loc[..., 1] / b) ** 2 <= 1.0) & (np.abs(loc[..., 2]) <= 0.5 * length)
    if prim.kind == "Cone_y":
        r1, r2, length = prim.axes_mm
        y = d[..., 1]
        in_slab = np.abs(y) <= 0.5 * length
        rad = r1 + (r2 - r1) * (y + 0.5 * length) / length
        return in_slab & (d[..., 0] ** 2 + d[..., 2] ** 2 <= rad ** 2)
    raise ValueError(f"Unknown kind: {prim.kind}")


def _verify_forbild_micro_disjointness(
    macro: list[ForbildPrimitive],
    right_spheres: np.ndarray,
    left_ellipsoids: np.ndarray,
) -> dict[str, Any]:
    """Mathematically assert that micro-groups are disjoint & strictly inside known single-host primitives."""
    # 1. Right ear: pairwise sphere gap & strict containment in macro[17] (temporal bone)
    diff = right_spheres[:, None, :3] - right_spheres[None, :, :3]
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, 1e9)
    min_re_gap_mm = float((dist - right_spheres[:, None, 3] - right_spheres[None, :, 3]).min())
    assert min_re_gap_mm > 0.5, f"Right-ear air spheres overlap! min_gap={min_re_gap_mm} mm"

    dirs = np.array(
        [[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if dx or dy or dz],
        dtype=np.float64,
    )
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    re_pts = right_spheres[:, None, :3] + dirs[None, :, :] * right_spheres[:, None, 3:4]  # (317, 26, 3)
    in_temporal = _point_inside_primitive_np(re_pts, macro[17])
    assert bool(np.all(in_temporal)), "Not all right-ear spheres lie inside macro[17] temporal bone!"

    # 2. Left ear: pairwise AABB disjointness, strict containment inside brain macro[1],
    #    and ZERO overlap with macro[2..17]
    lo = left_ellipsoids[:, :3] - left_ellipsoids[:, 3:6]
    hi = left_ellipsoids[:, :3] + left_ellipsoids[:, 3:6]
    ov = np.all((lo[:, None, :] < hi[None, :, :] - 1e-9) & (hi[:, None, :] > lo[None, :, :] + 1e-9), axis=-1)
    np.fill_diagonal(ov, False)
    n_left_ov = int(ov.sum() // 2)
    assert n_left_ov == 0, f"Left-ear ellipsoids overlap: {n_left_ov}"

    le_pts = left_ellipsoids[:, None, :3] + dirs[None, :, :] * left_ellipsoids[:, None, 3:6]  # (144, 26, 3)
    in_brain = _point_inside_primitive_np(le_pts, macro[1])
    assert bool(np.all(in_brain)), "Not all left-ear ellipsoids lie inside brain macro[1]!"

    other_hits = 0
    for mp in macro[2:]:
        other_hits += int(np.sum(_point_inside_primitive_np(le_pts, mp)))
    assert other_hits == 0, f"Left-ear ellipsoids overlap macro[2..17]: {other_hits} boundary hits!"

    return {
        "right_ear_count": int(len(right_spheres)),
        "right_ear_min_gap_mm": min_re_gap_mm,
        "right_ear_all_inside_temporal_bone": True,
        "left_ear_count": int(len(left_ellipsoids)),
        "left_ear_pairwise_overlaps": n_left_ov,
        "left_ear_all_inside_brain_only": True,
        "left_ear_other_macro_hits": other_hits,
    }


# ---------------------------------------------------------------------------
# 3. Exact Analytic Ray-Primitive Interval Intersections (PyTorch float64/32)
# ---------------------------------------------------------------------------


def _clip_slab_torch(
    o_c: torch.Tensor,
    u_c: torch.Tensor,
    lo_val: float,
    hi_val: float,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersect [t0, t1] with lo_val <= o_c + t * u_c <= hi_val."""
    eps = 1e-12
    parallel = torch.abs(u_c) <= eps
    out_par = parallel & ((o_c < lo_val) | (o_c > hi_val))
    safe_u = torch.where(parallel, torch.ones_like(u_c), u_c)
    ta = (lo_val - o_c) / safe_u
    tb = (hi_val - o_c) / safe_u
    s0 = torch.minimum(ta, tb)
    s1 = torch.maximum(ta, tb)
    t0 = torch.where(parallel, t0, torch.maximum(t0, s0))
    t1 = torch.where(parallel, t1, torch.minimum(t1, s1))
    invalid = out_par | (t1 <= t0)
    t0 = torch.where(invalid, torch.zeros_like(t0), t0)
    t1 = torch.where(invalid, torch.zeros_like(t1), t1)
    return t0, t1


def _clip_halfspace_torch(
    o_c: torch.Tensor,
    u_c: torch.Tensor,
    sign: float,
    val: float,
    t0: torch.Tensor,
    t1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Intersect [t0, t1] with sign*(o_c + t*u_c) <= sign*val (sign=+1 for <=, -1 for >=)."""
    # sign * u_c * t <= sign * (val - o_c)
    su = sign * u_c
    rhs = sign * (val - o_c)
    eps = 1e-12
    parallel = torch.abs(su) <= eps
    out_par = parallel & (rhs < 0.0)
    safe_su = torch.where(parallel, torch.ones_like(su), su)
    t_cut = rhs / safe_su
    t1 = torch.where((~parallel) & (su > 0.0), torch.minimum(t1, t_cut), t1)
    t0 = torch.where((~parallel) & (su < 0.0), torch.maximum(t0, t_cut), t0)
    invalid = out_par | (t1 <= t0)
    t0 = torch.where(invalid, torch.zeros_like(t0), t0)
    t1 = torch.where(invalid, torch.zeros_like(t1), t1)
    return t0, t1


def ray_primitive_interval_torch(
    p_src: torch.Tensor,
    u_dir: torch.Tensor,
    prim: ForbildPrimitive,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact analytic ray intersection [t0, t1] in mm (t0 == t1 == 0 if miss).

    ``p_src`` and unit direction ``u_dir`` have broadcastable shape ``(..., 3)``.
    """
    dev = u_dir.device
    dt = u_dir.dtype
    c = torch.tensor(prim.center_mm, device=dev, dtype=dt)
    o = p_src - c  # (..., 3)

    if prim.kind in ("Sphere", "Ellipsoid", "Ellipsoid_free"):
        if prim.kind == "Ellipsoid_free":
            rot = torch.tensor(prim.rot, device=dev, dtype=dt)
            ol = torch.matmul(o, rot)
            ul = torch.matmul(u_dir, rot)
        else:
            ol = o
            ul = u_dir
        inv_a = torch.tensor([1.0 / prim.axes_mm[0], 1.0 / prim.axes_mm[1], 1.0 / prim.axes_mm[2]], device=dev, dtype=dt)
        os_ = ol * inv_a
        us_ = ul * inv_a
        A = torch.sum(us_ * us_, dim=-1)
        B = 2.0 * torch.sum(os_ * us_, dim=-1)
        C_q = torch.sum(os_ * os_, dim=-1) - 1.0
        disc = B * B - 4.0 * A * C_q
        hit = disc > 0.0
        sqrt_d = torch.sqrt(torch.clamp(disc, min=0.0))
        denom = torch.where(A > 1e-15, 2.0 * A, torch.ones_like(A))
        t0 = torch.where(hit, (-B - sqrt_d) / denom, torch.zeros_like(A))
        t1 = torch.where(hit, (-B + sqrt_d) / denom, torch.zeros_like(A))
        if prim.clip_axis is not None:
            t0, t1 = _clip_halfspace_torch(
                p_src[..., prim.clip_axis].expand_as(t0),
                u_dir[..., prim.clip_axis],
                prim.clip_sign,
                prim.clip_val_mm,
                t0,
                t1,
            )
        return t0, t1

    if prim.kind == "Ellipt_Cyl":
        rot = torch.tensor(prim.rot, device=dev, dtype=dt)
        ol = torch.matmul(o, rot)
        ul = torch.matmul(u_dir, rot)
        a, b, length = prim.axes_mm
        ox_s, oy_s = ol[..., 0] / a, ol[..., 1] / b
        ux_s, uy_s = ul[..., 0] / a, ul[..., 1] / b
        A = ux_s * ux_s + uy_s * uy_s
        B = 2.0 * (ox_s * ux_s + oy_s * uy_s)
        C_q = ox_s * ox_s + oy_s * oy_s - 1.0
        par = A <= 1e-14
        disc = B * B - 4.0 * A * C_q
        safe_A = torch.where(par, torch.ones_like(A), A)
        sqrt_d = torch.sqrt(torch.clamp(disc, min=0.0))
        t0_q = (-B - sqrt_d) / (2.0 * safe_A)
        t1_q = (-B + sqrt_d) / (2.0 * safe_A)
        big = torch.full_like(A, 1e9)
        t0 = torch.where(par, torch.where(C_q < 0.0, -big, torch.zeros_like(A)), torch.where(disc > 0.0, t0_q, torch.zeros_like(A)))
        t1 = torch.where(par, torch.where(C_q < 0.0, big, torch.zeros_like(A)), torch.where(disc > 0.0, t1_q, torch.zeros_like(A)))
        t0, t1 = _clip_slab_torch(ol[..., 2].expand_as(t0), ul[..., 2], -0.5 * length, 0.5 * length, t0, t1)
        return t0, t1

    if prim.kind == "Cone_y":
        r1, r2, length = prim.axes_mm
        r0 = 0.5 * (r1 + r2)
        k = (r2 - r1) / length
        big = torch.full(u_dir.shape[:-1], 1e9, device=dev, dtype=dt)
        s0, s1 = _clip_slab_torch(o[..., 1].expand_as(big), u_dir[..., 1], -0.5 * length, 0.5 * length, -big, big)
        slab_ok = s1 > s0

        alpha = r0 + k * o[..., 1]
        beta = k * u_dir[..., 1]
        ox, oz = o[..., 0], o[..., 2]
        ux, uz = u_dir[..., 0], u_dir[..., 2]
        A = ux * ux + uz * uz - beta * beta
        B = 2.0 * (ox * ux + oz * uz - alpha * beta)
        C_q = ox * ox + oz * oz - alpha * alpha

        f_s0 = (A * s0 + B) * s0 + C_q
        f_s1 = (A * s1 + B) * s1 + C_q
        in_s0 = f_s0 <= 0.0
        in_s1 = f_s1 <= 0.0

        disc = B * B - 4.0 * A * C_q
        sqrt_d = torch.sqrt(torch.clamp(disc, min=0.0))
        eps_a = 1e-12
        pos_a = A > eps_a
        neg_a = A < -eps_a
        lin_a = (~pos_a) & (~neg_a)
        safe_2a = torch.where(lin_a, torch.ones_like(A), 2.0 * A)
        r_a = (-B - sqrt_d) / safe_2a
        r_b = (-B + sqrt_d) / safe_2a
        r_lo = torch.minimum(r_a, r_b)
        r_hi = torch.maximum(r_a, r_b)

        # Case A > 0: f <= 0 on [r_lo, r_hi]
        t0_pos = torch.where(disc > 0.0, torch.maximum(s0, r_lo), torch.zeros_like(A))
        t1_pos = torch.where(disc > 0.0, torch.minimum(s1, r_hi), torch.zeros_like(A))

        # Case A < 0: f <= 0 on (-inf, r_lo] U [r_hi, +inf); convex slab intersects at most one piece
        t0_neg = torch.where(
            in_s0 & in_s1,
            s0,
            torch.where(in_s0, s0, torch.where(in_s1, torch.maximum(s0, r_hi), torch.zeros_like(A))),
        )
        t1_neg = torch.where(
            in_s0 & in_s1,
            s1,
            torch.where(in_s0, torch.minimum(s1, r_lo), torch.where(in_s1, s1, torch.zeros_like(A))),
        )

        # Case A ~ 0: linear B*t + C_q <= 0
        safe_b = torch.where(torch.abs(B) > 1e-12, B, torch.ones_like(B))
        t_lin = -C_q / safe_b
        t0_lin = torch.where(
            torch.abs(B) <= 1e-12,
            torch.where(C_q <= 0.0, s0, torch.zeros_like(A)),
            torch.where(B > 0.0, s0, torch.maximum(s0, t_lin)),
        )
        t1_lin = torch.where(
            torch.abs(B) <= 1e-12,
            torch.where(C_q <= 0.0, s1, torch.zeros_like(A)),
            torch.where(B > 0.0, torch.minimum(s1, t_lin), s1),
        )

        t0 = torch.where(pos_a, t0_pos, torch.where(neg_a, t0_neg, t0_lin))
        t1 = torch.where(pos_a, t1_pos, torch.where(neg_a, t1_neg, t1_lin))
        valid = slab_ok & (t1 > t0)
        return torch.where(valid, t0, torch.zeros_like(t0)), torch.where(valid, t1, torch.zeros_like(t1))

    raise ValueError(f"Unsupported kind: {prim.kind}")


# ---------------------------------------------------------------------------
# 4. Exact Priority-Override CSG Line Integration (Macro Sweep + Micro Delta)
# ---------------------------------------------------------------------------


def _eval_csg_sweep_torch(
    p_src: torch.Tensor,
    u_dir: torch.Tensor,
    primitives: list[ForbildPrimitive],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact priority-override CSG interval sweep over ``M`` primitives.

    ``p_src`` and ``u_dir`` have flat shape ``(N, 3)`` (unit ``u_dir``).
    Returns exact ``(L_water_mm, L_bone_mm)`` with shape ``(N,)``.
    """
    dev = u_dir.device
    dt = u_dir.dtype
    n_rays = u_dir.shape[0]
    m = len(primitives)

    t0s = torch.empty((n_rays, m), device=dev, dtype=dt)
    t1s = torch.empty((n_rays, m), device=dev, dtype=dt)
    w_vals = torch.tensor([0.0 if p.is_bone else p.rho for p in primitives], device=dev, dtype=dt)
    b_vals = torch.tensor([1.0 if p.is_bone else 0.0 for p in primitives], device=dev, dtype=dt)

    for i, prim in enumerate(primitives):
        a, b = ray_primitive_interval_torch(p_src, u_dir, prim)
        t0s[:, i] = a
        t1s[:, i] = b

    # Clamp intervals to t >= 0 (in front of source; all head primitives are > 450 mm from source)
    t0s = torch.clamp(t0s, min=0.0)
    t1s = torch.clamp(t1s, min=0.0)
    active = t1s > t0s + 1e-12  # (N, M)

    # Sort all 2M event endpoints per ray: (N, 2M)
    events = torch.cat([t0s, t1s], dim=-1)
    events, _ = torch.sort(events, dim=-1)

    seg_len = events[:, 1:] - events[:, :-1]  # (N, 2M-1)
    seg_mid = 0.5 * (events[:, 1:] + events[:, :-1])  # (N, 2M-1)
    valid_seg = seg_len > 1e-12

    # Membership of each midpoint in each primitive: (N, 2M-1, M)
    in_prim = (
        active[:, None, :]
        & (seg_mid[:, :, None] > t0s[:, None, :])
        & (seg_mid[:, :, None] < t1s[:, None, :])
    )
    # Highest-index active primitive wins (painter's priority order)
    idx_grid = torch.arange(1, m + 1, device=dev, dtype=torch.int32)[None, None, :]
    winner_1based = torch.amax(torch.where(in_prim, idx_grid, torch.zeros_like(idx_grid)), dim=-1)  # (N, 2M-1)
    has_winner = valid_seg & (winner_1based > 0)
    winner_idx = torch.clamp(winner_1based - 1, min=0).long()

    seg_w = torch.where(has_winner, w_vals[winner_idx] * seg_len, torch.zeros_like(seg_len))
    seg_b = torch.where(has_winner, b_vals[winner_idx] * seg_len, torch.zeros_like(seg_len))
    return torch.sum(seg_w, dim=-1), torch.sum(seg_b, dim=-1)


def _ray_aabb_hit_torch(
    p_src: torch.Tensor,
    u_dir: torch.Tensor,
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> torch.Tensor:
    """Fast vectorized ray-AABB culling mask for micro-primitive clusters."""
    dev, dt = u_dir.device, u_dir.dtype
    lo = torch.tensor(bmin, device=dev, dtype=dt)
    hi = torch.tensor(bmax, device=dev, dtype=dt)
    eps = 1e-12
    par = torch.abs(u_dir) <= eps
    safe_u = torch.where(par, torch.ones_like(u_dir), u_dir)
    t1 = (lo - p_src) / safe_u
    t2 = (hi - p_src) / safe_u
    tmin = torch.minimum(t1, t2)
    tmax = torch.maximum(t1, t2)
    # Parallel axes must already lie within [lo, hi]
    par_out = torch.any(par & ((p_src < lo) | (p_src > hi)), dim=-1)
    tmin = torch.where(par, torch.full_like(tmin, -1e9), tmin)
    tmax = torch.where(par, torch.full_like(tmax, 1e9), tmax)
    enter = torch.amax(tmin, dim=-1)
    exit_ = torch.amin(tmax, dim=-1)
    return (~par_out) & (exit_ > torch.clamp(enter, min=0.0))


def eval_forbild_rays_fast_torch(
    p_src: torch.Tensor,
    u_dir: torch.Tensor,
    model: ForbildHeadModel,
    *,
    micro_chunk: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact decomposed FORBILD line integrals (L_water_mm, L_bone_mm) for rays (N, 3)."""
    dev, dt = u_dir.device, u_dir.dtype
    lw, lb = _eval_csg_sweep_torch(p_src, u_dir, model.macro_primitives)

    # 1. Right inner ear: 317 disjoint air spheres strictly inside temporal bone (#17, bone=1 -> bone=0)
    re_arr = model.right_ear_spheres
    re_min = tuple((re_arr[:, :3] - re_arr[:, 3:4]).min(axis=0) - 0.5)
    re_max = tuple((re_arr[:, :3] + re_arr[:, 3:4]).max(axis=0) + 0.5)
    re_hit = _ray_aabb_hit_torch(p_src, u_dir, re_min, re_max)
    if bool(torch.any(re_hit)):
        idx_re = torch.nonzero(re_hit, as_tuple=False).squeeze(-1)
        ps = p_src[idx_re]  # (K, 3)
        ud = u_dir[idx_re]  # (K, 3)
        re_t = torch.tensor(re_arr, device=dev, dtype=dt)  # (317, 4)
        dl_air = torch.zeros((ps.shape[0],), device=dev, dtype=dt)
        for s0 in range(0, re_t.shape[0], micro_chunk):
            blk = re_t[s0 : s0 + micro_chunk]  # (C, 4)
            oc = ps[:, None, :] - blk[None, :, :3]  # (K, C, 3)
            b_dot = torch.sum(oc * ud[:, None, :], dim=-1)  # (K, C) since |ud|=1
            c_q = torch.sum(oc * oc, dim=-1) - blk[None, :, 3] ** 2
            disc = b_dot * b_dot - c_q
            chord = 2.0 * torch.sqrt(torch.clamp(disc, min=0.0))
            dl_air = dl_air + torch.sum(chord, dim=-1)
        lb[idx_re] = torch.clamp(lb[idx_re] - dl_air, min=0.0)

    # 2. Left inner ear: 144 disjoint bone ellipsoids strictly inside brain (#1, rho=1.050 -> bone=1)
    le_arr = model.left_ear_ellipsoids
    le_min = tuple((le_arr[:, :3] - le_arr[:, 3:6]).min(axis=0) - 0.5)
    le_max = tuple((le_arr[:, :3] + le_arr[:, 3:6]).max(axis=0) + 0.5)
    le_hit = _ray_aabb_hit_torch(p_src, u_dir, le_min, le_max)
    if bool(torch.any(le_hit)):
        idx_le = torch.nonzero(le_hit, as_tuple=False).squeeze(-1)
        ps = p_src[idx_le]  # (K, 3)
        ud = u_dir[idx_le]  # (K, 3)
        le_t = torch.tensor(le_arr, device=dev, dtype=dt)  # (144, 6)
        dl_bone = torch.zeros((ps.shape[0],), device=dev, dtype=dt)
        for s0 in range(0, le_t.shape[0], micro_chunk):
            blk = le_t[s0 : s0 + micro_chunk]  # (C, 6)
            inv_axes = 1.0 / blk[None, :, 3:6]  # (1, C, 3)
            os_ = (ps[:, None, :] - blk[None, :, :3]) * inv_axes
            us_ = ud[:, None, :] * inv_axes
            A = torch.sum(us_ * us_, dim=-1)
            B = 2.0 * torch.sum(os_ * us_, dim=-1)
            C_q = torch.sum(os_ * os_, dim=-1) - 1.0
            disc = B * B - 4.0 * A * C_q
            chord = torch.sqrt(torch.clamp(disc, min=0.0)) / torch.clamp(A, min=1e-15)
            dl_bone = dl_bone + torch.sum(chord, dim=-1)
        lb[idx_le] = lb[idx_le] + dl_bone
        lw[idx_le] = torch.clamp(lw[idx_le] - FORBILD_BRAIN_RHO * dl_bone, min=0.0)

    return lw, lb


def trace_forbild_bruteforce_cpu(
    p_src_np: np.ndarray,
    u_dir_np: np.ndarray,
    model: ForbildHeadModel,
) -> tuple[np.ndarray, np.ndarray]:
    """Brute-force 479-primitive exact CSG reference on CPU float64 for unit-test verification."""
    p_src = torch.as_tensor(p_src_np, dtype=torch.float64)
    u_dir = torch.as_tensor(u_dir_np, dtype=torch.float64)
    u_dir = u_dir / torch.linalg.norm(u_dir, dim=-1, keepdim=True)
    lw, lb = _eval_csg_sweep_torch(p_src, u_dir, model.all_primitives)
    return lw.numpy(), lb.numpy()


def project_forbild_sinograms(
    model: ForbildHeadModel,
    geometry: SimpleNamespace,
    *,
    sub_rays: int = 2,
    device: torch.device | str = "cpu",
    view_chunk: int = 16,
    dtype: torch.dtype = torch.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent analytic curved-detector CSG projection of official 3D FORBILD Head.

    Returns ``(L_water_mm, L_bone_mm)`` with shape ``(N_views, V_rows, U_cols)`` float32.
    Mode 1 (canonical 70 keV FORBILD): ``L_mono_eq = L_water_mm + 1.800 * L_bone_mm``.
    Mode 2 (120 kVp NIST cortical bone): feed ``(L_water_mm, L_bone_mm)`` directly to
    ``PhysicsModel.polychromatic_sinogram``.
    """
    dev = torch.device(device)
    n_views = int(geometry.total_projs)
    rows = int(geometry.detector_rows)
    cols = int(geometry.detector_cols)
    sod = float(geometry.sod)
    sdd = float(geometry.sdd)
    du_rad = float(geometry.detector_psize_u)
    dw_mm = float(geometry.detector_psize_w)

    phi_all = torch.as_tensor(
        np.asarray(geometry.source_pos, dtype=np.float64) + float(geometry.lambda_0),
        device=dev,
        dtype=dtype,
    )
    zs_all = torch.as_tensor(
        np.asarray(geometry.gantry_movements, dtype=np.float64) + float(geometry.gantry_begin_z),
        device=dev,
        dtype=dtype,
    )
    col_base = torch.as_tensor(np.asarray(geometry.col_coords, dtype=np.float64), device=dev, dtype=dtype)
    row_base = torch.as_tensor(np.asarray(geometry.row_coords, dtype=np.float64), device=dev, dtype=dtype)

    sub_offs = (np.arange(sub_rays, dtype=np.float64) + 0.5) / sub_rays - 0.5
    sub_pairs = [(float(ow * dw_mm), float(ou * du_rad)) for ow in sub_offs for ou in sub_offs]
    inv_n_sub = 1.0 / float(len(sub_pairs))

    out_w = np.zeros((n_views, rows, cols), dtype=np.float32)
    out_b = np.zeros((n_views, rows, cols), dtype=np.float32)

    for v0 in range(0, n_views, view_chunk):
        v1 = min(v0 + view_chunk, n_views)
        b_sz = v1 - v0
        phi = phi_all[v0:v1]
        zs = zs_all[v0:v1]
        c_phi = torch.cos(phi)
        s_phi = torch.sin(phi)
        p_src_v = torch.stack([sod * c_phi, sod * s_phi, zs], dim=-1)[:, None, None, :]  # (B,1,1,3)
        ev = torch.stack([-c_phi, -s_phi, torch.zeros_like(c_phi)], dim=-1)[:, None, None, :]
        eu = torch.stack([-s_phi, c_phi, torch.zeros_like(c_phi)], dim=-1)[:, None, None, :]

        lw_acc = torch.zeros((b_sz, rows, cols), device=dev, dtype=dtype)
        lb_acc = torch.zeros((b_sz, rows, cols), device=dev, dtype=dtype)

        for dw_off, du_off in sub_pairs:
            alpha = col_base + du_off
            w_row = row_base + dw_off
            ca = (sdd * torch.cos(alpha))[None, None, :, None]
            sa = (sdd * torch.sin(alpha))[None, None, :, None]
            p_dst = p_src_v + ca * ev + sa * eu
            p_dst = p_dst.expand(-1, rows, -1, -1).clone()
            p_dst[..., 2] = p_dst[..., 2] + w_row[None, :, None]

            vec = p_dst - p_src_v
            u_dir = vec / torch.clamp(torch.linalg.norm(vec, dim=-1, keepdim=True), min=1e-12)
            p_src_flat = p_src_v.expand_as(p_dst).reshape(-1, 3)
            u_dir_flat = u_dir.reshape(-1, 3)

            lw_sub, lb_sub = eval_forbild_rays_fast_torch(p_src_flat, u_dir_flat, model)
            lw_acc += lw_sub.reshape(b_sz, rows, cols)
            lb_acc += lb_sub.reshape(b_sz, rows, cols)

        out_w[v0:v1] = (lw_acc * inv_n_sub).cpu().numpy().astype(np.float32)
        out_b[v0:v1] = (lb_acc * inv_n_sub).cpu().numpy().astype(np.float32)

    return out_w, out_b


# ---------------------------------------------------------------------------
# 5. Exact Analytical 3D Ground Truth & Strictly Eroded ROI Manifest
# ---------------------------------------------------------------------------


def eval_forbild_ground_truth(
    model: ForbildHeadModel,
    physics: H.PhysicsModel,
    *,
    volume_shape: tuple[int, int, int] = (128, 352, 352),
    voxel_spacing_zyx: tuple[float, float, float] = (0.75, 0.75, 0.75),
    sub: int = 4,
    z_chunk: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Supersampled exact priority-override GT in HU for both modes.

    Returns ``(gt_mono_canonical_hu, gt_poly_vmi70_hu)`` float32 ``(Z, Y, X)``.
    - ``gt_mono_canonical_hu``: official FORBILD ``HU = 1000 * (rho - 1)`` (bone = +800 HU).
    - ``gt_poly_vmi70_hu``: NIST SRD 126 cortical-bone VMI at 70 keV (bone = +1593.5 HU).
    """
    nz, ny, nx = volume_shape
    dz, dy, dx = voxel_spacing_zyx
    zc = (np.arange(nz, dtype=np.float64) - (nz - 1) / 2.0) * dz
    yc = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * dy
    xc = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * dx

    offs = (np.arange(sub, dtype=np.float64) + 0.5) / sub - 0.5
    bone_vmi70_rho = float(physics.mu_bone_70 / physics.mu_water_70)

    gt_mono_rho = np.zeros(volume_shape, dtype=np.float64)
    gt_poly_rho = np.zeros(volume_shape, dtype=np.float64)

    re_arr = model.right_ear_spheres
    le_arr = model.left_ear_ellipsoids
    re_z_lo, re_z_hi = float((re_arr[:, 2] - re_arr[:, 3]).min()), float((re_arr[:, 2] + re_arr[:, 3]).max())
    le_z_lo, le_z_hi = float((le_arr[:, 2] - le_arr[:, 5]).min()), float((le_arr[:, 2] + le_arr[:, 5]).max())

    # Precompute 2D base grid indices for micro-cluster bounding boxes
    re_x_mask = (xc >= (re_arr[:, 0] - re_arr[:, 3]).min() - dx) & (xc <= (re_arr[:, 0] + re_arr[:, 3]).max() + dx)
    re_y_mask = (yc >= (re_arr[:, 1] - re_arr[:, 3]).min() - dy) & (yc <= (re_arr[:, 1] + re_arr[:, 3]).max() + dy)
    re_ix = np.nonzero(re_x_mask)[0]
    re_iy = np.nonzero(re_y_mask)[0]

    le_x_mask = (xc >= (le_arr[:, 0] - le_arr[:, 3]).min() - dx) & (xc <= (le_arr[:, 0] + le_arr[:, 3]).max() + dx)
    le_y_mask = (yc >= (le_arr[:, 1] - le_arr[:, 4]).min() - dy) & (yc <= (le_arr[:, 1] + le_arr[:, 4]).max() + dy)
    le_ix = np.nonzero(le_x_mask)[0]
    le_iy = np.nonzero(le_y_mask)[0]

    inv_sub3 = 1.0 / float(sub ** 3)
    for oz in offs:
        for oy in offs:
            for ox in offs:
                xs = xc + ox * dx
                ys = yc + oy * dy
                yy, xx = np.meshgrid(ys, xs, indexing="ij")  # (ny, nx)
                for z0 in range(0, nz, z_chunk):
                    z1 = min(z0 + z_chunk, nz)
                    zs = zc[z0:z1] + oz * dz
                    zz = zs[:, None, None]
                    pts = np.empty((z1 - z0, ny, nx, 3), dtype=np.float64)
                    pts[..., 0] = xx[None, :, :]
                    pts[..., 1] = yy[None, :, :]
                    pts[..., 2] = zz

                    rho_m = np.zeros((z1 - z0, ny, nx), dtype=np.float64)
                    rho_p = np.zeros((z1 - z0, ny, nx), dtype=np.float64)
                    for prim in model.macro_primitives:
                        mask = _point_inside_primitive_np(pts, prim)
                        if np.any(mask):
                            rho_m[mask] = prim.rho
                            rho_p[mask] = bone_vmi70_rho if prim.is_bone else prim.rho

                    # Right inner-ear air spheres inside sub-box
                    if zs.max() >= re_z_lo and zs.min() <= re_z_hi and len(re_ix) and len(re_iy):
                        sub_pts = pts[:, re_iy[:, None], re_ix[None, :], :]  # (bz, ry, rx, 3)
                        # Filter spheres intersecting this z slab
                        s_sel = (re_arr[:, 2] + re_arr[:, 3] >= zs.min()) & (re_arr[:, 2] - re_arr[:, 3] <= zs.max())
                        if np.any(s_sel):
                            sub_m = rho_m[:, re_iy[:, None], re_ix[None, :]]
                            sub_p = rho_p[:, re_iy[:, None], re_ix[None, :]]
                            for cx_, cy_, cz_, r_ in re_arr[s_sel]:
                                hit = (
                                    (sub_pts[..., 0] - cx_) ** 2
                                    + (sub_pts[..., 1] - cy_) ** 2
                                    + (sub_pts[..., 2] - cz_) ** 2
                                    <= r_ * r_
                                )
                                if np.any(hit):
                                    sub_m[hit] = 0.0
                                    sub_p[hit] = 0.0
                            rho_m[:, re_iy[:, None], re_ix[None, :]] = sub_m
                            rho_p[:, re_iy[:, None], re_ix[None, :]] = sub_p

                    # Left inner-ear bone ellipsoids inside sub-box
                    if zs.max() >= le_z_lo and zs.min() <= le_z_hi and len(le_ix) and len(le_iy):
                        sub_pts = pts[:, le_iy[:, None], le_ix[None, :], :]
                        e_sel = (le_arr[:, 2] + le_arr[:, 5] >= zs.min()) & (le_arr[:, 2] - le_arr[:, 5] <= zs.max())
                        if np.any(e_sel):
                            sub_m = rho_m[:, le_iy[:, None], le_ix[None, :]]
                            sub_p = rho_p[:, le_iy[:, None], le_ix[None, :]]
                            for cx_, cy_, cz_, rx_, ry_, rz_ in le_arr[e_sel]:
                                hit = (
                                    ((sub_pts[..., 0] - cx_) / rx_) ** 2
                                    + ((sub_pts[..., 1] - cy_) / ry_) ** 2
                                    + ((sub_pts[..., 2] - cz_) / rz_) ** 2
                                    <= 1.0
                                )
                                if np.any(hit):
                                    sub_m[hit] = FORBILD_BONE_RHO
                                    sub_p[hit] = bone_vmi70_rho
                            rho_m[:, le_iy[:, None], le_ix[None, :]] = sub_m
                            rho_p[:, le_iy[:, None], le_ix[None, :]] = sub_p

                    gt_mono_rho[z0:z1] += rho_m * inv_sub3
                    gt_poly_rho[z0:z1] += rho_p * inv_sub3

    gt_mono_hu = ((gt_mono_rho - 1.0) * 1000.0).astype(np.float32)
    gt_poly_hu = ((gt_poly_rho - 1.0) * 1000.0).astype(np.float32)
    return gt_mono_hu, gt_poly_hu


def build_forbild_roi_masks(
    gt_mono_hu: np.ndarray,
    model: ForbildHeadModel,
    *,
    voxel_spacing_zyx: tuple[float, float, float] = (0.75, 0.75, 0.75),
    erode_iters: int = 3,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Build strictly eroded homogeneous parenchyma ROIs + lesion & inner-ear ROIs.

    Every homogeneous parenchyma ROI is guaranteed to have ``GT_SD == 0.000 HU``
    (exact ``+50.0 HU`` ground truth) via 3-voxel 3D erosion away from every boundary.
    """
    nz, ny, nx = gt_mono_hu.shape
    dz, dy, dx = voxel_spacing_zyx
    zc = (np.arange(nz, dtype=np.float64) - (nz - 1) / 2.0) * dz
    yc = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * dy
    xc = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * dx
    zz, yy, xx = np.meshgrid(zc, yc, xc, indexing="ij")

    # Homogeneous brain parenchyma: exact +50.0 HU (+/- 0.05 HU tolerance)
    pure_brain = np.abs(gt_mono_hu - 50.0) < 0.05
    eroded_brain = binary_erosion(pure_brain, iterations=erode_iters)

    z_safe = np.abs(zz) <= 42.0
    brain_all = eroded_brain & z_safe
    brain_central = eroded_brain & (np.abs(zz) <= 12.0)
    brain_offmid = eroded_brain & (np.abs(zz) >= 25.0) & (np.abs(zz) <= 42.0)
    brain_pf_base = eroded_brain & (np.abs(zz) <= 15.0) & (yy >= 15.0)

    # Low-contrast subdural hematoma "13" (+55.0 HU, +5.0 HU contrast)
    p13 = next(p for p in model.macro_primitives if p.name == "13")
    pts_full = np.stack([xx, yy, zz], axis=-1)
    subdural_raw = _point_inside_primitive_np(pts_full, p13) & (np.abs(gt_mono_hu - 55.0) < 0.1)
    subdural_core = binary_erosion(subdural_raw, iterations=1)
    dist_p13 = np.sqrt(
        (xx - p13.center_mm[0]) ** 2 + (yy - p13.center_mm[1]) ** 2 + (zz - p13.center_mm[2]) ** 2
    )
    subdural_bg = eroded_brain & (dist_p13 >= 14.0) & (dist_p13 <= 28.0) & (np.abs(zz) <= 15.0)

    # Low-contrast posterior spheres "3" (+52.5 HU) & "4" (+47.5 HU)
    p3 = next(p for p in model.macro_primitives if p.name == "3")
    p4 = next(p for p in model.macro_primitives if p.name == "4")
    s3_core = binary_erosion(_point_inside_primitive_np(pts_full, p3) & (np.abs(gt_mono_hu - 52.5) < 0.1), iterations=1)
    s4_core = binary_erosion(_point_inside_primitive_np(pts_full, p4) & (np.abs(gt_mono_hu - 47.5) < 0.1), iterations=1)
    s34_bg = eroded_brain & (np.abs(xx) <= 25.0) & (yy <= -65.0) & (yy >= -105.0) & (np.abs(zz) <= 10.0)

    # Right inner-ear air-bubble lattice ROI (temporal bone box)
    right_ear_box = (xx >= 52.0) & (xx <= 90.0) & (np.abs(yy) <= 14.0) & (np.abs(zz) <= 10.5)

    rois = {
        "Brain_All": brain_all,
        "Brain_Central": brain_central,
        "Brain_OffMid": brain_offmid,
        "Brain_PF_Base": brain_pf_base,
        "Subdural_13": subdural_core,
        "Subdural_13_BG": subdural_bg,
        "Sphere3_p2p5": s3_core,
        "Sphere4_m2p5": s4_core,
        "Sphere34_BG": s34_bg,
        "RightEar_Bubbles": right_ear_box,
    }

    manifest: dict[str, Any] = {}
    for name, mask in rois.items():
        n_vox = int(mask.sum())
        assert n_vox > 0, f"Empty FORBILD ROI: {name}"
        vals = gt_mono_hu[mask].astype(np.float64)
        z_vals = zz[mask]
        manifest[name] = {
            "voxels": n_vox,
            "gt_mean_hu": float(vals.mean()),
            "gt_sd_hu": float(vals.std()),
            "z_min_mm": float(z_vals.min()),
            "z_max_mm": float(z_vals.max()),
        }

    # Hard zero-leakage assertion on all 4 homogeneous parenchyma ROIs
    for pname in ("Brain_All", "Brain_Central", "Brain_OffMid", "Brain_PF_Base"):
        assert manifest[pname]["gt_sd_hu"] < 1e-3, f"Non-zero GT_SD in {pname}: {manifest[pname]}"
        assert abs(manifest[pname]["gt_mean_hu"] - 50.0) < 1e-3, f"GT mean drift in {pname}"

    return rois, manifest


def score_forbild_volume(
    vol_hu: np.ndarray,
    gt_hu: np.ndarray,
    rois: dict[str, np.ndarray],
) -> dict[str, float]:
    """Compute quantitative metrics on a reconstructed 3D FORBILD head volume."""
    out: dict[str, float] = {}
    for rname in ("Brain_All", "Brain_Central", "Brain_OffMid", "Brain_PF_Base"):
        m = rois[rname]
        err = (vol_hu[m] - gt_hu[m]).astype(np.float64)
        out[f"{rname}_rmse"] = float(np.sqrt(np.mean(err ** 2)))
        out[f"{rname}_bias"] = float(np.mean(err))
        out[f"{rname}_sd"] = float(np.std(vol_hu[m].astype(np.float64)))

    # Subdural hematoma "13" (+5.0 HU nominal contrast)
    m_les = rois["Subdural_13"]
    m_bg = rois["Subdural_13_BG"]
    c_les = float(np.mean(vol_hu[m_les].astype(np.float64)) - np.mean(vol_hu[m_bg].astype(np.float64)))
    sd_bg = float(np.std(vol_hu[m_bg].astype(np.float64)))
    out["Subdural13_contrast_hu"] = c_les
    out["Subdural13_contrast_err_hu"] = float(c_les - 5.0)
    out["Subdural13_cnr"] = float(abs(c_les) / max(sd_bg, 1e-6))

    # Low-contrast spheres "3" (+2.5 HU) & "4" (-2.5 HU)
    bg34 = float(np.mean(vol_hu[rois["Sphere34_BG"]].astype(np.float64)))
    c3 = float(np.mean(vol_hu[rois["Sphere3_p2p5"]].astype(np.float64)) - bg34)
    c4 = float(np.mean(vol_hu[rois["Sphere4_m2p5"]].astype(np.float64)) - bg34)
    out["Sphere3_contrast_hu"] = c3
    out["Sphere4_contrast_hu"] = c4

    # Right inner-ear air-bubble structural RMSE & Pearson r
    m_re = rois["RightEar_Bubbles"]
    v_re = vol_hu[m_re].astype(np.float64)
    g_re = gt_hu[m_re].astype(np.float64)
    out["RightEar_rmse"] = float(np.sqrt(np.mean((v_re - g_re) ** 2)))
    v_c = v_re - v_re.mean()
    g_c = g_re - g_re.mean()
    out["RightEar_pearson_r"] = float(np.dot(v_c, g_c) / max(np.linalg.norm(v_c) * np.linalg.norm(g_c), 1e-12))
    return out
