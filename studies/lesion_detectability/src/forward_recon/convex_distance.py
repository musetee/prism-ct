"""Exact Euclidean distances from points and axis-aligned boxes to the convex CSG primitives.

Every primitive of both phantoms is convex, so one operation is enough: the orthogonal
projection of a point onto the solid. Distances follow from it, and the gap between a box and
a solid is the limit of alternating projections (Cheney & Goldstein 1959).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


def closest_on_ellipsoid_surface(p_local: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Closest point on the surface of an axis-aligned centred ellipsoid (any dimension).

    Solves ``sum (r_i y_i / (t + r_i^2))^2 = 1`` for its largest root by bisection, for points
    inside or outside.
    """
    p = np.asarray(p_local, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)
    sign = np.where(p < 0.0, -1.0, 1.0)
    y = np.abs(p)
    r2 = r * r
    k = int(np.argmin(r))
    r2_min = float(r2[k])

    def f(t: float) -> float:
        with np.errstate(divide="ignore"):
            q = np.where(y > 0.0, r * y / np.maximum(t + r2, 1e-300), 0.0)
        return float(np.sum(q * q) - 1.0)

    if y[k] <= 1e-12:
        # Degenerate interior case: the root may sit exactly at t = -r_min^2.
        others = np.abs(r2 - r2_min) > 1e-12
        x = np.zeros_like(y)
        x[others] = r2[others] * y[others] / (r2[others] - r2_min)
        s = float(np.sum((x[others] / r[others]) ** 2))
        if s <= 1.0 and not np.any(y[~others] > 1e-12):
            x[k] = r[k] * np.sqrt(max(1.0 - s, 0.0))
            return sign * x
    lo = -r2_min + float(r[k] * y[k])
    hi = -r2_min + float(np.linalg.norm(r * y)) + 1e-12
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if f(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    t = 0.5 * (lo + hi)
    return sign * (r2 * y / np.maximum(t + r2, 1e-300))


@dataclass(frozen=True)
class ConvexSolid:
    """Named convex solid: membership test and projection, both in world coordinates (mm)."""

    name: str
    material: str
    contains: Callable[[np.ndarray], bool]
    surface_point: Callable[[np.ndarray], np.ndarray]  # nearest boundary point

    def project(self, p: np.ndarray) -> np.ndarray:
        """Nearest point of the solid (``p`` itself when inside)."""
        return np.asarray(p, dtype=np.float64) if self.contains(p) else self.surface_point(p)

    def distance(self, p: np.ndarray) -> float:
        """Distance from a point outside the solid to it (0 inside)."""
        return float(np.linalg.norm(self.project(p) - p))

    def depth(self, p: np.ndarray) -> float:
        """Distance from a point inside the solid to its boundary (0 outside)."""
        return float(np.linalg.norm(self.surface_point(p) - p)) if self.contains(p) else 0.0

    def box_gap(self, lo: np.ndarray, hi: np.ndarray, iters: int = 20000) -> float:
        """Distance between the box ``[lo, hi]`` and the solid; 0 when they touch or overlap."""
        b = 0.5 * (lo + hi)
        prev = np.inf
        for _ in range(iters):
            s = self.project(b)
            b = np.clip(s, lo, hi)
            gap = float(np.linalg.norm(s - b))
            if gap < 1e-9:
                return 0.0
            if prev - gap < 1e-13:
                return gap
            prev = gap
        return prev

    def box_depth(self, lo: np.ndarray, hi: np.ndarray) -> float:
        """Clearance of a box held inside the solid (0 if any corner is outside).

        The depth function of a convex set is concave, so its minimum over a box is at a corner.
        """
        corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1]) for c in (lo[2], hi[2])])
        return min(self.depth(c) for c in corners)


def ellipsoid_solid(name: str, material: str, center: Any, radii: Any, world_to_local: Any) -> ConvexSolid:
    c = np.asarray(center, dtype=np.float64)
    r = np.asarray(radii, dtype=np.float64)
    rot = np.asarray(world_to_local, dtype=np.float64)

    def contains(p: np.ndarray) -> bool:
        q = rot @ (np.asarray(p, dtype=np.float64) - c) / r
        return bool(q @ q <= 1.0)

    def surface(p: np.ndarray) -> np.ndarray:
        return rot.T @ closest_on_ellipsoid_surface(rot @ (np.asarray(p, dtype=np.float64) - c), r) + c

    return ConvexSolid(name, material, contains, surface)


def forbild_solid(prim: Any, material: str, name: str | None = None) -> ConvexSolid:
    """Convex solid of one FORBILD primitive (all five primitive kinds, optional half-space clip)."""
    c = np.asarray(prim.center_mm, dtype=np.float64)
    label = name or f"#{prim.index}:{prim.name}"

    if prim.kind in ("Sphere", "Ellipsoid", "Ellipsoid_free") and prim.clip_axis is None:
        return ellipsoid_solid(label, material, c, prim.axes_mm, np.asarray(prim.rot).T)

    if prim.kind == "Ellipsoid":  # axis-aligned, clipped by one coordinate half-space
        ax = int(prim.clip_axis)
        r = np.asarray(prim.axes_mm, dtype=np.float64)
        rest = [i for i in range(3) if i != ax]
        section = r[rest] * np.sqrt(max(1.0 - ((prim.clip_val_mm - c[ax]) / r[ax]) ** 2, 0.0))

        def clipped(p: np.ndarray) -> bool:
            return bool(prim.clip_sign * (p[ax] - prim.clip_val_mm) <= 1e-12)

        def contains(p: np.ndarray) -> bool:
            q = (np.asarray(p, dtype=np.float64) - c) / r
            return bool(q @ q <= 1.0) and clipped(p)

        def surface(p: np.ndarray) -> np.ndarray:
            p = np.asarray(p, dtype=np.float64)
            cands = []
            s = closest_on_ellipsoid_surface(p - c, r) + c
            if clipped(s):
                cands.append(s)
            d = p.copy()
            d[ax] = prim.clip_val_mm
            uv = (p - c)[rest]
            if np.sum((uv / section) ** 2) > 1.0:
                d[rest] = closest_on_ellipsoid_surface(uv, section) + c[rest]
            cands.append(d)
            return min(cands, key=lambda q: float(np.linalg.norm(q - p)))

        return ConvexSolid(label, material, contains, surface)

    if prim.kind == "Ellipt_Cyl":
        rot = np.asarray(prim.rot, dtype=np.float64)
        ab = np.asarray(prim.axes_mm[:2], dtype=np.float64)
        half = 0.5 * float(prim.axes_mm[2])

        def contains(p: np.ndarray) -> bool:
            q = (np.asarray(p, dtype=np.float64) - c) @ rot
            return bool(np.sum((q[:2] / ab) ** 2) <= 1.0 and abs(q[2]) <= half)

        def surface(p: np.ndarray) -> np.ndarray:
            q = (np.asarray(p, dtype=np.float64) - c) @ rot
            in_side = bool(np.sum((q[:2] / ab) ** 2) <= 1.0)
            in_slab = abs(q[2]) <= half
            side = closest_on_ellipsoid_surface(q[:2], ab)
            cap = half if q[2] >= 0.0 else -half
            if in_side and in_slab:
                to_side = np.array([side[0], side[1], q[2]])
                to_cap = np.array([q[0], q[1], cap])
                out = min((to_side, to_cap), key=lambda v: float(np.linalg.norm(v - q)))
            else:
                xy = q[:2] if in_side else side
                out = np.array([xy[0], xy[1], float(np.clip(q[2], -half, half))])
            return rot @ out + c

        return ConvexSolid(label, material, contains, surface)

    if prim.kind == "Cone_y":
        r1, r2, length = (float(v) for v in prim.axes_mm)
        half = 0.5 * length
        poly = np.array([[0.0, -half], [r1, -half], [r2, half], [0.0, half]])  # (rho, y) profile

        def to_rho(p: np.ndarray) -> tuple[float, float, np.ndarray]:
            d = np.asarray(p, dtype=np.float64) - c
            rho = float(np.hypot(d[0], d[2]))
            e = np.array([d[0], 0.0, d[2]]) / rho if rho > 1e-12 else np.array([1.0, 0.0, 0.0])
            return rho, float(d[1]), e

        def contains(p: np.ndarray) -> bool:
            rho, y, _ = to_rho(p)
            return bool(abs(y) <= half and rho <= r1 + (r2 - r1) * (y + half) / length)

        def surface(p: np.ndarray) -> np.ndarray:
            rho, y, e = to_rho(p)
            q = np.array([rho, y])
            best, best_d = None, np.inf
            for a, b in ((poly[0], poly[1]), (poly[1], poly[2]), (poly[2], poly[3])):
                t = float(np.clip((q - a) @ (b - a) / ((b - a) @ (b - a)), 0.0, 1.0))
                s = a + t * (b - a)
                dist = float(np.linalg.norm(s - q))
                if dist < best_d:
                    best, best_d = s, dist
            return c + best[0] * e + np.array([0.0, best[1], 0.0])

        return ConvexSolid(label, material, contains, surface)

    raise ValueError(f"Unsupported FORBILD primitive kind {prim.kind!r}")
