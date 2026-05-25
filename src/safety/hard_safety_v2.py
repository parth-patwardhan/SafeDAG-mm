"""
hard_safety_v2.py
==================
Hard Safety Projection v2 — OBB-aware post-processing constraint solver.

What changed vs v1:
  * Collision check now uses oriented bounding boxes (OBB), not point centres.
    Vehicles have non-trivial extent (~4.5 x 1.9 m on nuScenes), so two
    centres 2.5 m apart can still overlap by >1 m in the box sense. v1 was
    geometrically too lenient; videos showed contact while the metric said
    "collision-free". v2 fixes this.
  * Default safety radius bumped from 2.5 m to 4.0 m (sum of half-lengths
    of two head-to-tail nuScenes vehicles, with small buffer).
  * Optional road-snap step: if a projected point falls outside the road
    polygon, snap it to the nearest on-road point. Off by default to
    preserve the v1 behaviour for runs that don't pass a road polygon.
  * Two collision metrics reported by design:
      - point_collision_rate  (centre-distance < radius)  -- prior-work compat
      - obb_collision_rate    (any timestep's boxes overlap) -- strict, honest

Drop-in replacement for hard_safety.HardSafetyProjection.

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

try:
    from shapely.geometry import Point, Polygon as ShapelyPolygon
    from shapely.affinity import rotate as shapely_rotate, translate as shapely_translate
    from shapely.ops import nearest_points, unary_union
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False


# nuScenes vehicle defaults (metres). The vehicle class on nuScenes spans
# ~4.5 x 1.9; we use 4.5 x 2.0 to be slightly conservative.
DEFAULT_EGO_LENGTH = 4.5
DEFAULT_EGO_WIDTH = 2.0
DEFAULT_NBR_LENGTH = 4.5
DEFAULT_NBR_WIDTH = 2.0


# ─────────────────────────────────────────────────────────────────────────────
# OBB helpers
# ─────────────────────────────────────────────────────────────────────────────

def _heading_from_trajectory(traj: np.ndarray, idx: int) -> float:
    """Heading angle (radians) at step `idx` of trajectory `traj` (T, 2).

    Uses forward difference where possible, backward at the last step,
    and falls back to 0 if the trajectory is stationary at this point.
    """
    T = traj.shape[0]
    if T < 2:
        return 0.0
    if idx < T - 1:
        dx, dy = traj[idx + 1] - traj[idx]
    else:
        dx, dy = traj[idx] - traj[idx - 1]
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        # try a longer baseline
        if idx >= 2:
            dx, dy = traj[idx] - traj[idx - 2]
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return 0.0
    return float(np.arctan2(dy, dx))


def _obb_corners(cx: float, cy: float, heading: float,
                 length: float, width: float) -> np.ndarray:
    """Return the 4 corners (4, 2) of an oriented bounding box.

    Box is `length` along the heading axis, `width` perpendicular.
    Corners are returned in CCW order starting from front-right.
    """
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    hl, hw = length / 2.0, width / 2.0
    # local frame corners (front-right, front-left, rear-left, rear-right)
    local = np.array([
        [hl,  -hw],
        [hl,   hw],
        [-hl,  hw],
        [-hl, -hw],
    ])
    R = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    world = local @ R.T + np.array([cx, cy])
    return world


def _obb_polygon(cx: float, cy: float, heading: float,
                 length: float, width: float) -> "ShapelyPolygon":
    """Return a Shapely Polygon for the OBB. Requires Shapely."""
    if not HAS_SHAPELY:
        raise RuntimeError("Shapely is required for OBB polygon checks.")
    corners = _obb_corners(cx, cy, heading, length, width)
    return ShapelyPolygon(corners)


def _obb_overlap(
    ego_xy: np.ndarray, ego_heading: float,
    nbr_xy: np.ndarray, nbr_heading: float,
    ego_length: float = DEFAULT_EGO_LENGTH, ego_width: float = DEFAULT_EGO_WIDTH,
    nbr_length: float = DEFAULT_NBR_LENGTH, nbr_width: float = DEFAULT_NBR_WIDTH,
) -> bool:
    """Return True if the two OBBs overlap. Uses Shapely if available,
    otherwise falls back to a separating-axis theorem (SAT) implementation."""
    if HAS_SHAPELY:
        a = _obb_polygon(ego_xy[0], ego_xy[1], ego_heading, ego_length, ego_width)
        b = _obb_polygon(nbr_xy[0], nbr_xy[1], nbr_heading, nbr_length, nbr_width)
        return bool(a.intersects(b))
    # SAT fallback
    a = _obb_corners(ego_xy[0], ego_xy[1], ego_heading, ego_length, ego_width)
    b = _obb_corners(nbr_xy[0], nbr_xy[1], nbr_heading, nbr_length, nbr_width)
    return _sat_overlap(a, b)


def _sat_overlap(poly_a: np.ndarray, poly_b: np.ndarray) -> bool:
    """Separating-axis theorem for two convex polygons (4, 2).

    Returns True iff the polygons overlap.
    """
    for poly in (poly_a, poly_b):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            axis = np.array([-edge[1], edge[0]])
            n = np.linalg.norm(axis)
            if n < 1e-12:
                continue
            axis = axis / n
            proj_a = poly_a @ axis
            proj_b = poly_b @ axis
            if proj_a.max() < proj_b.min() or proj_b.max() < proj_a.min():
                return False  # separating axis found
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Hard safety projection (v2)
# ─────────────────────────────────────────────────────────────────────────────

class HardSafetyProjectionV2:
    """OBB-aware hard constraint solver for trajectory safety.

    Pipeline per timestep t:
      1. Estimate ego heading from current prediction
      2. For each valid neighbour at time t, build their OBB
      3. If any OBB overlaps the ego OBB at distance < safety_radius:
            shift ego laterally (perpendicular to heading) away from the
            nearest neighbour, in steps of `shift_step`, until either:
              (a) no OBB overlaps and centre-distance >= safety_radius, or
              (b) max_iters reached -> decelerate (shorten step from prev)
      4. If road_polygon provided and point falls outside: snap to nearest
         on-road point.
      5. Final smoothing pass to remove sudden jumps.
    """

    def __init__(
        self,
        safety_radius: float = 4.0,
        max_iters: int = 24,
        shift_step: float = 0.25,
        min_speed_fraction: float = 0.1,
        smoothing_weight: float = 0.3,
        ego_length: float = DEFAULT_EGO_LENGTH,
        ego_width: float = DEFAULT_EGO_WIDTH,
        nbr_length: float = DEFAULT_NBR_LENGTH,
        nbr_width: float = DEFAULT_NBR_WIDTH,
        enable_road_snap: bool = False,
    ):
        self.safety_radius = float(safety_radius)
        self.max_iters = int(max_iters)
        self.shift_step = float(shift_step)
        self.min_speed_fraction = float(min_speed_fraction)
        self.smoothing_weight = float(smoothing_weight)
        self.ego_length = float(ego_length)
        self.ego_width = float(ego_width)
        self.nbr_length = float(nbr_length)
        self.nbr_width = float(nbr_width)
        self.enable_road_snap = bool(enable_road_snap)

    # ── helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _normalise(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        if n < 1e-9:
            return np.zeros_like(v)
        return v / n

    def _build_road_polygon(
        self, road_polys: Optional[Sequence[np.ndarray]]
    ):
        """Build a unified Shapely polygon from a list of (N, 2) coord arrays.
        Returns None if Shapely is unavailable, polys is empty, or road
        snapping is disabled.
        """
        if not self.enable_road_snap or not HAS_SHAPELY:
            return None
        if road_polys is None or len(road_polys) == 0:
            return None
        polys = []
        for arr in road_polys:
            arr = np.asarray(arr)
            if arr.ndim != 2 or arr.shape[0] < 3:
                continue
            try:
                p = ShapelyPolygon(arr)
                if p.is_valid and p.area > 0:
                    polys.append(p)
            except Exception:
                continue
        if not polys:
            return None
        try:
            return unary_union(polys)
        except Exception:
            return None

    # ── core projection ──────────────────────────────────────────────────

    def project(
        self,
        pred: np.ndarray,
        nbr_futures: np.ndarray,
        nbr_mask: np.ndarray,
        road_polys: Optional[Sequence[np.ndarray]] = None,
        nbr_headings: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Apply OBB-aware hard projection to a single predicted trajectory.

        Args:
            pred:         (T, 2) predicted ego trajectory
            nbr_futures:  (N, T, 2) neighbour future trajectories
            nbr_mask:     (N,) 1 for valid neighbour, 0 for padding
            road_polys:   optional list of polygon coord arrays (N_i, 2)
            nbr_headings: optional (N, T) precomputed neighbour headings.
                          If None, headings are estimated from nbr_futures.

        Returns:
            (T, 2) safe trajectory.
        """
        pred = np.asarray(pred, dtype=np.float64).copy()
        nbr_futures = np.asarray(nbr_futures, dtype=np.float64)
        nbr_mask = np.asarray(nbr_mask).astype(bool)
        T = pred.shape[0]
        N = nbr_futures.shape[0] if nbr_futures.size > 0 else 0

        road_poly = self._build_road_polygon(road_polys)

        for t in range(T):
            # Active neighbours at time t
            if N == 0 or not nbr_mask.any():
                # nothing to avoid; only road check still possible
                pass
            else:
                ego_heading = _heading_from_trajectory(pred, t)
                for _ in range(self.max_iters):
                    # compute nearest neighbour by centre-distance among valid
                    nbr_xy_t = nbr_futures[:, t, :]              # (N, 2)
                    diffs = nbr_xy_t - pred[t]                   # (N, 2)
                    dists = np.linalg.norm(diffs, axis=1)        # (N,)
                    dists_masked = np.where(nbr_mask, dists, np.inf)
                    j = int(np.argmin(dists_masked))
                    nearest_dist = float(dists_masked[j])
                    if not np.isfinite(nearest_dist):
                        break

                    # neighbour heading
                    if nbr_headings is not None:
                        nbr_h = float(nbr_headings[j, t])
                    else:
                        nbr_h = _heading_from_trajectory(nbr_futures[j], t)

                    overlap = _obb_overlap(
                        pred[t], ego_heading,
                        nbr_xy_t[j], nbr_h,
                        self.ego_length, self.ego_width,
                        self.nbr_length, self.nbr_width,
                    )
                    if (not overlap) and (nearest_dist >= self.safety_radius):
                        break

                    # shift laterally away from the nearest neighbour
                    away = self._normalise(pred[t] - nbr_xy_t[j])
                    if np.allclose(away, 0.0):
                        # exactly co-located; pick perpendicular to ego heading
                        away = np.array([-np.sin(ego_heading), np.cos(ego_heading)])
                    pred[t] = pred[t] + self.shift_step * away

                else:
                    # max_iters exhausted -> decelerate toward previous point
                    if t > 0:
                        prev = pred[t - 1]
                        step = pred[t] - prev
                        slowed = prev + self.min_speed_fraction * step
                        pred[t] = slowed

            # road snap
            if road_poly is not None and HAS_SHAPELY:
                pt = Point(pred[t, 0], pred[t, 1])
                if not road_poly.contains(pt):
                    try:
                        nearest_on_road = nearest_points(road_poly, pt)[0]
                        pred[t, 0] = float(nearest_on_road.x)
                        pred[t, 1] = float(nearest_on_road.y)
                    except Exception:
                        pass

        # smoothing pass
        if self.smoothing_weight > 0.0 and T >= 3:
            smoothed = pred.copy()
            w = self.smoothing_weight
            for t in range(1, T - 1):
                smoothed[t] = (1 - w) * pred[t] + w * 0.5 * (pred[t - 1] + pred[t + 1])
            pred = smoothed

        return pred


# ─────────────────────────────────────────────────────────────────────────────
# Metrics — both lenient (point) and strict (OBB)
# ─────────────────────────────────────────────────────────────────────────────

def trajectory_has_point_collision(
    pred: np.ndarray, nbr_futures: np.ndarray, nbr_mask: np.ndarray,
    radius: float = 2.5,
) -> bool:
    """Lenient centre-distance check (used by most prior work)."""
    if nbr_futures.size == 0 or not np.any(nbr_mask):
        return False
    pred = np.asarray(pred)               # (T, 2)
    nbr = np.asarray(nbr_futures)         # (N, T, 2)
    diffs = nbr - pred[None, :, :]        # (N, T, 2)
    dists = np.linalg.norm(diffs, axis=-1)  # (N, T)
    dists = dists[np.asarray(nbr_mask).astype(bool)]  # valid neighbours only
    return bool((dists < radius).any())


def trajectory_has_obb_collision(
    pred: np.ndarray, nbr_futures: np.ndarray, nbr_mask: np.ndarray,
    ego_length: float = DEFAULT_EGO_LENGTH, ego_width: float = DEFAULT_EGO_WIDTH,
    nbr_length: float = DEFAULT_NBR_LENGTH, nbr_width: float = DEFAULT_NBR_WIDTH,
    nbr_headings: Optional[np.ndarray] = None,
) -> bool:
    """Strict OBB overlap check at any predicted timestep."""
    pred = np.asarray(pred, dtype=np.float64)
    nbr_futures = np.asarray(nbr_futures, dtype=np.float64)
    nbr_mask = np.asarray(nbr_mask).astype(bool)
    if nbr_futures.size == 0 or not nbr_mask.any():
        return False
    T = pred.shape[0]
    N = nbr_futures.shape[0]
    for t in range(T):
        ego_h = _heading_from_trajectory(pred, t)
        for j in range(N):
            if not nbr_mask[j]:
                continue
            nbr_h = (float(nbr_headings[j, t]) if nbr_headings is not None
                     else _heading_from_trajectory(nbr_futures[j], t))
            if _obb_overlap(
                pred[t], ego_h, nbr_futures[j, t], nbr_h,
                ego_length, ego_width, nbr_length, nbr_width,
            ):
                return True
    return False


def min_separation_metres(
    pred: np.ndarray, nbr_futures: np.ndarray, nbr_mask: np.ndarray,
) -> float:
    """Minimum centre-to-centre distance from ego to any valid neighbour
    across all timesteps. Returns +inf if no valid neighbours."""
    if nbr_futures.size == 0 or not np.any(nbr_mask):
        return float("inf")
    pred = np.asarray(pred)
    nbr = np.asarray(nbr_futures)
    diffs = nbr - pred[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    dists = dists[np.asarray(nbr_mask).astype(bool)]
    if dists.size == 0:
        return float("inf")
    return float(dists.min())


# ─────────────────────────────────────────────────────────────────────────────
# Backwards-compat alias so existing imports keep working
# ─────────────────────────────────────────────────────────────────────────────

class HardSafetyProjection(HardSafetyProjectionV2):
    """Alias for code that imported the v1 class name. Same API."""
    pass


__all__ = [
    "HardSafetyProjection",
    "HardSafetyProjectionV2",
    "trajectory_has_point_collision",
    "trajectory_has_obb_collision",
    "min_separation_metres",
    "DEFAULT_EGO_LENGTH",
    "DEFAULT_EGO_WIDTH",
    "DEFAULT_NBR_LENGTH",
    "DEFAULT_NBR_WIDTH",
]
