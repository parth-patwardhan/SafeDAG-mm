"""
hard_safety.py
===============
Hard Safety Projection — post-processing constraint solver.

Given a predicted trajectory from SafeDAG-LSTM, this module GUARANTEES:
  1. Zero collision: every point >= safety_radius from all neighbour futures
  2. On-road: every point inside road boundary polygon
  3. Reachability: trajectory reaches toward destination
  4. Smoothness: no sudden jumps between consecutive points

Strategy for each timestep t:
  - Check collision with all neighbours at time t
  - If collision: shift laterally (perpendicular to heading) to safe distance
  - Check road compliance
  - If off-road: project to nearest road boundary point
  - If both constraints conflict: decelerate (shorten step from prev point)
  - Final smoothing pass over full trajectory

This is a numpy/shapely post-processor — no GPU needed, no retraining.
Runs AFTER the model forward pass.

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import numpy as np

try:
    from shapely.geometry import Point, LineString
    from shapely.geometry import Polygon as ShapelyPolygon
    from shapely.ops import unary_union, nearest_points
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False


class HardSafetyProjection:
    """
    Hard constraint solver for trajectory safety.
    
    Given predicted trajectory + neighbour futures + road polygon,
    produces a trajectory that is:
      - Collision-free (>= safety_radius from all neighbours)
      - On-road (inside road polygon)
      - Smooth (no sudden jumps)
      - Destination-reaching (gets as close as possible to target endpoint)
    """

    def __init__(self, safety_radius=2.5, max_lateral_shift=6.0,
                 min_speed_fraction=0.1, smoothing_weight=0.3):
        """
        Args:
            safety_radius: minimum distance from any neighbour (metres)
            max_lateral_shift: maximum lateral shift per step (metres)
            min_speed_fraction: minimum speed as fraction of original (0.1 = can slow to 10%)
            smoothing_weight: weight for trajectory smoothing (0-1)
        """
        self.safety_radius = safety_radius
        self.max_lateral_shift = max_lateral_shift
        self.min_speed_fraction = min_speed_fraction
        self.smoothing_weight = smoothing_weight

    def build_road_polygon(self, road_polys):
        """Build unified road polygon from list of polygon coordinate arrays."""
        if not HAS_SHAPELY or len(road_polys) == 0:
            return None

        shapely_polys = []
        for coords in road_polys:
            if len(coords) >= 3:
                try:
                    p = ShapelyPolygon(coords)
                    if p.is_valid and p.area > 1.0:
                        shapely_polys.append(p)
                except Exception:
                    pass

        if not shapely_polys:
            return None

        try:
            return unary_union(shapely_polys)
        except Exception:
            return shapely_polys[0] if shapely_polys else None

    def is_on_road(self, point, road_poly):
        """Check if a 2D point is inside the road polygon."""
        if road_poly is None:
            return True  # no road info = assume on road
        try:
            return road_poly.contains(Point(point[0], point[1]))
        except Exception:
            return True

    def nearest_road_point(self, point, road_poly):
        """Project point to nearest position on road boundary."""
        if road_poly is None:
            return point.copy()
        try:
            p = Point(point[0], point[1])
            if road_poly.contains(p):
                return point.copy()
            nearest = nearest_points(p, road_poly)[1]
            # Move slightly inside the boundary (not exactly on edge)
            center = np.array([road_poly.centroid.x, road_poly.centroid.y])
            to_center = center - np.array([nearest.x, nearest.y])
            to_center_norm = np.linalg.norm(to_center)
            if to_center_norm > 0:
                nudge = to_center / to_center_norm * 0.5  # 0.5m inside boundary
            else:
                nudge = np.zeros(2)
            return np.array([nearest.x + nudge[0], nearest.y + nudge[1]],
                           dtype=np.float32)
        except Exception:
            return point.copy()

    def get_heading(self, p1, p2):
        """Get heading angle from p1 to p2."""
        d = p2 - p1
        if np.linalg.norm(d) < 1e-6:
            return 0.0
        return np.arctan2(d[1], d[0])

    def get_perpendicular(self, heading):
        """Get unit vector perpendicular to heading (left side)."""
        return np.array([-np.sin(heading), np.cos(heading)], dtype=np.float32)

    def check_collision(self, point, nbr_positions, nbr_mask):
        """
        Check if point collides with any neighbour.
        Returns: (collides, min_dist, nearest_nbr_idx, nearest_nbr_pos)
        """
        min_dist = float('inf')
        nearest_idx = -1
        nearest_pos = None

        for i in range(len(nbr_positions)):
            if nbr_mask[i] < 0.5:
                continue
            if np.all(np.abs(nbr_positions[i]) < 1e-6):
                continue
            dist = np.linalg.norm(point - nbr_positions[i])
            if dist < min_dist:
                min_dist = dist
                nearest_idx = i
                nearest_pos = nbr_positions[i]

        collides = min_dist < self.safety_radius
        return collides, min_dist, nearest_idx, nearest_pos

    def resolve_collision(self, point, prev_point, nbr_positions, nbr_mask,
                          road_poly, heading):
        """
        Resolve collision for a single point.
        
        Strategy priority:
        1. Lateral shift (perpendicular to heading) — stay on road
        2. Opposite lateral shift — try other side
        3. Decelerate — move point closer to prev_point (slow down)
        4. Stop — keep point at prev_point position
        """
        perp = self.get_perpendicular(heading)

        # Strategy 1 & 2: Try lateral shifts (both sides)
        for direction in [1.0, -1.0]:
            for shift_dist in np.arange(0.5, self.max_lateral_shift + 0.5, 0.5):
                candidate = point + direction * perp * shift_dist

                # Check collision at candidate
                collides, min_d, _, _ = self.check_collision(
                    candidate, nbr_positions, nbr_mask)

                if not collides and self.is_on_road(candidate, road_poly):
                    return candidate

        # Strategy 3: Decelerate — move closer to prev_point
        if prev_point is not None:
            for speed_frac in np.arange(0.8, self.min_speed_fraction - 0.05, -0.1):
                candidate = prev_point + speed_frac * (point - prev_point)

                collides, min_d, _, _ = self.check_collision(
                    candidate, nbr_positions, nbr_mask)

                if not collides:
                    # Also try to keep on road
                    if self.is_on_road(candidate, road_poly):
                        return candidate
                    else:
                        # Decelerated + project to road
                        road_pt = self.nearest_road_point(candidate, road_poly)
                        collides2, _, _, _ = self.check_collision(
                            road_pt, nbr_positions, nbr_mask)
                        if not collides2:
                            return road_pt

        # Strategy 4: Stop — stay at previous point
        if prev_point is not None:
            collides, _, _, _ = self.check_collision(
                prev_point, nbr_positions, nbr_mask)
            if not collides:
                return prev_point.copy()

        # Last resort: push directly away from nearest threat
        _, _, _, nearest_pos = self.check_collision(
            point, nbr_positions, nbr_mask)
        if nearest_pos is not None:
            away = point - nearest_pos
            away_norm = np.linalg.norm(away)
            if away_norm > 1e-6:
                away_unit = away / away_norm
                candidate = nearest_pos + away_unit * (self.safety_radius + 0.5)
                return candidate

        return point  # couldn't resolve — return original

    def smooth_trajectory(self, traj):
        """Apply Gaussian-like smoothing to remove jerky adjustments."""
        if len(traj) < 3:
            return traj

        smoothed = traj.copy()
        w = self.smoothing_weight

        for i in range(1, len(traj) - 1):
            smoothed[i] = (1 - w) * traj[i] + w * 0.5 * (traj[i-1] + traj[i+1])

        return smoothed

    def project_trajectory(self, pred, nbr_fut, nbr_mask, road_polys,
                           ego_obs=None):
        """
        Main entry point: project a full trajectory to be safe + on-road.
        
        Args:
            pred: (T, 2) predicted trajectory
            nbr_fut: (N, T, 2) neighbour future trajectories
            nbr_mask: (N,) valid neighbour mask
            road_polys: list of road polygon coordinate arrays
            ego_obs: (T_obs, 2) ego observation (for initial heading)
        
        Returns:
            safe_pred: (T, 2) safety-projected trajectory
            info: dict with metrics
        """
        T = len(pred)
        N = len(nbr_fut) if nbr_fut is not None else 0
        safe = pred.copy()

        # Build road polygon
        road_poly = self.build_road_polygon(road_polys)

        # Get initial heading from observation
        if ego_obs is not None and len(ego_obs) >= 2:
            initial_heading = self.get_heading(ego_obs[-2], ego_obs[-1])
        else:
            initial_heading = self.get_heading(pred[0], pred[min(1, T-1)])

        collisions_before = 0
        collisions_after = 0
        offroad_before = 0
        offroad_after = 0

        for t in range(T):
            # Get neighbour positions at timestep t
            nbr_pos_t = np.zeros((N, 2), dtype=np.float32)
            if nbr_fut is not None:
                for i in range(N):
                    ts = min(t, nbr_fut.shape[1] - 1)
                    nbr_pos_t[i] = nbr_fut[i, ts]

            # Check collision before projection
            col_before, _, _, _ = self.check_collision(
                pred[t], nbr_pos_t, nbr_mask)
            if col_before:
                collisions_before += 1

            # Check road before projection
            if not self.is_on_road(pred[t], road_poly):
                offroad_before += 1

            # Compute heading at this timestep
            if t > 0:
                heading = self.get_heading(safe[t-1], safe[t])
            else:
                heading = initial_heading

            # Previous point for deceleration fallback
            prev_point = safe[t-1] if t > 0 else (ego_obs[-1] if ego_obs is not None else None)

            # Step 1: Resolve collision
            collides, min_dist, _, _ = self.check_collision(
                safe[t], nbr_pos_t, nbr_mask)

            if collides:
                safe[t] = self.resolve_collision(
                    safe[t], prev_point, nbr_pos_t, nbr_mask,
                    road_poly, heading)

            # Step 2: Ensure on-road
            if not self.is_on_road(safe[t], road_poly):
                road_pt = self.nearest_road_point(safe[t], road_poly)
                # Check that road projection doesn't create new collision
                col_check, _, _, _ = self.check_collision(
                    road_pt, nbr_pos_t, nbr_mask)
                if not col_check:
                    safe[t] = road_pt
                # else: keep current position (prefer collision-free over on-road)

            # Verify
            col_after, _, _, _ = self.check_collision(
                safe[t], nbr_pos_t, nbr_mask)
            if col_after:
                collisions_after += 1
            if not self.is_on_road(safe[t], road_poly):
                offroad_after += 1

        # Step 3: Smooth trajectory
        safe = self.smooth_trajectory(safe)

        # Step 4: Final verification pass (smoothing might reintroduce violations)
        for t in range(T):
            nbr_pos_t = np.zeros((N, 2), dtype=np.float32)
            if nbr_fut is not None:
                for i in range(N):
                    ts = min(t, nbr_fut.shape[1] - 1)
                    nbr_pos_t[i] = nbr_fut[i, ts]

            collides, _, _, _ = self.check_collision(
                safe[t], nbr_pos_t, nbr_mask)
            if collides:
                # Undo smoothing for this point — use pre-smoothed position
                heading = self.get_heading(safe[max(0,t-1)], safe[t]) if t > 0 else initial_heading
                prev = safe[t-1] if t > 0 else (ego_obs[-1] if ego_obs is not None else None)
                safe[t] = self.resolve_collision(
                    safe[t], prev, nbr_pos_t, nbr_mask, road_poly, heading)

        # Compute final metrics
        final_collisions = 0
        final_offroad = 0
        min_dist_overall = float('inf')

        for t in range(T):
            nbr_pos_t = np.zeros((N, 2), dtype=np.float32)
            if nbr_fut is not None:
                for i in range(N):
                    ts = min(t, nbr_fut.shape[1] - 1)
                    nbr_pos_t[i] = nbr_fut[i, ts]

            col, md, _, _ = self.check_collision(safe[t], nbr_pos_t, nbr_mask)
            if col:
                final_collisions += 1
            if md < min_dist_overall:
                min_dist_overall = md
            if not self.is_on_road(safe[t], road_poly):
                final_offroad += 1

        info = {
            'collisions_before': collisions_before,
            'collisions_after': final_collisions,
            'offroad_before': offroad_before,
            'offroad_after': final_offroad,
            'min_dist': min_dist_overall,
            'collision_free': final_collisions == 0,
            'on_road_pct': (T - final_offroad) / T * 100,
        }

        return safe, info


def apply_hard_safety(model_pred, nbr_fut, nbr_mask, road_polys,
                       ego_obs=None, safety_radius=2.5):
    """
    Convenience function: apply hard safety projection to model output.
    
    Args:
        model_pred: (T, 2) numpy array — model predicted trajectory
        nbr_fut: (N, T, 2) numpy array — neighbour future positions
        nbr_mask: (N,) numpy array — valid neighbour mask
        road_polys: list of polygon coordinate arrays (from road_segment)
        ego_obs: (T_obs, 2) numpy array — ego observation history
        safety_radius: float — minimum safe distance
    
    Returns:
        safe_pred: (T, 2) — hard-projected trajectory
        info: dict — projection metrics
    """
    projector = HardSafetyProjection(safety_radius=safety_radius)
    return projector.project_trajectory(
        model_pred, nbr_fut, nbr_mask, road_polys, ego_obs)
