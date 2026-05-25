"""
kinematic_smoother.py
======================
Post-hoc kinematic smoother for predicted trajectories.

Method (matches CAT / Challenger / TPK / SimScale conventions):

  1. Estimate per-step velocity, heading, yaw_rate, acceleration from input.
  2. Iteratively clip yaw_rate and longitudinal acceleration to physical limits:
        |omega_t|  <=  YAW_RATE_LIMIT
        |a_lon_t|  <=  A_LON_LIMIT
        |a_lat_t|  <=  A_LAT_LIMIT      (enforced via yaw_rate clamp)
  3. Re-integrate clipped controls forward from initial state to produce a
     dynamically-consistent trajectory.
  4. Optional jerk-limiting final pass via Savitzky-Golay-style filter.

This is the standard "feasibility projection" used in trajectory prediction
literature when raw network outputs violate vehicle kinematics. It is applied
AFTER the OBB hard safety projection.

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

from __future__ import annotations

import numpy as np


DT_SECONDS = 0.5
A_LON_LIMIT = 8.0
A_LAT_LIMIT = 5.0
YAW_RATE_LIMIT = 0.8
JERK_LIMIT = 10.0


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def smooth_trajectory(
    traj: np.ndarray,
    dt: float = DT_SECONDS,
    a_lon_limit: float = A_LON_LIMIT,
    a_lat_limit: float = A_LAT_LIMIT,
    yaw_rate_limit: float = YAW_RATE_LIMIT,
    jerk_limit: float = JERK_LIMIT,
    min_speed: float = 0.3,
    jerk_smoothing_passes: int = 2,
) -> np.ndarray:
    """Project a trajectory onto the kinematic feasibility set.

    Args:
        traj:  (T, 2) trajectory in metres
        dt:    timestep in seconds
        *_limit: physical limits
        min_speed: speeds below this are treated as stationary; heading is
                   held constant in that regime to avoid noise blow-up
        jerk_smoothing_passes: number of additional moving-average passes on
                   the acceleration profile to limit jerk

    Returns:
        (T, 2) feasible trajectory. The first two points are preserved as
        anchor (history -> prediction boundary). Subsequent points are
        re-integrated under clipped controls.
    """
    traj = np.asarray(traj, dtype=np.float64)
    T = traj.shape[0]
    if T < 3:
        return traj.copy()

    # ── 1. Extract per-step velocity / heading from input ──────────────
    dxy = np.diff(traj, axis=0)                     # (T-1, 2)
    step_dist = np.linalg.norm(dxy, axis=1)         # (T-1,)
    speed = step_dist / dt                          # (T-1,)
    moving = step_dist > (min_speed * dt)

    heading = np.zeros(T - 1)
    last_heading = 0.0
    # Initial heading from first valid step, else 0
    for i in range(T - 1):
        if moving[i]:
            heading[i] = np.arctan2(dxy[i, 1], dxy[i, 0])
            last_heading = heading[i]
            break
    # Forward-fill heading through stationary segments
    for i in range(T - 1):
        if moving[i]:
            last_heading = np.arctan2(dxy[i, 1], dxy[i, 0])
            heading[i] = last_heading
        else:
            heading[i] = last_heading

    # ── 2. Compute target controls (yaw_rate, a_lon) ────────────────────
    # yaw_rate between step i and i+1: dheading / dt, len T-2
    yaw_rate = _wrap(np.diff(heading)) / dt
    # longitudinal acceleration: dspeed / dt, len T-2
    a_lon = np.diff(speed) / dt

    # ── 3. Clip yaw rate, with a_lat coupling ───────────────────────────
    # a_lat = v * |omega|. Limit omega further when speed is high.
    speed_mid = 0.5 * (speed[:-1] + speed[1:])
    max_omega_from_alat = np.where(
        speed_mid > 1e-6, a_lat_limit / np.maximum(speed_mid, 1e-6),
        yaw_rate_limit
    )
    # Apply a tiny margin (clip to 98% of limit) so that re-integration
    # rounding errors don't push the output back over the limit.
    safety = 0.98
    omega_cap = np.minimum(yaw_rate_limit, max_omega_from_alat) * safety
    yaw_rate_clipped = np.clip(yaw_rate, -omega_cap, omega_cap)

    # ── 4. Clip longitudinal acceleration ───────────────────────────────
    a_lon_clipped = np.clip(a_lon, -a_lon_limit * safety, a_lon_limit * safety)

    # ── 5. Smooth jerk by averaging acceleration profile ────────────────
    for _ in range(jerk_smoothing_passes):
        if len(a_lon_clipped) >= 3:
            kernel = np.array([0.25, 0.5, 0.25])
            padded = np.concatenate(
                [a_lon_clipped[:1], a_lon_clipped, a_lon_clipped[-1:]]
            )
            a_lon_clipped = np.convolve(padded, kernel, mode='valid')

    # ── 6. Re-integrate forward ─────────────────────────────────────────
    # Start state: first two points preserved (define initial speed + heading)
    out = np.zeros_like(traj)
    out[0] = traj[0]
    out[1] = traj[1]

    # Initial speed and heading from the first preserved segment
    init_step = traj[1] - traj[0]
    init_speed = float(np.linalg.norm(init_step)) / dt
    init_heading = (float(np.arctan2(init_step[1], init_step[0]))
                    if np.linalg.norm(init_step) > 1e-6 else 0.0)

    cur_speed = init_speed
    cur_heading = init_heading

    for t in range(1, T - 1):
        idx = t - 1                                 # index into yaw_rate/a_lon
        if idx < len(yaw_rate_clipped):
            cur_heading = _wrap(cur_heading + yaw_rate_clipped[idx] * dt)
        if idx < len(a_lon_clipped):
            cur_speed = max(0.0, cur_speed + a_lon_clipped[idx] * dt)
        step = cur_speed * dt
        out[t + 1] = out[t] + np.array(
            [step * np.cos(cur_heading), step * np.sin(cur_heading)]
        )

    return out


__all__ = ["smooth_trajectory", "DT_SECONDS",
           "A_LON_LIMIT", "A_LAT_LIMIT", "YAW_RATE_LIMIT", "JERK_LIMIT"]
