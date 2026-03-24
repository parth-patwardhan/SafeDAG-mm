"""
lane_adversarial.py
====================
Lane-Following Adversarial Agent Generator.

Instead of straight-line constant-velocity trajectories, this generates
adversarial agents that FOLLOW ACTUAL ROAD LANES from the nuScenes map.

The agent can:
  - Follow a lane centerline (including curves and turns)
  - Make lane changes (switch to adjacent lane mid-trajectory)
  - Perform cut-ins (merge into ego's lane from adjacent lane)
  - Approach from intersecting roads (cross-path collisions)
  - Vary speed along the trajectory

Method:
  1. Query nuScenes map for all lane centerlines near the ego
  2. For each lane, generate a candidate trajectory by following the lane
     at a sampled speed profile
  3. Score each candidate by proximity to ego future trajectory
  4. Pick the most dangerous candidate (closest approach)
  5. Optionally: blend two lanes to create lane-change trajectories

Inspired by CAT (CoRL 2023) Fig 3/4 scenario types.

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import math
import numpy as np
from scipy.interpolate import interp1d


def get_nearby_lane_centerlines(nusc_map, center_x, center_y, radius=60.0):
    """
    Extract lane centerline polylines near (center_x, center_y) in global coords.

    Returns list of numpy arrays, each (N_points, 2) in LOCAL coordinates
    (relative to center_x, center_y).
    """
    centerlines = []

    try:
        # Get lane records
        lanes = nusc_map.lane
        for lane_record in lanes:
            lane_token = lane_record['token']
            try:
                # Get the centerline for this lane
                # nuScenes stores lane as a list of pose dicts or as arcline paths
                centerline = nusc_map.discretize_lanes([lane_token], resolution_meters=1.0)

                if lane_token in centerline:
                    pts = np.array(centerline[lane_token])  # (N, 2) or (N, 3)
                    if pts.ndim == 2 and pts.shape[0] > 2:
                        if pts.shape[1] >= 2:
                            pts_2d = pts[:, :2]
                            # Convert to local coordinates
                            local = pts_2d - np.array([center_x, center_y])
                            # Check if any point is within radius
                            dists = np.linalg.norm(local, axis=1)
                            if np.any(dists < radius):
                                centerlines.append(local.astype(np.float32))
            except Exception:
                continue
    except Exception:
        pass

    # Fallback: try lane_connector for intersection lanes
    try:
        for connector in nusc_map.lane_connector:
            conn_token = connector['token']
            try:
                centerline = nusc_map.discretize_lanes([conn_token], resolution_meters=1.0)
                if conn_token in centerline:
                    pts = np.array(centerline[conn_token])
                    if pts.ndim == 2 and pts.shape[0] > 2:
                        pts_2d = pts[:, :2]
                        local = pts_2d - np.array([center_x, center_y])
                        dists = np.linalg.norm(local, axis=1)
                        if np.any(dists < radius):
                            centerlines.append(local.astype(np.float32))
            except Exception:
                continue
    except Exception:
        pass

    return centerlines


def sample_trajectory_on_lane(lane_pts, speed, dt=0.5, pred_len=12, obs_len=8,
                                start_fraction=None, direction=1):
    """
    Generate a trajectory by "driving" along a lane centerline at given speed.

    Args:
        lane_pts: (N, 2) — lane centerline points (local coords, ~1m spacing)
        speed: float — m/s
        dt: float — timestep
        pred_len: int — prediction horizon
        obs_len: int — observation horizon
        start_fraction: float [0, 1] — where to start on the lane (None=random)
        direction: 1 or -1 — forward or reverse along lane

    Returns:
        obs_traj: (obs_len, 2) — observation trajectory
        fut_traj: (pred_len, 2) — future trajectory
        or None if lane too short
    """
    if len(lane_pts) < 5:
        return None

    # Compute cumulative arc length along the lane
    diffs = np.diff(lane_pts, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    cum_length = np.concatenate([[0], np.cumsum(seg_lengths)])
    total_length = cum_length[-1]

    if total_length < 5.0:
        return None

    # How much distance we need for full trajectory
    total_time = (obs_len + pred_len) * dt
    total_dist = speed * total_time

    if total_dist > total_length * 0.9:
        # Lane too short for this speed, reduce speed
        speed = total_length * 0.9 / total_time
        total_dist = speed * total_time

    # Pick starting distance along the lane
    if start_fraction is not None:
        start_dist = start_fraction * (total_length - total_dist)
    else:
        max_start = max(0, total_length - total_dist)
        start_dist = np.random.uniform(0, max_start) if max_start > 0 else 0

    # Handle reverse direction
    if direction == -1:
        lane_pts = lane_pts[::-1].copy()
        diffs = np.diff(lane_pts, axis=0)
        seg_lengths = np.linalg.norm(diffs, axis=1)
        cum_length = np.concatenate([[0], np.cumsum(seg_lengths)])

    # Interpolate positions at each timestep
    try:
        fx = interp1d(cum_length, lane_pts[:, 0], kind='linear',
                       fill_value='extrapolate')
        fy = interp1d(cum_length, lane_pts[:, 1], kind='linear',
                       fill_value='extrapolate')
    except Exception:
        return None

    # Generate positions
    total_steps = obs_len + pred_len
    positions = np.zeros((total_steps, 2), dtype=np.float32)

    for t in range(total_steps):
        d = start_dist + speed * t * dt
        d = np.clip(d, 0, total_length)
        positions[t, 0] = fx(d)
        positions[t, 1] = fy(d)

    obs_traj = positions[:obs_len]
    fut_traj = positions[obs_len:]

    return obs_traj, fut_traj


def generate_lane_change_trajectory(lane1_pts, lane2_pts, speed, dt=0.5,
                                       pred_len=12, obs_len=8,
                                       merge_start=0.3, merge_end=0.6):
    """
    Generate a lane-change trajectory: start on lane1, merge to lane2.

    This creates realistic cut-in and lane-change scenarios.

    Args:
        lane1_pts, lane2_pts: (N, 2) — two nearby lane centerlines
        speed: m/s
        merge_start: fraction of trajectory where merge begins
        merge_end: fraction where merge completes
    """
    t1 = sample_trajectory_on_lane(lane1_pts, speed, dt, pred_len, obs_len)
    t2 = sample_trajectory_on_lane(lane2_pts, speed, dt, pred_len, obs_len)

    if t1 is None or t2 is None:
        return None

    obs1, fut1 = t1
    obs2, fut2 = t2

    total_steps = obs_len + pred_len
    full1 = np.concatenate([obs1, fut1])
    full2 = np.concatenate([obs2, fut2])

    # Blend: start on lane1, smoothly transition to lane2
    blended = np.zeros((total_steps, 2), dtype=np.float32)
    for t in range(total_steps):
        frac = t / (total_steps - 1)
        if frac < merge_start:
            alpha = 0.0
        elif frac > merge_end:
            alpha = 1.0
        else:
            # Smooth cosine interpolation
            alpha = 0.5 * (1 - math.cos(math.pi * (frac - merge_start) /
                                          (merge_end - merge_start)))
        blended[t] = (1 - alpha) * full1[t] + alpha * full2[t]

    return blended[:obs_len], blended[obs_len:]


def score_candidate(ego_fut, adv_fut):
    """Score an adversarial candidate by minimum distance to ego future."""
    min_len = min(len(ego_fut), len(adv_fut))
    if min_len == 0:
        return float('inf')
    dists = np.linalg.norm(ego_fut[:min_len] - adv_fut[:min_len], axis=1)
    return dists.min()


def generate_lane_adversarial(ego_obs, ego_fut, nusc_map, ego_global_center,
                                obs_len=8, pred_len=12, dt=0.5,
                                n_candidates=50, max_neighbors=6):
    """
    Generate adversarial agent that follows actual road lanes.

    Steps:
      1. Get all lane centerlines near ego
      2. Generate many candidate trajectories (different lanes, speeds, directions)
      3. Also generate lane-change candidates
      4. Score by proximity to ego future
      5. Return the most dangerous candidate

    Args:
        ego_obs: (obs_len, 2) — ego observation in local coords
        ego_fut: (pred_len, 2) — ego future in local coords
        nusc_map: NuScenesMap object
        ego_global_center: (2,) — global coordinates of scene origin

    Returns:
        dict with 'obs', 'fut', 'min_dist', 'type' (lane_follow/lane_change/fallback)
    """
    # Get nearby lanes
    lanes = get_nearby_lane_centerlines(
        nusc_map, ego_global_center[0], ego_global_center[1], radius=60.0)

    candidates = []

    if len(lanes) > 0:
        # ── Strategy 1: Follow each lane at different speeds and directions ──
        speeds = [3.0, 5.0, 7.0, 9.0, 11.0]
        directions = [1, -1]

        for lane in lanes:
            for speed in speeds:
                for direction in directions:
                    for start_frac in [0.0, 0.25, 0.5, 0.75]:
                        result = sample_trajectory_on_lane(
                            lane, speed, dt, pred_len, obs_len,
                            start_fraction=start_frac, direction=direction)
                        if result is not None:
                            obs, fut = result
                            dist = score_candidate(ego_fut, fut)
                            candidates.append({
                                'obs': obs, 'fut': fut,
                                'min_dist': dist, 'type': 'lane_follow'
                            })

        # ── Strategy 2: Lane change between nearby lane pairs ────────────
        for i in range(len(lanes)):
            for j in range(len(lanes)):
                if i == j:
                    continue
                # Check if lanes are nearby (potential lane change pair)
                mid_i = lanes[i][len(lanes[i])//2] if len(lanes[i]) > 0 else np.zeros(2)
                mid_j = lanes[j][len(lanes[j])//2] if len(lanes[j]) > 0 else np.zeros(2)
                lane_dist = np.linalg.norm(mid_i - mid_j)

                if 2.0 < lane_dist < 8.0:  # Adjacent lanes
                    for speed in [5.0, 8.0]:
                        for ms, me in [(0.2, 0.5), (0.3, 0.6), (0.4, 0.7)]:
                            result = generate_lane_change_trajectory(
                                lanes[i], lanes[j], speed, dt,
                                pred_len, obs_len, ms, me)
                            if result is not None:
                                obs, fut = result
                                dist = score_candidate(ego_fut, fut)
                                candidates.append({
                                    'obs': obs, 'fut': fut,
                                    'min_dist': dist, 'type': 'lane_change'
                                })

                if len(candidates) > n_candidates * 3:
                    break
            if len(candidates) > n_candidates * 3:
                break

    # ── Fallback: gradient-optimized straight line (existing method) ──────
    if len(candidates) < 5:
        # Generate some straight-line candidates as fallback
        for _ in range(20):
            angle = np.random.uniform(0, 2 * math.pi)
            dist = 5.0 + np.random.uniform(0, 15.0)
            speed = 3.0 + np.random.uniform(0, 8.0)
            heading = angle + math.pi + np.random.uniform(-0.5, 0.5)

            mid_idx = pred_len // 2
            start_x = ego_fut[mid_idx, 0] + dist * math.cos(angle)
            start_y = ego_fut[mid_idx, 1] + dist * math.sin(angle)

            times_obs = -np.arange(obs_len, 0, -1, dtype=np.float32) * dt
            times_fut = np.arange(pred_len, dtype=np.float32) * dt
            vx = speed * math.cos(heading)
            vy = speed * math.sin(heading)

            obs = np.stack([start_x + vx * times_obs,
                            start_y + vy * times_obs], axis=1).astype(np.float32)
            fut = np.stack([start_x + vx * times_fut,
                            start_y + vy * times_fut], axis=1).astype(np.float32)

            dist_score = score_candidate(ego_fut, fut)
            candidates.append({
                'obs': obs, 'fut': fut,
                'min_dist': dist_score, 'type': 'fallback'
            })

    if len(candidates) == 0:
        # Last resort: place agent directly on collision course
        heading = math.atan2(ego_fut[-1, 1] - ego_fut[0, 1],
                              ego_fut[-1, 0] - ego_fut[0, 0]) + math.pi
        speed = 5.0
        mid = ego_fut[pred_len // 2]
        start_x = mid[0] + 10.0 * math.cos(heading + math.pi)
        start_y = mid[1] + 10.0 * math.sin(heading + math.pi)

        times_obs = -np.arange(obs_len, 0, -1, dtype=np.float32) * dt
        times_fut = np.arange(pred_len, dtype=np.float32) * dt
        vx = speed * math.cos(heading)
        vy = speed * math.sin(heading)

        obs = np.stack([start_x + vx * times_obs,
                        start_y + vy * times_obs], axis=1).astype(np.float32)
        fut = np.stack([start_x + vx * times_fut,
                        start_y + vy * times_fut], axis=1).astype(np.float32)

        return {'obs': obs, 'fut': fut,
                'min_dist': score_candidate(ego_fut, fut), 'type': 'fallback'}

    # Sort by danger (closest approach to ego)
    candidates.sort(key=lambda c: c['min_dist'])

    # Return the most dangerous one
    best = candidates[0]
    return {
        'obs': best['obs'].astype(np.float32),
        'fut': best['fut'].astype(np.float32),
        'min_dist': best['min_dist'],
        'type': best['type'],
    }


def generate_lane_adversarial_no_map(ego_obs, ego_fut, nb_obs, nb_fut,
                                        obs_len=8, pred_len=12, dt=0.5):
    """
    Fallback when no map is available: use existing agent trajectories
    as "lane templates" and perturb them to create adversarial trajectories.

    This is smarter than straight lines because real agent trajectories
    naturally follow road geometry.
    """
    candidates = []

    # Use existing neighbour trajectories as templates
    for i in range(nb_obs.shape[0]):
        if not np.any(np.abs(nb_obs[i]) > 1e-6):
            continue

        # Template: this neighbour's actual trajectory
        template_obs = nb_obs[i].copy()
        template_fut = nb_fut[i].copy()

        # Strategy 1: Speed up this agent to collide with ego
        for speed_factor in [1.5, 2.0, 2.5, 3.0]:
            obs_shifted = template_obs * speed_factor
            fut_shifted = template_fut * speed_factor
            dist = score_candidate(ego_fut, fut_shifted)
            candidates.append({
                'obs': obs_shifted.astype(np.float32),
                'fut': fut_shifted.astype(np.float32),
                'min_dist': dist, 'type': 'template_speedup'
            })

        # Strategy 2: Mirror trajectory to approach from opposite side
        obs_mirror = template_obs.copy()
        fut_mirror = template_fut.copy()
        obs_mirror[:, 0] = -obs_mirror[:, 0]
        fut_mirror[:, 0] = -fut_mirror[:, 0]
        dist = score_candidate(ego_fut, fut_mirror)
        candidates.append({
            'obs': obs_mirror.astype(np.float32),
            'fut': fut_mirror.astype(np.float32),
            'min_dist': dist, 'type': 'template_mirror'
        })

        # Strategy 3: Shift trajectory to cross ego's path
        ego_mid = ego_fut[pred_len // 2]
        nb_mid = template_fut[min(pred_len // 2, len(template_fut) - 1)]
        shift = ego_mid - nb_mid

        obs_cross = template_obs + shift * 0.8
        fut_cross = template_fut + shift * 0.8
        dist = score_candidate(ego_fut, fut_cross)
        candidates.append({
            'obs': obs_cross.astype(np.float32),
            'fut': fut_cross.astype(np.float32),
            'min_dist': dist, 'type': 'template_cross'
        })

    # Fallback straight lines
    for _ in range(10):
        angle = np.random.uniform(0, 2 * math.pi)
        d = 5.0 + np.random.uniform(0, 15.0)
        speed = 3.0 + np.random.uniform(0, 8.0)
        heading = angle + math.pi

        mid = ego_fut[pred_len // 2]
        sx = mid[0] + d * math.cos(angle)
        sy = mid[1] + d * math.sin(angle)

        times_o = -np.arange(obs_len, 0, -1, dtype=np.float32) * dt
        times_f = np.arange(pred_len, dtype=np.float32) * dt
        vx, vy = speed * math.cos(heading), speed * math.sin(heading)

        obs = np.stack([sx + vx * times_o, sy + vy * times_o], 1).astype(np.float32)
        fut = np.stack([sx + vx * times_f, sy + vy * times_f], 1).astype(np.float32)

        dist = score_candidate(ego_fut, fut)
        candidates.append({'obs': obs, 'fut': fut, 'min_dist': dist, 'type': 'fallback'})

    if not candidates:
        # Absolute last resort
        heading = math.atan2(ego_fut[-1, 1], ego_fut[-1, 0]) + math.pi
        speed = 5.0
        sx, sy = ego_fut[pred_len//2, 0] + 10, ego_fut[pred_len//2, 1]
        times_o = -np.arange(obs_len, 0, -1, dtype=np.float32) * dt
        times_f = np.arange(pred_len, dtype=np.float32) * dt
        vx, vy = speed * math.cos(heading), speed * math.sin(heading)
        obs = np.stack([sx + vx * times_o, sy + vy * times_o], 1).astype(np.float32)
        fut = np.stack([sx + vx * times_f, sy + vy * times_f], 1).astype(np.float32)
        return {'obs': obs, 'fut': fut, 'min_dist': 999, 'type': 'fallback'}

    candidates.sort(key=lambda c: c['min_dist'])
    best = candidates[0]
    return {
        'obs': best['obs'].astype(np.float32),
        'fut': best['fut'].astype(np.float32),
        'min_dist': best['min_dist'],
        'type': best['type'],
    }
