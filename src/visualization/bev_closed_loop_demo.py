"""
bev_closed_loop_demo.py
========================
Complete closed-loop demonstration for thesis:

1. Extract real nuScenes scene with BEV map (drivable area boundaries)
2. Insert adversarial vehicle ON THE ROAD (within drivable area)
3. Show the CRASH scenario (ego follows original path → collision)
4. Ego REPLANS trajectory to AVOID crash while STAYING ON ROAD
5. Visualize everything: original → crash → safe avoidance

Both adversarial agent and ego vehicle must obey drivable area boundaries.

This is the key visual demonstration for the thesis defense.

Run:
    python -u src/visualization/bev_closed_loop_demo.py \
        --data_root /data/public/Challenger/data/advnusc

Author: Parth (st188889), University of Stuttgart
"""

import os
import sys
import math
import numpy as np
import pickle

import torch
import torch.nn as nn

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Polygon as MplPolygon
import matplotlib.animation as animation

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1: Extract scene with drivable area from nuScenes
# ═════════════════════════════════════════════════════════════════════════════

def extract_scene_with_map(nusc, nusc_map, scene, obs_len=8, pred_len=12):
    """
    Extract one complete scene: ego trajectory, neighbours, and drivable area.

    Returns dict with all data needed for the demo, or None if scene is unsuitable.
    """
    seq_len = obs_len + pred_len

    AGENT_CATS = {
        'vehicle.car', 'vehicle.truck', 'vehicle.bus.rigid',
        'vehicle.bus.bendy', 'vehicle.motorcycle',
    }

    # Collect sample tokens
    sample_tokens = []
    token = scene['first_sample_token']
    while token:
        sample_tokens.append(token)
        s = nusc.get('sample', token)
        token = s['next'] if s['next'] else None

    if len(sample_tokens) < seq_len:
        return None

    # Get ego poses (global coordinates)
    ego_poses_global = []
    for st in sample_tokens:
        s = nusc.get('sample', st)
        sd = nusc.get('sample_data', s['data']['LIDAR_TOP'])
        ep = nusc.get('ego_pose', sd['ego_pose_token'])
        ego_poses_global.append(np.array(ep['translation'][:2], dtype=np.float32))

    # Pick best window (most agents visible)
    best_start = 0
    best_count = 0
    for start in range(0, len(sample_tokens) - seq_len + 1, 4):
        mid_token = sample_tokens[start + obs_len]
        s = nusc.get('sample', mid_token)
        count = sum(1 for a in s['anns']
                    if nusc.get('sample_annotation', a)['category_name'] in AGENT_CATS)
        if count > best_count:
            best_count = count
            best_start = start

    if best_count < 2:
        return None

    start = best_start
    end = start + seq_len
    mid = start + obs_len

    # Origin = ego position at observation end (local coordinate frame)
    origin = ego_poses_global[mid - 1].copy()
    ego_global_center = origin.copy()

    # Ego trajectory in local coords
    ego_traj = np.stack(ego_poses_global[start:end])
    ego_obs = (ego_traj[:obs_len] - origin).astype(np.float32)
    ego_fut = (ego_traj[obs_len:] - origin).astype(np.float32)

    # ── Extract drivable area polygon in local coords ─────────────────
    drivable_polygons_local = []
    patch_radius = 80  # metres around ego

    try:
        for record in nusc_map.drivable_area:
            for token in record['polygon_tokens']:
                poly = nusc_map.extract_polygon(token)
                if poly is None or poly.is_empty:
                    continue
                coords = np.array(poly.exterior.coords)

                # Check if polygon is near our scene
                if (coords[:, 0].max() < origin[0] - patch_radius or
                    coords[:, 0].min() > origin[0] + patch_radius or
                    coords[:, 1].max() < origin[1] - patch_radius or
                    coords[:, 1].min() > origin[1] + patch_radius):
                    continue

                # Convert to local coordinates
                local_coords = (coords - origin).astype(np.float32)
                drivable_polygons_local.append(local_coords)
    except Exception as e:
        print(f"    Warning: drivable area extraction failed: {e}")

    if len(drivable_polygons_local) == 0:
        # Fallback: use agent bounding box as drivable area estimate
        pass

    # ── Extract neighbour trajectories ────────────────────────────────
    agent_tracks = {}
    for t_idx, st in enumerate(sample_tokens[start:end]):
        s = nusc.get('sample', st)
        for ann_token in s['anns']:
            ann = nusc.get('sample_annotation', ann_token)
            if ann['category_name'] not in AGENT_CATS:
                continue
            inst = ann['instance_token']
            if inst not in agent_tracks:
                agent_tracks[inst] = {}
            agent_tracks[inst][t_idx] = (
                np.array(ann['translation'][:2], dtype=np.float32) - origin)

    neighbours = []
    for inst, track in agent_tracks.items():
        obs_present = sum(1 for t in range(obs_len) if t in track)
        if obs_present < obs_len // 2:
            continue

        nb_obs = np.zeros((obs_len, 2), dtype=np.float32)
        nb_fut = np.zeros((pred_len, 2), dtype=np.float32)

        for i in range(obs_len):
            if i in track:
                nb_obs[i] = track[i]
        for i in range(pred_len):
            if (obs_len + i) in track:
                nb_fut[i] = track[obs_len + i]

        if np.linalg.norm(nb_obs[-1]) > 50:
            continue

        neighbours.append({'obs': nb_obs, 'fut': nb_fut})

    if len(neighbours) < 1:
        return None

    # ── Extract lane dividers for visualization ───────────────────────
    lane_lines_local = []
    try:
        for record in nusc_map.lane_divider:
            line_token = record.get('line_token', '')
            if not line_token:
                continue
            line = nusc_map.extract_line(line_token)
            if line is None or line.is_empty:
                continue
            coords = np.array(line.coords)
            if (coords[:, 0].max() < origin[0] - patch_radius or
                coords[:, 0].min() > origin[0] + patch_radius):
                continue
            local = (coords - origin).astype(np.float32)
            lane_lines_local.append(local)
    except Exception:
        pass

    return {
        'ego_obs': ego_obs,
        'ego_fut': ego_fut,
        'ego_global_center': ego_global_center,
        'neighbours': neighbours,
        'drivable_polygons': drivable_polygons_local,
        'lane_lines': lane_lines_local,
        'scene_name': scene['name'],
    }


# ═════════════════════════════════════════════════════════════════════════════
# Helper: Check if point is inside drivable area
# ═════════════════════════════════════════════════════════════════════════════

def point_in_drivable(x, y, drivable_polygons):
    """Check if (x, y) is inside any drivable area polygon."""
    from shapely.geometry import Point

    if len(drivable_polygons) == 0:
        return True  # No map data, assume OK

    pt = Point(x, y)
    for poly_coords in drivable_polygons:
        from shapely.geometry import Polygon as ShapelyPolygon
        try:
            poly = ShapelyPolygon(poly_coords)
            if poly.contains(pt):
                return True
        except Exception:
            continue
    return False


def get_drivable_boundary_distance(x, y, drivable_polygons):
    """Get signed distance to nearest drivable area boundary. Negative = outside."""
    from shapely.geometry import Point, Polygon as ShapelyPolygon

    if len(drivable_polygons) == 0:
        return 10.0  # Assume safe

    pt = Point(x, y)
    min_dist = float('inf')
    is_inside = False

    for poly_coords in drivable_polygons:
        try:
            poly = ShapelyPolygon(poly_coords)
            dist = poly.exterior.distance(pt)
            if poly.contains(pt):
                is_inside = True
                min_dist = min(min_dist, dist)
            else:
                min_dist = min(min_dist, dist)
        except Exception:
            continue

    return min_dist if is_inside else -min_dist


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2: Insert adversarial car ON THE ROAD
# ═════════════════════════════════════════════════════════════════════════════

def insert_adversarial_on_road(ego_fut, ego_obs, neighbours, drivable_polygons,
                                 obs_len=8, pred_len=12, dt=0.5,
                                 num_restarts=10, num_iters=250, lr=0.04):
    """
    Generate adversarial agent constrained to drivable area.

    The agent MUST stay on the road at all times.
    """
    ego_fut_t = torch.from_numpy(ego_fut).float()
    T = pred_len

    # Collect valid starting positions (on-road agent positions)
    road_positions = []
    road_headings = []

    for nb in neighbours:
        pos = nb['obs'][-1]
        if np.any(np.abs(pos) > 1e-6):
            if point_in_drivable(pos[0], pos[1], drivable_polygons):
                road_positions.append(pos)
                h = np.arctan2(nb['fut'][-1, 1] - nb['obs'][-1, 1],
                                nb['fut'][-1, 0] - nb['obs'][-1, 0])
                road_headings.append(h)

    # Also add positions along ego path
    for i in range(0, len(ego_fut), 3):
        if point_in_drivable(ego_fut[i, 0], ego_fut[i, 1], drivable_polygons):
            road_positions.append(ego_fut[i])

    ego_heading = np.arctan2(ego_fut[-1, 1] - ego_fut[0, 1],
                              ego_fut[-1, 0] - ego_fut[0, 0])

    best_result = None
    best_score = float('inf')

    for restart in range(num_restarts):
        torch.manual_seed(restart * 137 + 42)

        # ── Initialize on or near the road ────────────────────────────
        if len(road_positions) > 0 and restart < num_restarts * 2 // 3:
            ref = road_positions[restart % len(road_positions)]
            # Small offset along road direction
            if len(road_headings) > 0:
                rh = road_headings[restart % len(road_headings)]
            else:
                rh = ego_heading
            offset = 5.0 + torch.rand(1).item() * 15.0
            lateral = (torch.rand(1).item() - 0.5) * 6.0  # ±3m lateral
            init_x = ref[0] + offset * math.cos(rh) + lateral * math.cos(rh + math.pi/2)
            init_y = ref[1] + offset * math.sin(rh) + lateral * math.sin(rh + math.pi/2)
            init_h = rh + math.pi + (torch.rand(1).item() - 0.5) * 0.8  # roughly opposing
        else:
            # Along ego path
            ego_idx = int(torch.rand(1).item() * T)
            lateral = (torch.rand(1).item() - 0.5) * 8.0
            perp = ego_heading + math.pi / 2
            init_x = ego_fut[ego_idx, 0] + lateral * math.cos(perp)
            init_y = ego_fut[ego_idx, 1] + lateral * math.sin(perp)
            init_h = ego_heading + math.pi

        start_x = nn.Parameter(torch.tensor(float(init_x)))
        start_y = nn.Parameter(torch.tensor(float(init_y)))
        heading = nn.Parameter(torch.tensor(float(init_h)))
        speed = nn.Parameter(torch.tensor(3.0 + torch.rand(1).item() * 5.0))

        optimizer = torch.optim.Adam([start_x, start_y, heading, speed], lr=lr)

        for it in range(num_iters):
            optimizer.zero_grad()

            s = torch.clamp(speed, 1.0, 10.0)
            vx = s * torch.cos(heading)
            vy = s * torch.sin(heading)
            times = torch.arange(T, dtype=torch.float32) * dt
            xs = start_x + vx * times
            ys = start_y + vy * times
            traj = torch.stack([xs, ys], dim=1)

            # Collision objective
            dists = torch.norm(traj - ego_fut_t, dim=1)
            collision_loss = -1.0 * torch.logsumexp(-dists / 1.0, dim=0)

            # Road boundary penalty: check each point
            road_penalty = torch.tensor(0.0)
            for t in range(0, T, 3):  # Check every 3rd point for speed
                bd = get_drivable_boundary_distance(
                    xs[t].item(), ys[t].item(), drivable_polygons)
                if bd < 0:  # Outside road
                    road_penalty = road_penalty + (-bd) ** 2

            loss = collision_loss + 2.0 * road_penalty
            loss.backward()
            optimizer.step()

        # Evaluate
        with torch.no_grad():
            s = torch.clamp(speed, 1.0, 10.0)
            vx = s * torch.cos(heading)
            vy = s * torch.sin(heading)

            times_fut = torch.arange(T, dtype=torch.float32) * dt
            fut_traj = torch.stack([start_x + vx * times_fut,
                                    start_y + vy * times_fut], dim=1)

            times_obs = -torch.arange(obs_len, 0, -1, dtype=torch.float32) * dt
            obs_traj = torch.stack([start_x + vx * times_obs,
                                    start_y + vy * times_obs], dim=1)

            min_dist = torch.norm(fut_traj - ego_fut_t, dim=1).min().item()

            # Check how many points are on road
            on_road_count = 0
            for t in range(T):
                if point_in_drivable(fut_traj[t, 0].item(), fut_traj[t, 1].item(),
                                      drivable_polygons):
                    on_road_count += 1
            on_road_ratio = on_road_count / T

        # Score: prefer on-road + close to ego
        score = min_dist + (1.0 - on_road_ratio) * 100.0

        if score < best_score:
            best_score = score
            best_result = {
                'obs': obs_traj.numpy().astype(np.float32),
                'fut': fut_traj.numpy().astype(np.float32),
                'min_dist': min_dist,
                'on_road_ratio': on_road_ratio,
            }

    return best_result


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3: Ego replanning — AVOID crash while STAYING ON ROAD
# ═════════════════════════════════════════════════════════════════════════════

def replan_ego_trajectory(ego_obs, ego_fut_original, adv_agent,
                           drivable_polygons, pred_len=12, dt=0.5,
                           num_iters=500, lr=0.02,
                           safety_radius=3.0):
    """
    Replan ego trajectory to avoid adversarial agent while staying on road.

    Starts from the original ground truth trajectory and optimizes:
    - Collision avoidance: stay at least safety_radius away from adversarial agent
    - Road constraint: stay within drivable area
    - Smoothness: trajectory should be smooth (small accelerations)
    - Similarity: don't deviate too far from original path (maintain general direction)

    Returns:
        safe_trajectory: (pred_len, 2) — the replanned safe ego path
        info: dict with optimization details
    """
    # Initialize from original trajectory (this is what ego WOULD have done)
    ego_planned = torch.from_numpy(ego_fut_original.copy()).float()
    ego_planned.requires_grad_(False)

    # Parameterize as offsets from original trajectory
    # This ensures the replanned path stays close to the original intent
    offsets = nn.Parameter(torch.zeros_like(ego_planned))

    adv_fut = torch.from_numpy(adv_agent['fut']).float()
    ego_obs_t = torch.from_numpy(ego_obs).float()

    optimizer = torch.optim.Adam([offsets], lr=lr)

    best_traj = ego_planned.clone()
    best_loss = float('inf')
    collision_resolved = False

    for it in range(num_iters):
        optimizer.zero_grad()

        # Current planned trajectory = original + learned offsets
        traj = ego_planned + offsets  # (pred_len, 2)

        # ── Loss 1: Collision avoidance ───────────────────────────────
        # Must stay at least safety_radius away from adversarial agent
        T = min(len(traj), len(adv_fut))
        dists_to_adv = torch.norm(traj[:T] - adv_fut[:T], dim=1)

        # Strong exponential penalty for being too close
        collision_penalty = torch.exp(-dists_to_adv / safety_radius).sum()

        # Hinge: extra penalty if within safety_radius
        violations = torch.clamp(safety_radius - dists_to_adv, min=0)
        hinge_penalty = (violations ** 2).sum()

        # ── Loss 2: Stay on road ─────────────────────────────────────
        road_penalty = torch.tensor(0.0)
        for t in range(0, len(traj), 2):
            bd = get_drivable_boundary_distance(
                traj[t, 0].item(), traj[t, 1].item(), drivable_polygons)
            if bd < 1.0:  # Approaching or outside boundary
                road_penalty = road_penalty + (1.0 - bd) ** 2

        # ── Loss 3: Smoothness ────────────────────────────────────────
        # Penalise sharp accelerations
        if len(traj) > 2:
            velocities = traj[1:] - traj[:-1]
            accelerations = velocities[1:] - velocities[:-1]
            smoothness = (accelerations ** 2).sum()
        else:
            smoothness = torch.tensor(0.0)

        # ── Loss 4: Don't deviate too much from original ─────────────
        deviation = ((traj - ego_planned) ** 2).mean()

        # ── Loss 5: Continuity with observation ──────────────────────
        # First predicted point should be close to last observed point
        continuity = ((traj[0] - ego_obs_t[-1]) ** 2).sum()

        # ── Combined loss ─────────────────────────────────────────────
        total_loss = (
            10.0 * collision_penalty +   # Highest priority: avoid crash
            8.0 * hinge_penalty +        # Hard safety margin
            3.0 * road_penalty +         # Stay on road
            0.5 * smoothness +           # Smooth trajectory
            0.3 * deviation +            # Don't go crazy
            2.0 * continuity             # Connect to observation
        )

        total_loss.backward()
        optimizer.step()

        # Clamp offsets to reasonable range (max 15m deviation)
        with torch.no_grad():
            offsets.data.clamp_(-15.0, 15.0)

        # Track best
        current_loss = total_loss.item()
        min_dist_to_adv = dists_to_adv.min().item()

        if min_dist_to_adv >= safety_radius:
            collision_resolved = True

        if current_loss < best_loss:
            best_loss = current_loss
            best_traj = (ego_planned + offsets).detach().clone()

    # Final check
    with torch.no_grad():
        final_dists = torch.norm(best_traj[:T] - adv_fut[:T], dim=1)
        final_min_dist = final_dists.min().item()

        # Check road compliance
        on_road_count = 0
        for t in range(len(best_traj)):
            if point_in_drivable(best_traj[t, 0].item(), best_traj[t, 1].item(),
                                  drivable_polygons):
                on_road_count += 1

        max_deviation = torch.norm(best_traj - ego_planned, dim=1).max().item()

    info = {
        'min_dist_to_adv': final_min_dist,
        'collision_avoided': final_min_dist >= safety_radius,
        'on_road_ratio': on_road_count / len(best_traj),
        'max_deviation': max_deviation,
    }

    return best_traj.numpy().astype(np.float32), info


# ═════════════════════════════════════════════════════════════════════════════
# STEP 4: Visualization — the complete BEV demo
# ═════════════════════════════════════════════════════════════════════════════

def draw_vehicle(ax, x, y, heading, color, width=1.8, length=4.0,
                  alpha=0.9, zorder=5, edge_color='black', label=None):
    cos_h, sin_h = np.cos(heading), np.sin(heading)
    hw, hl = width / 2, length / 2
    corners = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    rot = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    rotated = corners @ rot.T + np.array([x, y])
    poly = plt.Polygon(rotated, closed=True, facecolor=color,
                        edgecolor=edge_color, linewidth=1.5,
                        alpha=alpha, zorder=zorder, label=label)
    ax.add_patch(poly)
    front = np.array([x + hl * 0.7 * cos_h, y + hl * 0.7 * sin_h])
    ax.plot(front[0], front[1], marker=(3, 0, np.degrees(heading) - 90),
            markersize=5, color='white', zorder=zorder + 1)


def heading_from_traj(traj):
    if len(traj) < 2: return 0.0
    dx = traj[-1, 0] - traj[0, 0]
    dy = traj[-1, 1] - traj[0, 1]
    return np.arctan2(dy, dx) if (abs(dx) > 0.01 or abs(dy) > 0.01) else 0.0


def draw_scene(ax, scene_data, adv_agent=None, safe_traj=None, replan_info=None,
                title="BEV Scene", show_legend=True):
    """Draw complete BEV scene with map, vehicles, and trajectories."""

    ax.set_facecolor('#2A2A2A')

    # ── Draw drivable area ────────────────────────────────────────────
    for poly_coords in scene_data['drivable_polygons']:
        patch = MplPolygon(poly_coords, closed=True,
                           facecolor='#3D3D3D', edgecolor='#555555',
                           linewidth=0.5, alpha=0.9, zorder=1)
        ax.add_patch(patch)

    # ── Draw lane lines ───────────────────────────────────────────────
    for line in scene_data['lane_lines']:
        ax.plot(line[:, 0], line[:, 1], '--', color='#777777',
                linewidth=0.5, alpha=0.6, zorder=2)

    # Grid
    for g in range(-80, 81, 20):
        ax.axhline(y=g, color='#333333', linewidth=0.2, alpha=0.3)
        ax.axvline(x=g, color='#333333', linewidth=0.2, alpha=0.3)

    ego_obs = scene_data['ego_obs']
    ego_fut = scene_data['ego_fut']

    # ── Draw ego observation ──────────────────────────────────────────
    ax.plot(ego_obs[:, 0], ego_obs[:, 1], '-', color='#4FC3F7',
            linewidth=2.5, alpha=0.8, zorder=4)

    # ── Draw original ego future (dashed — what would have happened) ──
    ax.plot(ego_fut[:, 0], ego_fut[:, 1], '--', color='#4FC3F7',
            linewidth=2.0, alpha=0.4, zorder=4, label='Original ego path')

    # ── Draw SAFE replanned trajectory (if provided) ──────────────────
    if safe_traj is not None:
        ax.plot(safe_traj[:, 0], safe_traj[:, 1], '-', color='#00E676',
                linewidth=3.0, alpha=0.9, zorder=9, label='Safe replanned path')

        # Arrow showing deviation
        mid = len(ego_fut) // 2
        if mid < len(safe_traj):
            ax.annotate('', xy=(safe_traj[mid, 0], safe_traj[mid, 1]),
                        xytext=(ego_fut[mid, 0], ego_fut[mid, 1]),
                        arrowprops=dict(arrowstyle='->', color='#00E676',
                                        lw=2.0, connectionstyle='arc3,rad=0.3'),
                        zorder=10)

        # Info box
        if replan_info is not None:
            info_text = (f"Min dist to adversary: {replan_info['min_dist_to_adv']:.1f}m\n"
                        f"Collision avoided: {'YES' if replan_info['collision_avoided'] else 'NO'}\n"
                        f"On-road: {replan_info['on_road_ratio']*100:.0f}%\n"
                        f"Max deviation: {replan_info['max_deviation']:.1f}m")
            ax.text(0.02, 0.02, info_text, transform=ax.transAxes,
                    fontsize=8, color='#00E676', fontfamily='monospace',
                    verticalalignment='bottom',
                    bbox=dict(boxstyle='round', facecolor='#1A1A1A',
                              edgecolor='#00E676', alpha=0.9),
                    zorder=20)

    # ── Draw ego vehicle ──────────────────────────────────────────────
    h = heading_from_traj(ego_obs)
    draw_vehicle(ax, ego_obs[-1, 0], ego_obs[-1, 1], h,
                 '#2196F3', label='Ego vehicle', zorder=10,
                 edge_color='white')

    # ── Draw neighbours ───────────────────────────────────────────────
    for i, nb in enumerate(scene_data['neighbours']):
        if np.any(np.abs(nb['obs']) > 1e-6):
            ax.plot(nb['obs'][:, 0], nb['obs'][:, 1], '-', color='#66BB6A',
                    linewidth=1.5, alpha=0.5, zorder=3)
            ax.plot(nb['fut'][:, 0], nb['fut'][:, 1], '--', color='#66BB6A',
                    linewidth=1.0, alpha=0.3, zorder=3)
            h = heading_from_traj(nb['obs'])
            draw_vehicle(ax, nb['obs'][-1, 0], nb['obs'][-1, 1], h,
                         '#4CAF50',
                         label='Original neighbour' if i == 0 else None,
                         zorder=7, edge_color='#A5D6A7')

    # ── Draw adversarial agent ────────────────────────────────────────
    if adv_agent is not None:
        ax.plot(adv_agent['obs'][:, 0], adv_agent['obs'][:, 1], '-',
                color='#FF1744', linewidth=3.0, alpha=0.9, zorder=8)
        ax.plot(adv_agent['fut'][:, 0], adv_agent['fut'][:, 1], '--',
                color='#FF1744', linewidth=2.5, alpha=0.5, zorder=8)
        h = heading_from_traj(adv_agent['obs'])
        draw_vehicle(ax, adv_agent['obs'][-1, 0], adv_agent['obs'][-1, 1], h,
                     '#FF1744', label='Adversarial agent', zorder=11,
                     edge_color='#FFCDD2', width=2.0, length=4.5)

        # Danger zone
        circle = plt.Circle((adv_agent['obs'][-1, 0], adv_agent['obs'][-1, 1]),
                             radius=3.0, color='#FF1744', alpha=0.12, zorder=2)
        ax.add_patch(circle)

    # ── Formatting ────────────────────────────────────────────────────
    title_color = 'white'
    if 'CRASH' in title:
        title_color = '#FF1744'
    elif 'SAFE' in title or 'Avoidance' in title:
        title_color = '#00E676'

    ax.set_title(title, fontsize=14, fontweight='bold', color=title_color, pad=10)
    ax.set_xlabel('X (metres)', color='#888888')
    ax.set_ylabel('Y (metres)', color='#888888')
    ax.tick_params(colors='#888888')
    ax.set_aspect('equal')

    # Auto-range
    all_pts = np.concatenate([ego_obs, ego_fut])
    if adv_agent is not None:
        all_pts = np.concatenate([all_pts, adv_agent['obs'], adv_agent['fut']])
    if safe_traj is not None:
        all_pts = np.concatenate([all_pts, safe_traj])
    margin = 20
    ax.set_xlim(all_pts[:, 0].min() - margin, all_pts[:, 0].max() + margin)
    ax.set_ylim(all_pts[:, 1].min() - margin, all_pts[:, 1].max() + margin)

    # Scale bar
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    bx, by = xlim[0] + 2, ylim[0] + 2
    ax.plot([bx, bx + 10], [by, by], '-', color='white', lw=2, zorder=20)
    ax.text(bx + 5, by + 1.5, '10m', color='white', fontsize=8,
            ha='center', zorder=20)

    if show_legend:
        leg = ax.legend(loc='upper right', fontsize=8, facecolor='#3C3C3C',
                         edgecolor='#666666', labelcolor='white')
        leg.set_zorder(20)


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str,
                        default='/data/public/Challenger/data/advnusc')
    parser.add_argument('--version', type=str, default='v1.0-trainval')
    parser.add_argument('--n_scenes', type=int, default=4)
    parser.add_argument('--output_dir', type=str, default=None)
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures',
                                        'closed_loop_demo')
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Load nuScenes + maps ──────────────────────────────────────────
    from nuscenes.nuscenes import NuScenes
    from nuscenes.map_expansion.map_api import NuScenesMap

    print("Loading nuScenes...")
    nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)
    print(f"  {len(nusc.scene)} scenes")

    # Load available maps
    maps = {}
    for log in nusc.log:
        loc = log['location']
        if loc not in maps:
            try:
                maps[loc] = NuScenesMap(dataroot=args.data_root, map_name=loc)
                print(f"  ✅ Map: {loc}")
            except Exception as e:
                print(f"  ⚠️ Map {loc}: {e}")

    scenes_done = 0

    for si, scene in enumerate(nusc.scene):
        if scenes_done >= args.n_scenes:
            break

        log = nusc.get('log', scene['log_token'])
        location = log['location']
        if location not in maps:
            continue

        print(f"\n{'='*60}")
        print(f"  Processing scene {si+1}: {scene['name']}")
        print(f"{'='*60}")

        # Step 1: Extract scene with map
        scene_data = extract_scene_with_map(nusc, maps[location], scene)
        if scene_data is None:
            print("  Skipping (insufficient data)")
            continue

        print(f"  Ego obs: {scene_data['ego_obs'].shape}")
        print(f"  Ego fut: {scene_data['ego_fut'].shape}")
        print(f"  Neighbours: {len(scene_data['neighbours'])}")
        print(f"  Drivable polygons: {len(scene_data['drivable_polygons'])}")

        # Step 2: Insert adversarial agent on road
        print("  Inserting adversarial agent (on-road)...")
        adv = insert_adversarial_on_road(
            scene_data['ego_fut'], scene_data['ego_obs'],
            scene_data['neighbours'], scene_data['drivable_polygons'])
        print(f"    Min dist: {adv['min_dist']:.2f}m | On-road: {adv['on_road_ratio']*100:.0f}%")

        # Step 3: Replan ego trajectory
        print("  Replanning ego trajectory to avoid crash...")
        safe_traj, replan_info = replan_ego_trajectory(
            scene_data['ego_obs'], scene_data['ego_fut'], adv,
            scene_data['drivable_polygons'])
        print(f"    Collision avoided: {replan_info['collision_avoided']}")
        print(f"    Min dist to adversary: {replan_info['min_dist_to_adv']:.2f}m")
        print(f"    On-road: {replan_info['on_road_ratio']*100:.0f}%")
        print(f"    Max deviation: {replan_info['max_deviation']:.2f}m")

        # Step 4: Generate 3-panel visualization
        fig, axes = plt.subplots(1, 3, figsize=(30, 10))
        fig.patch.set_facecolor('#1A1A1A')
        fig.suptitle(f'Collision-Aware Trajectory Replanning — {scene_data["scene_name"]}',
                      fontsize=16, fontweight='bold', color='white', y=0.98)

        # Panel 1: Original scene (no adversary)
        draw_scene(axes[0], scene_data, adv_agent=None, safe_traj=None,
                    title='1. Original Scene')

        # Panel 2: Crash scenario (adversary inserted, ego follows original path)
        draw_scene(axes[1], scene_data, adv_agent=adv, safe_traj=None,
                    title='2. CRASH — Adversarial Agent Inserted')

        # Panel 3: Safe avoidance (ego replans around adversary)
        draw_scene(axes[2], scene_data, adv_agent=adv, safe_traj=safe_traj,
                    replan_info=replan_info,
                    title='3. SAFE — Ego Avoids Collision')

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        path = os.path.join(args.output_dir, f'closed_loop_{scenes_done + 1}.png')
        plt.savefig(path, dpi=200, bbox_inches='tight', facecolor='#1A1A1A')
        plt.close()
        print(f"  ✅ Saved: {path}")

        # Also save individual large panels
        for panel_idx, (panel_title, show_adv, show_safe) in enumerate([
            ('original', False, False),
            ('crash', True, False),
            ('avoidance', True, True),
        ]):
            fig_single, ax_single = plt.subplots(1, 1, figsize=(12, 10))
            fig_single.patch.set_facecolor('#1A1A1A')

            titles = {
                'original': f'Original BEV Scene — {scene_data["scene_name"]}',
                'crash': f'CRASH — Adversarial Agent on Road',
                'avoidance': f'SAFE — Ego Avoids Collision (stays on road)',
            }

            draw_scene(ax_single, scene_data,
                        adv_agent=adv if show_adv else None,
                        safe_traj=safe_traj if show_safe else None,
                        replan_info=replan_info if show_safe else None,
                        title=titles[panel_title])

            single_path = os.path.join(args.output_dir,
                                        f'scene_{scenes_done+1}_{panel_title}.png')
            plt.savefig(single_path, dpi=200, bbox_inches='tight',
                        facecolor='#1A1A1A')
            plt.close()

        scenes_done += 1

    print()
    print("=" * 60)
    print(f"  Closed-loop demo complete!")
    print(f"  {scenes_done} scenes processed")
    print(f"  Output: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
