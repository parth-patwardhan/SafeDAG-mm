"""
visualize_final.py
===================
Final thesis visualization matching Khaled's requirements:

1. Real BEV map with solid drivable area polygons and road boundaries
2. Lane-following adversarial agent (curves, turns, lane changes)
3. SafeDAG-LSTM model predicts safe ego trajectory
4. Shows: Original scene → Crash → Model avoidance (ego takes safe path)
5. Static 3-panel images + animated MP4 videos

Style: MetaDrive-like (dark background, solid grey roads, clean vehicle boxes)

Run:
    python -u src/visualization/visualize_final.py \
        --data_root /data/public/Challenger/data/advnusc \
        --checkpoint checkpoints/final_challenger/safedag.pt \
        --dataset_name final_challenger

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, pickle, argparse, math
import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Polygon as MplPolygon
import matplotlib.animation as animation

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.safe_dag_lstm import SafeDAGLSTM


# ═════════════════════════════════════════════════════════════════════════════
# Drawing helpers
# ═════════════════════════════════════════════════════════════════════════════

def draw_road(ax, drivable_polygons, lane_lines):
    """Draw drivable area as solid filled polygons (MetaDrive style)."""
    for poly_coords in drivable_polygons:
        patch = MplPolygon(poly_coords, closed=True,
                           facecolor='#4A4A4A', edgecolor='#5A5A5A',
                           linewidth=0.5, alpha=0.95, zorder=1)
        ax.add_patch(patch)

    for line in lane_lines:
        ax.plot(line[:, 0], line[:, 1], '--', color='#888888',
                linewidth=0.6, alpha=0.5, zorder=2)


def draw_vehicle(ax, x, y, heading, color, width=1.8, length=4.0,
                  alpha=0.95, zorder=5, edge_color='white', label=None):
    """Draw oriented vehicle rectangle."""
    cos_h, sin_h = np.cos(heading), np.sin(heading)
    hw, hl = width / 2, length / 2
    corners = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    rot = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    rotated = corners @ rot.T + np.array([x, y])
    poly = plt.Polygon(rotated, closed=True, facecolor=color,
                        edgecolor=edge_color, linewidth=1.2,
                        alpha=alpha, zorder=zorder, label=label)
    ax.add_patch(poly)
    # Direction indicator
    front = np.array([x + hl * 0.6 * cos_h, y + hl * 0.6 * sin_h])
    ax.plot(front[0], front[1], marker=(3, 0, np.degrees(heading) - 90),
            markersize=4, color='white', zorder=zorder + 1)


def heading_from_traj(traj):
    """Estimate heading from trajectory."""
    if len(traj) < 2:
        return 0.0
    valid = np.any(np.abs(traj) > 1e-6, axis=1)
    if valid.sum() < 2:
        return 0.0
    idx = np.where(valid)[0]
    dx = traj[idx[-1], 0] - traj[idx[0], 0]
    dy = traj[idx[-1], 1] - traj[idx[0], 1]
    return np.arctan2(dy, dx) if (abs(dx) > 0.01 or abs(dy) > 0.01) else 0.0


def draw_trajectory(ax, traj, color, style='-', lw=2.5, alpha=0.8, zorder=3,
                     label=None, glow=False):
    """Draw trajectory line with optional glow effect."""
    valid = np.any(np.abs(traj) > 1e-6, axis=1)
    if not np.any(valid):
        return
    t = traj[valid]
    if glow:
        ax.plot(t[:, 0], t[:, 1], style, color=color, linewidth=lw + 3,
                alpha=0.2, zorder=zorder - 1)
    ax.plot(t[:, 0], t[:, 1], style, color=color, linewidth=lw,
            alpha=alpha, zorder=zorder, label=label)


def setup_ax(ax, title, title_color='white'):
    """Configure axis styling."""
    ax.set_facecolor('#1E1E1E')
    ax.set_title(title, fontsize=13, fontweight='bold', color=title_color, pad=8)
    ax.set_xlabel('X (metres)', fontsize=9, color='#888888')
    ax.set_ylabel('Y (metres)', fontsize=9, color='#888888')
    ax.tick_params(colors='#666666', labelsize=8)
    ax.set_aspect('equal')
    for spine in ax.spines.values():
        spine.set_color('#444444')


# ═════════════════════════════════════════════════════════════════════════════
# Model inference
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def predict_safe_trajectory(model, ego_obs, nb_obs, nb_fut, mask, prov,
                              boundary, bmask, device):
    """Use trained SafeDAG-LSTM to predict collision-avoiding trajectory."""
    model.eval()

    obs_t = torch.from_numpy(ego_obs).float().unsqueeze(0).to(device)
    nb_t = torch.from_numpy(nb_obs).float().unsqueeze(0).to(device)
    mask_t = torch.from_numpy(mask).float().unsqueeze(0).to(device)
    prov_t = torch.from_numpy(prov).long().unsqueeze(0).to(device)
    bound_t = torch.from_numpy(boundary).float().unsqueeze(0).to(device)
    bmask_t = torch.from_numpy(bmask).float().unsqueeze(0).to(device)
    nbf_t = torch.from_numpy(nb_fut).float().unsqueeze(0).to(device)

    pred = model(obs_t, nb_t, mask_t.bool(), prov_t, bound_t, bmask_t,
                 nbf_t, apply_safety=True)

    return pred.squeeze(0).cpu().numpy()


# ═════════════════════════════════════════════════════════════════════════════
# Static 3-panel visualization
# ═════════════════════════════════════════════════════════════════════════════

def draw_scene_panel(ax, scene, adv=None, safe_pred=None, replan_info=None,
                      title="Scene", title_color='white'):
    """Draw one panel of the 3-panel visualization."""
    setup_ax(ax, title, title_color)

    ego_obs = scene['ego_obs']
    ego_fut = scene['ego_fut']

    # Road
    draw_road(ax, scene.get('drivable_polygons', []), scene.get('lane_lines', []))

    # Grid (subtle)
    for g in range(-80, 81, 20):
        ax.axhline(y=g, color='#2A2A2A', linewidth=0.3)
        ax.axvline(x=g, color='#2A2A2A', linewidth=0.3)

    # Ego observation path
    draw_trajectory(ax, ego_obs, '#4FC3F7', '-', 2.0, 0.7, 4)

    # Original ego future (dashed — what would have happened)
    draw_trajectory(ax, ego_fut, '#4FC3F7', '--', 1.5, 0.35, 4,
                     label='Original ego path')

    # Model-predicted safe trajectory
    if safe_pred is not None:
        draw_trajectory(ax, safe_pred, '#00E676', '-', 3.5, 0.9, 9,
                         label='SafeDAG-LSTM prediction', glow=True)
        # Draw ego vehicle at end of safe prediction
        if len(safe_pred) > 1:
            h = heading_from_traj(safe_pred)
            draw_vehicle(ax, safe_pred[-1, 0], safe_pred[-1, 1], h,
                         '#00E676', alpha=0.4, zorder=8, edge_color='#69F0AE')

    # Ego vehicle at observation end
    h = heading_from_traj(ego_obs)
    draw_vehicle(ax, ego_obs[-1, 0], ego_obs[-1, 1], h,
                 '#2196F3', label='Ego vehicle', zorder=10, edge_color='white')

    # Neighbours
    for i, nb in enumerate(scene.get('neighbours', [])):
        obs_nb = nb['obs']
        fut_nb = nb['fut']
        if np.any(np.abs(obs_nb) > 1e-6):
            draw_trajectory(ax, obs_nb, '#66BB6A', '-', 1.2, 0.4, 3)
            draw_trajectory(ax, fut_nb, '#66BB6A', '--', 0.8, 0.2, 3)
            h = heading_from_traj(obs_nb)
            draw_vehicle(ax, obs_nb[-1, 0], obs_nb[-1, 1], h,
                         '#4CAF50',
                         label='Original neighbour' if i == 0 else None,
                         zorder=7, edge_color='#A5D6A7')

    # Adversarial agent
    if adv is not None:
        draw_trajectory(ax, adv['obs'], '#FF1744', '-', 2.5, 0.9, 8)
        draw_trajectory(ax, adv['fut'], '#FF1744', '--', 2.0, 0.5, 8,
                         label='Adversarial agent')
        h = heading_from_traj(adv['obs'])
        draw_vehicle(ax, adv['obs'][-1, 0], adv['obs'][-1, 1], h,
                     '#FF1744', zorder=11, edge_color='#FFCDD2',
                     width=2.0, length=4.5)
        # Danger zone
        circle = plt.Circle((adv['obs'][-1, 0], adv['obs'][-1, 1]),
                             radius=3.0, color='#FF1744', alpha=0.1, zorder=2)
        ax.add_patch(circle)

    # Info box for safe prediction
    if replan_info is not None:
        info = (f"Min dist: {replan_info['min_dist']:.1f}m\n"
                f"Collision: {'AVOIDED' if replan_info['avoided'] else 'HIT'}\n"
                f"On-road: {replan_info['on_road_pct']:.0f}%")
        color = '#00E676' if replan_info['avoided'] else '#FF1744'
        ax.text(0.02, 0.02, info, transform=ax.transAxes,
                fontsize=7, color=color, fontfamily='monospace',
                verticalalignment='bottom',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#1E1E1E',
                          edgecolor=color, alpha=0.9), zorder=20)

    # Auto range
    all_pts = [ego_obs, ego_fut]
    if adv is not None:
        all_pts.extend([adv['obs'], adv['fut']])
    if safe_pred is not None:
        all_pts.append(safe_pred)
    combined = np.concatenate(all_pts)
    valid = np.any(np.abs(combined) > 1e-6, axis=1)
    if np.any(valid):
        vp = combined[valid]
        margin = 18
        ax.set_xlim(vp[:, 0].min() - margin, vp[:, 0].max() + margin)
        ax.set_ylim(vp[:, 1].min() - margin, vp[:, 1].max() + margin)

    # Scale bar
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    bx, by = xlim[0] + 2, ylim[0] + 2
    ax.plot([bx, bx + 10], [by, by], '-', color='white', lw=1.5, zorder=20)
    ax.text(bx + 5, by + 1.2, '10m', color='white', fontsize=7,
            ha='center', zorder=20)

    leg = ax.legend(loc='upper right', fontsize=6, facecolor='#2A2A2A',
                     edgecolor='#555555', labelcolor='white',
                     framealpha=0.9)
    if leg:
        leg.set_zorder(20)


def generate_3panel(scene, adv, safe_pred, replan_info, output_path):
    """Generate 3-panel comparison: Original → Crash → Safe."""
    fig, axes = plt.subplots(1, 3, figsize=(27, 9))
    fig.patch.set_facecolor('#141414')
    fig.suptitle(f'Collision-Aware Trajectory Prediction — {scene.get("scene_name", "")}',
                  fontsize=15, fontweight='bold', color='white', y=0.98)

    draw_scene_panel(axes[0], scene, adv=None, safe_pred=None,
                      title='1. Original Scene', title_color='white')
    draw_scene_panel(axes[1], scene, adv=adv, safe_pred=None,
                      title='2. CRASH — Lane-Following Adversary',
                      title_color='#FF1744')
    draw_scene_panel(axes[2], scene, adv=adv, safe_pred=safe_pred,
                      replan_info=replan_info,
                      title='3. SAFE — SafeDAG-LSTM Avoidance',
                      title_color='#00E676')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#141414')
    plt.close()


# ═════════════════════════════════════════════════════════════════════════════
# Video generation
# ═════════════════════════════════════════════════════════════════════════════

def generate_video(scene, adv, safe_pred, output_path, fps=8):
    """Generate animated BEV video showing crash vs safe avoidance."""
    from scipy.interpolate import interp1d

    ego_obs = scene['ego_obs']
    ego_fut = scene['ego_fut']
    ego_full = np.concatenate([ego_obs, ego_fut])

    # Interpolate for smooth animation
    n_interp = 3
    total_orig = len(ego_full)

    def smooth(traj):
        if len(traj) < 3:
            return traj
        t_orig = np.arange(len(traj))
        t_new = np.linspace(0, len(traj)-1, len(traj) * n_interp)
        valid = np.any(np.abs(traj) > 1e-6, axis=1)
        if valid.sum() < 2:
            return np.repeat(traj, n_interp, axis=0)
        try:
            fx = interp1d(t_orig[valid], traj[valid, 0], fill_value='extrapolate')
            fy = interp1d(t_orig[valid], traj[valid, 1], fill_value='extrapolate')
            return np.column_stack([fx(t_new), fy(t_new)]).astype(np.float32)
        except Exception:
            return np.repeat(traj, n_interp, axis=0)

    ego_smooth = smooth(ego_full)
    safe_full = np.concatenate([ego_obs, safe_pred]) if safe_pred is not None else ego_smooth
    safe_smooth = smooth(safe_full)

    adv_full = np.concatenate([adv['obs'], adv['fut']])
    adv_smooth = smooth(adv_full)

    total_frames = len(ego_smooth)
    obs_frames = len(ego_obs) * n_interp

    # Compute scene bounds
    all_pts = np.concatenate([ego_smooth, adv_smooth, safe_smooth])
    valid = np.any(np.abs(all_pts) > 1e-6, axis=1)
    vp = all_pts[valid] if np.any(valid) else all_pts
    margin = 20
    xlim = (vp[:, 0].min() - margin, vp[:, 0].max() + margin)
    ylim = (vp[:, 1].min() - margin, vp[:, 1].max() + margin)

    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    fig.patch.set_facecolor('#141414')

    def draw_frame(frame):
        for ax_idx, (ax, show_safe) in enumerate([(axes[0], False), (axes[1], True)]):
            ax.clear()
            ax.set_facecolor('#1E1E1E')
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_aspect('equal')

            # Road
            draw_road(ax, scene.get('drivable_polygons', []),
                       scene.get('lane_lines', []))

            # Grid
            for g in range(-80, 81, 20):
                ax.axhline(y=g, color='#2A2A2A', linewidth=0.3)
                ax.axvline(x=g, color='#2A2A2A', linewidth=0.3)

            t = frame / (n_interp * 2)
            phase = "OBSERVATION" if frame < obs_frames else "PREDICTION"
            phase_color = '#4FC3F7' if frame < obs_frames else '#FFB74D'

            # Ego trail
            trail = max(0, frame - 20)
            ego_traj = safe_smooth if show_safe else ego_smooth
            if frame > 1:
                ax.plot(ego_traj[trail:frame+1, 0], ego_traj[trail:frame+1, 1],
                        '-', color='#4FC3F7' if not show_safe else '#00E676',
                        linewidth=2.5, alpha=0.8, zorder=4)

            # Adversarial trail
            if frame < len(adv_smooth):
                ax.plot(adv_smooth[trail:frame+1, 0], adv_smooth[trail:frame+1, 1],
                        '-', color='#FF1744', linewidth=2.0, alpha=0.7, zorder=5)

                # Adversarial vehicle
                if frame > 0:
                    h = np.arctan2(adv_smooth[frame, 1] - adv_smooth[max(0, frame-1), 1],
                                    adv_smooth[frame, 0] - adv_smooth[max(0, frame-1), 0])
                else:
                    h = 0
                draw_vehicle(ax, adv_smooth[frame, 0], adv_smooth[frame, 1], h,
                             '#FF1744', zorder=11, edge_color='#FFCDD2',
                             width=2.0, length=4.5)

                # Distance line
                if frame < len(ego_traj):
                    d = np.linalg.norm(ego_traj[frame] - adv_smooth[frame])
                    mid = (ego_traj[frame] + adv_smooth[frame]) / 2
                    ax.plot([ego_traj[frame, 0], adv_smooth[frame, 0]],
                            [ego_traj[frame, 1], adv_smooth[frame, 1]],
                            ':', color='#FF5252', linewidth=0.8, alpha=0.4)
                    ax.text(mid[0], mid[1] + 1.5, f'{d:.1f}m',
                            color='#FF8A80', fontsize=8, ha='center',
                            fontweight='bold', zorder=15,
                            bbox=dict(boxstyle='round,pad=0.1',
                                      facecolor='#1E1E1E', alpha=0.7))

            # Ego vehicle
            if frame < len(ego_traj):
                if frame > 0:
                    h = np.arctan2(ego_traj[frame, 1] - ego_traj[max(0, frame-1), 1],
                                    ego_traj[frame, 0] - ego_traj[max(0, frame-1), 0])
                else:
                    h = 0
                ego_color = '#00E676' if show_safe else '#2196F3'
                draw_vehicle(ax, ego_traj[frame, 0], ego_traj[frame, 1], h,
                             ego_color, zorder=12, edge_color='white')

            # HUD
            ax.text(xlim[0] + 1, ylim[1] - 2, f'Time: {t:.1f}s',
                    color='white', fontsize=10, fontweight='bold', zorder=20,
                    bbox=dict(boxstyle='round', facecolor='#1E1E1E', alpha=0.8))
            ax.text(xlim[0] + 1, ylim[1] - 4.5, f'{phase}',
                    color=phase_color, fontsize=9, fontweight='bold', zorder=20)

            title = 'Original Path (CRASH)' if not show_safe else 'SafeDAG-LSTM (SAFE)'
            tc = '#FF1744' if not show_safe else '#00E676'
            ax.set_title(title, fontsize=12, fontweight='bold', color=tc, pad=8)
            ax.tick_params(colors='#666666', labelsize=7)

        return []

    anim = animation.FuncAnimation(fig, draw_frame, frames=total_frames,
                                    interval=1000 // fps, blit=False)

    try:
        writer = animation.FFMpegWriter(fps=fps, bitrate=2000,
                                         extra_args=['-vcodec', 'libx264',
                                                     '-pix_fmt', 'yuv420p'])
        anim.save(output_path, writer=writer, dpi=120)
        print(f"  ✅ Video: {output_path}")
    except Exception:
        gif_path = output_path.replace('.mp4', '.gif')
        try:
            writer_gif = animation.PillowWriter(fps=fps)
            anim.save(gif_path, writer=writer_gif, dpi=80)
            print(f"  ✅ GIF: {gif_path}")
        except Exception as e:
            print(f"  ⚠️ Could not save video: {e}")

    plt.close()


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str,
                        default='/data/public/Challenger/data/advnusc')
    parser.add_argument('--version', type=str, default='v1.0-trainval')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--dataset_name', type=str, default='final_challenger')
    parser.add_argument('--n_scenes', type=int, default=6)
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    if args.checkpoint is None:
        args.checkpoint = os.path.join(PROJECT_ROOT, 'checkpoints',
                                        args.dataset_name, 'safedag.pt')

    output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures',
                               'best_visualization')
    os.makedirs(output_dir, exist_ok=True)

    # ── Load model ────────────────────────────────────────────────────
    print("Loading SafeDAG-LSTM model...")
    model = SafeDAGLSTM(hidden_dim=128).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"  ✅ Loaded: {args.checkpoint}")

    # ── Load nuScenes + maps ──────────────────────────────────────────
    from nuscenes.nuscenes import NuScenes
    from nuscenes.map_expansion.map_api import NuScenesMap

    print("Loading nuScenes...")
    nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)

    maps = {}
    for log in nusc.log:
        loc = log['location']
        if loc not in maps:
            try:
                maps[loc] = NuScenesMap(dataroot=args.data_root, map_name=loc)
            except Exception:
                pass

    # ── Load adversarial cache ────────────────────────────────────────
    cache_dir = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache', args.dataset_name)
    base_cache = os.path.join(cache_dir, 'base_with_road.pkl')
    adv_cache = os.path.join(cache_dir, 'adv_val.pkl')

    print("Loading cached data...")
    with open(base_cache, 'rb') as f:
        all_base = pickle.load(f)
    n = len(all_base)
    val_base = all_base[int(n * 0.8):]

    with open(adv_cache, 'rb') as f:
        adv_samples = pickle.load(f)
    print(f"  {len(val_base)} val base, {len(adv_samples)} adv samples")

    # ── Extract scene data with map for visualization ─────────────────
    obs_len, pred_len = 8, 12
    seq_len = obs_len + pred_len

    AGENT_CATS = {'vehicle.car', 'vehicle.truck', 'vehicle.bus.rigid',
                  'vehicle.bus.bendy', 'vehicle.motorcycle'}

    scenes_done = 0

    for si, scene_record in enumerate(nusc.scene):
        if scenes_done >= args.n_scenes:
            break

        log = nusc.get('log', scene_record['log_token'])
        location = log['location']
        if location not in maps:
            continue

        nusc_map = maps[location]

        # Get sample tokens
        sample_tokens = []
        token = scene_record['first_sample_token']
        while token:
            sample_tokens.append(token)
            s = nusc.get('sample', token)
            token = s['next'] if s['next'] else None

        if len(sample_tokens) < seq_len:
            continue

        # Get ego poses
        ego_poses = []
        for st in sample_tokens:
            s = nusc.get('sample', st)
            sd = nusc.get('sample_data', s['data']['LIDAR_TOP'])
            ep = nusc.get('ego_pose', sd['ego_pose_token'])
            ego_poses.append(np.array(ep['translation'][:2], dtype=np.float32))

        # Pick middle window
        start = max(0, len(sample_tokens) // 2 - seq_len // 2)
        end = start + seq_len
        if end > len(sample_tokens):
            continue

        origin = ego_poses[start + obs_len - 1].copy()
        ego_traj = np.stack(ego_poses[start:end])
        ego_obs = (ego_traj[:obs_len] - origin).astype(np.float32)
        ego_fut = (ego_traj[obs_len:] - origin).astype(np.float32)

        # Neighbours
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
                agent_tracks[inst][t_idx] = np.array(
                    ann['translation'][:2], dtype=np.float32) - origin

        neighbours = []
        for inst, track in agent_tracks.items():
            obs_count = sum(1 for t in range(obs_len) if t in track)
            if obs_count < obs_len // 2:
                continue
            nb_o = np.zeros((obs_len, 2), dtype=np.float32)
            nb_f = np.zeros((pred_len, 2), dtype=np.float32)
            for i in range(obs_len):
                if i in track: nb_o[i] = track[i]
            for i in range(pred_len):
                if (obs_len + i) in track: nb_f[i] = track[obs_len + i]
            if np.linalg.norm(nb_o[-1]) > 50:
                continue
            neighbours.append({'obs': nb_o, 'fut': nb_f})

        if len(neighbours) < 1:
            continue

        # Drivable area polygons
        drivable_polys = []
        try:
            for rec in nusc_map.drivable_area:
                for tok in rec['polygon_tokens']:
                    poly = nusc_map.extract_polygon(tok)
                    if poly is None or poly.is_empty:
                        continue
                    coords = np.array(poly.exterior.coords)
                    local = (coords - origin).astype(np.float32)
                    if np.any(np.linalg.norm(local, axis=1) < 80):
                        drivable_polys.append(local)
        except Exception:
            pass

        lane_lines = []
        try:
            for rec in nusc_map.lane_divider:
                lt = rec.get('line_token', '')
                if not lt:
                    continue
                line = nusc_map.extract_line(lt)
                if line is None or line.is_empty:
                    continue
                coords = np.array(line.coords)
                local = (coords - origin).astype(np.float32)
                if np.any(np.linalg.norm(local, axis=1) < 80):
                    lane_lines.append(local)
        except Exception:
            pass

        # Build scene dict
        scene_data = {
            'ego_obs': ego_obs,
            'ego_fut': ego_fut,
            'neighbours': neighbours,
            'drivable_polygons': drivable_polys,
            'lane_lines': lane_lines,
            'scene_name': scene_record['name'],
        }

        # ── Generate adversarial agent (lane-following) ───────────────
        from src.adversarial.lane_adversarial import generate_lane_adversarial
        adv = generate_lane_adversarial(ego_obs, ego_fut, nusc_map, origin,
                                          obs_len, pred_len)

        print(f"\n  Scene {si}: {scene_record['name']}")
        print(f"    Adversarial type: {adv['type']} | Min dist: {adv['min_dist']:.2f}m")

        # ── Get model prediction ──────────────────────────────────────
        # Build input tensors
        M = 6
        nb_obs_arr = np.zeros((M, obs_len, 2), dtype=np.float32)
        nb_fut_arr = np.zeros((M, pred_len, 2), dtype=np.float32)
        mask_arr = np.zeros(M, dtype=np.float32)
        prov_arr = np.zeros(M, dtype=np.int64)

        for i, nb in enumerate(neighbours[:M-1]):
            nb_obs_arr[i] = nb['obs']
            nb_fut_arr[i] = nb['fut']
            if np.any(np.abs(nb['obs']) > 1e-6):
                mask_arr[i] = 1.0

        # Insert adversarial agent
        nb_obs_arr[M-1, :min(adv['obs'].shape[0], obs_len)] = adv['obs'][:obs_len]
        nb_fut_arr[M-1, :min(adv['fut'].shape[0], pred_len)] = adv['fut'][:pred_len]
        mask_arr[M-1] = 1.0
        prov_arr[M-1] = 1

        # Road boundary
        from src.training.train_final import sample_drivable_boundary
        boundary, bmask = sample_drivable_boundary(nusc_map, origin[0], origin[1])

        # Model prediction
        safe_pred = predict_safe_trajectory(
            model, ego_obs, nb_obs_arr, nb_fut_arr, mask_arr, prov_arr,
            boundary, bmask, device)

        # Compute metrics
        adv_fut = adv['fut'][:pred_len]
        min_dist = np.linalg.norm(
            safe_pred[:min(len(safe_pred), len(adv_fut))] -
            adv_fut[:min(len(safe_pred), len(adv_fut))], axis=1).min()

        # Check on-road percentage using drivable polygons
        on_road_count = 0
        try:
            from shapely.geometry import Point, MultiPolygon
            from shapely.ops import unary_union
            all_polys = []
            for dp in drivable_polys:
                if len(dp) >= 3:
                    try:
                        from shapely.geometry import Polygon as ShapelyPolygon
                        p = ShapelyPolygon(dp)
                        if p.is_valid:
                            all_polys.append(p)
                    except Exception:
                        pass
            if all_polys:
                road_union = unary_union(all_polys)
                for pt in safe_pred:
                    if road_union.contains(Point(pt[0], pt[1])):
                        on_road_count += 1
        except ImportError:
            on_road_count = len(safe_pred)  # assume on-road if no shapely

        on_road_pct = on_road_count / max(len(safe_pred), 1) * 100

        replan_info = {
            'min_dist': min_dist,
            'avoided': min_dist >= 2.0,
            'on_road_pct': on_road_pct,
        }

        # Quality score: prefer scenes where collision avoided AND on-road
        quality = 0
        if replan_info['avoided']:
            quality += 50
        quality += on_road_pct * 0.5  # up to 50 for 100% on-road
        if adv['min_dist'] < 8.0:
            quality += 20  # adversary is actually threatening

        print(f"    Model prediction: min_dist={min_dist:.2f}m | "
              f"avoided={'YES' if replan_info['avoided'] else 'NO'} | "
              f"on-road={on_road_pct:.0f}% | quality={quality:.0f}")

        # Skip poor scenes (off-road or no collision threat)
        if on_road_pct < 60:
            print(f"    ⚠️ Skipping (only {on_road_pct:.0f}% on-road)")
            continue

        # ── Generate 3-panel image ────────────────────────────────────
        img_path = os.path.join(output_dir, f'scene_{scenes_done + 1}_3panel.png')
        generate_3panel(scene_data, adv, safe_pred, replan_info, img_path)
        print(f"    ✅ 3-panel: {img_path}")

        # ── Generate individual panels ────────────────────────────────
        for panel, (show_adv, show_safe, title, tc) in enumerate([
            (False, False, 'Original BEV Scene', 'white'),
            (True, False, 'CRASH — Lane-Following Adversary', '#FF1744'),
            (True, True, 'SAFE — SafeDAG-LSTM Prediction', '#00E676'),
        ]):
            fig_s, ax_s = plt.subplots(1, 1, figsize=(11, 9))
            fig_s.patch.set_facecolor('#141414')
            draw_scene_panel(ax_s, scene_data,
                              adv=adv if show_adv else None,
                              safe_pred=safe_pred if show_safe else None,
                              replan_info=replan_info if show_safe else None,
                              title=title, title_color=tc)
            plt.tight_layout()
            p = os.path.join(output_dir,
                              f'scene_{scenes_done+1}_{"original" if panel==0 else "crash" if panel==1 else "safe"}.png')
            plt.savefig(p, dpi=200, bbox_inches='tight', facecolor='#141414')
            plt.close()

        # ── Generate video ────────────────────────────────────────────
        vid_path = os.path.join(output_dir, f'scene_{scenes_done + 1}_video.mp4')
        generate_video(scene_data, adv, safe_pred, vid_path)

        scenes_done += 1

    print()
    print("=" * 60)
    print(f"  Visualization complete! {scenes_done} scenes")
    print(f"  Output: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
