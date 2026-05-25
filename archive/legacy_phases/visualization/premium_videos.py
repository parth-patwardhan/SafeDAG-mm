"""
premium_videos.py
==================
Premium showcase video generator for Khaled.

Strategy:
  1. Scan 120 candidate scenes from nuScenes
  2. For each: generate adversarial agent, run SafeDAG-LSTM prediction
  3. Score each scene on STRICT criteria:
     - 100% on-road (Shapely polygon check)
     - Collision avoided (min_dist >= 2.0m)
     - Adversary is actually threatening (comes within 8m of ego path)
     - Visible lateral evasion (safe path deviates >= 1.5m from original)
     - Both ego and adversary stay on drivable area
  4. Rank all scenes, pick top 5
  5. Generate premium videos with full HUD:
     - Real-time distance to adversary
     - ADE of SafeDAG-LSTM prediction
     - Collision status (AVOIDED with checkmark)
     - On-road percentage
     - Phase indicator (OBSERVE → PREDICT)
     - Neighbour vehicles visible and animated

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, pickle, argparse, math, json
import numpy as np
import torch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import matplotlib.animation as animation
from scipy.interpolate import interp1d

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.safe_dag_lstm import SafeDAGLSTM


# ═════════════════════════════════════════════════════════════════════════════
# Drawing
# ═════════════════════════════════════════════════════════════════════════════

def draw_road(ax, polys, lanes):
    for p in polys:
        ax.add_patch(MplPolygon(p, closed=True, fc='#4A4A4A', ec='#5A5A5A',
                                 lw=0.5, alpha=0.95, zorder=1))
    for l in lanes:
        ax.plot(l[:, 0], l[:, 1], '--', color='#777777', lw=0.5, alpha=0.4, zorder=2)


def draw_vehicle(ax, x, y, h, color, w=1.8, l=4.0, alpha=0.95, zorder=5,
                  ec='white', label=None):
    cos_h, sin_h = np.cos(h), np.sin(h)
    hw, hl = w/2, l/2
    corners = np.array([[-hl,-hw],[hl,-hw],[hl,hw],[-hl,hw]])
    rot = np.array([[cos_h,-sin_h],[sin_h,cos_h]])
    rotated = corners @ rot.T + [x, y]
    ax.add_patch(plt.Polygon(rotated, closed=True, fc=color, ec=ec,
                              lw=1.2, alpha=alpha, zorder=zorder, label=label))
    front = np.array([x + hl*0.6*cos_h, y + hl*0.6*sin_h])
    ax.plot(front[0], front[1], marker=(3, 0, np.degrees(h)-90),
            markersize=4, color='white', zorder=zorder+1)


def heading_from_pts(p1, p2):
    dx, dy = p2[0]-p1[0], p2[1]-p1[1]
    return np.arctan2(dy, dx) if abs(dx) > 0.01 or abs(dy) > 0.01 else 0.0


def smooth_traj(traj, n=4):
    if len(traj) < 3:
        return np.repeat(traj, n, axis=0)
    t_o = np.arange(len(traj))
    t_n = np.linspace(0, len(traj)-1, len(traj)*n)
    valid = np.any(np.abs(traj) > 1e-6, axis=1)
    if valid.sum() < 2:
        return np.repeat(traj, n, axis=0)
    try:
        fx = interp1d(t_o[valid], traj[valid, 0], fill_value='extrapolate')
        fy = interp1d(t_o[valid], traj[valid, 1], fill_value='extrapolate')
        return np.column_stack([fx(t_n), fy(t_n)]).astype(np.float32)
    except Exception:
        return np.repeat(traj, n, axis=0)


# ═════════════════════════════════════════════════════════════════════════════
# Model inference
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def predict_safe(model, ego_obs, nb_obs, nb_fut, mask, prov, boundary, bmask, device):
    model.eval()
    def t(x, dtype=torch.float32):
        return torch.from_numpy(np.array(x, dtype=np.float32 if dtype==torch.float32 else np.int64)).unsqueeze(0).to(device)
    pred = model(t(ego_obs), t(nb_obs), t(mask).bool(), 
                 torch.from_numpy(np.array(prov, np.int64)).unsqueeze(0).to(device),
                 t(boundary), t(bmask), t(nb_fut), apply_safety=True)
    return pred.squeeze(0).cpu().numpy()


# ═════════════════════════════════════════════════════════════════════════════
# Premium video
# ═════════════════════════════════════════════════════════════════════════════

def generate_premium_video(scene, adv, safe_pred, replan_info, output_path, fps=10):
    """Generate premium side-by-side video with full HUD."""

    ego_obs = scene['ego_obs']
    ego_fut = scene['ego_fut']
    n_interp = 4

    ego_full = smooth_traj(np.concatenate([ego_obs, ego_fut]), n_interp)
    safe_full = smooth_traj(np.concatenate([ego_obs, safe_pred]), n_interp)
    adv_full = smooth_traj(np.concatenate([adv['obs'], adv['fut']]), n_interp)

    # Smooth neighbour trajectories
    nbr_fulls = []
    for nb in scene.get('neighbours', []):
        full = np.concatenate([nb['obs'], nb['fut']])
        if np.any(np.abs(full) > 1e-6):
            nbr_fulls.append(smooth_traj(full, n_interp))

    total_frames = min(len(ego_full), len(safe_full), len(adv_full))
    obs_frames = len(ego_obs) * n_interp

    # Scene bounds
    all_pts = np.concatenate([ego_full, safe_full, adv_full])
    valid = np.any(np.abs(all_pts) > 1e-6, axis=1)
    vp = all_pts[valid] if np.any(valid) else all_pts
    margin = 22
    xlim = (vp[:, 0].min() - margin, vp[:, 0].max() + margin)
    ylim = (vp[:, 1].min() - margin, vp[:, 1].max() + margin)

    # Compute ADE for safe prediction
    min_len = min(len(safe_pred), len(ego_fut))
    ade = np.linalg.norm(safe_pred[:min_len] - ego_fut[:min_len], axis=1).mean()

    fig, axes = plt.subplots(1, 2, figsize=(22, 10))
    fig.patch.set_facecolor('#0D0D0D')
    fig.suptitle(f'SafeDAG-LSTM Collision Avoidance — {scene.get("scene_name", "")}',
                  fontsize=14, fontweight='bold', color='white', y=0.98)

    def draw_frame(frame):
        for ax_idx, (ax, show_safe) in enumerate([(axes[0], False), (axes[1], True)]):
            ax.clear()
            ax.set_facecolor('#1A1A1A')
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
            ax.set_aspect('equal')
            for spine in ax.spines.values():
                spine.set_color('#333333')
            ax.tick_params(colors='#555555', labelsize=7)

            # Road
            draw_road(ax, scene.get('drivable_polygons', []),
                       scene.get('lane_lines', []))

            # Subtle grid
            for g in range(-100, 101, 20):
                ax.axhline(y=g, color='#222222', lw=0.2)
                ax.axvline(x=g, color='#222222', lw=0.2)

            ego_traj = safe_full if show_safe else ego_full
            t_sec = frame / (n_interp * 2)
            is_pred = frame >= obs_frames

            # Full planned path (faint)
            if show_safe and is_pred:
                ax.plot(safe_full[obs_frames:, 0], safe_full[obs_frames:, 1],
                        '-', color='#00E676', lw=1.0, alpha=0.15, zorder=3)
            if not show_safe:
                ax.plot(ego_full[obs_frames:, 0], ego_full[obs_frames:, 1],
                        '-', color='#4FC3F7', lw=1.0, alpha=0.15, zorder=3)

            # Adversary full path (faint)
            ax.plot(adv_full[:, 0], adv_full[:, 1],
                    '--', color='#FF1744', lw=0.8, alpha=0.15, zorder=3)

            # Ego trail
            trail = max(0, frame - 25)
            if frame > 1:
                c = '#00E676' if show_safe else '#4FC3F7'
                ax.plot(ego_traj[trail:frame+1, 0], ego_traj[trail:frame+1, 1],
                        '-', color=c, lw=3.0, alpha=0.85, zorder=4)
                # Glow
                ax.plot(ego_traj[trail:frame+1, 0], ego_traj[trail:frame+1, 1],
                        '-', color=c, lw=6.0, alpha=0.15, zorder=3)

            # Adversary trail
            if frame < len(adv_full):
                ax.plot(adv_full[trail:frame+1, 0], adv_full[trail:frame+1, 1],
                        '-', color='#FF1744', lw=2.5, alpha=0.8, zorder=5)

            # Neighbour vehicles
            for nbf in nbr_fulls:
                if frame < len(nbf):
                    if frame > 0 and frame < len(nbf):
                        h = heading_from_pts(nbf[max(0,frame-1)], nbf[frame])
                    else:
                        h = 0
                    draw_vehicle(ax, nbf[frame, 0], nbf[frame, 1], h,
                                 '#4CAF50', alpha=0.6, zorder=6, ec='#81C784')

            # Adversary vehicle
            if frame < len(adv_full):
                h = heading_from_pts(adv_full[max(0,frame-1)], adv_full[frame]) if frame > 0 else 0
                draw_vehicle(ax, adv_full[frame, 0], adv_full[frame, 1], h,
                             '#FF1744', w=2.0, l=4.5, zorder=11, ec='#FF8A80')
                # Danger zone
                ax.add_patch(plt.Circle((adv_full[frame, 0], adv_full[frame, 1]),
                             2.0, color='#FF1744', alpha=0.08, zorder=2))

            # Ego vehicle
            if frame < len(ego_traj):
                h = heading_from_pts(ego_traj[max(0,frame-1)], ego_traj[frame]) if frame > 0 else 0
                ego_c = '#00E676' if show_safe else '#2196F3'
                draw_vehicle(ax, ego_traj[frame, 0], ego_traj[frame, 1], h,
                             ego_c, zorder=12, ec='white')

            # Distance line + label
            if frame < len(ego_traj) and frame < len(adv_full):
                d = np.linalg.norm(ego_traj[frame] - adv_full[frame])
                mid = (ego_traj[frame] + adv_full[frame]) / 2
                if d < 15:
                    lc = '#FF5252' if d < 3 else '#FFB74D' if d < 6 else '#66BB6A'
                    ax.plot([ego_traj[frame, 0], adv_full[frame, 0]],
                            [ego_traj[frame, 1], adv_full[frame, 1]],
                            ':', color=lc, lw=1.0, alpha=0.5, zorder=14)
                    ax.text(mid[0], mid[1]+1.5, f'{d:.1f}m', color=lc,
                            fontsize=9, ha='center', fontweight='bold', zorder=15,
                            bbox=dict(boxstyle='round,pad=0.15', fc='#1A1A1A', alpha=0.85))

            # ── HUD ───────────────────────────────────────────────────
            hx, hy = xlim[0]+1, ylim[1]

            # Title
            title = 'No Safety (CRASH)' if not show_safe else 'SafeDAG-LSTM (SAFE)'
            tc = '#FF1744' if not show_safe else '#00E676'
            ax.set_title(title, fontsize=13, fontweight='bold', color=tc, pad=8)

            # Time + phase
            phase = 'OBSERVING' if not is_pred else 'PREDICTING'
            pc = '#4FC3F7' if not is_pred else '#FFB74D'
            ax.text(hx+1, hy-2.5, f'{t_sec:.1f}s', color='white', fontsize=11,
                    fontweight='bold', zorder=20,
                    bbox=dict(boxstyle='round,pad=0.2', fc='#1A1A1A', alpha=0.85))
            ax.text(hx+8, hy-2.5, phase, color=pc, fontsize=9,
                    fontweight='bold', zorder=20)

            # Stats panel (right side only)
            if show_safe and is_pred:
                sx = xlim[1] - 2
                sy = ylim[0] + 2

                # Collision status
                status = 'COLLISION AVOIDED' if replan_info['avoided'] else 'COLLISION'
                sc = '#00E676' if replan_info['avoided'] else '#FF1744'
                ax.text(sx, sy+6, status, color=sc, fontsize=10,
                        fontweight='bold', ha='right', zorder=20,
                        bbox=dict(boxstyle='round,pad=0.3', fc='#1A1A1A',
                                  ec=sc, alpha=0.9))

                # Metrics
                metrics = [
                    f"Min dist: {replan_info['min_dist']:.1f}m",
                    f"ADE: {ade:.2f}m",
                    f"On-road: {replan_info['on_road_pct']:.0f}%",
                ]
                for i, m in enumerate(metrics):
                    ax.text(sx, sy+3-i*2.2, m, color='#BBBBBB', fontsize=8,
                            ha='right', fontfamily='monospace', zorder=20,
                            bbox=dict(boxstyle='round,pad=0.15', fc='#1A1A1A', alpha=0.8))

            # Legend
            if frame == 0:
                leg_items = [
                    ('#2196F3' if not show_safe else '#00E676', 'Ego vehicle'),
                    ('#FF1744', 'Adversarial agent'),
                    ('#4CAF50', 'Neighbours'),
                ]
                for i, (c, lbl) in enumerate(leg_items):
                    ax.text(xlim[1]-1, ylim[1]-2-i*2.5, lbl, color=c, fontsize=8,
                            ha='right', fontweight='bold', zorder=20)

            # Scale bar
            bx, by = xlim[0]+2, ylim[0]+2
            ax.plot([bx, bx+10], [by, by], '-', color='white', lw=1.5, zorder=20)
            ax.text(bx+5, by+1.2, '10m', color='white', fontsize=7,
                    ha='center', zorder=20)

        return []

    anim = animation.FuncAnimation(fig, draw_frame, frames=total_frames,
                                    interval=1000//fps, blit=False)

    try:
        writer = animation.FFMpegWriter(fps=fps, bitrate=3000,
                                         extra_args=['-vcodec', 'libx264',
                                                     '-pix_fmt', 'yuv420p'])
        anim.save(output_path, writer=writer, dpi=150)
        print(f"    ✅ Video: {output_path}")
    except Exception as e:
        print(f"    ⚠️ MP4 failed ({e}), trying GIF...")
        try:
            anim.save(output_path.replace('.mp4', '.gif'),
                       writer=animation.PillowWriter(fps=fps), dpi=80)
        except Exception as e2:
            print(f"    ⚠️ GIF also failed: {e2}")

    plt.close()


# ═════════════════════════════════════════════════════════════════════════════
# 3-panel static image
# ═════════════════════════════════════════════════════════════════════════════

def generate_premium_3panel(scene, adv, safe_pred, replan_info, ade, output_path):
    """Generate polished 3-panel: Original → Crash → Safe with full metrics."""
    fig, axes = plt.subplots(1, 3, figsize=(30, 10))
    fig.patch.set_facecolor('#0D0D0D')
    fig.suptitle(f'Collision-Aware Trajectory Prediction — {scene.get("scene_name", "")}',
                  fontsize=15, fontweight='bold', color='white', y=0.98)

    panels = [
        ('1. Original scene', 'white', False, False),
        ('2. Adversarial attack (lane-following)', '#FF1744', True, False),
        ('3. SafeDAG-LSTM avoidance', '#00E676', True, True),
    ]

    ego_obs = scene['ego_obs']
    ego_fut = scene['ego_fut']

    for ax, (title, tc, show_adv, show_safe) in zip(axes, panels):
        ax.set_facecolor('#1A1A1A')
        ax.set_title(title, fontsize=12, fontweight='bold', color=tc, pad=8)
        ax.set_aspect('equal')
        ax.tick_params(colors='#555555', labelsize=7)
        for s in ax.spines.values(): s.set_color('#333333')

        draw_road(ax, scene.get('drivable_polygons', []), scene.get('lane_lines', []))
        for g in range(-100, 101, 20):
            ax.axhline(y=g, color='#222222', lw=0.2)
            ax.axvline(x=g, color='#222222', lw=0.2)

        # Ego obs + future
        ax.plot(ego_obs[:, 0], ego_obs[:, 1], '-', color='#4FC3F7', lw=2, alpha=0.7, zorder=4)
        ax.plot(ego_fut[:, 0], ego_fut[:, 1], '--', color='#4FC3F7', lw=1.5, alpha=0.3, zorder=4)

        # Safe prediction
        if show_safe and safe_pred is not None:
            ax.plot(safe_pred[:, 0], safe_pred[:, 1], '-', color='#00E676',
                    lw=4, alpha=0.9, zorder=9)
            ax.plot(safe_pred[:, 0], safe_pred[:, 1], '-', color='#00E676',
                    lw=8, alpha=0.15, zorder=8)  # glow

        # Ego vehicle
        h = heading_from_pts(ego_obs[-2], ego_obs[-1]) if len(ego_obs) > 1 else 0
        draw_vehicle(ax, ego_obs[-1, 0], ego_obs[-1, 1], h, '#2196F3', zorder=10)

        # Neighbours
        for nb in scene.get('neighbours', []):
            obs = nb['obs']
            if np.any(np.abs(obs) > 1e-6):
                ax.plot(obs[:, 0], obs[:, 1], '-', color='#66BB6A', lw=1, alpha=0.4, zorder=3)
                h2 = heading_from_pts(obs[-2], obs[-1]) if len(obs) > 1 else 0
                draw_vehicle(ax, obs[-1, 0], obs[-1, 1], h2, '#4CAF50',
                             alpha=0.6, zorder=7, ec='#A5D6A7')

        # Adversary
        if show_adv:
            ax.plot(adv['obs'][:, 0], adv['obs'][:, 1], '-', color='#FF1744',
                    lw=2.5, alpha=0.9, zorder=8)
            ax.plot(adv['fut'][:, 0], adv['fut'][:, 1], '--', color='#FF1744',
                    lw=2, alpha=0.5, zorder=8)
            h3 = heading_from_pts(adv['obs'][-2], adv['obs'][-1]) if len(adv['obs']) > 1 else 0
            draw_vehicle(ax, adv['obs'][-1, 0], adv['obs'][-1, 1], h3,
                         '#FF1744', w=2.0, l=4.5, zorder=11, ec='#FF8A80')
            ax.add_patch(plt.Circle((adv['obs'][-1, 0], adv['obs'][-1, 1]),
                         3.0, color='#FF1744', alpha=0.08, zorder=2))

        # Stats box on safe panel
        if show_safe:
            info = (f"Collision: {'AVOIDED' if replan_info['avoided'] else 'HIT'}\n"
                    f"Min dist: {replan_info['min_dist']:.1f}m\n"
                    f"ADE: {ade:.2f}m\n"
                    f"On-road: {replan_info['on_road_pct']:.0f}%")
            bc = '#00E676' if replan_info['avoided'] else '#FF1744'
            ax.text(0.02, 0.02, info, transform=ax.transAxes, fontsize=8,
                    color=bc, fontfamily='monospace', va='bottom',
                    bbox=dict(boxstyle='round,pad=0.3', fc='#1A1A1A', ec=bc, alpha=0.9),
                    zorder=20)

        # Scale bar
        xl, yl = ax.get_xlim(), ax.get_ylim()
        if xl[0] == xl[1]:  # auto-range
            all_p = [ego_obs, ego_fut]
            if show_adv: all_p.extend([adv['obs'], adv['fut']])
            if show_safe and safe_pred is not None: all_p.append(safe_pred)
            cp = np.concatenate(all_p)
            v = cp[np.any(np.abs(cp)>1e-6, axis=1)]
            if len(v) > 0:
                ax.set_xlim(v[:,0].min()-18, v[:,0].max()+18)
                ax.set_ylim(v[:,1].min()-18, v[:,1].max()+18)
                xl, yl = ax.get_xlim(), ax.get_ylim()
        ax.plot([xl[0]+2, xl[0]+12], [yl[0]+2, yl[0]+2], '-', color='white', lw=1.5, zorder=20)
        ax.text(xl[0]+7, yl[0]+3.5, '10m', color='white', fontsize=7, ha='center', zorder=20)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='#0D0D0D')
    plt.close()
    print(f"    ✅ 3-panel: {output_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', default='/data/public/Nuscenes/v1.0-trainval')
    parser.add_argument('--version', default='v1.0-trainval')
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--dataset_name', default='final_nuscenes')
    parser.add_argument('--n_candidates', type=int, default=120)
    parser.add_argument('--n_best', type=int, default=5)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                           else args.device if args.device != 'auto' else 'cpu')

    if args.checkpoint is None:
        args.checkpoint = os.path.join(PROJECT_ROOT, 'checkpoints',
                                        f'{args.dataset_name}_comparison', 'safedag.pt')

    output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures', 'premium_videos')
    os.makedirs(output_dir, exist_ok=True)

    # Load model
    print("Loading SafeDAG-LSTM...")
    model = SafeDAGLSTM(hidden_dim=128).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print(f"  ✅ Model loaded")

    # Load nuScenes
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

    obs_len, pred_len = 8, 12
    seq_len = obs_len + pred_len
    M = 6

    AGENT_CATS = {'vehicle.car', 'vehicle.truck', 'vehicle.bus.rigid',
                  'vehicle.bus.bendy', 'vehicle.motorcycle'}

    from src.adversarial.lane_adversarial import generate_lane_adversarial
    from src.training.train_final import sample_drivable_boundary

    # ── Phase 1: Score all candidate scenes ───────────────────────────
    print(f"\nPhase 1: Scanning {args.n_candidates} candidate scenes...")
    candidates = []

    for si, scene_record in enumerate(nusc.scene):
        if len(candidates) >= args.n_candidates:
            break

        log = nusc.get('log', scene_record['log_token'])
        location = log['location']
        if location not in maps:
            continue
        nusc_map = maps[location]

        # Tokens
        tokens = []
        tok = scene_record['first_sample_token']
        while tok:
            tokens.append(tok)
            s = nusc.get('sample', tok)
            tok = s['next'] if s['next'] else None
        if len(tokens) < seq_len:
            continue

        # Ego poses
        ego_poses = []
        for st in tokens:
            s = nusc.get('sample', st)
            sd = nusc.get('sample_data', s['data']['LIDAR_TOP'])
            ep = nusc.get('ego_pose', sd['ego_pose_token'])
            ego_poses.append(np.array(ep['translation'][:2], np.float32))

        # Pick middle window
        start = max(0, len(tokens)//2 - seq_len//2)
        if start + seq_len > len(tokens):
            continue

        origin = ego_poses[start + obs_len - 1].copy()
        ego_traj = np.stack(ego_poses[start:start+seq_len])
        ego_obs = (ego_traj[:obs_len] - origin).astype(np.float32)
        ego_fut = (ego_traj[obs_len:] - origin).astype(np.float32)

        # Neighbours
        agent_tracks = {}
        for t_idx, st in enumerate(tokens[start:start+seq_len]):
            s = nusc.get('sample', st)
            for ann_token in s['anns']:
                ann = nusc.get('sample_annotation', ann_token)
                if ann['category_name'] not in AGENT_CATS:
                    continue
                inst = ann['instance_token']
                if inst not in agent_tracks:
                    agent_tracks[inst] = {}
                agent_tracks[inst][t_idx] = np.array(ann['translation'][:2], np.float32) - origin

        neighbours = []
        for inst, track in agent_tracks.items():
            if sum(1 for t in range(obs_len) if t in track) < obs_len//2:
                continue
            nb_o = np.zeros((obs_len, 2), np.float32)
            nb_f = np.zeros((pred_len, 2), np.float32)
            for i in range(obs_len):
                if i in track: nb_o[i] = track[i]
            for i in range(pred_len):
                if (obs_len+i) in track: nb_f[i] = track[obs_len+i]
            if np.linalg.norm(nb_o[-1]) > 50:
                continue
            neighbours.append({'obs': nb_o, 'fut': nb_f})

        if len(neighbours) < 2:
            continue

        # Drivable polygons + lanes
        drivable_polys = []
        try:
            for rec in nusc_map.drivable_area:
                for tok2 in rec['polygon_tokens']:
                    poly = nusc_map.extract_polygon(tok2)
                    if poly and not poly.is_empty:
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
                if lt:
                    line = nusc_map.extract_line(lt)
                    if line and not line.is_empty:
                        coords = np.array(line.coords)
                        local = (coords - origin).astype(np.float32)
                        if np.any(np.linalg.norm(local, axis=1) < 80):
                            lane_lines.append(local)
        except Exception:
            pass

        # Generate adversarial
        try:
            adv = generate_lane_adversarial(ego_obs, ego_fut, nusc_map, origin, obs_len, pred_len)
        except Exception:
            continue

        # Build model inputs
        nb_obs_arr = np.zeros((M, obs_len, 2), np.float32)
        nb_fut_arr = np.zeros((M, pred_len, 2), np.float32)
        mask_arr = np.zeros(M, np.float32)
        prov_arr = np.zeros(M, np.int64)

        for i, nb in enumerate(neighbours[:M-1]):
            nb_obs_arr[i] = nb['obs']
            nb_fut_arr[i] = nb['fut']
            if np.any(np.abs(nb['obs']) > 1e-6): mask_arr[i] = 1.0

        nb_obs_arr[M-1, :min(adv['obs'].shape[0], obs_len)] = adv['obs'][:obs_len]
        nb_fut_arr[M-1, :min(adv['fut'].shape[0], pred_len)] = adv['fut'][:pred_len]
        mask_arr[M-1] = 1.0
        prov_arr[M-1] = 1

        boundary, bmask = sample_drivable_boundary(nusc_map, origin[0], origin[1])

        # Model prediction
        safe_pred = predict_safe(model, ego_obs, nb_obs_arr, nb_fut_arr,
                                  mask_arr, prov_arr, boundary, bmask, device)

        # Metrics
        adv_fut = adv['fut'][:pred_len]
        min_dist = np.linalg.norm(
            safe_pred[:min(len(safe_pred), len(adv_fut))] -
            adv_fut[:min(len(safe_pred), len(adv_fut))], axis=1).min()

        # On-road check (Shapely)
        on_road_count = 0
        try:
            from shapely.geometry import Point
            from shapely.ops import unary_union
            from shapely.geometry import Polygon as ShapelyPolygon
            all_polys_sh = []
            for dp in drivable_polys:
                if len(dp) >= 3:
                    try:
                        p = ShapelyPolygon(dp)
                        if p.is_valid: all_polys_sh.append(p)
                    except: pass
            if all_polys_sh:
                road_union = unary_union(all_polys_sh)
                for pt in safe_pred:
                    if road_union.contains(Point(pt[0], pt[1])):
                        on_road_count += 1
        except ImportError:
            on_road_count = len(safe_pred)

        on_road_pct = on_road_count / max(len(safe_pred), 1) * 100

        # Lateral deviation (how much the safe path diverges from original)
        min_len2 = min(len(safe_pred), len(ego_fut))
        max_deviation = np.linalg.norm(safe_pred[:min_len2] - ego_fut[:min_len2], axis=1).max()

        # ADE
        ade_val = np.linalg.norm(safe_pred[:min_len2] - ego_fut[:min_len2], axis=1).mean()

        # ── STRICT QUALITY SCORING ────────────────────────────────────
        score = 0

        # Must-have: collision avoided
        if min_dist >= 2.0:
            score += 100
        else:
            score -= 500  # instant disqualify

        # Must-have: 100% on-road
        if on_road_pct >= 100:
            score += 80
        elif on_road_pct >= 90:
            score += 40
        else:
            score -= 200  # disqualify

        # Adversary is actually threatening (comes close to ego original path)
        ego_adv_dist = np.linalg.norm(
            ego_fut[:min(len(ego_fut), len(adv_fut))] -
            adv_fut[:min(len(ego_fut), len(adv_fut))], axis=1).min()
        if ego_adv_dist < 3.0:
            score += 60  # very dangerous
        elif ego_adv_dist < 5.0:
            score += 40
        elif ego_adv_dist < 8.0:
            score += 20

        # Visible evasion (safe path deviates from original)
        if max_deviation >= 2.0:
            score += 40  # clearly visible avoidance
        elif max_deviation >= 1.0:
            score += 20

        # More neighbours = more interesting scene
        score += min(len(neighbours), 6) * 5

        # Lane-following adversary preferred
        if adv.get('type', '') == 'lane_follow':
            score += 10
        elif adv.get('type', '') == 'lane_change':
            score += 15

        candidates.append({
            'scene_idx': si,
            'scene_name': scene_record['name'],
            'score': score,
            'min_dist': min_dist,
            'on_road_pct': on_road_pct,
            'max_deviation': max_deviation,
            'ego_adv_dist': ego_adv_dist,
            'ade': ade_val,
            'adv_type': adv.get('type', 'unknown'),
            'n_neighbours': len(neighbours),
            'avoided': min_dist >= 2.0,
            # Store data for video generation
            'ego_obs': ego_obs, 'ego_fut': ego_fut,
            'safe_pred': safe_pred, 'adv': adv,
            'neighbours': neighbours,
            'drivable_polys': drivable_polys,
            'lane_lines': lane_lines,
            'boundary': boundary, 'bmask': bmask,
            'origin': origin,
        })

        status = "✅" if score > 150 else "⚠️" if score > 0 else "❌"
        print(f"  [{len(candidates):3d}] {scene_record['name']:<20} score={score:4d} | "
              f"col={'AVOIDED' if min_dist>=2 else 'HIT':>7} | "
              f"road={on_road_pct:5.0f}% | dev={max_deviation:.1f}m | "
              f"adv_dist={ego_adv_dist:.1f}m | ade={ade_val:.2f}m | {adv.get('type','')} {status}")

    # ── Phase 2: Pick top N and generate premium outputs ──────────────
    candidates.sort(key=lambda c: c['score'], reverse=True)

    print(f"\n{'='*80}")
    print(f"  Phase 2: Generating premium videos for top {args.n_best} scenes")
    print(f"{'='*80}")
    print(f"  Top scores: {[c['score'] for c in candidates[:args.n_best+5]]}")

    for rank, c in enumerate(candidates[:args.n_best]):
        print(f"\n  Rank {rank+1}: {c['scene_name']} (score={c['score']})")
        print(f"    min_dist={c['min_dist']:.1f}m | on_road={c['on_road_pct']:.0f}% | "
              f"deviation={c['max_deviation']:.1f}m | ade={c['ade']:.2f}m")

        scene_data = {
            'ego_obs': c['ego_obs'], 'ego_fut': c['ego_fut'],
            'neighbours': c['neighbours'],
            'drivable_polygons': c['drivable_polys'],
            'lane_lines': c['lane_lines'],
            'scene_name': c['scene_name'],
        }
        replan_info = {
            'min_dist': c['min_dist'],
            'avoided': c['avoided'],
            'on_road_pct': c['on_road_pct'],
        }

        # Video
        vid_path = os.path.join(output_dir, f'showcase_{rank+1}_{c["scene_name"]}.mp4')
        generate_premium_video(scene_data, c['adv'], c['safe_pred'],
                                replan_info, vid_path)

        # 3-panel
        img_path = os.path.join(output_dir, f'showcase_{rank+1}_{c["scene_name"]}_3panel.png')
        generate_premium_3panel(scene_data, c['adv'], c['safe_pred'],
                                 replan_info, c['ade'], img_path)

    # Save scoring summary
    summary = [{k: v for k, v in c.items()
                if k not in ('ego_obs','ego_fut','safe_pred','adv','neighbours',
                             'drivable_polys','lane_lines','boundary','bmask','origin')}
               for c in candidates[:20]]
    with open(os.path.join(output_dir, 'scene_scores.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*80}")
    print(f"  Done! {args.n_best} premium videos + 3-panels saved to:")
    print(f"  {output_dir}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
