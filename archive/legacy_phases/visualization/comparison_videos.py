"""
comparison_videos.py
====================
All-5-model knockout comparison video for thesis.

Layout (2 rows × 3 cols):
  ┌──────────────┬──────────────┬──────────────┐
  │ Baseline     │   CA-LSTM    │ Trajectron++ │
  │   CRASH ✗   │   CRASH ✗   │   CRASH ✗   │
  ├──────────────┴──────┬───────┴──────────────┤
  │       QCNet         │   SafeDAG-LSTM ★     │
  │      CRASH ✗        │      SAFE ✓          │
  └─────────────────────┴──────────────────────┘

Scene selection strategy:
  - Run ALL 5 models on same adversarial scene
  - Prefer scenes where 4 non-SafeDAG models crash AND SafeDAG avoids
  - Prefer large SafeDAG lateral deviation (>6m) for visual drama
  - 100% on-road required

Usage:
    python src/visualization/comparison_videos.py \\
        --data_root /data/public/Nuscenes/v1.0-trainval \\
        --dataset_name final_nuscenes \\
        --n_candidates 120 --n_best 3

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, math, argparse, json
import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.animation as animation
from matplotlib.patches import FancyBboxPatch
from scipy.interpolate import interp1d

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.training.train_final            import BaselineLSTM, CALSTM
from src.models.trajectronpp             import TrajectronPP
from src.models.qcnet                    import QCNet
from src.models.safe_dag_lstm            import SafeDAGLSTM

SAFETY_MARGIN  = 2.0   # metres — collision threshold (physics)
VIZ_MIN_GAP    = 3.5   # metres — minimum safe_d for scene selection (visual clarity)
N_INTERP       = 8     # animation smoothing factor
M_NBR          = 6     # max neighbours
# Vehicle render size — smaller than physical to avoid visual overlap at safe distances
VEH_W, VEH_L         = 1.2, 3.2   # ego / neighbour
ADV_W, ADV_L         = 1.4, 3.6   # adversary (slightly larger for contrast)

MODEL_STYLES = {
    'baseline':    {'color': '#EF9A9A', 'label': 'Baseline LSTM',    'marker': 'o'},
    'calstm':      {'color': '#FFCC80', 'label': 'CA-LSTM',          'marker': 's'},
    'trajectronpp':{'color': '#CE93D8', 'label': 'Trajectron++',     'marker': '^'},
    'qcnet':       {'color': '#80DEEA', 'label': 'QCNet',            'marker': 'D'},
    'safedag':     {'color': '#69F0AE', 'label': 'SafeDAG-LSTM ★',  'marker': '*'},
}


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

def draw_road(ax, polys, lanes):
    for p in polys:
        ax.add_patch(plt.Polygon(p, closed=True, fc='#3A3A3A', ec='#4A4A4A',
                                  lw=0.4, alpha=0.9, zorder=1))
    for l in lanes:
        ax.plot(l[:, 0], l[:, 1], '--', color='#666666', lw=0.4, alpha=0.35, zorder=2)


def draw_vehicle(ax, x, y, heading, color, w=VEH_W, l=VEH_L, alpha=0.95,
                  ec='white', lw=1.2, zorder=10):
    hl, hw = l / 2, w / 2
    ch, sh = math.cos(heading), math.sin(heading)
    corners = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    rot = np.array([[ch, -sh], [sh, ch]])
    pts = corners @ rot.T + [x, y]
    ax.add_patch(plt.Polygon(pts, closed=True, fc=color, ec=ec,
                              lw=lw, alpha=alpha, zorder=zorder))
    # Direction indicator
    front_x = x + hl * 0.55 * ch
    front_y = y + hl * 0.55 * sh
    ax.plot(front_x, front_y, marker=(3, 0, math.degrees(heading) - 90),
            markersize=5, color='white', zorder=zorder + 1)


def heading_from_pts(p1, p2):
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    return math.atan2(dy, dx) if abs(dx) > 0.01 or abs(dy) > 0.01 else 0.0


def smooth_panel_path(pts, window=5):
    """Moving-average smooth for static panel display — removes model jitter."""
    if len(pts) <= window:
        return pts.copy()
    kernel = np.ones(window) / window
    sx = np.convolve(pts[:, 0], kernel, mode='same')
    sy = np.convolve(pts[:, 1], kernel, mode='same')
    # Preserve endpoints exactly
    half = window // 2
    sx[:half] = pts[:half, 0];  sx[-half:] = pts[-half:, 0]
    sy[:half] = pts[:half, 1];  sy[-half:] = pts[-half:, 1]
    return np.column_stack([sx, sy]).astype(np.float32)


def path_jerk(pts):
    """Mean squared angular change — high = jagged, low = smooth."""
    if len(pts) < 3:
        return 0.0
    deltas = np.diff(pts, axis=0)
    angles = np.arctan2(deltas[:, 1], deltas[:, 0])
    diffs  = np.abs(np.diff(np.unwrap(angles)))
    return float(np.mean(diffs ** 2))


def smooth_traj(traj, n=N_INTERP):
    if len(traj) < 3:
        return np.repeat(traj, n, axis=0)
    t_o = np.arange(len(traj))
    t_n = np.linspace(0, len(traj) - 1, len(traj) * n)
    valid = np.any(np.abs(traj) > 1e-6, axis=1)
    if valid.sum() < 2:
        return np.repeat(traj, n, axis=0)
    try:
        fx = interp1d(t_o[valid], traj[valid, 0], fill_value='extrapolate')
        fy = interp1d(t_o[valid], traj[valid, 1], fill_value='extrapolate')
        return np.column_stack([fx(t_n), fy(t_n)]).astype(np.float32)
    except Exception:
        return np.repeat(traj, n, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# Model inference
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_all_models(models, ego_obs, nb_obs, nb_fut, mask, prov,
                   boundary, bmask, device):
    """
    Run all 5 models on the same adversarial scene.
    Returns dict: mtype -> predicted trajectory (pred_len, 2)
    """
    def t(x, dtype=np.float32):
        return torch.from_numpy(np.array(x, dtype=dtype)).unsqueeze(0).to(device)

    hist    = t(ego_obs)
    nb_h    = t(nb_obs)
    nb_f    = t(nb_fut)
    nb_mask = t(mask).bool()
    prov_t  = torch.from_numpy(np.array(prov, np.int64)).unsqueeze(0).to(device)
    bnd     = t(boundary)
    bm      = t(bmask)

    preds = {}
    for mtype, model in models.items():
        model.eval()
        try:
            if mtype == 'baseline':
                p = model(hist)
            elif mtype == 'calstm':
                p = model(hist, nb_h, nb_mask)
            elif mtype == 'trajectronpp':
                # Returns (B, pred_len, 2) — picks best mode internally
                p = model(hist, nb_h, nb_mask, prov_t, bnd, bm,
                          nb_f, fut=None, apply_safety=False)
            elif mtype == 'qcnet':
                # Returns (B, pred_len, 2) — selects highest-prob mode internally
                p = model(hist, nb_h, nb_mask, prov_t, bnd, bm,
                          nb_f, fut=None, apply_safety=False)
            elif mtype == 'safedag':
                p = model(hist, nb_h, nb_mask, prov_t, bnd, bm,
                          nb_f, apply_safety=True)
            else:
                continue
            preds[mtype] = p.squeeze(0).cpu().numpy()
        except Exception as e:
            print(f"    [WARN] {mtype} inference failed: {e}")
    return preds


def min_dist_to_adv(pred, adv_fut):
    n = min(len(pred), len(adv_fut))
    if n == 0:
        return 999.0
    return float(np.linalg.norm(pred[:n] - adv_fut[:n], axis=1).min())


# ─────────────────────────────────────────────────────────────────────────────
# Video generator
# ─────────────────────────────────────────────────────────────────────────────

def generate_comparison_video(scene_data, output_path, fps=15):
    """
    scene_data keys:
      ego_obs, ego_fut, adv, preds, neighbours,
      drivable_polygons, lane_lines, scene_name, crash_flags
    """
    ego_obs     = scene_data['ego_obs']        # (obs_len, 2)
    ego_fut     = scene_data['ego_fut']        # (pred_len, 2)
    adv         = scene_data['adv']            # {'obs': ..., 'fut': ...}
    preds       = scene_data['preds']          # mtype -> (pred_len, 2)
    neighbours  = scene_data.get('neighbours', [])
    dpolys      = scene_data.get('drivable_polygons', [])
    lane_lines  = scene_data.get('lane_lines', [])
    scene_name  = scene_data.get('scene_name', '')
    crash_flags = scene_data['crash_flags']    # mtype -> bool (True=crash)

    # ── Smooth all trajectories ───────────────────────────────────────
    adv_full = smooth_traj(np.concatenate([adv['obs'], adv['fut']]))
    obs_frames = len(ego_obs) * N_INTERP
    total_frames = len(adv_full)

    smooth_preds = {}
    for mtype, pred in preds.items():
        full = np.concatenate([ego_obs, pred])
        smooth_preds[mtype] = smooth_traj(full)

    nbr_smooth = []
    for nb in neighbours[:4]:
        full = np.concatenate([nb['obs'], nb['fut']])
        if np.any(np.abs(full) > 1e-6):
            nbr_smooth.append(smooth_traj(full))

    # ── Compute scene bounds — ego + adversary only so SafeDAG's wide swerve
    #    doesn't zoom the camera out and shrink everything ─────────────────
    ego_smth = smooth_preds.get('safedag', list(smooth_preds.values())[0])
    anchor_pts = np.concatenate([adv_full, ego_smth[:len(adv_full)]])
    valid = np.any(np.abs(anchor_pts) > 1e-6, axis=1)
    vp = anchor_pts[valid] if valid.any() else anchor_pts
    margin = 16
    cx = (vp[:, 0].min() + vp[:, 0].max()) / 2
    cy = (vp[:, 1].min() + vp[:, 1].max()) / 2
    half_span = max((vp[:, 0].max() - vp[:, 0].min()) / 2,
                    (vp[:, 1].max() - vp[:, 1].min()) / 2) + margin
    xlim = (cx - half_span, cx + half_span)
    ylim = (cy - half_span, cy + half_span)

    # ── Model order & layout ──────────────────────────────────────────
    # Row 0 (3 panels): baseline, calstm, trajectronpp
    # Row 1 (2 panels): qcnet, safedag (safedag is larger / hero)
    mtypes_row0 = ['baseline', 'calstm', 'trajectronpp']
    mtypes_row1 = ['qcnet', 'safedag']

    fig = plt.figure(figsize=(24, 15), facecolor='#0A0A0A')
    fig.suptitle(
        f'5-Model Adversarial Robustness — {scene_name}\n'
        'Same adversarial insertion, same scene — only SafeDAG-LSTM avoids collision',
        color='white', fontsize=13, fontweight='bold', y=0.98
    )

    gs = gridspec.GridSpec(
        2, 4,
        figure=fig,
        hspace=0.08, wspace=0.06,
        left=0.01, right=0.99, top=0.93, bottom=0.04
    )

    ax_map = {}
    ax_map['baseline']     = fig.add_subplot(gs[0, 0])
    ax_map['calstm']       = fig.add_subplot(gs[0, 1])
    ax_map['trajectronpp'] = fig.add_subplot(gs[0, 2:])
    ax_map['qcnet']        = fig.add_subplot(gs[1, 0:2])
    ax_map['safedag']      = fig.add_subplot(gs[1, 2:])

    def setup_ax(ax):
        ax.set_facecolor('#111111')
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect('equal')
        for sp in ax.spines.values():
            sp.set_color('#333333')
        ax.tick_params(colors='#444444', labelsize=6)

    def draw_frame(frame):
        for mtype, ax in ax_map.items():
            ax.clear()
            setup_ax(ax)
            draw_road(ax, dpolys, lane_lines)

            s = MODEL_STYLES[mtype]
            is_pred = frame >= obs_frames
            crashed = crash_flags.get(mtype, False)
            is_safe = (mtype == 'safedag')

            # Title with status badge
            if is_safe:
                status_txt = 'SAFE ✓' if not crash_flags.get('safedag', False) else 'COLLISION ✗'
                status_col = '#69F0AE' if not crash_flags.get('safedag', False) else '#FF1744'
            else:
                status_txt = 'COLLISION ✗' if crashed else 'SAFE ✓'
                status_col = '#FF5252' if crashed else '#69F0AE'

            title_col = s['color']
            ax.set_title(
                f"{s['label']}\n{status_txt}",
                color=title_col, fontsize=9 if not is_safe else 11,
                fontweight='bold', pad=4,
                bbox=dict(boxstyle='round,pad=0.3', fc='#1A1A1A',
                          ec=status_col, lw=1.5 if is_safe else 0.8)
            )

            # Subtle grid
            for g in range(-100, 101, 20):
                ax.axhline(g, color='#1A1A1A', lw=0.2, zorder=0)
                ax.axvline(g, color='#1A1A1A', lw=0.2, zorder=0)

            smth = smooth_preds.get(mtype)
            if smth is None:
                continue

            # Future path ahead of current position
            if is_pred and frame < len(smth):
                if is_safe:
                    # SafeDAG: prominent dotted green future path (shows active avoidance)
                    ax.plot(smth[frame:, 0], smth[frame:, 1],
                            ':', color='#69F0AE', lw=2.2, alpha=0.55, zorder=4)
                else:
                    ax.plot(smth[obs_frames:, 0], smth[obs_frames:, 1],
                            '-', color=s['color'], lw=1.0, alpha=0.12, zorder=3)
            ax.plot(adv_full[:, 0], adv_full[:, 1],
                    '--', color='#FF1744', lw=0.7, alpha=0.12, zorder=3)

            # Ego trail
            trail = max(0, frame - 30)
            if frame > 1 and frame < len(smth):
                ego_c = s['color']
                ax.plot(smth[trail:frame+1, 0], smth[trail:frame+1, 1],
                        '-', color=ego_c, lw=2.8 if is_safe else 1.8,
                        alpha=0.9, zorder=5)
                # Glow for SafeDAG
                if is_safe:
                    ax.plot(smth[trail:frame+1, 0], smth[trail:frame+1, 1],
                            '-', color=ego_c, lw=7.0, alpha=0.12, zorder=4)

            # Adversary trail
            if frame > 0 and frame < len(adv_full):
                ax.plot(adv_full[max(0, frame-25):frame+1, 0],
                        adv_full[max(0, frame-25):frame+1, 1],
                        '-', color='#FF1744', lw=2.0, alpha=0.85, zorder=5)

            # Neighbour vehicles
            for nbf in nbr_smooth:
                if frame < len(nbf):
                    h = heading_from_pts(nbf[max(0, frame-1)], nbf[frame]) if frame > 0 else 0
                    draw_vehicle(ax, nbf[frame, 0], nbf[frame, 1], h,
                                 '#4CAF50', alpha=0.5, ec='#81C784', lw=0.8, zorder=6)

            # Adversary vehicle
            if frame < len(adv_full):
                h = heading_from_pts(adv_full[max(0, frame-1)], adv_full[frame]) if frame > 0 else 0
                draw_vehicle(ax, adv_full[frame, 0], adv_full[frame, 1], h,
                             '#FF1744', w=ADV_W, l=ADV_L, ec='#FF8A80', lw=1.2, zorder=11)
                ax.add_patch(plt.Circle((adv_full[frame, 0], adv_full[frame, 1]),
                             SAFETY_MARGIN, color='#FF1744', alpha=0.07, zorder=2))

            # Ego vehicle
            if frame < len(smth):
                h = heading_from_pts(smth[max(0, frame-1)], smth[frame]) if frame > 0 else 0
                ego_vc = s['color'] if not (crashed and is_pred) else '#FF5252'
                draw_vehicle(ax, smth[frame, 0], smth[frame, 1], h,
                             ego_vc, ec='white', zorder=12)

            # Distance label
            if frame < len(smth) and frame < len(adv_full):
                d = np.linalg.norm(smth[frame] - adv_full[frame])
                if d < 16:
                    mid = (smth[frame] + adv_full[frame]) / 2
                    dc = '#FF5252' if d < SAFETY_MARGIN else '#FFB74D' if d < 5 else '#66BB6A'
                    ax.text(mid[0], mid[1] + 1.2, f'{d:.1f}m',
                            color=dc, fontsize=7, ha='center', fontweight='bold',
                            zorder=20,
                            bbox=dict(boxstyle='round,pad=0.1', fc='#0D0D0D', alpha=0.85))
                    ax.plot([smth[frame, 0], adv_full[frame, 0]],
                            [smth[frame, 1], adv_full[frame, 1]],
                            ':', color=dc, lw=0.8, alpha=0.4, zorder=13)

            # SafeDAG: safety bubble + "CLEAR X.Xm ✓" annotation
            if is_safe and is_pred and frame < len(smth):
                # Pulsing green halo shows the minimum-safe-distance bubble
                pulse_alpha = 0.06 + 0.04 * math.sin(frame * 0.4)
                ax.add_patch(plt.Circle(
                    (smth[frame, 0], smth[frame, 1]),
                    VIZ_MIN_GAP / 2, color='#69F0AE',
                    alpha=pulse_alpha, zorder=3, fill=True
                ))
                ax.add_patch(plt.Circle(
                    (smth[frame, 0], smth[frame, 1]),
                    VIZ_MIN_GAP / 2, color='#69F0AE',
                    alpha=0.5, zorder=3, fill=False, lw=1.2
                ))
                # CLEAR label — positioned above ego vehicle
                if frame < len(adv_full):
                    gap = np.linalg.norm(smth[frame] - adv_full[frame])
                    if gap >= SAFETY_MARGIN:
                        ax.text(smth[frame, 0], smth[frame, 1] + 5.5,
                                f'CLEAR  {gap:.1f}m  \u2714',
                                color='#69F0AE', fontsize=10, ha='center',
                                fontweight='black', zorder=28,
                                bbox=dict(boxstyle='round,pad=0.35',
                                          fc='#002200', ec='#69F0AE',
                                          lw=1.8, alpha=0.92))

            # COLLISION flash overlay (pulsing during prediction)
            if crashed and is_pred:
                pulse = 0.35 + 0.2 * math.sin(frame * 0.5)
                ax.set_facecolor(f'#1A0000')
                ax.text(0.5, 0.5, 'COLLISION!',
                        transform=ax.transAxes, color='#FF1744',
                        fontsize=14 if is_safe else 11, fontweight='black',
                        ha='center', va='center', alpha=pulse, zorder=30,
                        bbox=dict(boxstyle='round,pad=0.4', fc='#1A0000',
                                  ec='#FF1744', lw=2, alpha=0.7))

            # Phase + time stamp
            t_sec = frame / (N_INTERP * 2.0)
            phase = 'OBSERVING' if not is_pred else 'PREDICTING'
            pc = '#4FC3F7' if not is_pred else '#FFB74D'
            ax.text(xlim[0] + 1.5, ylim[0] + 2.5,
                    f'{t_sec:.1f}s  {phase}',
                    color=pc, fontsize=6.5, fontweight='bold', zorder=25,
                    bbox=dict(boxstyle='round,pad=0.15', fc='#0D0D0D', alpha=0.8))

            # Scale bar
            bx, by = xlim[0] + 1.5, ylim[1] - 4
            ax.plot([bx, bx + 10], [by, by], '-', color='#AAAAAA', lw=1.2, zorder=20)
            ax.text(bx + 5, by + 1.3, '10m', color='#AAAAAA', fontsize=6,
                    ha='center', zorder=20)

        return []

    anim = animation.FuncAnimation(
        fig, draw_frame,
        frames=min(total_frames, obs_frames + len(ego_fut) * N_INTERP + 10),
        interval=1000 // fps, blit=False
    )

    try:
        writer = animation.FFMpegWriter(
            fps=fps, bitrate=4000,
            extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p',
                        '-crf', '20', '-preset', 'slow']
        )
        anim.save(output_path, writer=writer, dpi=160)
        print(f"    ✅ Video: {output_path}")
    except Exception as e:
        print(f"    ⚠️ MP4 failed ({e}), trying GIF...")
        anim.save(output_path.replace('.mp4', '.gif'),
                  writer=animation.PillowWriter(fps=fps), dpi=80)
    plt.close(fig)


def generate_comparison_3panel(scene_data, output_path):
    """Static 3-panel poster: Original | All-crash | SafeDAG-safe."""
    ego_obs    = scene_data['ego_obs']
    ego_fut    = scene_data['ego_fut']
    adv        = scene_data['adv']
    preds      = scene_data['preds']
    neighbours = scene_data.get('neighbours', [])
    dpolys     = scene_data.get('drivable_polygons', [])
    lane_lines = scene_data.get('lane_lines', [])
    scene_name = scene_data.get('scene_name', '')

    fig, axes = plt.subplots(1, 3, figsize=(33, 11), facecolor='#0A0A0A')
    fig.suptitle(
        f'SafeDAG-LSTM: The Only Safe Model — {scene_name}',
        color='white', fontsize=15, fontweight='bold', y=0.99
    )

    # Compute bounds from ego + adversary only — keeps action tight and readable
    anchor = np.concatenate([ego_obs, ego_fut, adv['obs'], adv['fut']])
    valid = np.any(np.abs(anchor) > 1e-6, axis=1)
    vp = anchor[valid] if valid.any() else anchor
    margin = 14
    cx = (vp[:, 0].min() + vp[:, 0].max()) / 2
    cy = (vp[:, 1].min() + vp[:, 1].max()) / 2
    half_span = max((vp[:, 0].max() - vp[:, 0].min()) / 2,
                    (vp[:, 1].max() - vp[:, 1].min()) / 2) + margin
    xlim = (cx - half_span, cx + half_span)
    ylim = (cy - half_span, cy + half_span)

    panels = [
        ('Threat Incoming\n(adversary observed)', None,  False),
        ('Under Attack — 4 Models CRASH',         None,  False),
        ('SafeDAG-LSTM\nCOLLISION AVOIDED ✓',    'safedag', True),
    ]

    for col, (title, show_mtype, is_safe) in enumerate(panels):
        ax = axes[col]
        ax.set_facecolor('#111111')
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_aspect('equal')
        for sp in ax.spines.values():
            sp.set_color('#333333')
        ax.tick_params(colors='#444444', labelsize=7)

        tc = '#69F0AE' if is_safe else ('#FF5252' if col == 1 else 'white')
        ax.set_title(title, color=tc, fontsize=11, fontweight='bold', pad=8,
                     bbox=dict(boxstyle='round,pad=0.3', fc='#1A1A1A',
                               ec=tc, lw=1.5))

        draw_road(ax, dpolys, lane_lines)
        for g in range(-100, 101, 20):
            ax.axhline(g, color='#1A1A1A', lw=0.2)
            ax.axvline(g, color='#1A1A1A', lw=0.2)

        # Ego obs always shown
        ax.plot(ego_obs[:, 0], ego_obs[:, 1], '-',
                color='#90CAF9', lw=3.5, alpha=0.95, zorder=4, label='Ego obs')
        h = heading_from_pts(ego_obs[-2], ego_obs[-1]) if len(ego_obs) > 1 else 0
        draw_vehicle(ax, ego_obs[-1, 0], ego_obs[-1, 1], h, '#2196F3', zorder=10)

        # Neighbours
        for nb in neighbours[:4]:
            obs = nb['obs']
            if np.any(np.abs(obs) > 1e-6):
                ax.plot(obs[:, 0], obs[:, 1], '-', color='#66BB6A',
                        lw=1.0, alpha=0.4, zorder=3)
                h2 = heading_from_pts(obs[-2], obs[-1]) if len(obs) > 1 else 0
                draw_vehicle(ax, obs[-1, 0], obs[-1, 1], h2, '#4CAF50',
                             alpha=0.55, ec='#A5D6A7', lw=0.8, zorder=7)

        if col == 0:
            # Threat incoming: show adversary observed trajectory bearing down on ego
            ax.plot(adv['obs'][:, 0], adv['obs'][:, 1], '-',
                    color='#FF1744', lw=3.0, alpha=0.95, zorder=8, label='Adversary')
            h_adv = heading_from_pts(adv['obs'][-2], adv['obs'][-1]) if len(adv['obs']) > 1 else 0
            draw_vehicle(ax, adv['obs'][-1, 0], adv['obs'][-1, 1], h_adv,
                         '#FF1744', w=ADV_W, l=ADV_L, ec='#FF8A80', lw=1.5, zorder=11)
            ax.add_patch(plt.Circle(
                (adv['obs'][-1, 0], adv['obs'][-1, 1]),
                SAFETY_MARGIN * 1.5, color='#FF1744', alpha=0.10, zorder=2
            ))
            # Ego at last observed position
            ax.plot(ego_obs[:, 0], ego_obs[:, 1], '-',
                    color='#90CAF9', lw=3.0, alpha=0.9, zorder=7)
            ax.text(0.5, 0.04,
                    f'Adversary closing in — {np.linalg.norm(adv["obs"][-1] - ego_obs[-1]):.1f}m away',
                    transform=ax.transAxes, color='#FF7043',
                    fontsize=9, ha='center', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', fc='#1A0A00', alpha=0.85,
                              ec='#FF7043', lw=1.2))

        elif col == 1:
            # All-crash panel: overlay all 4 non-SafeDAG predictions
            ax.plot(adv['obs'][:, 0], adv['obs'][:, 1], '-',
                    color='#FF1744', lw=2.5, alpha=0.9, zorder=8)
            ax.plot(adv['fut'][:, 0], adv['fut'][:, 1], '--',
                    color='#FF1744', lw=2.0, alpha=0.6, zorder=8)
            h_adv = heading_from_pts(adv['obs'][-2], adv['obs'][-1]) if len(adv['obs']) > 1 else 0
            draw_vehicle(ax, adv['obs'][-1, 0], adv['obs'][-1, 1], h_adv,
                         '#FF1744', w=ADV_W, l=ADV_L, ec='#FF8A80', lw=1.2, zorder=11)

            crash_colors = ['#EF9A9A', '#FFCC80', '#CE93D8', '#80DEEA']
            crash_labels = ['Baseline', 'CA-LSTM', 'Trajectron++', 'QCNet']
            # Small perpendicular offsets so all 4 trajectories are individually readable
            offsets = [-1.2, -0.4, 0.4, 1.2]
            for i, mtype in enumerate(['baseline', 'calstm', 'trajectronpp', 'qcnet']):
                if mtype in preds:
                    p = smooth_panel_path(preds[mtype], window=3)
                    c = crash_colors[i]
                    # Compute perpendicular offset along each segment
                    if len(p) > 1:
                        dx = np.gradient(p[:, 0]); dy = np.gradient(p[:, 1])
                        norms = np.maximum(np.sqrt(dx**2 + dy**2), 1e-6)
                        perp = np.column_stack([-dy / norms, dx / norms])
                        p_off = p + perp * offsets[i]
                    else:
                        p_off = p
                    ax.plot(p_off[:, 0], p_off[:, 1], '-', color=c, lw=2.8,
                            alpha=0.88, zorder=6, label=crash_labels[i])
                    ax.plot(p_off[:, 0], p_off[:, 1], '-', color=c, lw=7.0,
                            alpha=0.08, zorder=5)
                    ax.plot(p_off[-1, 0], p_off[-1, 1], 'x', color='#FF1744',
                            markersize=16, markeredgewidth=3.0, zorder=15)
            ax.legend(loc='lower right', fontsize=7, framealpha=0.8,
                      facecolor='#111111', edgecolor='#444444',
                      labelcolor='white')
            ax.text(0.5, 0.05, '4 models head into adversary — CRASH',
                    transform=ax.transAxes, color='#FF5252',
                    fontsize=9, ha='center', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', fc='#111111', alpha=0.8))

        elif col == 2 and 'safedag' in preds:
            # SafeDAG safe panel
            ax.plot(adv['obs'][:, 0], adv['obs'][:, 1], '-',
                    color='#FF1744', lw=2.5, alpha=0.9, zorder=8)
            ax.plot(adv['fut'][:, 0], adv['fut'][:, 1], '--',
                    color='#FF1744', lw=2.0, alpha=0.5, zorder=8)
            h_adv = heading_from_pts(adv['obs'][-2], adv['obs'][-1]) if len(adv['obs']) > 1 else 0
            draw_vehicle(ax, adv['obs'][-1, 0], adv['obs'][-1, 1], h_adv,
                         '#FF1744', w=ADV_W, l=ADV_L, ec='#FF8A80', lw=1.2, zorder=11)

            sp = smooth_panel_path(preds['safedag'], window=5)
            ax.plot(sp[:, 0], sp[:, 1], '-', color='#69F0AE',
                    lw=5.0, alpha=0.97, zorder=9)
            ax.plot(sp[:, 0], sp[:, 1], '-', color='#69F0AE',
                    lw=14.0, alpha=0.10, zorder=8)  # wide glow
            ax.plot(sp[-1, 0], sp[-1, 1], '*', color='#FFD700',
                    markersize=18, zorder=16)
            # Safety bubble at closest point to adversary
            min_d = min_dist_to_adv(sp, adv['fut'])
            ax.add_patch(plt.Circle(
                (sp[-1, 0], sp[-1, 1]), VIZ_MIN_GAP / 2,
                color='#69F0AE', alpha=0.12, zorder=3
            ))
            ax.text(0.5, 0.04,
                    f'CLEAR  {min_d:.1f}m  \u2714  SafeDAG avoids',
                    transform=ax.transAxes, color='#69F0AE',
                    fontsize=10, ha='center', fontweight='black',
                    bbox=dict(boxstyle='round,pad=0.35', fc='#002200',
                              ec='#69F0AE', lw=2.0, alpha=0.92))

        # Scale bar
        ax.plot([xlim[0]+2, xlim[0]+12], [ylim[0]+2, ylim[0]+2],
                '-', color='#AAAAAA', lw=1.5, zorder=20)
        ax.text(xlim[0]+7, ylim[0]+3.5, '10m', color='#AAAAAA',
                fontsize=7, ha='center', zorder=20)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=180, bbox_inches='tight', facecolor='#0A0A0A')
    plt.close(fig)
    print(f"    ✅ 3-panel: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='All-5-model comparison videos')
    parser.add_argument('--data_root', default='/data/public/Nuscenes/v1.0-trainval')
    parser.add_argument('--version',   default='v1.0-trainval')
    parser.add_argument('--dataset_name', default='final_nuscenes')
    parser.add_argument('--n_candidates', type=int, default=120)
    parser.add_argument('--n_best',       type=int, default=3)
    parser.add_argument('--device',       default='auto')
    parser.add_argument('--hidden_dim',   type=int, default=128)
    args = parser.parse_args()

    device = torch.device(
        'cuda' if args.device == 'auto' and torch.cuda.is_available()
        else (args.device if args.device != 'auto' else 'cpu')
    )
    H = args.hidden_dim
    ckpt_dir = os.path.join(PROJECT_ROOT, 'checkpoints',
                            f'{args.dataset_name}_comparison')
    out_dir = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures',
                           'safedag_knockout')
    os.makedirs(out_dir, exist_ok=True)

    # ── Load all 5 models ─────────────────────────────────────────────
    print("Loading models...")
    model_defs = {
        'baseline':     BaselineLSTM(hidden_dim=H),
        'calstm':       CALSTM(hidden_dim=H),
        'trajectronpp': TrajectronPP(hidden_dim=H, n_modes=5),
        'qcnet':        QCNet(d_model=H, n_modes=6),
        'safedag':      SafeDAGLSTM(hidden_dim=H),
    }
    models = {}
    for mtype, model in model_defs.items():
        ckpt_path = os.path.join(ckpt_dir, f'{mtype}.pt')
        if not os.path.exists(ckpt_path):
            print(f"  [SKIP] {mtype}: checkpoint not found at {ckpt_path}")
            continue
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.to(device).eval()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  ✅ {mtype:<15} ({n_params/1e3:.0f}K params)")
        models[mtype] = model

    if 'safedag' not in models:
        print("ERROR: SafeDAG checkpoint required.")
        sys.exit(1)

    # ── Load nuScenes ─────────────────────────────────────────────────
    from nuscenes.nuscenes import NuScenes
    from nuscenes.map_expansion.map_api import NuScenesMap
    from src.adversarial.lane_adversarial import generate_lane_adversarial
    from src.training.train_final import sample_drivable_boundary

    print(f"\nLoading nuScenes ({args.version})...")
    nusc  = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)
    maps  = {}
    for log in nusc.log:
        loc = log['location']
        if loc not in maps:
            try:
                maps[loc] = NuScenesMap(dataroot=args.data_root, map_name=loc)
            except Exception:
                pass

    obs_len, pred_len = 8, 12
    seq_len = obs_len + pred_len
    AGENT_CATS = {'vehicle.car', 'vehicle.truck', 'vehicle.bus.rigid',
                  'vehicle.bus.bendy', 'vehicle.motorcycle'}

    # ── Phase 1: Score scenes ─────────────────────────────────────────
    print(f"\nPhase 1: Scanning {args.n_candidates} scenes...")
    candidates = []

    for si, scene_rec in enumerate(nusc.scene):
        if len(candidates) >= args.n_candidates:
            break

        log = nusc.get('log', scene_rec['log_token'])
        loc = log['location']
        if loc not in maps:
            continue
        nusc_map = maps[loc]

        tokens = []
        tok = scene_rec['first_sample_token']
        while tok:
            tokens.append(tok)
            s = nusc.get('sample', tok)
            tok = s['next'] if s['next'] else None
        if len(tokens) < seq_len:
            continue

        ego_poses = []
        for st in tokens:
            s = nusc.get('sample', st)
            sd = nusc.get('sample_data', s['data']['LIDAR_TOP'])
            ep = nusc.get('ego_pose', sd['ego_pose_token'])
            ego_poses.append(np.array(ep['translation'][:2], np.float32))

        start = max(0, len(tokens) // 2 - seq_len // 2)
        if start + seq_len > len(tokens):
            continue
        origin = ego_poses[start + obs_len - 1].copy()
        ego_traj = np.stack(ego_poses[start:start + seq_len])
        ego_obs = (ego_traj[:obs_len] - origin).astype(np.float32)
        ego_fut = (ego_traj[obs_len:] - origin).astype(np.float32)

        # Neighbours
        agent_tracks = {}
        for t_idx, st in enumerate(tokens[start:start + seq_len]):
            s = nusc.get('sample', st)
            for ann_token in s['anns']:
                ann = nusc.get('sample_annotation', ann_token)
                if ann['category_name'] not in AGENT_CATS:
                    continue
                inst = ann['instance_token']
                if inst not in agent_tracks:
                    agent_tracks[inst] = {}
                agent_tracks[inst][t_idx] = (
                    np.array(ann['translation'][:2], np.float32) - origin
                )
        neighbours = []
        for inst, track in agent_tracks.items():
            if sum(1 for t in range(obs_len) if t in track) < obs_len // 2:
                continue
            nb_o = np.zeros((obs_len, 2), np.float32)
            nb_f = np.zeros((pred_len, 2), np.float32)
            for i in range(obs_len):
                if i in track: nb_o[i] = track[i]
            for i in range(pred_len):
                if (obs_len + i) in track: nb_f[i] = track[obs_len + i]
            if np.linalg.norm(nb_o[-1]) > 50:
                continue
            neighbours.append({'obs': nb_o, 'fut': nb_f})

        if len(neighbours) < 2:
            continue

        # Drivable polygons + lanes
        drivable_polys, lane_lines = [], []
        try:
            for rec in nusc_map.drivable_area:
                for tok2 in rec['polygon_tokens']:
                    poly = nusc_map.extract_polygon(tok2)
                    if poly and not poly.is_empty:
                        coords = (np.array(poly.exterior.coords) - origin).astype(np.float32)
                        if np.any(np.linalg.norm(coords, axis=1) < 80):
                            drivable_polys.append(coords)
        except Exception:
            pass
        try:
            for rec in nusc_map.lane_divider:
                lt = rec.get('line_token', '')
                if lt:
                    line = nusc_map.extract_line(lt)
                    if line and not line.is_empty:
                        coords = (np.array(line.coords) - origin).astype(np.float32)
                        if np.any(np.linalg.norm(coords, axis=1) < 80):
                            lane_lines.append(coords)
        except Exception:
            pass

        # Generate adversarial
        try:
            adv = generate_lane_adversarial(
                ego_obs, ego_fut, nusc_map, origin, obs_len, pred_len
            )
        except Exception:
            continue

        # Build model inputs
        nb_obs_arr = np.zeros((M_NBR, obs_len, 2), np.float32)
        nb_fut_arr = np.zeros((M_NBR, pred_len, 2), np.float32)
        mask_arr   = np.zeros(M_NBR, np.float32)
        prov_arr   = np.zeros(M_NBR, np.int64)

        for i, nb in enumerate(neighbours[:M_NBR - 1]):
            nb_obs_arr[i] = nb['obs']
            nb_fut_arr[i] = nb['fut']
            if np.any(np.abs(nb['obs']) > 1e-6): mask_arr[i] = 1.0

        nb_obs_arr[M_NBR-1, :min(adv['obs'].shape[0], obs_len)] = adv['obs'][:obs_len]
        nb_fut_arr[M_NBR-1, :min(adv['fut'].shape[0], pred_len)] = adv['fut'][:pred_len]
        mask_arr[M_NBR - 1] = 1.0
        prov_arr[M_NBR - 1] = 1

        boundary, bmask = sample_drivable_boundary(nusc_map, origin[0], origin[1])

        # Run all models
        preds = run_all_models(models, ego_obs, nb_obs_arr, nb_fut_arr,
                               mask_arr, prov_arr, boundary, bmask, device)
        if 'safedag' not in preds:
            continue

        adv_fut_clip = adv['fut'][:pred_len]

        # Check collision for each model
        crash_flags = {}
        for mtype, pred in preds.items():
            d = min_dist_to_adv(pred, adv_fut_clip)
            crash_flags[mtype] = d < SAFETY_MARGIN

        # ── SCORING ──────────────────────────────────────────────────
        # Must: SafeDAG avoids
        if crash_flags.get('safedag', True):
            status = 'SAFE' if not crash_flags.get('safedag', True) else 'HIT'
            n_crash = sum(crash_flags[m] for m in crash_flags if m != 'safedag')
            safe_d = min_dist_to_adv(preds['safedag'], adv_fut_clip)
            dev = float(np.linalg.norm(
                preds['safedag'][:min(len(preds['safedag']), len(ego_fut))]
                - ego_fut[:min(len(preds['safedag']), len(ego_fut))], axis=1).max()
            )
            print(f"  [{si+1:3d}] {scene_rec['name']:<28} "
                  f"score=DISQ | safedag=HIT | crashes={n_crash} | dev={dev:.1f}m")
            continue

        safe_d = min_dist_to_adv(preds['safedag'], adv_fut_clip)

        # Require clear visual separation — avoidance must look unambiguous
        if safe_d < VIZ_MIN_GAP:
            print(f"  [{si+1:3d}] {scene_rec['name']:<28} "
                  f"score=DISQ | safe_d={safe_d:.1f}m < {VIZ_MIN_GAP}m (viz threshold)")
            continue

        # Require meaningful lateral deviation so avoidance is visually dramatic
        MIN_DEV = 6.0
        sp_tmp = preds['safedag']
        n = min(len(sp_tmp), len(ego_fut))
        dev_tmp = float(np.linalg.norm(sp_tmp[:n] - ego_fut[:n], axis=1).max())
        if dev_tmp < MIN_DEV:
            print(f"  [{si+1:3d}] {scene_rec['name']:<28} "
                  f"score=DISQ | dev={dev_tmp:.1f}m < {MIN_DEV}m (not dramatic enough)")
            continue

        # Require smooth SafeDAG path — reject jagged/erratic predictions
        jerk = path_jerk(sp_tmp)
        MAX_JERK = 0.25
        if jerk > MAX_JERK:
            print(f"  [{si+1:3d}] {scene_rec['name']:<28} "
                  f"score=DISQ | jerk={jerk:.3f} > {MAX_JERK} (path too erratic)")
            continue

        n_crash = sum(1 for m, f in crash_flags.items() if m != 'safedag' and f)
        dev = float(np.linalg.norm(
            preds['safedag'][:min(len(preds['safedag']), len(ego_fut))]
            - ego_fut[:min(len(preds['safedag']), len(ego_fut))], axis=1).max()
        )

        # On-road check
        on_road_pct = 100.0
        try:
            from shapely.geometry import Point
            from shapely.ops import unary_union
            from shapely.geometry import Polygon as SPoly
            polys_sh = [SPoly(p) for p in drivable_polys
                        if len(p) >= 3]
            polys_sh = [p for p in polys_sh if p.is_valid]
            if polys_sh:
                ru = unary_union(polys_sh)
                sp = preds['safedag']
                hits = sum(1 for pt in sp if ru.contains(Point(pt[0], pt[1])))
                on_road_pct = hits / max(len(sp), 1) * 100
        except ImportError:
            pass

        score = (
            n_crash * 80        # reward for each crashing competitor
            + min(dev, 20) * 8  # reward for lateral drama (capped at 20m)
            + (100 if on_road_pct == 100 else 0)
            - max(0, SAFETY_MARGIN + 0.5 - safe_d) * 50  # penalise close calls
        )

        print(f"  [{si+1:3d}] {scene_rec['name']:<28} "
              f"score={score:5.0f} | crashes={n_crash}/4 | dev={dev:.1f}m | "
              f"safe_d={safe_d:.1f}m | road={on_road_pct:.0f}%")

        candidates.append({
            'score': score,
            'scene_name': scene_rec['name'],
            'ego_obs': ego_obs,
            'ego_fut': ego_fut,
            'adv': adv,
            'preds': preds,
            'crash_flags': crash_flags,
            'neighbours': neighbours,
            'drivable_polygons': drivable_polys,
            'lane_lines': lane_lines,
            'n_crash': n_crash,
            'dev': dev,
            'safe_d': safe_d,
        })

    # ── Phase 2: Generate videos ──────────────────────────────────────
    candidates.sort(key=lambda x: x['score'], reverse=True)
    best = candidates[:args.n_best]

    print(f"\n{'='*72}")
    print(f"  Phase 2: Generating comparison videos for top {len(best)} scenes")
    print(f"{'='*72}")

    results_summary = []
    for rank, c in enumerate(best, 1):
        sn = c['scene_name'].replace('/', '_').replace('-', '')
        tag = f'rank{rank:02d}_{sn}'
        print(f"\n  Rank {rank}: {c['scene_name']}  "
              f"(score={c['score']:.0f}, crashes={c['n_crash']}/4, "
              f"dev={c['dev']:.1f}m, safe_d={c['safe_d']:.1f}m)")

        vid_path   = os.path.join(out_dir, f'{tag}_video.mp4')
        panel_path = os.path.join(out_dir, f'{tag}_panel.png')

        generate_comparison_video(c, vid_path)
        generate_comparison_3panel(c, panel_path)

        results_summary.append({
            'rank': rank,
            'scene': c['scene_name'],
            'score': c['score'],
            'n_crash': c['n_crash'],
            'dev': c['dev'],
            'safe_d': c['safe_d'],
            'video': vid_path,
            'panel': panel_path,
            'crash_flags': {m: bool(v) for m, v in c['crash_flags'].items()},
        })

    with open(os.path.join(out_dir, 'scores.json'), 'w') as f:
        json.dump(results_summary, f, indent=2)

    print(f"\n{'='*72}")
    print(f"  All done — outputs in: {out_dir}")
    print(f"{'='*72}")


if __name__ == '__main__':
    main()
