"""
generate_collision_video.py
============================
Generates a video showing:
  - Ego vehicle moving along its trajectory
  - Original neighbours moving
  - Adversarial agent approaching ego on collision course
  - Frame-by-frame BEV animation with timestamps
  - Collision moment highlighted with flash effect

Outputs: MP4 video file

Author: Parth (st188889), University of Stuttgart
"""

import os
import sys
import pickle
import math
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)


def draw_vehicle_patch(ax, x, y, heading, color, width=1.8, length=4.0,
                        alpha=0.9, zorder=5, edge_color='black', linewidth=1.5):
    """Draw oriented vehicle rectangle, return the patch for animation."""
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    hw, hl = width / 2, length / 2
    corners = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    rot = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    rotated = corners @ rot.T + np.array([x, y])
    poly = plt.Polygon(rotated, closed=True, facecolor=color,
                        edgecolor=edge_color, linewidth=linewidth,
                        alpha=alpha, zorder=zorder)
    ax.add_patch(poly)
    return poly


def estimate_heading(p1, p2):
    """Heading from p1 to p2."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    if abs(dx) < 0.001 and abs(dy) < 0.001:
        return 0.0
    return np.arctan2(dy, dx)


def interpolate_trajectory(traj, n_interp=4):
    """Interpolate trajectory for smoother animation."""
    valid = np.any(np.abs(traj) > 1e-6, axis=1)
    if not np.any(valid):
        return traj

    from scipy.interpolate import interp1d
    valid_idx = np.where(valid)[0]
    if len(valid_idx) < 2:
        return traj

    t_orig = np.arange(len(traj))
    t_new = np.linspace(0, len(traj) - 1, len(traj) * n_interp)

    try:
        fx = interp1d(t_orig[valid_idx], traj[valid_idx, 0], kind='cubic',
                       fill_value='extrapolate')
        fy = interp1d(t_orig[valid_idx], traj[valid_idx, 1], kind='cubic',
                       fill_value='extrapolate')
        return np.column_stack([fx(t_new), fy(t_new)])
    except Exception:
        # Fallback: linear
        fx = interp1d(t_orig[valid_idx], traj[valid_idx, 0],
                       fill_value='extrapolate')
        fy = interp1d(t_orig[valid_idx], traj[valid_idx, 1],
                       fill_value='extrapolate')
        return np.column_stack([fx(t_new), fy(t_new)])


def generate_video(base_sample, adv_sample, output_path, fps=10, dpi=150):
    """Generate collision video for one scene."""

    obs, fut, nb_obs, nb_fut = [np.array(x, dtype=np.float32) for x in base_sample[:4]]
    a_obs, a_fut, a_nb_obs, a_nb_fut, a_mask, a_prov = adv_sample
    a_obs = np.array(a_obs, dtype=np.float32)
    a_fut = np.array(a_fut, dtype=np.float32)
    a_nb_obs = np.array(a_nb_obs, dtype=np.float32)
    a_nb_fut = np.array(a_nb_fut, dtype=np.float32)
    a_mask = np.array(a_mask, dtype=np.float32)
    a_prov = np.array(a_prov, dtype=np.int64)

    # Full ego trajectory
    ego_full = np.concatenate([a_obs, a_fut])  # (20, 2)

    # Interpolate for smooth animation
    n_interp = 3
    ego_smooth = interpolate_trajectory(ego_full, n_interp)

    # Neighbour trajectories (original + adversarial)
    nbr_trajs = []
    nbr_colors = []
    nbr_labels = []
    for i in range(a_nb_obs.shape[0]):
        if a_mask[i] < 0.5:
            continue
        full_traj = np.concatenate([a_nb_obs[i], a_nb_fut[i]])
        smooth = interpolate_trajectory(full_traj, n_interp)
        nbr_trajs.append(smooth)
        if a_prov[i] == 1:
            nbr_colors.append('#FF1744')
            nbr_labels.append('Adversarial Agent')
        else:
            nbr_colors.append('#4CAF50')
            nbr_labels.append('Original Neighbour')

    total_frames = len(ego_smooth)
    obs_frames = len(a_obs) * n_interp

    # Compute scene bounds
    all_pts = [ego_smooth]
    for t in nbr_trajs:
        all_pts.append(t)
    all_pts = np.concatenate(all_pts)
    valid = np.any(np.abs(all_pts) > 1e-6, axis=1)
    vp = all_pts[valid] if np.any(valid) else all_pts
    margin = 20
    xlim = (vp[:, 0].min() - margin, vp[:, 0].max() + margin)
    ylim = (vp[:, 1].min() - margin, vp[:, 1].max() + margin)

    # Find collision frame (closest approach between ego and adversarial)
    collision_frame = -1
    collision_dist = float('inf')
    for nt, nc in zip(nbr_trajs, nbr_colors):
        if nc == '#FF1744':  # adversarial
            min_len = min(len(ego_smooth), len(nt))
            for f in range(min_len):
                d = np.linalg.norm(ego_smooth[f] - nt[f])
                if d < collision_dist:
                    collision_dist = d
                    collision_frame = f

    # ── Create animation ──────────────────────────────────────────────
    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    fig.patch.set_facecolor('#1A1A1A')

    def draw_frame(frame):
        ax.clear()
        ax.set_facecolor('#2C2C2C')
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect('equal')

        # Grid
        for g in range(int(xlim[0]) - 10, int(xlim[1]) + 10, 10):
            ax.axhline(y=g, color='#444444', linewidth=0.3, alpha=0.5)
            ax.axvline(x=g, color='#444444', linewidth=0.3, alpha=0.5)

        # Phase label
        t_seconds = frame / (n_interp * 2)  # 2Hz base rate
        if frame < obs_frames:
            phase = "OBSERVATION"
            phase_color = '#4FC3F7'
        else:
            phase = "PREDICTION"
            phase_color = '#FFB74D'

        # Check for collision flash
        is_collision = False
        if collision_frame >= 0 and abs(frame - collision_frame) < 3:
            is_collision = True
            ax.set_facecolor('#3D1A1A')

        # ── Draw trajectory history (trail) ───────────────────────────
        trail_start = max(0, frame - 15)

        # Ego trail
        if frame > 1:
            ax.plot(ego_smooth[trail_start:frame+1, 0],
                    ego_smooth[trail_start:frame+1, 1],
                    '-', color='#4FC3F7', linewidth=2.5, alpha=0.7, zorder=3)

        # Future trajectory (faded)
        if frame < total_frames - 1:
            ax.plot(ego_smooth[frame:, 0], ego_smooth[frame:, 1],
                    '--', color='#4FC3F7', linewidth=1.0, alpha=0.2, zorder=2)

        # ── Draw neighbours ───────────────────────────────────────────
        for nt, nc, nl in zip(nbr_trajs, nbr_colors, nbr_labels):
            if frame >= len(nt):
                continue

            # Trail
            ts = max(0, frame - 15)
            if frame > 1:
                ax.plot(nt[ts:frame+1, 0], nt[ts:frame+1, 1],
                        '-', color=nc, linewidth=2.0, alpha=0.6, zorder=3)

            # Vehicle
            if frame > 0:
                h = estimate_heading(nt[max(0, frame-1)], nt[frame])
            else:
                h = 0

            if nc == '#FF1744':  # Adversarial
                draw_vehicle_patch(ax, nt[frame, 0], nt[frame, 1], h,
                                   color=nc, edge_color='#FFCDD2',
                                   width=2.0, length=4.5, zorder=11)

                # Distance line to ego
                if frame < len(ego_smooth):
                    d = np.linalg.norm(ego_smooth[frame] - nt[frame])
                    ax.plot([ego_smooth[frame, 0], nt[frame, 0]],
                            [ego_smooth[frame, 1], nt[frame, 1]],
                            ':', color='#FF5252', linewidth=1.0, alpha=0.5, zorder=4)
                    mid_x = (ego_smooth[frame, 0] + nt[frame, 0]) / 2
                    mid_y = (ego_smooth[frame, 1] + nt[frame, 1]) / 2
                    ax.text(mid_x, mid_y + 1.5, f'{d:.1f}m',
                            color='#FF8A80', fontsize=9, ha='center',
                            fontweight='bold', zorder=15,
                            bbox=dict(boxstyle='round,pad=0.15',
                                      facecolor='#2C2C2C', alpha=0.7))

                # Danger zone
                if d < 5.0:
                    circle = plt.Circle((nt[frame, 0], nt[frame, 1]),
                                        radius=3.0, color='#FF1744',
                                        alpha=0.15, zorder=2)
                    ax.add_patch(circle)

                # COLLISION label
                if is_collision:
                    ax.text(mid_x, mid_y + 4, 'COLLISION!',
                            color='#FF1744', fontsize=16, ha='center',
                            fontweight='bold', zorder=20,
                            bbox=dict(boxstyle='round,pad=0.3',
                                      facecolor='#1A1A1A', edgecolor='#FF1744'))
            else:
                draw_vehicle_patch(ax, nt[frame, 0], nt[frame, 1], h,
                                   color=nc, edge_color='#A5D6A7', zorder=7)

        # ── Draw ego vehicle ──────────────────────────────────────────
        if frame > 0:
            ego_h = estimate_heading(ego_smooth[max(0, frame-1)], ego_smooth[frame])
        else:
            ego_h = estimate_heading(ego_smooth[0], ego_smooth[min(1, len(ego_smooth)-1)])

        ego_color = '#FF5252' if is_collision else '#2196F3'
        draw_vehicle_patch(ax, ego_smooth[frame, 0], ego_smooth[frame, 1],
                           ego_h, color=ego_color, edge_color='white',
                           zorder=12)

        # ── HUD ───────────────────────────────────────────────────────
        ax.text(xlim[0] + 1, ylim[1] - 2,
                f'Time: {t_seconds:.1f}s', color='white', fontsize=12,
                fontweight='bold', zorder=20,
                bbox=dict(boxstyle='round', facecolor='#1A1A1A', alpha=0.8))

        ax.text(xlim[0] + 1, ylim[1] - 5,
                f'Phase: {phase}', color=phase_color, fontsize=11,
                fontweight='bold', zorder=20)

        # Legend
        ax.text(xlim[1] - 1, ylim[1] - 2, 'Ego Vehicle',
                color='#4FC3F7', fontsize=9, ha='right', zorder=20)
        ax.text(xlim[1] - 1, ylim[1] - 4, 'Original Neighbours',
                color='#4CAF50', fontsize=9, ha='right', zorder=20)
        ax.text(xlim[1] - 1, ylim[1] - 6, 'Adversarial Agent',
                color='#FF1744', fontsize=9, ha='right', fontweight='bold', zorder=20)

        # Scale bar
        bar_x = xlim[0] + 2
        bar_y = ylim[0] + 2
        ax.plot([bar_x, bar_x + 10], [bar_y, bar_y], '-', color='white',
                linewidth=2, zorder=20)
        ax.text(bar_x + 5, bar_y + 1, '10m', color='white', fontsize=8,
                ha='center', zorder=20)

        ax.set_xlabel('X (metres)', color='#888888')
        ax.set_ylabel('Y (metres)', color='#888888')
        ax.tick_params(colors='#888888')

        title = 'BEV Scene — Adversarial Agent Collision Demonstration'
        if is_collision:
            title = 'BEV Scene — COLLISION DETECTED!'
        ax.set_title(title, fontsize=14, fontweight='bold',
                      color='#FF1744' if is_collision else 'white', pad=10)

        return []

    # Create animation
    print(f"  Generating {total_frames} frames...")
    anim = animation.FuncAnimation(fig, draw_frame, frames=total_frames,
                                    interval=1000 // fps, blit=False)

    # Save as MP4
    writer = animation.FFMpegWriter(fps=fps, bitrate=2000,
                                     extra_args=['-vcodec', 'libx264',
                                                 '-pix_fmt', 'yuv420p'])

    try:
        anim.save(output_path, writer=writer, dpi=dpi)
        print(f"  ✅ Video saved: {output_path}")
    except Exception as e:
        print(f"  FFmpeg not available, trying Pillow (GIF)...")
        gif_path = output_path.replace('.mp4', '.gif')
        try:
            writer_gif = animation.PillowWriter(fps=fps)
            anim.save(gif_path, writer=writer_gif, dpi=100)
            print(f"  ✅ GIF saved: {gif_path}")
        except Exception as e2:
            print(f"  Saving individual frames instead...")
            frames_dir = output_path.replace('.mp4', '_frames')
            os.makedirs(frames_dir, exist_ok=True)
            for f in range(0, total_frames, 2):  # every other frame
                draw_frame(f)
                frame_path = os.path.join(frames_dir, f'frame_{f:04d}.png')
                fig.savefig(frame_path, dpi=100, facecolor='#1A1A1A',
                            bbox_inches='tight')
            print(f"  ✅ Frames saved to: {frames_dir}")

    plt.close()


def main():
    cache_dir = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache', 'nuscenes')
    output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures', 'videos')
    os.makedirs(output_dir, exist_ok=True)

    # Load data
    base_cache = os.path.join(cache_dir, 'nuscenes_train_base.pkl')
    print(f"Loading base samples...")
    with open(base_cache, 'rb') as f:
        all_base = pickle.load(f)

    n_train = int(len(all_base) * 0.8)
    val_base = all_base[n_train:]

    adv_cache = os.path.join(cache_dir, 'v2_adv_val.pkl')
    if not os.path.exists(adv_cache):
        adv_cache = os.path.join(cache_dir, 'nuscenes_train_adversarial_val.pkl')
    print(f"Loading adversarial samples...")
    with open(adv_cache, 'rb') as f:
        adv_samples = pickle.load(f)

    # Find the scene with the closest adversarial approach (most dramatic collision)
    print("Finding best collision scene...")
    best_idx = 0
    best_min_dist = float('inf')

    for i in range(min(500, len(adv_samples))):
        a_obs, a_fut, a_nb_obs, a_nb_fut, a_mask, a_prov = adv_samples[i]
        a_prov = np.array(a_prov)
        a_mask = np.array(a_mask)

        ego_fut = np.array(a_fut, dtype=np.float32)

        for j in range(len(a_prov)):
            if a_prov[j] == 1 and a_mask[j] > 0.5:
                nb_fut = np.array(a_nb_fut[j], dtype=np.float32)
                dists = np.linalg.norm(ego_fut - nb_fut[:len(ego_fut)], axis=1)
                md = dists.min()
                # Also check that there are some original neighbours for context
                n_orig = sum(1 for k in range(len(a_mask)) if a_mask[k] > 0.5 and a_prov[k] == 0)
                if md < best_min_dist and n_orig >= 2:
                    best_min_dist = md
                    best_idx = i

    print(f"  Best scene: index {best_idx}, closest approach: {best_min_dist:.2f}m")

    # Generate video for best scene
    print()
    print("Generating collision video...")
    generate_video(val_base[best_idx], adv_samples[best_idx],
                   os.path.join(output_dir, 'adversarial_collision.mp4'),
                   fps=8, dpi=150)

    # Generate 2 more for variety
    for extra in range(2):
        idx = (best_idx + 100 * (extra + 1)) % len(adv_samples)
        print(f"\nGenerating video for scene {idx}...")
        generate_video(val_base[idx], adv_samples[idx],
                       os.path.join(output_dir, f'collision_scene_{extra + 2}.mp4'),
                       fps=8, dpi=150)

    print()
    print("=" * 60)
    print(f"  Videos saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
