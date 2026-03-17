"""
visualize_bev_maps.py
=====================
Generate proper BEV (Bird's Eye View) map visualizations showing:
  - Ego vehicle as oriented rectangle
  - Original neighbours as oriented rectangles
  - Adversarial agent as highlighted red rectangle
  - Trajectory paths with direction arrows
  - Grid overlay with distance scale
  - Before/After comparison

Produces thesis-ready figures that look like actual BEV driving maps.

Run on cluster:
    python -u src/visualization/visualize_bev_maps.py

Author: Parth (st188889), University of Stuttgart
"""

import os
import sys
import pickle
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)


def draw_vehicle(ax, x, y, heading, color, label=None, width=1.8, length=4.0,
                 alpha=0.8, zorder=5, edge_color='black'):
    """Draw a vehicle as an oriented rectangle on BEV map."""
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)

    # Rectangle corners (centred on x, y)
    hw, hl = width / 2, length / 2
    corners = np.array([
        [-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]
    ])

    # Rotate
    rot = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
    rotated = corners @ rot.T + np.array([x, y])

    poly = plt.Polygon(rotated, closed=True, facecolor=color, edgecolor=edge_color,
                        linewidth=1.5, alpha=alpha, zorder=zorder, label=label)
    ax.add_patch(poly)

    # Direction indicator (small triangle at front)
    front = np.array([x + hl * 0.8 * cos_h, y + hl * 0.8 * sin_h])
    ax.plot(front[0], front[1], marker=(3, 0, np.degrees(heading) - 90),
            markersize=6, color='white', zorder=zorder + 1)


def estimate_heading(traj):
    """Estimate heading from trajectory direction."""
    if len(traj) < 2:
        return 0.0
    dx = traj[-1, 0] - traj[0, 0]
    dy = traj[-1, 1] - traj[0, 1]
    if abs(dx) < 0.01 and abs(dy) < 0.01:
        return 0.0
    return np.arctan2(dy, dx)


def draw_trajectory(ax, traj, color, style='-', linewidth=2.0, alpha=0.7,
                     show_arrows=True, zorder=3):
    """Draw trajectory with optional direction arrows."""
    valid = np.any(np.abs(traj) > 1e-6, axis=1)
    if not np.any(valid):
        return

    # Find continuous valid segments
    t = traj[valid]
    ax.plot(t[:, 0], t[:, 1], style, color=color, linewidth=linewidth,
            alpha=alpha, zorder=zorder,
            path_effects=[pe.Stroke(linewidth=linewidth + 1, foreground='white',
                                     alpha=0.3), pe.Normal()])

    # Direction arrows at intervals
    if show_arrows and len(t) > 3:
        for i in range(0, len(t) - 1, max(1, len(t) // 4)):
            dx = t[min(i + 1, len(t) - 1), 0] - t[i, 0]
            dy = t[min(i + 1, len(t) - 1), 1] - t[i, 1]
            if abs(dx) > 0.01 or abs(dy) > 0.01:
                ax.annotate('', xy=(t[i, 0] + dx * 0.5, t[i, 1] + dy * 0.5),
                           xytext=(t[i, 0], t[i, 1]),
                           arrowprops=dict(arrowstyle='->', color=color,
                                          lw=1.5, alpha=alpha),
                           zorder=zorder + 1)


def draw_bev_scene(ax, obs, fut, nb_obs, nb_fut, mask=None, prov=None,
                    title="BEV Scene", show_legend=True):
    """Draw a complete BEV driving scene."""

    # ── Background ────────────────────────────────────────────────────
    ax.set_facecolor('#2C2C2C')

    # Grid
    grid_range = 60
    for g in range(-grid_range, grid_range + 1, 10):
        ax.axhline(y=g, color='#444444', linewidth=0.5, alpha=0.5)
        ax.axvline(x=g, color='#444444', linewidth=0.5, alpha=0.5)

    # Road-like background (light grey strip along main direction)
    ego_heading = estimate_heading(np.concatenate([obs, fut]))
    road_cos = np.cos(ego_heading + np.pi / 2)
    road_sin = np.sin(ego_heading + np.pi / 2)

    # Draw faint road lanes
    for offset in [-3, 0, 3]:
        lx = np.array([-50, 50]) * np.cos(ego_heading)
        ly = np.array([-50, 50]) * np.sin(ego_heading)
        ox = offset * road_cos
        oy = offset * road_sin
        ax.plot(lx + ox, ly + oy, '--', color='#666666', linewidth=0.8,
                alpha=0.4, zorder=1)

    # ── Ego vehicle ───────────────────────────────────────────────────
    # Observation trajectory
    draw_trajectory(ax, obs, color='#4FC3F7', style='-', linewidth=2.5,
                     alpha=0.8, zorder=4)
    # Future trajectory
    draw_trajectory(ax, fut, color='#4FC3F7', style='--', linewidth=2.0,
                     alpha=0.5, zorder=4)

    # Ego vehicle at observation end
    ego_heading = estimate_heading(obs)
    draw_vehicle(ax, obs[-1, 0], obs[-1, 1], ego_heading,
                 color='#2196F3', label='Ego Vehicle', zorder=10,
                 edge_color='white')

    # Ego at prediction end (ghost)
    if np.any(np.abs(fut[-1]) > 1e-6):
        fut_heading = estimate_heading(fut)
        draw_vehicle(ax, fut[-1, 0], fut[-1, 1], fut_heading,
                     color='#2196F3', alpha=0.3, zorder=6,
                     edge_color='#4FC3F7')

    # ── Neighbours ────────────────────────────────────────────────────
    n_nbr = nb_obs.shape[0]
    for i in range(n_nbr):
        is_valid = True
        if mask is not None:
            is_valid = mask[i] > 0.5
        elif np.all(np.abs(nb_obs[i]) < 1e-6):
            is_valid = False

        if not is_valid:
            continue

        is_adversarial = False
        if prov is not None and prov[i] == 1:
            is_adversarial = True

        if is_adversarial:
            # Adversarial agent — RED, prominent
            draw_trajectory(ax, nb_obs[i], color='#FF1744', style='-',
                             linewidth=3.0, alpha=0.9, zorder=8)
            draw_trajectory(ax, nb_fut[i], color='#FF1744', style='--',
                             linewidth=2.5, alpha=0.6, zorder=8)

            heading = estimate_heading(nb_obs[i])
            draw_vehicle(ax, nb_obs[i][-1, 0], nb_obs[i][-1, 1], heading,
                         color='#FF1744', label='Adversarial Agent',
                         zorder=11, edge_color='#FFCDD2', width=2.0, length=4.5)

            # Danger zone highlight
            circle = plt.Circle((nb_obs[i][-1, 0], nb_obs[i][-1, 1]),
                                radius=5.0, color='#FF1744', alpha=0.1,
                                zorder=2)
            ax.add_patch(circle)

            # Warning label
            ax.annotate('ADVERSARIAL', xy=(nb_obs[i][-1, 0], nb_obs[i][-1, 1]),
                        xytext=(nb_obs[i][-1, 0] + 3, nb_obs[i][-1, 1] + 3),
                        fontsize=7, color='#FF1744', fontweight='bold',
                        arrowprops=dict(arrowstyle='->', color='#FF1744', lw=1),
                        zorder=15, bbox=dict(boxstyle='round,pad=0.2',
                                             facecolor='#2C2C2C', edgecolor='#FF1744',
                                             alpha=0.8))
        else:
            # Original neighbour — GREEN
            draw_trajectory(ax, nb_obs[i], color='#66BB6A', style='-',
                             linewidth=1.8, alpha=0.6, zorder=3)
            draw_trajectory(ax, nb_fut[i], color='#66BB6A', style='--',
                             linewidth=1.5, alpha=0.3, zorder=3)

            heading = estimate_heading(nb_obs[i])
            if np.any(np.abs(nb_obs[i][-1]) > 1e-6):
                draw_vehicle(ax, nb_obs[i][-1, 0], nb_obs[i][-1, 1], heading,
                             color='#4CAF50',
                             label='Original Neighbour' if i == 0 else None,
                             zorder=7, edge_color='#A5D6A7')

    # ── Formatting ────────────────────────────────────────────────────
    ax.set_title(title, fontsize=14, fontweight='bold', color='white', pad=10)
    ax.set_xlabel('X (metres)', fontsize=10, color='#BBBBBB')
    ax.set_ylabel('Y (metres)', fontsize=10, color='#BBBBBB')
    ax.tick_params(colors='#888888')
    ax.set_aspect('equal')

    # Auto-range based on data
    all_points = [obs, fut]
    for i in range(n_nbr):
        if mask is not None and mask[i] > 0.5:
            all_points.extend([nb_obs[i], nb_fut[i]])
        elif np.any(np.abs(nb_obs[i]) > 1e-6):
            all_points.extend([nb_obs[i], nb_fut[i]])

    all_pts = np.concatenate(all_points)
    valid_pts = all_pts[np.any(np.abs(all_pts) > 1e-6, axis=1)]
    if len(valid_pts) > 0:
        margin = 15
        ax.set_xlim(valid_pts[:, 0].min() - margin, valid_pts[:, 0].max() + margin)
        ax.set_ylim(valid_pts[:, 1].min() - margin, valid_pts[:, 1].max() + margin)

    # Scale bar
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    bar_x = xlim[0] + (xlim[1] - xlim[0]) * 0.05
    bar_y = ylim[0] + (ylim[1] - ylim[0]) * 0.05
    ax.plot([bar_x, bar_x + 10], [bar_y, bar_y], '-', color='white',
            linewidth=2, zorder=20)
    ax.text(bar_x + 5, bar_y + 1, '10m', color='white', fontsize=8,
            ha='center', zorder=20)

    if show_legend:
        leg = ax.legend(loc='upper right', fontsize=8, facecolor='#3C3C3C',
                         edgecolor='#666666', labelcolor='white')
        leg.set_zorder(20)


def generate_bev_visualizations(base_samples, adv_samples, output_dir,
                                  n_scenes=6):
    """Generate BEV map visualizations for multiple scenes."""

    os.makedirs(output_dir, exist_ok=True)

    # ── Individual before/after comparisons ───────────────────────────
    for scene_idx in range(min(n_scenes, len(base_samples))):
        idx = scene_idx * (len(base_samples) // n_scenes)

        fig, axes = plt.subplots(1, 2, figsize=(20, 9))
        fig.patch.set_facecolor('#1A1A1A')

        # Clean scene
        base = base_samples[idx]
        obs, fut, nb_obs, nb_fut = base[:4]
        obs = np.array(obs, dtype=np.float32)
        fut = np.array(fut, dtype=np.float32)
        nb_obs = np.array(nb_obs, dtype=np.float32)
        nb_fut = np.array(nb_fut, dtype=np.float32)

        draw_bev_scene(axes[0], obs, fut, nb_obs, nb_fut,
                        title=f'Scene {idx + 1} — Original BEV',
                        show_legend=True)

        # Adversarial scene
        adv = adv_samples[idx]
        a_obs, a_fut, a_nb_obs, a_nb_fut, a_mask, a_prov = adv
        a_obs = np.array(a_obs, dtype=np.float32)
        a_fut = np.array(a_fut, dtype=np.float32)
        a_nb_obs = np.array(a_nb_obs, dtype=np.float32)
        a_nb_fut = np.array(a_nb_fut, dtype=np.float32)
        a_mask = np.array(a_mask, dtype=np.float32)
        a_prov = np.array(a_prov, dtype=np.int64)

        draw_bev_scene(axes[1], a_obs, a_fut, a_nb_obs, a_nb_fut,
                        mask=a_mask, prov=a_prov,
                        title=f'Scene {idx + 1} — With Adversarial Agent',
                        show_legend=True)

        plt.tight_layout()
        path = os.path.join(output_dir, f'bev_scene_{scene_idx + 1}.png')
        plt.savefig(path, dpi=200, bbox_inches='tight', facecolor='#1A1A1A')
        plt.close()
        print(f"  Saved: {path}")

    # ── Combined grid view (2x3) ─────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(24, 14))
    fig.patch.set_facecolor('#1A1A1A')
    fig.suptitle('BEV Map Modification — Adversarial Agent Insertion',
                  fontsize=18, fontweight='bold', color='white', y=0.98)

    for col in range(3):
        idx = col * (len(base_samples) // 3)

        # Top row: clean
        base = base_samples[idx]
        obs, fut, nb_obs, nb_fut = [np.array(x, dtype=np.float32) for x in base[:4]]
        draw_bev_scene(axes[0, col], obs, fut, nb_obs, nb_fut,
                        title=f'Scene {idx + 1} — Original',
                        show_legend=(col == 0))

        # Bottom row: adversarial
        adv = adv_samples[idx]
        a_obs, a_fut, a_nb_obs, a_nb_fut, a_mask, a_prov = adv
        a_data = [np.array(x, dtype=np.float32) for x in [a_obs, a_fut, a_nb_obs, a_nb_fut, a_mask]]
        a_prov = np.array(a_prov, dtype=np.int64)

        draw_bev_scene(axes[1, col], a_data[0], a_data[1], a_data[2], a_data[3],
                        mask=a_data[4], prov=a_prov,
                        title=f'Scene {idx + 1} — Modified (Adversarial)',
                        show_legend=(col == 0))

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    grid_path = os.path.join(output_dir, 'bev_modification_grid.png')
    plt.savefig(grid_path, dpi=200, bbox_inches='tight', facecolor='#1A1A1A')
    plt.close()
    print(f"  Saved: {grid_path}")

    # ── Single hero image (best scene for thesis) ─────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(22, 10))
    fig.patch.set_facecolor('#1A1A1A')

    # Pick a scene with good neighbour density
    best_idx = 0
    best_count = 0
    for i in range(min(100, len(base_samples))):
        nb = np.array(base_samples[i][2])
        count = sum(1 for j in range(nb.shape[0]) if np.any(np.abs(nb[j]) > 1e-6))
        if count > best_count:
            best_count = count
            best_idx = i

    base = base_samples[best_idx]
    obs, fut, nb_obs, nb_fut = [np.array(x, dtype=np.float32) for x in base[:4]]
    draw_bev_scene(axes[0], obs, fut, nb_obs, nb_fut,
                    title='Original BEV Scene', show_legend=True)

    adv = adv_samples[best_idx]
    a_obs, a_fut, a_nb_obs, a_nb_fut, a_mask, a_prov = adv
    a_data = [np.array(x, dtype=np.float32) for x in [a_obs, a_fut, a_nb_obs, a_nb_fut, a_mask]]
    a_prov = np.array(a_prov, dtype=np.int64)

    draw_bev_scene(axes[1], a_data[0], a_data[1], a_data[2], a_data[3],
                    mask=a_data[4], prov=a_prov,
                    title='Modified BEV Scene (Adversarial Agent Inserted)',
                    show_legend=True)

    # Add annotation arrow between panels
    fig.text(0.5, 0.5, '→ ADVERSARIAL\n   INSERTION', fontsize=14,
             fontweight='bold', color='#FF1744', ha='center', va='center',
             transform=fig.transFigure)

    plt.tight_layout()
    hero_path = os.path.join(output_dir, 'bev_hero_comparison.png')
    plt.savefig(hero_path, dpi=250, bbox_inches='tight', facecolor='#1A1A1A')
    plt.close()
    print(f"  Saved: {hero_path}")


def main():
    cache_dir = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache', 'nuscenes')
    output_dir = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures', 'bev_maps')

    # Load base samples
    base_cache = os.path.join(cache_dir, 'nuscenes_train_base.pkl')
    print(f"Loading base samples from: {base_cache}")
    with open(base_cache, 'rb') as f:
        all_base = pickle.load(f)

    # Use validation split
    n_train = int(len(all_base) * 0.8)
    val_base = all_base[n_train:]
    print(f"  {len(val_base)} validation samples")

    # Load adversarial samples
    adv_cache = os.path.join(cache_dir, 'v2_adv_val.pkl')
    if not os.path.exists(adv_cache):
        adv_cache = os.path.join(cache_dir, 'nuscenes_train_adversarial_val.pkl')

    print(f"Loading adversarial samples from: {adv_cache}")
    with open(adv_cache, 'rb') as f:
        adv_samples = pickle.load(f)
    print(f"  {len(adv_samples)} adversarial samples")

    print()
    print("Generating BEV visualizations...")
    generate_bev_visualizations(val_base, adv_samples, output_dir, n_scenes=6)

    print()
    print("=" * 60)
    print(f"  All BEV maps saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
