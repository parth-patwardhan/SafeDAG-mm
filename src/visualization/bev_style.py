"""
bev_style.py
=============
Shared BEV drawing module for all thesis figures.

Conventions (aligned with literature):
  - Ego: red (#D62728)           — CAT / KING
  - Adversary: orange (#FF7F0E)  — AdvDiffuser
  - Other agents: grey (#7F7F7F) — CAT "Irrelevant Vehicle"
  - History: warm grey (#A0A0A0) — HiVT / Wayformer
  - GT future: dashed black      — MTR / QCNet
  - Predicted modes: tab10 categorical, alpha ∝ confidence — MTR
  - Chosen safe path: bright green (#00C853) — ours
  - Road: Argoverse triad (centerline dotted, divider dashed, border solid)
  - Drivable area: light grey (#F0F0F0) on white background

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, FancyBboxPatch
from matplotlib.lines import Line2D

# ═══════════════════════════════════════════════════════════════════
# CAT-aligned palette
# ═══════════════════════════════════════════════════════════════════

P = {
    'ego':        '#D62728',   # red — CAT / KING
    'ego_light':  '#FFCDD2',
    'adv':        '#FF7F0E',   # orange — AdvDiffuser
    'adv_light':  '#FFE0B2',
    'other':      '#7F7F7F',   # grey — CAT "Irrelevant Vehicle"
    'other_light':'#E0E0E0',
    'history':    '#A0A0A0',   # warm grey
    'gt':         '#000000',   # dashed black — MTR
    'chosen':     '#00C853',   # bright green — ours
    'chosen_glow':'#00C853',
    'centerline': '#999999',   # Argoverse
    'divider':    '#666666',
    'border':     '#333333',
    'drivable':   '#F0F0F0',
    'road_seg':   '#E8E8E8',
    'grid':       '#E0E0E0',
}

MODE_COLORS = [
    '#1F77B4', '#FF7F0E', '#2CA02C', '#D62728', '#9467BD', '#8C564B',
]  # tab10 first 6


# ═══════════════════════════════════════════════════════════════════
# rcParams — thesis quality (300 DPI, serif, print-ready)
# ═══════════════════════════════════════════════════════════════════

THESIS_RC = {
    'font.family': 'serif',
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'axes.linewidth': 0.6,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'legend.frameon': True,
    'legend.facecolor': 'white',
    'legend.edgecolor': '#CCCCCC',
    'legend.framealpha': 0.9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
    'lines.linewidth': 1.2,
    'axes.spines.top': False,
    'axes.spines.right': False,
}


def apply_style():
    plt.rcParams.update(THESIS_RC)


# ═══════════════════════════════════════════════════════════════════
# Drawing primitives
# ═══════════════════════════════════════════════════════════════════

def heading(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.arctan2(dy, dx) if abs(dx) > 0.01 or abs(dy) > 0.01 else 0.0


def draw_vehicle(ax, x, y, h, color, w=1.8, l=4.0, alpha=0.92, zorder=5,
                 ec='white', lw=1.0, label=None):
    """Draw a rotated rectangle for a vehicle."""
    c, s = np.cos(h), np.sin(h)
    hw, hl = w / 2, l / 2
    corners = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    rot = corners @ np.array([[c, s], [-s, c]]) + [x, y]
    patch = plt.Polygon(rot, closed=True, fc=color, ec=ec, lw=lw,
                         alpha=alpha, zorder=zorder, label=label)
    ax.add_patch(patch)


def draw_road_argoverse(ax, road_polys, drivable_polys, lane_dividers, road_dividers):
    """Draw road layers using the Argoverse convention."""
    # Drivable area (lightest)
    for p in drivable_polys:
        ax.add_patch(MplPolygon(p, closed=True, fc=P['drivable'], ec='none',
                                 alpha=0.5, zorder=0))
    # Road segments
    for p in road_polys:
        ax.add_patch(MplPolygon(p, closed=True, fc=P['road_seg'], ec=P['border'],
                                 lw=0.4, alpha=0.9, zorder=1))
    # Road dividers — solid yellow
    for d in road_dividers:
        ax.plot(d[:, 0], d[:, 1], '-', color='#FFD54F', lw=0.9, alpha=0.6, zorder=2)
    # Lane dividers — dashed grey (Argoverse convention)
    for l in lane_dividers:
        ax.plot(l[:, 0], l[:, 1], '--', color=P['divider'], lw=0.5, alpha=0.5, zorder=2)


def draw_trajectory(ax, traj, color, lw=2.0, ls='-', alpha=0.9, zorder=4,
                    label=None, marker='o', ms=3, time_gradient=False):
    """Draw a trajectory polyline with optional per-step time gradient."""
    if time_gradient and len(traj) > 1:
        T = len(traj)
        for t in range(T - 1):
            a = alpha * (0.3 + 0.7 * (t / T))
            ax.plot(traj[t:t+2, 0], traj[t:t+2, 1], ls, color=color,
                    lw=lw, alpha=a, zorder=zorder)
        if marker:
            for t in range(T):
                a = alpha * (0.3 + 0.7 * (t / T))
                ax.plot(traj[t, 0], traj[t, 1], marker, color=color,
                        ms=ms, alpha=a, zorder=zorder + 1)
    else:
        ax.plot(traj[:, 0], traj[:, 1], ls, color=color, lw=lw, alpha=alpha,
                zorder=zorder, label=label)
        if marker:
            ax.plot(traj[:, 0], traj[:, 1], marker, color=color, ms=ms,
                    alpha=alpha, zorder=zorder + 1)


def draw_modes_with_confidence(ax, modes_KT2, confidences_K, chosen_idx=None):
    """Draw K candidate trajectories with alpha proportional to confidence.
    The chosen mode is drawn last (on top) in bright green.
    """
    K = modes_KT2.shape[0]
    probs = np.exp(confidences_K) / np.exp(confidences_K).sum()  # softmax
    for k in range(K):
        if k == chosen_idx:
            continue
        a = float(np.clip(probs[k] * 2.5, 0.15, 0.7))
        draw_trajectory(ax, modes_KT2[k], color=MODE_COLORS[k % len(MODE_COLORS)],
                         lw=1.4, alpha=a, zorder=6, ms=2, time_gradient=True)
    if chosen_idx is not None:
        draw_trajectory(ax, modes_KT2[chosen_idx], color=P['chosen'],
                         lw=3.5, alpha=0.95, zorder=9, ms=4, time_gradient=True)
        # Glow
        ax.plot(modes_KT2[chosen_idx, :, 0], modes_KT2[chosen_idx, :, 1],
                '-', color=P['chosen_glow'], lw=8, alpha=0.15, zorder=8)


def add_scale_bar(ax, xlim, ylim, length_m=10):
    """Add a scale bar in the bottom-left."""
    x0 = xlim[0] + 3
    y0 = ylim[0] + 3
    ax.plot([x0, x0 + length_m], [y0, y0], '-', color='black', lw=1.5, zorder=20)
    ax.text(x0 + length_m / 2, y0 + 1.5, f"{length_m} m", ha='center',
            fontsize=7, color='black', zorder=20)


def add_scene_id(ax, scene_name, xlim, ylim):
    """Add scene ID in the top-right corner."""
    ax.text(xlim[1] - 1, ylim[1] - 2, scene_name,
            ha='right', va='top', fontsize=6.5, color='#666',
            fontfamily='monospace', zorder=20,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#ccc',
                       alpha=0.85, lw=0.5))


def add_metrics_overlay(ax, ade, fde, col_free, feasible, xlim, ylim):
    """Add ADE/FDE + safety flags in the bottom-right."""
    col_tag = "collision-free" if col_free else "COLLISION"
    col_color = '#00C853' if col_free else '#D62728'
    feas_tag = "feasible" if feasible else "infeasible"
    feas_color = '#00C853' if feasible else '#FF7F0E'
    text = f"ADE={ade:.2f} m  FDE={fde:.2f} m\n{col_tag}  ·  {feas_tag}"
    ax.text(xlim[1] - 1, ylim[0] + 2, text,
            ha='right', va='bottom', fontsize=7, color='#333', zorder=20,
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#ccc',
                       alpha=0.9, lw=0.5))


def add_horizon_caption(ax, xlim, ylim, obs_s=4.0, pred_s=6.0, dt=0.5):
    """Add prediction-horizon caption."""
    ax.text(xlim[0] + 1, ylim[1] - 2,
            f"{obs_s:.0f} s history → {pred_s:.0f} s future (Δt={dt} s)",
            fontsize=7, color='#555', zorder=20,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#ddd',
                       alpha=0.8, lw=0.4))


def add_timestep_ticks(ax, traj, dt=0.5, interval_s=1.0, color='black',
                       ms=5, zorder=15):
    """Add small dot markers at regular time intervals along a trajectory."""
    step = int(interval_s / dt)
    for t in range(0, len(traj), step):
        ax.plot(traj[t, 0], traj[t, 1], 'o', color=color, ms=ms,
                zorder=zorder, alpha=0.7)
        ax.text(traj[t, 0] + 0.8, traj[t, 1] + 0.8,
                f"{t * dt:.0f}s", fontsize=5.5, color='#555', zorder=zorder)


def build_legend_handles():
    """Standard thesis BEV legend handles."""
    return [
        Line2D([0], [0], color=P['history'], lw=2.5, label='Ego history'),
        Line2D([0], [0], color=P['gt'], lw=1.5, ls='--', label='Ground truth'),
        Line2D([0], [0], color=P['chosen'], lw=3.5, label='SafeDAG-MM selected'),
        Line2D([0], [0], color=MODE_COLORS[0], lw=1.5, alpha=0.5,
                label=f'Other {len(MODE_COLORS)-1} candidate modes'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=P['ego'],
                markersize=8, label='Ego vehicle'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=P['adv'],
                markersize=8, label='Adversarial agent'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor=P['other'],
                markersize=8, label='Other vehicles'),
    ]


def setup_bev_axes(ax, xlim, ylim, bg='white'):
    """Configure a BEV axis with the thesis style."""
    ax.set_facecolor(bg)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color('#999'); sp.set_linewidth(0.5)
    # Light grid
    for g in range(-200, 201, 20):
        ax.axhline(y=g, color=P['grid'], lw=0.15, zorder=0)
        ax.axvline(x=g, color=P['grid'], lw=0.15, zorder=0)
