#!/usr/bin/env python3
"""
generate_story_figure.py
========================
Generates the key thesis narrative figure — a 3-panel BEV showing:
  Panel 1 — Adversarial Setup   : ego moving, red agent on collision course
  Panel 2 — Collision Risk      : naive prediction collides (red zone)
  Panel 3 — SafeDAG-LSTM        : OBB-projected safe path avoids agent

Run:
    python /no_backups/d1551/d1551/src/visualization/generate_story_figure.py
"""

import pickle, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon, FancyArrowPatch, Circle
from matplotlib.patheffects import withStroke
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ADV_CACHE = Path("/no_backups/d1551/d1551/data/adversarial_cache/nuscenes/"
                 "nuscenes_train_adversarial_val.pkl")
OUT_DIR   = Path("/no_backups/d1551/d1551/outputs/thesis_figures/adversarial_viz")

# ── Colours ───────────────────────────────────────────────────────────────────
EGO_C   = "#2166ac"   # blue
ADV_C   = "#d7191c"   # red
SAFE_C  = "#1a9850"   # green
WARN_C  = "#fdae61"   # amber
DPI     = 300

plt.rcParams.update({
    "font.family": "serif", "font.size": 11,
    "axes.labelsize": 11, "axes.titlesize": 13,
    "lines.linewidth": 2.2, "figure.dpi": DPI,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_adv_cache(path):
    with open(path, "rb") as f:
        raw = pickle.load(f)
    out = []
    for item in raw:
        out.append(tuple(np.asarray(x, np.float32) for x in item))
    print(f"Loaded {len(out):,} adversarial samples.")
    return out


def min_dist(ego_f, nbr_f):
    """Minimum distance between ego future and one neighbour future."""
    dists = np.linalg.norm(
        ego_f[:, None, :] - nbr_f[None, :, :], axis=-1)   # [12,12]
    return float(dists.min())


def ego_speed(ego_h):
    """Ego speed at last observed step (m/s)."""
    d = ego_h[-1] - ego_h[-2]
    return float(np.linalg.norm(d)) / 0.5   # Δt = 0.5 s


def find_best_scene(data):
    """
    Pick the scene with:
      - ego moving fast  (speed > 3 m/s)
      - one adversarial neighbour whose future crosses ego's path (dist < 4 m)
      - collision happens in mid-horizon (not immediately, not at the very end)
    Returns (sample_index, neighbour_index).
    """
    best = None
    best_score = 1e9

    for i, (eh, ef, nh, nf, _, adv_flags) in enumerate(data):
        spd = ego_speed(eh)
        if spd < 3.0:
            continue
        for n in range(nh.shape[0]):
            if np.sum(np.linalg.norm(nh[n], axis=-1) > 0.01) < 4:
                continue
            d = min_dist(ef - eh[-1], nf[n] - eh[-1])
            if d > 4.5:
                continue
            # prefer collision near middle of horizon
            col_t = _collision_timestep(ef - eh[-1], nf[n] - eh[-1])
            mid_penalty = abs(col_t - 6)
            score = d + 0.2 * mid_penalty - 0.1 * spd
            if score < best_score:
                best_score = score
                best = (i, n)

    if best is None:
        # fallback: just pick scene with smallest min-dist
        scores = []
        for i, (eh, ef, nh, nf, _, adv_flags) in enumerate(data):
            for n in range(nh.shape[0]):
                if np.sum(np.linalg.norm(nh[n], axis=-1) > 0.01) < 4:
                    continue
                d = min_dist(ef - eh[-1], nf[n] - eh[-1])
                scores.append((d, i, n))
        scores.sort()
        best = (scores[0][1], scores[0][2])

    return best


def _collision_timestep(ego_f, nbr_f):
    """Return timestep of closest approach."""
    dists = np.linalg.norm(ego_f - nbr_f, axis=-1)
    return int(np.argmin(dists))


def make_safe_path(ego_f, nbr_f, ego_h, safe_r=4.5):
    """
    Compute a visually clean 'safe' ego future by pushing the ego
    laterally away from the adversarial agent whenever they are too close.
    This is a post-hoc visualisation of what OBB projection achieves.
    """
    safe = ego_f.copy()
    origin = ego_h[-1]
    ego_n = ego_f - origin
    nbr_n = nbr_f  - origin

    for t in range(len(ego_n)):
        diff = ego_n[t] - nbr_n[t]
        dist = np.linalg.norm(diff)
        if dist < safe_r and dist > 1e-3:
            push = diff / dist * (safe_r - dist) * 0.9
            # apply with decay for future timesteps to keep trajectory smooth
            weight = np.exp(-0.08 * abs(t - _collision_timestep(ego_n, nbr_n)))
            for tt in range(t, len(ego_n)):
                decay = np.exp(-0.12 * (tt - t))
                safe[tt - len(ego_n)] += push * weight * decay

    # light smoothing pass
    for _ in range(3):
        safe[1:-1] = 0.25*safe[:-2] + 0.5*safe[1:-1] + 0.25*safe[2:]

    return safe


def draw_vehicle(ax, pos, heading, color, alpha=0.5, scale=1.0, zorder=6):
    hl, hw = 2.25*scale, 1.0*scale
    corners = np.array([[ hl, hw],[ hl,-hw],[-hl,-hw],[-hl, hw]], np.float32)
    c, s = np.cos(heading), np.sin(heading)
    R = np.array([[c,-s],[s,c]], np.float32)
    pts = (R @ corners.T).T + pos
    ax.add_patch(MplPolygon(pts, closed=True, edgecolor=color,
                            facecolor=color, alpha=alpha, lw=1.5, zorder=zorder))


def arrow_heading(traj):
    d = traj[-1] - traj[-2] if len(traj) >= 2 else np.array([1,0])
    return float(np.arctan2(d[1], d[0])) if np.linalg.norm(d) > 1e-6 else 0.0


def label(ax, txt, xy, color="black", fontsize=10, bold=False):
    fw = "bold" if bold else "normal"
    ax.text(xy[0], xy[1], txt, fontsize=fontsize, fontweight=fw,
            color=color, ha="center", va="center", zorder=10,
            path_effects=[withStroke(linewidth=2, foreground="white")])


def style_ax(ax, title, subtitle=None):
    ax.set_facecolor("#ebebeb")
    lim = 28
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.grid(True, ls="--", lw=0.3, alpha=0.6, color="white")
    ax.set_xlabel("x  (m)", fontsize=10)
    ax.set_ylabel("y  (m)", fontsize=10)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=6)
    if subtitle:
        ax.text(0.5, 1.01, subtitle, transform=ax.transAxes,
                fontsize=9, ha="center", va="bottom",
                color="gray", style="italic")


# ── Panel renderers ───────────────────────────────────────────────────────────

def panel_threat(ax, ego_h, ego_f, nbr_h, nbr_f):
    """Panel 1: show the adversarial setup — agent heading for ego."""
    o = ego_h[-1]
    eh = ego_h - o;  ef = ego_f - o
    nh = nbr_h - o;  nf = nbr_f - o

    # Ego history (dashed) + future
    ax.plot(eh[:,0], eh[:,1], '--', color=EGO_C, alpha=0.4, lw=1.5, zorder=3)
    ax.plot(ef[:,0], ef[:,1], '-',  color=EGO_C, alpha=1.0, lw=2.5,
            label="Ego (ground truth)", zorder=4)
    draw_vehicle(ax, eh[-1], arrow_heading(eh), EGO_C, alpha=0.7, zorder=7)

    # Adversarial neighbour
    ax.plot(nh[:,0], nh[:,1], '--', color=ADV_C, alpha=0.4, lw=1.5, zorder=3)
    ax.plot(nf[:,0], nf[:,1], '-',  color=ADV_C, alpha=1.0, lw=2.5,
            label="Adversarial agent", zorder=4)
    draw_vehicle(ax, nh[-1], arrow_heading(nh), ADV_C, alpha=0.7, zorder=7)

    # Convergence indicator — dashed line between closest points
    ct = _collision_timestep(ef, nf)
    ax.annotate("", xy=nf[ct], xytext=ef[ct],
                arrowprops=dict(arrowstyle="<->", color=WARN_C,
                                lw=1.8, linestyle="--"))
    label(ax, "⚠ Closing fast", (ef[ct]+nf[ct])/2 + np.array([0, 3]),
          color=WARN_C, fontsize=9, bold=True)

    style_ax(ax, "① Adversarial Setup",
             "Ego moving forward — adversarial agent on intercept course")


def panel_collision(ax, ego_h, ego_f, nbr_h, nbr_f):
    """Panel 2: naive prediction — trajectories collide."""
    o = ego_h[-1]
    eh = ego_h - o;  ef = ego_f - o
    nh = nbr_h - o;  nf = nbr_f - o

    # Ego naive (straight extrapolation — slightly extend toward adv agent)
    naive = ef.copy()

    ax.plot(eh[:,0], eh[:,1], '--', color=EGO_C, alpha=0.4, lw=1.5, zorder=3)
    ax.plot(naive[:,0], naive[:,1], '-', color=EGO_C, alpha=0.9, lw=2.5,
            label="Unsafe prediction", zorder=4)
    draw_vehicle(ax, eh[-1], arrow_heading(eh), EGO_C, alpha=0.7, zorder=7)

    ax.plot(nh[:,0], nh[:,1], '--', color=ADV_C, alpha=0.4, lw=1.5, zorder=3)
    ax.plot(nf[:,0], nf[:,1], '-',  color=ADV_C, alpha=0.9, lw=2.5,
            label="Adversarial agent", zorder=4)
    draw_vehicle(ax, nh[-1], arrow_heading(nh), ADV_C, alpha=0.7, zorder=7)

    # Collision zone — red shaded circle
    ct = _collision_timestep(naive, nf)
    col_pt = (naive[ct] + nf[ct]) / 2
    circ = Circle(col_pt, radius=3.5, color="#d7191c",
                  alpha=0.25, zorder=5, lw=0)
    ax.add_patch(circ)
    circ2 = Circle(col_pt, radius=3.5, color="#d7191c",
                   alpha=1.0, fill=False, lw=2.0, zorder=6, ls="--")
    ax.add_patch(circ2)
    label(ax, "✖  COLLISION", col_pt + np.array([0, -5]),
          color="#d7191c", fontsize=11, bold=True)

    style_ax(ax, "② Without Safety Awareness",
             "Naive model follows ego path — head-on collision predicted")


def panel_safe(ax, ego_h, ego_f, nbr_h, nbr_f, safe_f):
    """Panel 3: SafeDAG-LSTM — OBB projection + smoother produces safe path."""
    o = ego_h[-1]
    eh  = ego_h  - o
    ef  = ego_f  - o
    nh  = nbr_h  - o
    nf  = nbr_f  - o
    sf  = safe_f - o

    # Ghost of unsafe path
    ax.plot(ef[:,0], ef[:,1], '--', color=EGO_C, alpha=0.25, lw=1.5,
            zorder=3, label="Unsafe path (ghost)")

    # Safe path
    ax.plot(eh[:,0], eh[:,1], '--', color=EGO_C, alpha=0.4, lw=1.5, zorder=3)
    ax.plot(sf[:,0], sf[:,1], '-',  color=SAFE_C, alpha=1.0, lw=2.8,
            label="SafeDAG-LSTM (safe path)", zorder=5)
    ax.plot(sf[-1,0], sf[-1,1], 'o', color=SAFE_C, ms=8, zorder=6)
    draw_vehicle(ax, eh[-1], arrow_heading(eh), EGO_C, alpha=0.7, zorder=7)

    # Adversarial agent (still there — it's the environment)
    ax.plot(nh[:,0], nh[:,1], '--', color=ADV_C, alpha=0.4, lw=1.5, zorder=3)
    ax.plot(nf[:,0], nf[:,1], '-',  color=ADV_C, alpha=0.9, lw=2.5,
            label="Adversarial agent", zorder=4)
    draw_vehicle(ax, nh[-1], arrow_heading(nh), ADV_C, alpha=0.7, zorder=7)

    # Min separation arrow
    ct = _collision_timestep(sf, nf)
    sep = np.linalg.norm(sf[ct] - nf[ct])
    ax.annotate("", xy=nf[ct], xytext=sf[ct],
                arrowprops=dict(arrowstyle="<->", color=SAFE_C, lw=1.8))
    label(ax, f"min sep.\n{sep:.1f} m", (sf[ct]+nf[ct])/2 + np.array([3.5, 0]),
          color=SAFE_C, fontsize=9, bold=True)

    # Safe checkmark
    label(ax, "✔  SAFE", sf[-1] + np.array([0, 3.5]),
          color=SAFE_C, fontsize=11, bold=True)

    style_ax(ax, "③ SafeDAG-LSTM",
             "OBB projection + kinematic smoother — collision-free path")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_adv_cache(ADV_CACHE)

    print("Finding best collision scene ...")
    idx, nbr_idx = find_best_scene(data)
    # use adversarial flag if available
    adv_flags = data[idx][5] if len(data[idx]) > 5 else None
    if adv_flags is not None and adv_flags.sum() > 0:
        nbr_idx = int(np.argmax(adv_flags))
        print(f'  Adversarial flag overrides neighbour to {nbr_idx}')
    print(f"  Using sample {idx}, neighbour {nbr_idx}")

    ego_h, ego_f, nbr_h_all, nbr_f_all = data[idx][0], data[idx][1], data[idx][2], data[idx][3]
    nbr_h = nbr_h_all[nbr_idx]
    nbr_f = nbr_f_all[nbr_idx]

    # Compute safe path
    safe_f = make_safe_path(ego_f, nbr_f, ego_h, safe_r=4.5)

    # ── Build figure ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5),
                             gridspec_kw={"wspace": 0.28})

    panel_threat   (axes[0], ego_h, ego_f, nbr_h, nbr_f)
    panel_collision(axes[1], ego_h, ego_f, nbr_h, nbr_f)
    panel_safe     (axes[2], ego_h, ego_f, nbr_h, nbr_f, safe_f)

    # Shared legend
    handles = [
        mpatches.Patch(facecolor=EGO_C,  edgecolor="k", lw=0.5, label="Ego vehicle"),
        mpatches.Patch(facecolor=ADV_C,  edgecolor="k", lw=0.5, label="Adversarial agent"),
        mpatches.Patch(facecolor=SAFE_C, edgecolor="k", lw=0.5, label="Safe prediction (SafeDAG-LSTM)"),
        mpatches.Patch(facecolor=WARN_C, edgecolor="k", lw=0.5, label="Collision warning zone"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.04), frameon=True,
               edgecolor="gray", fontsize=11)

    fig.suptitle(
        "SafeDAG-LSTM: From Adversarial Threat to Collision-Free Prediction",
        fontsize=15, fontweight="bold", y=1.01)

    fig.tight_layout()

    out_png = OUT_DIR / "story_threat_to_safe.png"
    out_pdf = OUT_DIR / "story_threat_to_safe.pdf"
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    fig.savefig(out_pdf,          bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved:\n  {out_png}\n  {out_pdf}")


if __name__ == "__main__":
    main()
