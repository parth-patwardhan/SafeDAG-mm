"""
defence_render.py
=================
Clean, presentation-grade renderer for the defence deck.

Produces a matched pair on the SAME nuScenes scene so the story reads clearly:

  * adv_safe.mp4   — the ego on its naive course (its real recorded path)
                     drives straight into an injected adversarial neighbour
                     → COLLISION (what happens WITHOUT the safety layer).
  * clean_safe.mp4 — same scene, same neighbour, but the ego follows the
                     SafeDAG-MM selected trajectory: it smoothly steers away
                     and stays on the drivable area → SAFE.

  * advgen_3panel.mp4 — three panels, one per adversary family
                     (lane-follow / lane-change cut-in / cross-path), built
                     directly from the lane_adversarial public functions to
                     showcase good adversary insertion. Collisions are fine
                     here — the point is the insertion, not the avoidance.

No fabricated data: ego + neighbours + map come from nuScenes, the safe path
from SafeDAG-MM + the safety pipeline, the adversaries from lane_adversarial.

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, argparse, json
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Polygon as MplPolygon, FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
import imageio_ffmpeg
matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.visualization.videos_final_mm import (
    get_cam_frames, get_per_step_vehs, get_map_layers, get_tracked_neighbours,
    predict_mm, select_best_mode, draw_veh, heading,
    OBS, PRED, M, SEQ, K_MODES, CATS,
)
from src.models.safe_dag_mm import SafeDAGMM
from src.safety.hard_safety_v2 import HardSafetyProjectionV2, min_separation_metres
from src.adversarial.lane_adversarial import (
    generate_lane_adversarial, generate_lane_adversarial_no_map,
    get_nearby_lane_centerlines, sample_trajectory_on_lane,
    generate_lane_change_trajectory, score_candidate,
)
from src.training.train_final import sample_drivable_boundary

# Collision when centre distance drops below ~ one car length (boxes overlap).
COLL_R = 3.2
BG = '#0E0E12'
ROAD = '#33373F'
DRIVABLE = '#23262D'

# Global seed base; adversary sampling is reseeded per-scene from this so that a
# scene's adversary is identical no matter what else was built before it.
_SEED = 0


# ═══════════════════════════════════════════════════════════════════
# Scene building (one scene by name, mirrors the scan-loop extraction)
# ═══════════════════════════════════════════════════════════════════

def build_scene(nusc, maps, sr, model, projector, device, want_adv=True):
    log = nusc.get('log', sr['log_token'])
    loc = log['location']
    if loc not in maps:
        return None
    nm = maps[loc]

    toks, tk = [], sr['first_sample_token']
    while tk:
        toks.append(tk)
        s = nusc.get('sample', tk)
        tk = s['next'] if s['next'] else None
    if len(toks) < SEQ:
        return None

    eps = []
    for st in toks:
        s = nusc.get('sample', st)
        sd = nusc.get('sample_data', s['data']['LIDAR_TOP'])
        ep = nusc.get('ego_pose', sd['ego_pose_token'])
        eps.append(np.array(ep['translation'][:2], np.float32))

    start = max(0, len(toks) // 2 - SEQ // 2)
    if start + SEQ > len(toks):
        return None
    origin = eps[start + OBS - 1].copy()
    et = np.stack(eps[start:start + SEQ])
    eo = (et[:OBS] - origin).astype(np.float32)
    ef = (et[OBS:] - origin).astype(np.float32)
    wtoks = toks[start:start + SEQ]

    cfs = get_cam_frames(nusc, wtoks)
    pv = get_per_step_vehs(nusc, wtoks, origin)
    nbs = get_tracked_neighbours(nusc, wtoks, origin)
    rp, dp, ld, rd = get_map_layers(nm, origin)

    # deterministic per-scene adversary (independent of build order)
    digits = int(''.join(ch for ch in sr['name'] if ch.isdigit()) or 0)
    np.random.seed((_SEED * 100003 + digits) % (2 ** 31))
    try:
        adv = generate_lane_adversarial(eo, ef, nm, origin, OBS, PRED)
    except Exception:
        return None

    nb_obs = np.zeros((M, OBS, 2), np.float32)
    nb_fut = np.zeros((M, PRED, 2), np.float32)
    mask = np.zeros(M, np.float32)
    prov = np.zeros(M, np.int64)
    for i, nb in enumerate(nbs[:M - 1]):
        nb_obs[i] = nb['obs']; nb_fut[i] = nb['fut']
        if np.any(np.abs(nb['obs']) > 1e-6):
            mask[i] = 1.0
    nb_obs[M - 1, :min(adv['obs'].shape[0], OBS)] = adv['obs'][:OBS]
    nb_fut[M - 1, :min(adv['fut'].shape[0], PRED)] = adv['fut'][:PRED]
    mask[M - 1] = 1.0
    prov[M - 1] = 1

    boundary, bmask = sample_drivable_boundary(nm, origin[0], origin[1])
    raw_preds, logits = predict_mm(model, eo, nb_obs, nb_fut, mask, prov,
                                   boundary, bmask, device)
    safe, chosen_idx, all_safe, info = select_best_mode(
        raw_preds, logits, nb_fut, mask, projector, dt=0.5)

    return dict(name=sr['name'], loc=loc, nm=nm, origin=origin,
                eo=eo, ef=ef, adv=adv, nbs=nbs, pv=pv, cf=cfs,
                rp=rp, dp=dp, ld=ld, rd=rd,
                safe=safe, info=info, mask=mask, nb_fut=nb_fut)


def onroad_fraction(pts, dp):
    """Fraction of trajectory points lying inside the drivable area."""
    if not dp or len(pts) == 0:
        return 0.0
    inside = np.zeros(len(pts), bool)
    for poly in dp:
        if len(poly) >= 3:
            inside |= MplPath(poly).contains_points(pts)
    return float(inside.mean())


def pair_metrics(sc):
    """Collision (naive) vs separation (safe) for the pair scene."""
    ef, safe = sc['ef'], sc['safe']
    adv_fut = sc['adv']['fut'][:PRED]
    n = min(len(ef), len(adv_fut))
    naive_d = np.linalg.norm(ef[:n] - adv_fut[:n], axis=1)
    safe_d = np.linalg.norm(safe[:n] - adv_fut[:n], axis=1)
    naive_min = float(naive_d.min())
    safe_min = float(safe_d.min())
    coll_i = int(np.argmin(naive_d))
    dev = float(np.linalg.norm(safe[:n] - ef[:n], axis=1).max())
    onroad = onroad_fraction(safe, sc['dp'])
    ego_travel = float(np.linalg.norm(ef[-1] - sc['eo'][0]))
    # Clearance of the safe path from EVERY drawn real vehicle (incl. untracked
    # ones the projector never saw) — so the green path can't graze a parked
    # truck. Checked at matching timesteps with a small +/-1 window.
    tc = np.inf
    for i in range(n):
        for st in (OBS + i - 1, OBS + i, OBS + i + 1):
            for v in sc['pv'].get(st, []):
                tc = min(tc, float(np.hypot(safe[i, 0] - v['x'],
                                            safe[i, 1] - v['y'])))
    traffic_clear = float(tc) if np.isfinite(tc) else 99.0
    # "makes sense" score: crashes without safety, clears the adversary AND all
    # real traffic with it, stays on-road, smooth deviation, ego actually moving.
    nice = -1e9
    if (naive_min < 2.2 and safe_min >= 4.0 and ego_travel > 8
            and traffic_clear >= 4.5):
        nice = (onroad * 120 - abs(dev - 6.0) * 4.0
                + min(safe_min, 8.0) * 2.0 + min(traffic_clear, 10.0) * 3.0)
    return dict(naive_min=naive_min, safe_min=safe_min, coll_step=coll_i,
                dev=dev, collides=naive_min < COLL_R, safe_ok=safe_min >= 4.0,
                onroad=onroad, ego_travel=ego_travel,
                traffic_clear=traffic_clear, nice=nice)


# ═══════════════════════════════════════════════════════════════════
# BEV drawing
# ═══════════════════════════════════════════════════════════════════

def _draw_map(ax, sc, xl, yl):
    ax.set_facecolor(BG)
    for p in sc['dp']:
        ax.add_patch(MplPolygon(p, closed=True, fc=DRIVABLE, ec='none', zorder=0))
    for p in sc['rp']:
        ax.add_patch(MplPolygon(p, closed=True, fc=ROAD, ec='#3E434C',
                                lw=0.6, alpha=0.98, zorder=1))
    for d in sc['rd']:
        ax.plot(d[:, 0], d[:, 1], '-', color='#F4C430', lw=1.4, alpha=0.55, zorder=2)
    for l in sc['ld']:
        ax.plot(l[:, 0], l[:, 1], color='#8A9099', lw=0.9, alpha=0.5,
                zorder=2, linestyle=(0, (6, 6)))
    ax.set_xlim(xl); ax.set_ylim(yl); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color('#33373F')


def _scale_bar(ax, xl, yl):
    x0 = xl[0] + (xl[1] - xl[0]) * 0.04
    y0 = yl[0] + (yl[1] - yl[0]) * 0.05
    ax.plot([x0, x0 + 10], [y0, y0], '-', color='white', lw=2.2, zorder=30)
    ax.text(x0 + 5, y0 + (yl[1] - yl[0]) * 0.012, '10 m', color='white',
            fontsize=11, ha='center', zorder=30)


def render_pair_video(sc, mode, opath, fps=3):
    """mode: 'adv' (naive path -> crash) or 'clean' (safe path -> avoid)."""
    ef, eo, safe = sc['ef'], sc['eo'], sc['safe']
    efull = np.concatenate([eo, ef])
    safe_full = np.concatenate([eo, safe])
    adv_full = np.concatenate([sc['adv']['obs'], sc['adv']['fut']])
    m = pair_metrics(sc)

    ego_path = efull if mode == 'adv' else safe_full

    allpts = np.concatenate([efull, safe_full, adv_full])
    allpts = allpts[np.any(np.abs(allpts) > 1e-6, axis=1)]
    mg = 14
    xl = (allpts[:, 0].min() - mg, allpts[:, 0].max() + mg)
    yl = (allpts[:, 1].min() - mg, allpts[:, 1].max() + mg)
    # keep aspect pleasant
    if (xl[1] - xl[0]) < (yl[1] - yl[0]):
        c = (xl[0] + xl[1]) / 2; h = (yl[1] - yl[0]) / 2
        xl = (c - h, c + h)

    fig = plt.figure(figsize=(19, 9))
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.04,
                          left=0.01, right=0.99, top=0.90, bottom=0.03)
    axc = fig.add_subplot(gs[0]); axb = fig.add_subplot(gs[1])

    is_adv = mode == 'adv'
    accent = '#FF3B4E' if is_adv else '#00E676'
    title = ('WITHOUT SafeDAG-MM  —  ego follows its normal path into the adversary'
             if is_adv else
             'WITH SafeDAG-MM  —  ego steers clear of the adversary, stays on-road')
    fig.text(0.5, 0.955, title, ha='center', va='center', color=accent,
             fontsize=19, fontweight='bold')
    fig.text(0.5, 0.917, f"nuScenes {sc['name']}  ·  {sc['loc']}",
             ha='center', va='center', color='#9AA0A8', fontsize=12)

    def frame(st):
        # ---------- CAM ----------
        axc.clear(); axc.set_facecolor('#000')
        axc.set_xticks([]); axc.set_yticks([])
        for sp in axc.spines.values():
            sp.set_color('#33373F')
        cf = sc['cf'][st] if st < len(sc['cf']) else None
        if cf is not None:
            try:
                axc.imshow(Image.open(cf))
            except Exception:
                cf = None
        if cf is None:
            axc.text(0.5, 0.5, 'no camera', color='#555', ha='center',
                     va='center', transform=axc.transAxes, fontsize=14)
        ph = 'observing' if st < OBS else 'reacting'
        axc.set_title(f'CAM_FRONT   t = {st*0.5:.1f} s  ({ph})',
                      color='#DDE1E6', fontsize=13, pad=8, fontweight='bold')

        # ---------- BEV ----------
        axb.clear()
        _draw_map(axb, sc, xl, yl)

        # dim real neighbours for context
        for v in sc['pv'].get(st, []):
            draw_veh(axb, v['x'], v['y'], v['h'], '#5A6069',
                     w=v['w'], l=v['l'], a=0.5, z=4, ec='#727783')

        ip = st >= OBS
        # planned path ahead (faint)
        if is_adv:
            axb.plot(efull[OBS:, 0], efull[OBS:, 1], '--', color='#FF8A80',
                     lw=2.0, alpha=0.35, zorder=5)
        else:
            axb.plot(safe_full[OBS:, 0], safe_full[OBS:, 1], '-', color=accent,
                     lw=3.0, alpha=0.30, zorder=5)

        # adversary trail + body
        t2 = max(0, st - 5)
        axb.plot(adv_full[t2:st + 1, 0], adv_full[t2:st + 1, 1], '-',
                 color='#FF3B4E', lw=3.0, alpha=0.9, zorder=7)
        if st < len(adv_full):
            ah = heading(adv_full[max(0, st - 1)], adv_full[st]) if st > 0 else 0
            draw_veh(axb, adv_full[st, 0], adv_full[st, 1], ah, '#FF3B4E',
                     w=2.0, l=4.6, z=11, ec='#FFB3BA')

        # ego trail + body
        tr = max(0, st - 6)
        ecol = '#FF6D3B' if is_adv else accent
        axb.plot(ego_path[tr:st + 1, 0], ego_path[tr:st + 1, 1], '-',
                 color=('#4FC3F7' if not ip else ecol), lw=3.2, alpha=0.9, zorder=8)
        if st < len(ego_path):
            eh = heading(ego_path[max(0, st - 1)], ego_path[st]) if st > 0 else 0
            draw_veh(axb, ego_path[st, 0], ego_path[st, 1], eh, '#2E9BFF',
                     w=2.0, l=4.6, z=12, ec='white')

        # collision flash (adv only)
        crashed = is_adv and ip and st >= (OBS + m['coll_step']) and m['collides']
        if crashed:
            cx, cy = adv_full[OBS + m['coll_step']]
            axb.scatter([cx], [cy], s=1600, marker='*', color='#FFD200',
                        edgecolor='#FF3B4E', linewidth=2, zorder=15)
            axb.text(cx, cy + (yl[1]-yl[0])*0.05, 'COLLISION', color='#FFD200',
                     fontsize=17, fontweight='bold', ha='center', zorder=16,
                     bbox=dict(boxstyle='round,pad=0.3', fc='#3A0000',
                               ec='#FF3B4E', lw=2))

        _scale_bar(axb, xl, yl)

        # HUD status box (bottom-right)
        hx = xl[1] - (xl[1]-xl[0])*0.03
        hy = yl[0] + (yl[1]-yl[0])*0.05
        if is_adv:
            msg = 'COLLISION' if crashed else 'ON COLLISION COURSE'
            sep = f"gap to adversary: {m['naive_min']:.1f} m"
            box = '#3A0000'
        else:
            msg = 'SAFE  —  collision avoided'
            sep = f"min separation: {m['safe_min']:.1f} m  (radius 4.0 m)"
            box = '#052611'
        axb.text(hx, hy + (yl[1]-yl[0])*0.055, msg, color=accent, fontsize=16,
                 fontweight='bold', ha='right', zorder=30,
                 bbox=dict(boxstyle='round,pad=0.35', fc=box, ec=accent, lw=2))
        axb.text(hx, hy, sep, color='#DDE1E6', fontsize=12, ha='right',
                 zorder=30, fontfamily='monospace')

        # legend
        items = [
            Line2D([0], [0], color='#2E9BFF', lw=4, label='Ego (autonomous car)'),
            Line2D([0], [0], color='#FF3B4E', lw=4, label='Injected adversary'),
        ]
        if not is_adv:
            items.append(Line2D([0], [0], color=accent, lw=4,
                                label='SafeDAG-MM safe path'))
        leg = axb.legend(handles=items, loc='upper left', fontsize=12,
                         framealpha=0.9, facecolor='#16181D', edgecolor='#33373F')
        for t in leg.get_texts():
            t.set_color('white')
        return []

    an = animation.FuncAnimation(fig, frame, frames=SEQ, interval=1000//fps)
    wr = animation.FFMpegWriter(fps=fps, bitrate=6000,
                                extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p'])
    an.save(opath, writer=wr, dpi=110)
    plt.close(fig)
    print(f"  saved {opath}")


def save_pair_preview(sc, opath):
    """Single side-by-side still (naive crash vs safe) for quick review."""
    m = pair_metrics(sc)
    eo, ef, safe = sc['eo'], sc['ef'], sc['safe']
    efull = np.concatenate([eo, ef]); safe_full = np.concatenate([eo, safe])
    adv_full = np.concatenate([sc['adv']['obs'], sc['adv']['fut']])
    allpts = np.concatenate([efull, safe_full, adv_full])
    allpts = allpts[np.any(np.abs(allpts) > 1e-6, axis=1)]
    mg = 14
    xl = (allpts[:, 0].min()-mg, allpts[:, 0].max()+mg)
    yl = (allpts[:, 1].min()-mg, allpts[:, 1].max()+mg)

    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    fig.patch.set_facecolor(BG)
    st = OBS + m['coll_step']
    for ax, is_adv in zip(axes, [True, False]):
        _draw_map(ax, sc, xl, yl)
        accent = '#FF3B4E' if is_adv else '#00E676'
        for v in sc['pv'].get(min(st, SEQ-1), []):
            draw_veh(ax, v['x'], v['y'], v['h'], '#5A6069', w=v['w'], l=v['l'],
                     a=0.5, z=4, ec='#727783')
        ax.plot(adv_full[:, 0], adv_full[:, 1], '-', color='#FF3B4E', lw=2.5, alpha=0.8, zorder=6)
        path = efull if is_adv else safe_full
        ax.plot(path[OBS:, 0], path[OBS:, 1], '-' if not is_adv else '--',
                color=accent, lw=3, alpha=0.8, zorder=7)
        draw_veh(ax, path[st, 0], path[st, 1], heading(path[st-1], path[st]),
                 '#2E9BFF', w=2, l=4.6, z=12, ec='white')
        draw_veh(ax, adv_full[st, 0], adv_full[st, 1],
                 heading(adv_full[st-1], adv_full[st]), '#FF3B4E', w=2, l=4.6, z=11, ec='#FFB3BA')
        ax.set_title('WITHOUT SafeDAG (crash)' if is_adv else 'WITH SafeDAG (safe)',
                     color=accent, fontsize=16, fontweight='bold')
    fig.suptitle(f"{sc['name']}  naive_min={m['naive_min']:.1f}m  safe_min={m['safe_min']:.1f}m  dev={m['dev']:.1f}m",
                 color='white', fontsize=13)
    fig.savefig(opath, dpi=80, facecolor=BG, bbox_inches='tight')
    plt.close(fig)
    print(f"  preview {opath}  naive_min={m['naive_min']:.1f} safe_min={m['safe_min']:.1f} dev={m['dev']:.1f}")


# ═══════════════════════════════════════════════════════════════════
# 3-panel adversary families (built directly from lane_adversarial fns)
# ═══════════════════════════════════════════════════════════════════

FAMILY_LABEL = {
    'lane_follow': 'Lane-follow (tailgating)',
    'lane_change': 'Lane-change / cut-in',
    'perturbation': 'Lane perturbation',
}


def make_family_adv(sc, family):
    """Construct the most-threatening adversary of a given family for a scene,
    using only the public lane_adversarial helpers (no generator edits)."""
    ef = sc['ef']

    # Family 3: lane/template perturbation — take a REAL neighbour's (smooth)
    # trajectory and perturb it continuously toward the ego so it becomes a
    # threat, while keeping physically-plausible, jump-free motion. This is the
    # smooth form of the template_perturbation manoeuvre (no teleporting
    # speed-up/mirror variants).
    if family == 'perturbation':
        best = None  # (min_dist, obs, fut)
        for nb in sc['nbs']:
            full = np.concatenate([nb['obs'], nb['fut']]).astype(np.float32)
            if not np.any(np.abs(nb['fut']) > 1e-6):
                continue
            if np.linalg.norm(full[-1] - full[0]) < 4.0:  # must be moving
                continue
            mid = PRED // 2
            shift = (ef[mid] - full[OBS + mid]) * 0.9
            # smooth 0->1 ramp: keep the entry (obs) near the real track, pull the
            # future in toward the ego. Cosine ramp => C1-continuous, no jumps.
            T = len(full)
            fr = np.clip((np.arange(T) - OBS // 2) / (T - 1 - OBS // 2), 0, 1)
            ramp = (0.5 * (1 - np.cos(np.pi * fr)))[:, None]
            pert = full + ramp * shift
            step = float(np.linalg.norm(np.diff(pert, axis=0), axis=1).max())
            if step > 7.0:  # reject anything that still moves implausibly fast
                continue
            d = score_candidate(ef, pert[OBS:])
            if best is None or d < best[0]:
                best = (d, pert[:OBS], pert[OBS:])
        if best is None:
            return None
        d, o, f = best
        return {'obs': o.astype(np.float32), 'fut': f.astype(np.float32),
                'min_dist': float(d), 'type': 'perturbation'}

    nm, origin = sc['nm'], sc['origin']
    lanes = get_nearby_lane_centerlines(nm, origin[0], origin[1], radius=60.0)
    if not lanes:
        return None
    best = None  # (rank, obs, fut)
    ego_head = ef[-1] - ef[0]
    ego_norm = np.linalg.norm(ego_head) + 1e-6

    if family == 'lane_follow':
        for lane in lanes:
            for speed in [3.0, 5.0, 7.0, 9.0, 11.0]:
                for sf in [0.0, 0.25, 0.5, 0.75]:
                    r = sample_trajectory_on_lane(
                        lane, speed, 0.5, PRED, OBS,
                        start_fraction=sf, direction=1)
                    if r is None:
                        continue
                    obs, fut = r
                    d = score_candidate(ef, fut)
                    ah = fut[-1] - fut[0]
                    cos = float(np.dot(ego_head, ah) /
                                (ego_norm * (np.linalg.norm(ah) + 1e-6)))
                    rank = d + max(0.0, -cos) * 4.0  # prefer same-direction, close
                    if best is None or rank < best[0]:
                        best = (rank, obs, fut)

    elif family == 'lane_change':
        for i in range(len(lanes)):
            for j in range(len(lanes)):
                if i == j:
                    continue
                mi = lanes[i][len(lanes[i]) // 2]
                mj = lanes[j][len(lanes[j]) // 2]
                if 2.0 < float(np.linalg.norm(mi - mj)) < 8.0:
                    for speed in [5.0, 8.0]:
                        for ms, me in [(0.2, 0.5), (0.3, 0.6), (0.4, 0.7)]:
                            r = generate_lane_change_trajectory(
                                lanes[i], lanes[j], speed, 0.5, PRED, OBS, ms, me)
                            if r is None:
                                continue
                            obs, fut = r
                            d = score_candidate(ef, fut)
                            if best is None or d < best[0]:
                                best = (d, obs, fut)

    if best is None:
        return None
    _, obs, fut = best
    return {'obs': obs.astype(np.float32), 'fut': fut.astype(np.float32),
            'min_dist': float(score_candidate(ef, fut)), 'type': family}


def _draw_adv_panel(ax, sc, P, st):
    xl, yl = P['xl'], P['yl']
    _draw_map(ax, sc, xl, yl)
    for v in sc['pv'].get(st, []):
        draw_veh(ax, v['x'], v['y'], v['h'], '#5A6069',
                 w=v['w'], l=v['l'], a=0.5, z=4, ec='#727783')
    efull, adv_full = P['efull'], P['adv_full']
    ax.plot(efull[OBS:, 0], efull[OBS:, 1], '--', color='#8FCAFF',
            lw=1.6, alpha=0.3, zorder=5)
    t2 = max(0, st - 5)
    ax.plot(adv_full[t2:st + 1, 0], adv_full[t2:st + 1, 1], '-',
            color='#FF3B4E', lw=3.2, alpha=0.9, zorder=7)
    if st < len(adv_full):
        ah = heading(adv_full[max(0, st - 1)], adv_full[st]) if st > 0 else 0
        draw_veh(ax, adv_full[st, 0], adv_full[st, 1], ah, '#FF3B4E',
                 w=2, l=4.6, z=11, ec='#FFB3BA')
    tr = max(0, st - 6)
    ax.plot(efull[tr:st + 1, 0], efull[tr:st + 1, 1], '-', color='#4FC3F7',
            lw=3.0, alpha=0.9, zorder=8)
    if st < len(efull):
        eh = heading(efull[max(0, st - 1)], efull[st]) if st > 0 else 0
        draw_veh(ax, efull[st, 0], efull[st, 1], eh, '#2E9BFF',
                 w=2, l=4.6, z=12, ec='white')
    _scale_bar(ax, xl, yl)
    ax.set_title(P['label'], color='#FF6D3B', fontsize=17, fontweight='bold', pad=8)


def render_families_3panel(triples, opath, fps=3):
    panels = []
    for (sc, adv, label) in triples:
        efull = np.concatenate([sc['eo'], sc['ef']])
        adv_full = np.concatenate([adv['obs'][:OBS], adv['fut'][:PRED]])
        n = min(len(sc['ef']), PRED)
        d = np.linalg.norm(sc['ef'][:n] - adv['fut'][:n], axis=1)
        allp = np.concatenate([efull, adv_full])
        allp = allp[np.any(np.abs(allp) > 1e-6, axis=1)]
        mg = 12
        xl = (allp[:, 0].min() - mg, allp[:, 0].max() + mg)
        yl = (allp[:, 1].min() - mg, allp[:, 1].max() + mg)
        # force a common panel aspect so all three cells fill equally (aligned heights)
        A = 1.09
        cw, ch = xl[1] - xl[0], yl[1] - yl[0]
        if cw / ch < A:
            need = A * ch; cx = (xl[0] + xl[1]) / 2
            xl = (cx - need / 2, cx + need / 2)
        else:
            need = cw / A; cy = (yl[0] + yl[1]) / 2
            yl = (cy - need / 2, cy + need / 2)
        panels.append(dict(sc=sc, efull=efull, adv_full=adv_full,
                           coll_step=int(np.argmin(d)),
                           collides=bool(d.min() < COLL_R),
                           xl=xl, yl=yl, label=label))

    fig = plt.figure(figsize=(24, 8.8))
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(1, 3, wspace=0.03, left=0.004, right=0.996,
                          top=0.85, bottom=0.02)
    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    fig.text(0.5, 0.955,
             'Adversarial insertion across three families  —  SafeDAG-MM attack generator',
             ha='center', color='#EDEFF2', fontsize=21, fontweight='bold')
    fig.text(0.5, 0.905,
             'red = injected adversary       blue = ego on its normal path',
             ha='center', color='#9AA0A8', fontsize=13)

    def frame(st):
        for ax, P in zip(axes, panels):
            ax.clear()
            _draw_adv_panel(ax, P['sc'], P, st)
        return []

    an = animation.FuncAnimation(fig, frame, frames=SEQ, interval=1000 // fps)
    wr = animation.FFMpegWriter(fps=fps, bitrate=6000,
                                extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p'])
    an.save(opath, writer=wr, dpi=100)
    plt.close(fig)
    print(f"  saved {opath}")


def build_family_triples(cands):
    families = ['lane_follow', 'lane_change', 'perturbation']
    options = {f: [] for f in families}
    for sc in cands:
        for f in families:
            adv = make_family_adv(sc, f)
            if adv is not None and adv['min_dist'] < 12.0:
                options[f].append((adv['min_dist'], sc, adv))
    for f in families:
        options[f].sort(key=lambda x: x[0])
        print(f"  family {f}: "
              + ', '.join(f"{sc['name']}({d:.1f})" for d, sc, _ in options[f][:5]))

    used, triples = set(), []
    for f in families:
        chosen = None
        for d, sc, adv in options[f]:
            if sc['name'] not in used:
                chosen = (sc, adv); used.add(sc['name']); break
        if chosen is None and options[f]:
            d, sc, adv = options[f][0]
            chosen = (sc, adv)
        if chosen is not None:
            sc, adv = chosen
            triples.append((sc, adv, f"{FAMILY_LABEL[f]}  -  {sc['name']}"))
    return triples


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def load_all(args):
    device = torch.device('cpu')
    print(f"Device: {device}")
    ckpt = args.checkpoint or os.path.join(
        PROJECT_ROOT, 'checkpoints', 'final_mm_nuscenes', 'safedag_mm.pt')
    model = SafeDAGMM(hidden_dim=128, num_modes=K_MODES).to(device)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    model.load_state_dict(state, strict=False); model.eval()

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
    projector = HardSafetyProjectionV2(safety_radius=args.safety_radius,
                                       max_iters=40, shift_step=0.3)
    return device, model, nusc, maps, projector


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--data_root', default='/data/public/Nuscenes/v1.0-trainval')
    pa.add_argument('--version', default='v1.0-trainval')
    pa.add_argument('--checkpoint', default=None)
    pa.add_argument('--safety_radius', type=float, default=4.0)
    pa.add_argument('--pair_scene', default=None,
                    help='scene name for the clean/adv pair')
    pa.add_argument('--pick', default=None,
                    help='comma-sep scene names to preview-score for pair selection')
    pa.add_argument('--out_dir', default=os.path.join(
        PROJECT_ROOT, 'outputs', 'defence_videos'))
    pa.add_argument('--preview', action='store_true')
    pa.add_argument('--families', action='store_true',
                    help='also render the 3-panel adversary-families video')
    pa.add_argument('--family_scenes',
                    default='scene-0045,scene-0120,scene-0068,scene-0070,'
                            'scene-0200,scene-0300,scene-0250,scene-0167',
                    help='candidate scenes to draw family adversaries from')
    pa.add_argument('--scan_pairs', type=int, default=0,
                    help='scan up to N scenes and rank them for the pair by the '
                         '"makes sense" score (on-road, smooth, crash->clear)')
    pa.add_argument('--seed', type=int, default=0,
                    help='seed numpy RNG for reproducible adversary sampling')
    args = pa.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    global _SEED
    _SEED = args.seed if args.seed is not None else 0

    device, model, nusc, maps, projector = load_all(args)
    scene_by_name = {s['name']: s for s in nusc.scene}

    if args.scan_pairs:
        prev_dir = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures', '_pair_scan')
        os.makedirs(prev_dir, exist_ok=True)
        ranked = []
        for sr in nusc.scene:
            if len(ranked) >= args.scan_pairs:
                break
            sc = build_scene(nusc, maps, sr, model, projector, device)
            if sc is None:
                continue
            m = pair_metrics(sc)
            ranked.append((m['nice'], sc, m))
            if m['nice'] > -1e8:
                print(f"  {sc['name']}: nice={m['nice']:6.1f} onroad={m['onroad']:.2f} "
                      f"dev={m['dev']:.1f} naive={m['naive_min']:.1f} safe={m['safe_min']:.1f}")
        ranked.sort(key=lambda x: x[0], reverse=True)
        print("\n=== TOP PAIR CANDIDATES ===")
        for nice, sc, m in ranked[:12]:
            print(f"  {sc['name']}: nice={nice:6.1f} onroad={m['onroad']:.2f} "
                  f"dev={m['dev']:.1f} naive={m['naive_min']:.1f} "
                  f"safe={m['safe_min']:.1f} traffic_clear={m['traffic_clear']:.1f}")
            save_pair_preview(sc, os.path.join(prev_dir, f'{sc["name"]}.png'))
        return

    names = []
    if args.pick:
        names = [n.strip() for n in args.pick.split(',') if n.strip()]
    elif args.pair_scene:
        names = [args.pair_scene]

    built = {}
    for nm in names:
        if nm not in scene_by_name:
            print(f"  [warn] unknown scene {nm}"); continue
        sc = build_scene(nusc, maps, scene_by_name[nm], model, projector, device)
        if sc is None:
            print(f"  [warn] could not build {nm}"); continue
        built[nm] = sc
        m = pair_metrics(sc)
        print(f"  {nm}: naive_min={m['naive_min']:.2f}  safe_min={m['safe_min']:.2f}  "
              f"dev={m['dev']:.2f}  collides={m['collides']}  safe_ok={m['safe_ok']}")
        if args.preview or args.pick:
            save_pair_preview(sc, os.path.join(
                PROJECT_ROOT, 'outputs', 'thesis_figures', '_pair_preview',
                f'{nm}.png'))

    if args.preview or args.pick:
        return

    if args.pair_scene and args.pair_scene in built:
        sc = built[args.pair_scene]
        render_pair_video(sc, 'adv', os.path.join(args.out_dir, 'adv_safe.mp4'))
        render_pair_video(sc, 'clean', os.path.join(args.out_dir, 'clean_safe.mp4'))
        print("Pair done.")

    if args.families:
        print("Building family adversaries...")
        cands = []
        for nm in [s.strip() for s in args.family_scenes.split(',') if s.strip()]:
            if nm not in scene_by_name:
                continue
            sc = built.get(nm) or build_scene(
                nusc, maps, scene_by_name[nm], model, projector, device)
            if sc is not None:
                cands.append(sc)
        triples = build_family_triples(cands)
        if len(triples) == 3:
            render_families_3panel(
                triples, os.path.join(args.out_dir, 'advgen_3panel.mp4'))
        else:
            print(f"  [warn] only {len(triples)} families available; not rendering")


if __name__ == '__main__':
    main()
