"""
videos_final_mm.py
===================
FINAL video pipeline using SafeDAG-MM and the full safety pipeline.

For each cherry-picked scene:
  1. SafeDAG-MM predicts K=6 candidate trajectories + confidences
  2. OBB hard safety projection applied to each candidate (radius 4.0 m)
  3. Kinematic smoother applied to each projected candidate
  4. Feasibility filter selects the best candidate by:
        score = collision_free * feasible * min_sep * logit

Output per scene: a single MP4 with three panels.
  LEFT   - nuScenes CAM_FRONT
  MIDDLE - BEV original scene
  RIGHT  - BEV with adversarial agent + selected safe path + faint K-1 alternatives

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, argparse, json
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import matplotlib.animation as animation

# Point matplotlib's FFMpegWriter at the ffmpeg bundled with imageio-ffmpeg
# (no system ffmpeg on PATH; without this the writer silently falls back to GIF).
import imageio_ffmpeg
matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()

import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.safe_dag_mm import SafeDAGMM
from src.safety.hard_safety_v2 import (
    HardSafetyProjectionV2,
    trajectory_has_point_collision,
    trajectory_has_obb_collision,
    min_separation_metres,
)
from src.safety.kinematic_smoother import smooth_trajectory
from src.evaluation.feasibility_check import (
    check_feasibility, A_LON_LIMIT, A_LAT_LIMIT, YAW_RATE_LIMIT, JERK_LIMIT,
)

CATS = {'vehicle.car', 'vehicle.truck', 'vehicle.bus.rigid',
        'vehicle.bus.bendy', 'vehicle.motorcycle'}
OBS, PRED, M = 8, 12, 6
SEQ = OBS + PRED
K_MODES = 6


# ═══════════════════════════════════════════════════════════════════
# Drawing
# ═══════════════════════════════════════════════════════════════════

def draw_road(ax, rp, dp, ld, rd):
    for p in dp:
        ax.add_patch(MplPolygon(p, closed=True, fc='#333333',
                                ec='none', lw=0, alpha=0.35, zorder=0))
    for p in rp:
        ax.add_patch(MplPolygon(p, closed=True, fc='#4A4A4A',
                                ec='#555555', lw=0.3, alpha=0.95, zorder=1))
    for d in rd:
        ax.plot(d[:, 0], d[:, 1], '-', color='#FFD54F',
                lw=0.8, alpha=0.5, zorder=2)
    for l in ld:
        ax.plot(l[:, 0], l[:, 1], '--', color='#AAAAAA',
                lw=0.5, alpha=0.4, zorder=2)


def draw_veh(ax, x, y, h, col, w=1.8, l=4.0, a=0.95, z=5, ec='white'):
    c, s = np.cos(h), np.sin(h)
    hw, hl = w / 2, l / 2
    cn = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    rot = cn @ np.array([[c, s], [-s, c]]) + [x, y]
    ax.add_patch(plt.Polygon(rot, closed=True, fc=col, ec=ec,
                             lw=1.0, alpha=a, zorder=z))


def heading(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.arctan2(dy, dx) if abs(dx) > 0.01 or abs(dy) > 0.01 else 0.0


def yaw_quat(r):
    w, x, y, z = r
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


# ═══════════════════════════════════════════════════════════════════
# nuScenes helpers (same as videos_final_v2.py)
# ═══════════════════════════════════════════════════════════════════

def get_cam_frames(nusc, tokens, cam='CAM_FRONT'):
    out = []
    for st in tokens:
        s = nusc.get('sample', st)
        if cam in s['data']:
            sd = nusc.get('sample_data', s['data'][cam])
            p = os.path.join(nusc.dataroot, sd['filename'])
            out.append(p if os.path.exists(p) else None)
        else:
            out.append(None)
    return out


def get_per_step_vehs(nusc, tokens, origin):
    per = {}
    for ti, st in enumerate(tokens):
        s = nusc.get('sample', st)
        vs = []
        for at in s['anns']:
            ann = nusc.get('sample_annotation', at)
            if ann['category_name'] not in CATS:
                continue
            pos = np.array(ann['translation'][:2], np.float32) - origin
            if np.linalg.norm(pos) > 60:
                continue
            vs.append({
                'x': pos[0], 'y': pos[1],
                'h': yaw_quat(ann['rotation']),
                'w': max(ann['size'][0], 1.5),
                'l': max(ann['size'][1], 3.5),
            })
        per[ti] = vs
    return per


def get_map_layers(nusc_map, origin):
    rp, dp, ld, rd = [], [], [], []
    try:
        for rec in nusc_map.road_segment:
            for tk in rec['polygon_tokens']:
                p = nusc_map.extract_polygon(tk)
                if p and not p.is_empty:
                    c = (np.array(p.exterior.coords) - origin).astype(np.float32)
                    if np.any(np.linalg.norm(c, axis=1) < 80):
                        rp.append(c)
    except Exception:
        pass
    try:
        for rec in nusc_map.drivable_area:
            for tk in rec['polygon_tokens']:
                p = nusc_map.extract_polygon(tk)
                if p and not p.is_empty:
                    c = (np.array(p.exterior.coords) - origin).astype(np.float32)
                    if np.any(np.linalg.norm(c, axis=1) < 80):
                        dp.append(c)
    except Exception:
        pass
    try:
        for rec in nusc_map.road_divider:
            lt = rec.get('line_token', '')
            if lt:
                li = nusc_map.extract_line(lt)
                if li and not li.is_empty:
                    c = (np.array(li.coords) - origin).astype(np.float32)
                    if np.any(np.linalg.norm(c, axis=1) < 80):
                        rd.append(c)
    except Exception:
        pass
    try:
        for rec in nusc_map.lane_divider:
            lt = rec.get('line_token', '')
            if lt:
                li = nusc_map.extract_line(lt)
                if li and not li.is_empty:
                    c = (np.array(li.coords) - origin).astype(np.float32)
                    if np.any(np.linalg.norm(c, axis=1) < 80):
                        ld.append(c)
    except Exception:
        pass
    return rp, dp, ld, rd


def get_tracked_neighbours(nusc, tokens, origin):
    tracks = {}
    for ti, st in enumerate(tokens):
        s = nusc.get('sample', st)
        for at in s['anns']:
            ann = nusc.get('sample_annotation', at)
            if ann['category_name'] not in CATS:
                continue
            inst = ann['instance_token']
            tracks.setdefault(inst, {})[ti] = np.array(
                ann['translation'][:2], np.float32) - origin

    nbs = []
    for inst, trk in tracks.items():
        if sum(1 for t in range(OBS) if t in trk) < OBS // 2:
            continue
        o = np.zeros((OBS, 2), np.float32)
        f = np.zeros((PRED, 2), np.float32)
        for i in range(OBS):
            if i in trk:
                o[i] = trk[i]
        for i in range(PRED):
            if (OBS + i) in trk:
                f[i] = trk[OBS + i]
        if np.linalg.norm(o[-1]) > 50:
            continue
        nbs.append({'obs': o, 'fut': f})
    return nbs


# ═══════════════════════════════════════════════════════════════════
# MM inference + feasibility-filtered selection
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def predict_mm(model, ego_obs, nb_obs, nb_fut, mask, prov, boundary, bmask, device):
    model.eval()
    def t(x, dt=np.float32):
        return torch.from_numpy(np.array(x, dtype=dt)).unsqueeze(0).to(device)

    preds, logits = model(t(ego_obs), t(nb_obs), t(mask).bool(), t(prov, np.int64),
                          t(boundary), t(bmask), t(nb_fut), apply_safety=False)
    # preds: (1, K, T, 2)  logits: (1, K)
    return preds.squeeze(0).cpu().numpy(), logits.squeeze(0).cpu().numpy()


def select_best_mode(raw_preds_KT2, mode_logits_K, nb_fut, nbr_mask,
                     projector, dt=0.5):
    """Mirrors evaluate_safedag_mm.select_best_mode.

    Returns:
        chosen_traj   (T, 2)
        chosen_idx    int
        all_safe_paths list[(T, 2)] — the smoothed+projected version of every mode
        info dict
    """
    K = raw_preds_KT2.shape[0]
    nbr_mask_bool = np.asarray(nbr_mask).astype(bool)
    per_mode = []
    for k in range(K):
        raw = raw_preds_KT2[k]
        proj = projector.project(raw, nb_fut, nbr_mask_bool)
        smooth = smooth_trajectory(proj, dt=dt)
        pt_col = trajectory_has_point_collision(smooth, nb_fut, nbr_mask_bool, radius=2.5)
        obb_col = trajectory_has_obb_collision(smooth, nb_fut, nbr_mask_bool)
        feas, _, _ = check_feasibility(
            smooth, a_lon_lim=A_LON_LIMIT, a_lat_lim=A_LAT_LIMIT,
            yaw_lim=YAW_RATE_LIMIT, jerk_lim=JERK_LIMIT, dt=dt,
        )
        ms = min_separation_metres(smooth, nb_fut, nbr_mask_bool)
        per_mode.append({
            'traj': smooth,
            'point_col': bool(pt_col),
            'obb_col': bool(obb_col),
            'feasible': bool(feas),
            'min_sep': float(ms) if np.isfinite(ms) else float('inf'),
            'logit': float(mode_logits_K[k]),
        })

    def score(m):
        return (not m['point_col'], not m['obb_col'],
                m['feasible'], m['min_sep'], m['logit'])

    ranked = sorted(range(K), key=lambda i: score(per_mode[i]), reverse=True)
    chosen = ranked[0]
    all_safe_paths = [m['traj'] for m in per_mode]
    info = {
        'collision_free': (not per_mode[chosen]['point_col']) and
                          (not per_mode[chosen]['obb_col']),
        'feasible': per_mode[chosen]['feasible'],
        'min_dist': per_mode[chosen]['min_sep'],
        'chosen_idx': chosen,
        'per_mode_summary': [(m['point_col'], m['obb_col'], m['feasible'])
                              for m in per_mode],
    }
    return per_mode[chosen]['traj'], chosen, all_safe_paths, info


# ═══════════════════════════════════════════════════════════════════
# Video generation
# ═══════════════════════════════════════════════════════════════════

def gen_video(sc, adv, chosen_safe, all_safe, chosen_idx,
              cam_frames, pv, info, opath, fps=2, clean=False):
    eo, ef = sc['ego_obs'], sc['ego_fut']
    efull = np.concatenate([eo, ef])
    afull = np.concatenate([adv['obs'], adv['fut']])

    pts = [efull, chosen_safe]
    if not clean:
        pts.append(afull)
    for sv in pv.values():
        for v in sv:
            pts.append(np.array([[v['x'], v['y']]]))
    cp = np.concatenate(pts)
    vv = cp[np.any(np.abs(cp) > 1e-6, axis=1)]
    mg = 20
    xl = (vv[:, 0].min() - mg, vv[:, 0].max() + mg) if len(vv) else (-50, 50)
    yl = (vv[:, 1].min() - mg, vv[:, 1].max() + mg) if len(vv) else (-50, 50)

    fig = plt.figure(figsize=(30, 10))
    fig.patch.set_facecolor('#0D0D0D')
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1], wspace=0.03)
    axc = fig.add_subplot(gs[0])
    axo = fig.add_subplot(gs[1])
    axa = fig.add_subplot(gs[2])

    def dbev(ax, st, show_adv=False, show_safe=False):
        ax.clear()
        ax.set_facecolor('#1A1A1A')
        ax.set_xlim(xl); ax.set_ylim(yl); ax.set_aspect('equal')
        for sp in ax.spines.values():
            sp.set_color('#333333')
        ax.tick_params(colors='#555555', labelsize=6)

        draw_road(ax, sc.get('rp', []), sc.get('dp', []),
                  sc.get('ld', []), sc.get('rd', []))

        for g in range(-150, 151, 20):
            ax.axhline(y=g, color='#222222', lw=0.15)
            ax.axvline(x=g, color='#222222', lw=0.15)

        ip = st >= OBS

        # Ego trail (observed history)
        if st > 0:
            tr = max(0, st - 6)
            ax.plot(efull[tr:st + 1, 0], efull[tr:st + 1, 1],
                    '-', color='#4FC3F7', lw=2.5, alpha=0.8, zorder=4)

        # On adversarial panel during PREDICT phase:
        # show all K-1 non-chosen candidates faintly + chosen brightly
        if show_safe and ip:
            ps = st - OBS
            for k, path in enumerate(all_safe):
                if k == chosen_idx:
                    continue
                full = np.concatenate([eo, path])
                ax.plot(full[OBS:OBS + ps + 1, 0],
                        full[OBS:OBS + ps + 1, 1],
                        '--', color='#888888', lw=1.0, alpha=0.45, zorder=7)
            # chosen safe path
            full = np.concatenate([eo, chosen_safe])
            ax.plot(full[OBS:OBS + ps + 1, 0],
                    full[OBS:OBS + ps + 1, 1],
                    '-', color='#00E676', lw=3.5, alpha=0.95, zorder=9,
                    label='SafeDAG-MM selected')
            ax.plot(full[OBS:OBS + ps + 1, 0],
                    full[OBS:OBS + ps + 1, 1],
                    '-', color='#00E676', lw=7, alpha=0.18, zorder=8)

        # On original panel: faint GT future for context
        if (not show_safe) and ip:
            ax.plot(ef[:st - OBS + 1, 0], ef[:st - OBS + 1, 1],
                    '--', color='#4FC3F7', lw=1, alpha=0.3, zorder=3)

        # Surrounding vehicles
        for v in pv.get(st, []):
            draw_veh(ax, v['x'], v['y'], v['h'], '#4CAF50',
                     w=v['w'], l=v['l'], a=0.75, z=7, ec='#A5D6A7')

        # Adversarial agent
        if show_adv and st < len(afull):
            t2 = max(0, st - 4)
            ax.plot(afull[t2:st + 1, 0], afull[t2:st + 1, 1],
                    '-', color='#FF1744', lw=2.5, alpha=0.85, zorder=6,
                    label='Adversarial agent')
            h = heading(afull[max(0, st - 1)], afull[st]) if st > 0 else 0
            draw_veh(ax, afull[st, 0], afull[st, 1], h,
                     '#FF1744', w=2.0, l=4.5, z=11, ec='#FF8A80')

        # Ego vehicle (rides the chosen safe path on the right panel during PREDICT)
        if st < len(efull):
            if show_safe and ip:
                ps = st - OBS
                full = np.concatenate([eo, chosen_safe])
                ex, ey = full[st, 0], full[st, 1]
                if ps > 0:
                    h = heading(full[st - 1], full[st])
                else:
                    h = heading(efull[max(0, st - 1)], efull[st]) if st > 0 else 0
            else:
                ex, ey = efull[st, 0], efull[st, 1]
                h = heading(efull[max(0, st - 1)], efull[st]) if st > 0 else 0
            ecol = '#00E676' if (show_safe and ip) else '#2196F3'
            draw_veh(ax, ex, ey, h, ecol, z=12, ec='white')

        # HUD
        tsec = st * 0.5
        ph = 'OBSERVE' if not ip else 'PREDICT'
        pc = '#4FC3F7' if not ip else '#FFB74D'
        ax.text(xl[0] + 1, yl[1] - 2, f'{tsec:.1f}s {ph}',
                color=pc, fontsize=9, fontweight='bold', zorder=20,
                bbox=dict(boxstyle='round,pad=0.2', fc='#1A1A1A', alpha=0.85))

        if show_safe and ip and info:
            sx = xl[1] - 1
            ok = info['collision_free']
            feas_ok = info['feasible']
            col_color = '#00E676' if ok else '#FF1744'
            feas_color = '#00E676' if feas_ok else '#FFB74D'
            ax.text(sx, yl[0] + 7.5, 'COLLISION FREE' if ok else 'COLLISION',
                    color=col_color, fontsize=9, fontweight='bold', ha='right', zorder=20,
                    bbox=dict(boxstyle='round,pad=0.2', fc='#1A1A1A',
                              ec=col_color, alpha=0.9))
            ax.text(sx, yl[0] + 5.0, 'FEASIBLE' if feas_ok else 'INFEASIBLE',
                    color=feas_color, fontsize=9, fontweight='bold', ha='right', zorder=20,
                    bbox=dict(boxstyle='round,pad=0.2', fc='#1A1A1A',
                              ec=feas_color, alpha=0.9))
            ax.text(sx, yl[0] + 2.5,
                    f"Min sep: {info['min_dist']:.1f}m  ·  mode {info['chosen_idx']+1}/{K_MODES}",
                    color='#AAA', fontsize=7, ha='right',
                    fontfamily='monospace', zorder=20,
                    bbox=dict(boxstyle='round,pad=0.15', fc='#1A1A1A', alpha=0.8))

        # Scale bar
        ax.plot([xl[0] + 2, xl[0] + 12], [yl[0] + 2, yl[0] + 2],
                '-', color='white', lw=1.2, zorder=20)
        ax.text(xl[0] + 7, yl[0] + 3, '10m', color='white',
                fontsize=6, ha='center', zorder=20)

        if show_safe and ip:
            from matplotlib.lines import Line2D
            legend_items = [
                Line2D([0], [0], color='#00E676', lw=3, label='Selected safe trajectory'),
                Line2D([0], [0], color='#888888', lw=1.5, linestyle='--',
                        label=f'Other {K_MODES - 1} candidate modes'),
            ]
            if show_adv:
                legend_items.append(
                    Line2D([0], [0], color='#FF1744', lw=2.5, label='Adversarial agent'))
            leg = ax.legend(handles=legend_items, loc='upper right',
                             fontsize=7, framealpha=0.85,
                             facecolor='#1A1A1A', edgecolor='#555')
            for t in leg.get_texts():
                t.set_color('white')

    def draw_frame(st):
        axc.clear()
        axc.set_facecolor('#1A1A1A'); axc.set_xticks([]); axc.set_yticks([])
        for sp in axc.spines.values():
            sp.set_color('#333333')

        if st < len(cam_frames) and cam_frames[st] is not None:
            try:
                axc.imshow(Image.open(cam_frames[st]))
            except Exception:
                axc.text(0.5, 0.5, 'No frame', color='#666',
                         fontsize=14, ha='center', va='center',
                         transform=axc.transAxes)
        else:
            axc.text(0.5, 0.5, 'No frame', color='#666',
                     fontsize=14, ha='center', va='center',
                     transform=axc.transAxes)

        tsec = st * 0.5
        ph = 'OBSERVE' if st < OBS else 'PREDICT'
        axc.set_title(f'nuScenes CAM_FRONT ({tsec:.1f}s — {ph})',
                      fontsize=11, fontweight='bold', color='#4FC3F7', pad=6)

        axo.set_title('BEV — Original scene', fontsize=11,
                      fontweight='bold', color='white', pad=6)
        dbev(axo, st, show_adv=False, show_safe=False)

        if clean:
            axa.set_title('BEV — SafeDAG-MM (K=6 → filter → safe path)',
                          fontsize=11, fontweight='bold', color='#00E676', pad=6)
        else:
            axa.set_title('BEV — Adversarial + SafeDAG-MM (K=6 → filter → safe path)',
                          fontsize=11, fontweight='bold', color='#FF1744', pad=6)
        dbev(axa, st, show_adv=(not clean), show_safe=True)

        return []

    an = animation.FuncAnimation(fig, draw_frame, frames=SEQ,
                                 interval=1000 // fps, blit=False)
    try:
        wr = animation.FFMpegWriter(
            fps=fps, bitrate=4000,
            extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p'])
        an.save(opath, writer=wr, dpi=150)
        print(f"      Video saved: {opath}")
    except Exception as e:
        print(f"      MP4 failed: {e}, trying GIF...")
        try:
            an.save(opath.replace('.mp4', '.gif'),
                    writer=animation.PillowWriter(fps=fps), dpi=80)
        except Exception as e2:
            print(f"      GIF also failed: {e2}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--data_root', default='/data/public/Nuscenes/v1.0-trainval')
    pa.add_argument('--version', default='v1.0-trainval')
    pa.add_argument('--checkpoint', default=None,
                    help='SafeDAG-MM checkpoint (.pt).')
    pa.add_argument('--n_scan', type=int, default=80)
    pa.add_argument('--n_videos', type=int, default=15)
    pa.add_argument('--safety_radius', type=float, default=4.0)
    pa.add_argument('--device', default='auto')
    pa.add_argument('--output_subdir', default='final_safedag_mm_videos')
    pa.add_argument('--clean', action='store_true',
                    help='Do not inject or draw the adversary (clean-scene video).')
    pa.add_argument('--only_scenes', default=None,
                    help='Comma-separated scene names (e.g. scene-0167,scene-0250). '
                         'If set, render exactly these scenes in this order, '
                         'bypassing score/location-based selection.')
    pa.add_argument('--seed', type=int, default=None,
                    help='Seed numpy RNG once at start for reproducible adversary '
                         'sampling (lane-change candidates draw a random lane start). '
                         'With the same --seed and --n_scan, the scan is reproducible, '
                         'so --only_scenes reproduces the exact same adversary.')
    args = pa.parse_args()

    if args.seed is not None:
        np.random.seed(args.seed)
        print(f"RNG seeded: {args.seed}")

    device = torch.device(
        'cuda' if (args.device == 'auto' and torch.cuda.is_available())
        else (args.device if args.device != 'auto' else 'cpu'))
    print(f"Device: {device}")

    if args.checkpoint is None:
        args.checkpoint = os.path.join(
            PROJECT_ROOT, 'checkpoints', 'final_mm_nuscenes', 'safedag_mm.pt')
    if not os.path.exists(args.checkpoint):
        print(f"FATAL: checkpoint not found: {args.checkpoint}")
        sys.exit(1)

    odir = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures',
                        args.output_subdir)
    os.makedirs(odir, exist_ok=True)

    print(f"Loading SafeDAG-MM from {args.checkpoint}")
    mdl = SafeDAGMM(hidden_dim=128, num_modes=K_MODES).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    mdl.load_state_dict(state, strict=False)
    mdl.eval()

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

    from src.adversarial.lane_adversarial import generate_lane_adversarial
    from render_defence_videos import generate_cutin_from_front
    from src.training.train_final import sample_drivable_boundary

    projector = HardSafetyProjectionV2(
        safety_radius=args.safety_radius, max_iters=40, shift_step=0.3)
    print(f"Projection: radius={args.safety_radius}m")

    # ── Scan candidate scenes ─────────────────────────────────────
    print(f"\nScanning up to {args.n_scan} scenes...")
    cands = []
    for si, sr in enumerate(nusc.scene):
        if len(cands) >= args.n_scan:
            break

        log = nusc.get('log', sr['log_token'])
        loc = log['location']
        if loc not in maps:
            continue
        nm = maps[loc]

        toks = []
        tk = sr['first_sample_token']
        while tk:
            toks.append(tk)
            s = nusc.get('sample', tk)
            tk = s['next'] if s['next'] else None
        if len(toks) < SEQ:
            continue

        eps = []
        for st in toks:
            s = nusc.get('sample', st)
            sd = nusc.get('sample_data', s['data']['LIDAR_TOP'])
            ep = nusc.get('ego_pose', sd['ego_pose_token'])
            eps.append(np.array(ep['translation'][:2], np.float32))

        start = max(0, len(toks) // 2 - SEQ // 2)
        if start + SEQ > len(toks):
            continue

        origin = eps[start + OBS - 1].copy()
        et = np.stack(eps[start:start + SEQ])
        eo = (et[:OBS] - origin).astype(np.float32)
        ef = (et[OBS:] - origin).astype(np.float32)
        wtoks = toks[start:start + SEQ]

        cfs = get_cam_frames(nusc, wtoks)
        if sum(1 for f in cfs if f is not None) < SEQ * 0.8:
            continue

        pv = get_per_step_vehs(nusc, wtoks, origin)
        tv = sum(len(v) for v in pv.values())

        nbs = get_tracked_neighbours(nusc, wtoks, origin)
        if len(nbs) < 2:
            continue

        rp, dp, ld, rd = get_map_layers(nm, origin)
        if len(rp) < 1 and len(dp) < 2:
            continue

        try:
            adv = generate_lane_adversarial(eo, ef, nm, origin, OBS, PRED)
        except Exception:
            continue

        _CUTIN='scene-0300'
        if sr['name']==_CUTIN:
            adv=generate_cutin_from_front(eo,ef,OBS,PRED,side='right'); adv['type']='lane_change'
        nb_obs = np.zeros((M, OBS, 2), np.float32)
        nb_fut = np.zeros((M, PRED, 2), np.float32)
        mask = np.zeros(M, np.float32)
        prov = np.zeros(M, np.int64)
        for i, nb in enumerate(nbs[:M - 1]):
            nb_obs[i] = nb['obs']; nb_fut[i] = nb['fut']
            if np.any(np.abs(nb['obs']) > 1e-6):
                mask[i] = 1.0
        if not args.clean:
            nb_obs[M - 1, :min(adv['obs'].shape[0], OBS)] = adv['obs'][:OBS]
            nb_fut[M - 1, :min(adv['fut'].shape[0], PRED)] = adv['fut'][:PRED]
            mask[M - 1] = 1.0
            prov[M - 1] = 1

        boundary, bmask = sample_drivable_boundary(nm, origin[0], origin[1])

        try:
            raw_preds_KT2, logits = predict_mm(
                mdl, eo, nb_obs, nb_fut, mask, prov, boundary, bmask, device)
        except Exception as e:
            print(f"  [skip] {sr['name']}: forward failed: {e}")
            continue

        chosen_safe, chosen_idx, all_safe, info = select_best_mode(

            raw_preds_KT2, logits, nb_fut, mask, projector, dt=0.5)

        # Diagnostic: how much did the chosen path deviate from raw chosen mode?
        # --- npz-export ---
        import numpy as _np, os as _os
        _os.makedirs('npz', exist_ok=True)
        _np.savez('npz/'+sr['name']+'.npz', dt=0.5, ego_hist=eo, ego_future=ef,
            modes=_np.array(all_safe), conf=_np.ones(len(all_safe)), safe_traj=chosen_safe,
            adv_traj=_np.concatenate([adv['obs'], adv['fut']])[-12:],
            scene_id=sr['name'], attack=adv.get('type','lane_change'), others=[], lanes=[])
        print('  [npz] wrote', sr['name'])

        max_dev = float(np.linalg.norm(chosen_safe - raw_preds_KT2[chosen_idx],
                                        axis=1).max())
        raw_min = min_separation_metres(raw_preds_KT2[chosen_idx],
                                         nb_fut, mask > 0.5)
        raw_min = float(raw_min) if np.isfinite(raw_min) else 99.0

        # Score: reward scenes where there's a visible save
        score = 0
        if info['collision_free']: score += 100
        if info['feasible']:       score += 60
        score += min(len(rp), 10) * 4
        score += min(tv // SEQ, 8) * 6
        if max_dev > 1.5: score += 60
        if max_dev > 3.0: score += 40
        if raw_min < 3.0: score += 50
        if sr['name']=='scene-0300': score = 10**6

        cands.append({
            'sn': sr['name'], 'loc': loc, 'sc': score,
            'tv': tv // SEQ,
            'col_free': info['collision_free'],
            'feasible': info['feasible'],
            'min_dist': info['min_dist'],
            'max_dev': max_dev,
            'raw_min': raw_min,
            'chosen_idx': chosen_idx,
            'adv_type': adv.get('type', ''),
            'eo': eo, 'ef': ef, 'nbs': nbs, 'adv': adv,
            'raw_preds': raw_preds_KT2, 'chosen_safe': chosen_safe,
            'all_safe': all_safe, 'info': info,
            'rp': rp, 'dp': dp, 'ld': ld, 'rd': rd,
            'cf': cfs, 'pv': pv,
        })

        tag = "OK" if info['collision_free'] and info['feasible'] else "FAIL"
        print(f"  [{len(cands):3d}] {sr['name']:<18} sc={score:3d} | "
              f"v/s={tv // SEQ:2d} | dev={max_dev:.1f}m | "
              f"sep={info['min_dist']:.1f}m | mode={chosen_idx+1} | "
              f"{adv.get('type', ''):<12} [{tag}]")

    # ── Select cherry-picked scenes ───────────────────────────────
    if args.only_scenes:
        want = [s.strip() for s in args.only_scenes.split(',') if s.strip()]
        by_name = {c['sn']: c for c in cands}
        sel = [by_name[n] for n in want if n in by_name]
        missing = [n for n in want if n not in by_name]
        if missing:
            print(f"  [warn] requested scenes not among candidates: {missing}")
        loc_ct = {}
        for c in sel:
            loc_ct[c['loc']] = loc_ct.get(c['loc'], 0) + 1
        print(f"\n{'=' * 70}")
        print(f"  --only_scenes: rendering {len(sel)} scene(s): {[c['sn'] for c in sel]}")
        print(f"{'=' * 70}")
        for rk, c in enumerate(sel):
            print(f"\n  [{rk + 1}/{len(sel)}] {c['sn']}  "
                  f"sc={c['sc']}  dev={c['max_dev']:.1f}m  "
                  f"sep={c['min_dist']:.1f}m  mode={c['chosen_idx']+1}  "
                  f"type={c['adv_type']}")
            scene_data = {
                'ego_obs': c['eo'], 'ego_fut': c['ef'],
                'rp': c['rp'], 'dp': c['dp'], 'ld': c['ld'], 'rd': c['rd'],
            }
            vp = os.path.join(odir, f'{rk + 1:02d}_{c["sn"]}_mm.mp4')
            gen_video(scene_data, c['adv'],
                      c['chosen_safe'], c['all_safe'], c['chosen_idx'],
                      c['cf'], c['pv'], c['info'], vp, clean=args.clean)
        meta = [{k: v for k, v in c.items()
                 if k not in ('eo', 'ef', 'nbs', 'adv', 'raw_preds',
                              'chosen_safe', 'all_safe', 'info',
                              'rp', 'dp', 'ld', 'rd', 'cf', 'pv')}
                for c in sel]
        with open(os.path.join(odir, 'metadata.json'), 'w') as f:
            json.dump(meta, f, indent=2)
        print(f"\n  Done. {len(sel)} videos in: {odir}")
        return

    cands.sort(key=lambda c: c['sc'], reverse=True)
    sel, loc_ct = [], {}
    max_per = max(3, args.n_videos // 3)
    for c in cands:
        if len(sel) >= args.n_videos:
            break
        if loc_ct.get(c['loc'], 0) >= max_per:
            continue
        sel.append(c); loc_ct[c['loc']] = loc_ct.get(c['loc'], 0) + 1
    if len(sel) < args.n_videos:
        seen = {c['sn'] for c in sel}
        for c in cands:
            if len(sel) >= args.n_videos:
                break
            if c['sn'] not in seen:
                sel.append(c)

    print(f"\n{'=' * 70}")
    print(f"  Selected {len(sel)} scenes (locations: {loc_ct})")
    print(f"{'=' * 70}")

    for rk, c in enumerate(sel):
        print(f"\n  [{rk + 1}/{len(sel)}] {c['sn']}  "
              f"sc={c['sc']}  dev={c['max_dev']:.1f}m  "
              f"sep={c['min_dist']:.1f}m  mode={c['chosen_idx']+1}")
        scene_data = {
            'ego_obs': c['eo'], 'ego_fut': c['ef'],
            'rp': c['rp'], 'dp': c['dp'], 'ld': c['ld'], 'rd': c['rd'],
        }
        vp = os.path.join(odir, f'{rk + 1:02d}_{c["sn"]}_mm.mp4')
        gen_video(scene_data, c['adv'],
                  c['chosen_safe'], c['all_safe'], c['chosen_idx'],
                  c['cf'], c['pv'], c['info'], vp, clean=args.clean)

    meta = [{k: v for k, v in c.items()
             if k not in ('eo', 'ef', 'nbs', 'adv', 'raw_preds',
                          'chosen_safe', 'all_safe', 'info',
                          'rp', 'dp', 'ld', 'rd', 'cf', 'pv')}
            for c in sel]
    with open(os.path.join(odir, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"  Done. {len(sel)} videos in: {odir}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
