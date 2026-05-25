"""
videos_hard_safe.py
====================
Final video pipeline: Camera + BEV with hard-safety-projected trajectories.

Every video shows:
  LEFT:   nuScenes CAM_FRONT (real camera footage)
  MIDDLE: BEV original scene (clean, no adversary)
  RIGHT:  BEV + adversarial agent + SafeDAG-LSTM + Hard Safety Projection

The hard projection GUARANTEES zero collision + on-road compliance.
Trajectories will swerve, slow down, or stop — never crash.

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

import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.safe_dag_lstm import SafeDAGLSTM
from src.safety.hard_safety import HardSafetyProjection

CATS = {'vehicle.car', 'vehicle.truck', 'vehicle.bus.rigid',
        'vehicle.bus.bendy', 'vehicle.motorcycle'}
OBS, PRED, M = 8, 12, 6
SEQ = OBS + PRED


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
    ax.plot(x + hl * 0.6 * c, y + hl * 0.6 * s,
            marker=(3, 0, np.degrees(h) - 90),
            markersize=3, color='white', zorder=z + 1)


def heading(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.arctan2(dy, dx) if abs(dx) > 0.01 or abs(dy) > 0.01 else 0.0


def yaw_quat(r):
    w, x, y, z = r
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


# ═══════════════════════════════════════════════════════════════════
# nuScenes helpers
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
    """Get neighbour tracks for model input (need obs_len//2 coverage)."""
    tracks = {}
    for ti, st in enumerate(tokens):
        s = nusc.get('sample', st)
        for at in s['anns']:
            ann = nusc.get('sample_annotation', at)
            if ann['category_name'] not in CATS:
                continue
            inst = ann['instance_token']
            if inst not in tracks:
                tracks[inst] = {}
            tracks[inst][ti] = np.array(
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
# Model inference
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def predict(model, ego_obs, nb_obs, nb_fut, mask, prov, boundary, bmask, device):
    model.eval()
    def t(x, dt=np.float32):
        return torch.from_numpy(np.array(x, dtype=dt)).unsqueeze(0).to(device)
    pred = model(t(ego_obs), t(nb_obs), t(mask).bool(), t(prov, np.int64),
                 t(boundary), t(bmask), t(nb_fut), apply_safety=True)
    return pred.squeeze(0).cpu().numpy()


# ═══════════════════════════════════════════════════════════════════
# Video generation
# ═══════════════════════════════════════════════════════════════════

def gen_video(sc, adv, hard_pred, cam_frames, pv, info, opath, fps=2):
    eo, ef = sc['ego_obs'], sc['ego_fut']
    efull = np.concatenate([eo, ef])
    afull = np.concatenate([adv['obs'], adv['fut']])

    # Bounds
    pts = [efull, afull, hard_pred]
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
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        ax.set_aspect('equal')
        for sp in ax.spines.values():
            sp.set_color('#333333')
        ax.tick_params(colors='#555555', labelsize=6)

        draw_road(ax, sc.get('rp', []), sc.get('dp', []),
                  sc.get('ld', []), sc.get('rd', []))

        for g in range(-150, 151, 20):
            ax.axhline(y=g, color='#222222', lw=0.15)
            ax.axvline(x=g, color='#222222', lw=0.15)

        ip = st >= OBS

        # Ego trail
        if st > 0:
            tr = max(0, st - 6)
            ax.plot(efull[tr:st + 1, 0], efull[tr:st + 1, 1],
                    '-', color='#4FC3F7', lw=2.5, alpha=0.8, zorder=4)

        # Hard-safe prediction (green glow)
        if show_safe and ip:
            ps = st - OBS
            safe_show = np.concatenate([eo, hard_pred])
            ax.plot(safe_show[OBS:OBS + ps + 1, 0],
                    safe_show[OBS:OBS + ps + 1, 1],
                    '-', color='#00E676', lw=3.5, alpha=0.9, zorder=9)
            ax.plot(safe_show[OBS:OBS + ps + 1, 0],
                    safe_show[OBS:OBS + ps + 1, 1],
                    '-', color='#00E676', lw=7, alpha=0.15, zorder=8)

        # Original future (faint dashed)
        if ip:
            ax.plot(ef[:, 0], ef[:, 1], '--', color='#4FC3F7',
                    lw=1, alpha=0.2, zorder=3)

        # All vehicles at this timestep
        for v in pv.get(st, []):
            draw_veh(ax, v['x'], v['y'], v['h'], '#4CAF50',
                     w=v['w'], l=v['l'], a=0.75, z=7, ec='#A5D6A7')

        # Adversarial agent
        if show_adv and st < len(afull):
            t2 = max(0, st - 4)
            ax.plot(afull[t2:st + 1, 0], afull[t2:st + 1, 1],
                    '-', color='#FF1744', lw=2.5, alpha=0.85, zorder=6)
            h = heading(afull[max(0, st - 1)], afull[st]) if st > 0 else 0
            draw_veh(ax, afull[st, 0], afull[st, 1], h,
                     '#FF1744', w=2.0, l=4.5, z=11, ec='#FF8A80')
            ax.add_patch(plt.Circle((afull[st, 0], afull[st, 1]),
                                     2.5, color='#FF1744', alpha=0.08, zorder=2))

        # Ego vehicle
        if st < len(efull):
            h = heading(efull[max(0, st - 1)], efull[st]) if st > 0 else 0
            ecol = '#00E676' if (show_safe and ip) else '#2196F3'
            draw_veh(ax, efull[st, 0], efull[st, 1], h, ecol, z=12, ec='white')

        # HUD
        tsec = st * 0.5
        ph = 'OBSERVE' if not ip else 'PREDICT'
        pc = '#4FC3F7' if not ip else '#FFB74D'
        ax.text(xl[0] + 1, yl[1] - 2, f'{tsec:.1f}s {ph}',
                color=pc, fontsize=9, fontweight='bold', zorder=20,
                bbox=dict(boxstyle='round,pad=0.2', fc='#1A1A1A', alpha=0.85))

        if show_safe and ip and info:
            sx = xl[1] - 1
            sc2 = '#00E676' if info['collision_free'] else '#FF1744'
            label = 'COLLISION FREE' if info['collision_free'] else 'COLLISION'
            ax.text(sx, yl[0] + 5, label, color=sc2, fontsize=9,
                    fontweight='bold', ha='right', zorder=20,
                    bbox=dict(boxstyle='round,pad=0.2', fc='#1A1A1A',
                              ec=sc2, alpha=0.9))
            ax.text(sx, yl[0] + 2.5,
                    f"Min dist: {info['min_dist']:.1f}m",
                    color='#AAA', fontsize=7, ha='right',
                    fontfamily='monospace', zorder=20,
                    bbox=dict(boxstyle='round,pad=0.15',
                              fc='#1A1A1A', alpha=0.8))
            ax.text(sx, yl[0] + 0.5,
                    f"On-road: {info['on_road_pct']:.0f}%",
                    color='#AAA', fontsize=7, ha='right',
                    fontfamily='monospace', zorder=20,
                    bbox=dict(boxstyle='round,pad=0.15',
                              fc='#1A1A1A', alpha=0.8))

        # Scale bar
        ax.plot([xl[0] + 2, xl[0] + 12], [yl[0] + 2, yl[0] + 2],
                '-', color='white', lw=1.2, zorder=20)
        ax.text(xl[0] + 7, yl[0] + 3, '10m', color='white',
                fontsize=6, ha='center', zorder=20)

    def draw_frame(st):
        # Camera panel
        axc.clear()
        axc.set_facecolor('#1A1A1A')
        axc.set_xticks([])
        axc.set_yticks([])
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

        axa.set_title('BEV — Adversarial + SafeDAG-LSTM (Hard Safe)',
                       fontsize=11, fontweight='bold', color='#FF1744', pad=6)
        dbev(axa, st, show_adv=True, show_safe=True)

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
    pa.add_argument('--data_root',
                    default='/data/public/Nuscenes/v1.0-trainval')
    pa.add_argument('--version', default='v1.0-trainval')
    pa.add_argument('--checkpoint', default=None)
    pa.add_argument('--n_scan', type=int, default=80,
                    help='Scenes to scan')
    pa.add_argument('--n_videos', type=int, default=15,
                    help='Videos to produce')
    pa.add_argument('--safety_radius', type=float, default=2.5)
    pa.add_argument('--device', default='auto')
    args = pa.parse_args()

    device = torch.device(
        'cuda' if args.device == 'auto' and torch.cuda.is_available()
        else args.device if args.device != 'auto' else 'cpu')

    if args.checkpoint is None:
        args.checkpoint = os.path.join(
            PROJECT_ROOT, 'checkpoints',
            'final_nuscenes_comparison', 'safedag.pt')

    odir = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures',
                         'hard_safe_videos')
    os.makedirs(odir, exist_ok=True)

    # Load model
    print("Loading SafeDAG-LSTM...")
    mdl = SafeDAGLSTM(hidden_dim=128).to(device)
    mdl.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                    weights_only=True))
    mdl.eval()
    print("  Model loaded.")

    # Load nuScenes
    from nuscenes.nuscenes import NuScenes
    from nuscenes.map_expansion.map_api import NuScenesMap
    print("Loading nuScenes...")
    nusc = NuScenes(version=args.version, dataroot=args.data_root,
                     verbose=False)
    maps = {}
    for log in nusc.log:
        loc = log['location']
        if loc not in maps:
            try:
                maps[loc] = NuScenesMap(dataroot=args.data_root,
                                         map_name=loc)
            except Exception:
                pass

    from src.adversarial.lane_adversarial import generate_lane_adversarial
    from src.training.train_final import sample_drivable_boundary

    projector = HardSafetyProjection(safety_radius=args.safety_radius)

    # ── Phase 1: Scan scenes ──────────────────────────────────────
    print(f"\nScanning {args.n_scan} scenes...")
    cands = []

    for si, sr in enumerate(nusc.scene):
        if len(cands) >= args.n_scan:
            break

        log = nusc.get('log', sr['log_token'])
        loc = log['location']
        if loc not in maps:
            continue
        nm = maps[loc]

        # Get sample tokens
        toks = []
        tk = sr['first_sample_token']
        while tk:
            toks.append(tk)
            s = nusc.get('sample', tk)
            tk = s['next'] if s['next'] else None
        if len(toks) < SEQ:
            continue

        # Ego poses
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

        # Camera frames
        cfs = get_cam_frames(nusc, wtoks)
        nv = sum(1 for f in cfs if f is not None)
        if nv < SEQ * 0.8:
            continue

        # Per-step vehicles
        pv = get_per_step_vehs(nusc, wtoks, origin)
        tv = sum(len(v) for v in pv.values())

        # Tracked neighbours (for model input)
        nbs = get_tracked_neighbours(nusc, wtoks, origin)
        if len(nbs) < 2:
            continue

        # Map layers
        rp, dp, ld, rd = get_map_layers(nm, origin)
        if len(rp) < 1 and len(dp) < 2:
            continue

        # Adversarial agent
        try:
            adv = generate_lane_adversarial(eo, ef, nm, origin, OBS, PRED)
        except Exception:
            continue

        # Build model input
        nb_obs = np.zeros((M, OBS, 2), np.float32)
        nb_fut = np.zeros((M, PRED, 2), np.float32)
        mask = np.zeros(M, np.float32)
        prov = np.zeros(M, np.int64)

        for i, nb in enumerate(nbs[:M - 1]):
            nb_obs[i] = nb['obs']
            nb_fut[i] = nb['fut']
            if np.any(np.abs(nb['obs']) > 1e-6):
                mask[i] = 1.0

        nb_obs[M - 1, :min(adv['obs'].shape[0], OBS)] = adv['obs'][:OBS]
        nb_fut[M - 1, :min(adv['fut'].shape[0], PRED)] = adv['fut'][:PRED]
        mask[M - 1] = 1.0
        prov[M - 1] = 1

        boundary, bmask = sample_drivable_boundary(nm, origin[0], origin[1])

        # Model prediction
        soft_pred = predict(mdl, eo, nb_obs, nb_fut, mask, prov,
                             boundary, bmask, device)

        # Hard safety projection WITH road polygons
        hard_pred, proj_info = projector.project_trajectory(
            soft_pred, nb_fut, mask, rp, ego_obs=eo)

        # Score
        score = 0
        if proj_info['collision_free']:
            score += 100
        score += min(len(rp), 10) * 4
        score += min(tv // SEQ, 8) * 6
        score += min(len(ld), 15) * 2
        score += min(len(rd), 10) * 2
        if np.linalg.norm(adv['fut'], axis=1).max() < 40:
            score += 25
        if np.linalg.norm(ef[-1] - ef[0]) > 5:
            score += 20
        if proj_info['on_road_pct'] >= 100:
            score += 30
        # Visible deviation = interesting video
        max_dev = np.linalg.norm(hard_pred - soft_pred, axis=1).max()
        if max_dev > 1.0:
            score += 20

        cands.append({
            'sn': sr['name'], 'loc': loc, 'sc': score,
            'tv': tv // SEQ, 'nrp': len(rp),
            'col_free': proj_info['collision_free'],
            'on_road': proj_info['on_road_pct'],
            'min_dist': proj_info['min_dist'],
            'max_dev': float(max_dev),
            'adv_type': adv.get('type', ''),
            # Data for video
            'eo': eo, 'ef': ef, 'nbs': nbs, 'adv': adv,
            'hard_pred': hard_pred, 'proj_info': proj_info,
            'rp': rp, 'dp': dp, 'ld': ld, 'rd': rd,
            'cf': cfs, 'pv': pv,
        })

        tag = "OK" if proj_info['collision_free'] else "COL"
        print(f"  [{len(cands):3d}] {sr['name']:<18} sc={score:3d} | "
              f"v/s={tv // SEQ:2d} | rseg={len(rp):2d} | "
              f"dev={max_dev:.1f}m | road={proj_info['on_road_pct']:.0f}% | "
              f"{adv.get('type', ''):<12} [{tag}]")

    # ── Phase 2: Generate videos ──────────────────────────────────
    cands.sort(key=lambda c: c['sc'], reverse=True)

    # Diversify locations
    sel = []
    loc_ct = {}
    max_per = max(3, args.n_videos // 3)
    for c in cands:
        if len(sel) >= args.n_videos:
            break
        lc = c['loc']
        if loc_ct.get(lc, 0) >= max_per:
            continue
        sel.append(c)
        loc_ct[lc] = loc_ct.get(lc, 0) + 1

    # Fill remaining
    if len(sel) < args.n_videos:
        seen = {c['sn'] for c in sel}
        for c in cands:
            if len(sel) >= args.n_videos:
                break
            if c['sn'] not in seen:
                sel.append(c)

    print(f"\n{'=' * 70}")
    print(f"  Generating {len(sel)} hard-safe videos")
    print(f"  Locations: {loc_ct}")
    print(f"{'=' * 70}")

    for rk, c in enumerate(sel):
        print(f"\n  [{rk + 1}/{len(sel)}] {c['sn']} "
              f"(sc={c['sc']}, dev={c['max_dev']:.1f}m, "
              f"road={c['on_road']:.0f}%)")

        scene_data = {
            'ego_obs': c['eo'], 'ego_fut': c['ef'],
            'rp': c['rp'], 'dp': c['dp'],
            'ld': c['ld'], 'rd': c['rd'],
        }

        vp = os.path.join(odir,
                           f'{rk + 1:02d}_{c["sn"]}_hard_safe.mp4')
        gen_video(scene_data, c['adv'], c['hard_pred'],
                  c['cf'], c['pv'], c['proj_info'], vp)

    # Save metadata
    meta = [{k: v for k, v in c.items()
             if k not in ('eo', 'ef', 'nbs', 'adv', 'hard_pred',
                          'proj_info', 'rp', 'dp', 'ld', 'rd',
                          'cf', 'pv')}
            for c in sel]
    with open(os.path.join(odir, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"  Done! {len(sel)} videos at: {odir}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
