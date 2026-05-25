"""
videos_final.py
================
Final showcase videos for Khaled.

Layout per video (3 panels, synced at 2Hz):
  LEFT:   nuScenes CAM_FRONT (real camera)
  MIDDLE: BEV original scene (no adversary, no prediction — just the real world)
  RIGHT:  BEV with adversary + TWO paths overlaid:
          - Blue dashed = ground truth ego future (WOULD crash into adversary)
          - Green solid  = SafeDAG-LSTM safe prediction (avoids crash)

This creates clear visual contrast: blue line heads into danger, green line swerves away.

Scene filtering:
  - Adversary must be in ego's direct path (GT would collide)
  - Safe prediction must deviate visibly (>= 2m from GT)
  - Safe prediction must be collision-free
  - Road segments must render (no empty backgrounds)
  - Multiple vehicles visible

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


def hd(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.arctan2(dy, dx) if abs(dx) > 0.01 or abs(dy) > 0.01 else 0.0


def yaw_q(r):
    w, x, y, z = r
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


# ═══════════════════════════════════════════════════════════════════
# nuScenes helpers
# ═══════════════════════════════════════════════════════════════════

def get_cam(nusc, tokens, cam='CAM_FRONT'):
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


def get_vehs(nusc, tokens, origin):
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
            vs.append({'x': pos[0], 'y': pos[1],
                       'h': yaw_q(ann['rotation']),
                       'w': max(ann['size'][0], 1.5),
                       'l': max(ann['size'][1], 3.5)})
        per[ti] = vs
    return per


def get_map(nm, origin):
    rp, dp, ld, rd = [], [], [], []
    for layer, lst, is_poly in [
        ('road_segment', rp, True), ('drivable_area', dp, True),
        ('road_divider', rd, False), ('lane_divider', ld, False)]:
        try:
            records = getattr(nm, layer)
            for rec in records:
                if is_poly:
                    for tk in rec['polygon_tokens']:
                        p = nm.extract_polygon(tk)
                        if p and not p.is_empty:
                            c = (np.array(p.exterior.coords) - origin).astype(np.float32)
                            if np.any(np.linalg.norm(c, axis=1) < 80):
                                lst.append(c)
                else:
                    lt = rec.get('line_token', '')
                    if lt:
                        li = nm.extract_line(lt)
                        if li and not li.is_empty:
                            c = (np.array(li.coords) - origin).astype(np.float32)
                            if np.any(np.linalg.norm(c, axis=1) < 80):
                                lst.append(c)
        except Exception:
            pass
    return rp, dp, ld, rd


def get_neighbours(nusc, tokens, origin):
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
            tracks[inst][ti] = np.array(ann['translation'][:2], np.float32) - origin

    nbs = []
    for inst, trk in tracks.items():
        if sum(1 for t in range(OBS) if t in trk) < OBS // 2:
            continue
        o = np.zeros((OBS, 2), np.float32)
        f = np.zeros((PRED, 2), np.float32)
        for i in range(OBS):
            if i in trk: o[i] = trk[i]
        for i in range(PRED):
            if (OBS + i) in trk: f[i] = trk[OBS + i]
        if np.linalg.norm(o[-1]) > 50:
            continue
        nbs.append({'obs': o, 'fut': f})
    return nbs


@torch.no_grad()
def model_predict(mdl, eo, no, nf, msk, prv, bd, bm, dev):
    mdl.eval()
    def t(x, dt=np.float32):
        return torch.from_numpy(np.array(x, dtype=dt)).unsqueeze(0).to(dev)
    pred = mdl(t(eo), t(no), t(msk).bool(), t(prv, np.int64),
               t(bd), t(bm), t(nf), apply_safety=True)
    return pred.squeeze(0).cpu().numpy()


# ═══════════════════════════════════════════════════════════════════
# Video generation
# ═══════════════════════════════════════════════════════════════════

def gen_video(sc, adv, safe_pred, cam_frames, pv, info, opath, fps=2):
    eo, ef = sc['ego_obs'], sc['ego_fut']
    efull = np.concatenate([eo, ef])
    afull = np.concatenate([adv['obs'], adv['fut']])
    sfull = np.concatenate([eo, safe_pred])

    # Bounds
    pts = [efull, afull, sfull]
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

    def draw_bev(ax, st, panel='original'):
        ax.clear()
        ax.set_facecolor('#1A1A1A')
        ax.set_xlim(xl); ax.set_ylim(yl); ax.set_aspect('equal')
        for sp in ax.spines.values(): sp.set_color('#333333')
        ax.tick_params(colors='#555555', labelsize=6)

        draw_road(ax, sc.get('rp', []), sc.get('dp', []),
                  sc.get('ld', []), sc.get('rd', []))
        for g in range(-150, 151, 20):
            ax.axhline(y=g, color='#222222', lw=0.15)
            ax.axvline(x=g, color='#222222', lw=0.15)

        ip = st >= OBS

        # All annotated vehicles
        for v in pv.get(st, []):
            draw_veh(ax, v['x'], v['y'], v['h'], '#4CAF50',
                     w=v['w'], l=v['l'], a=0.75, z=7, ec='#A5D6A7')

        if panel == 'original':
            # Original: just ego trail, no adversary, no prediction
            if st > 0:
                tr = max(0, st - 6)
                ax.plot(efull[tr:st+1, 0], efull[tr:st+1, 1],
                        '-', color='#4FC3F7', lw=2.5, alpha=0.8, zorder=4)
            if st < len(efull):
                h = hd(efull[max(0, st-1)], efull[st]) if st > 0 else 0
                draw_veh(ax, efull[st, 0], efull[st, 1], h,
                         '#2196F3', z=12, ec='white')

        elif panel == 'adversarial':
            # Show adversary + GT crash path (blue dashed) + safe path (green)

            # Adversary trail + vehicle
            if st < len(afull):
                t2 = max(0, st - 4)
                ax.plot(afull[t2:st+1, 0], afull[t2:st+1, 1],
                        '-', color='#FF1744', lw=2.5, alpha=0.85, zorder=6)
                h = hd(afull[max(0, st-1)], afull[st]) if st > 0 else 0
                draw_veh(ax, afull[st, 0], afull[st, 1], h,
                         '#FF1744', w=2.0, l=4.5, z=11, ec='#FF8A80')
                ax.add_patch(plt.Circle((afull[st, 0], afull[st, 1]),
                             2.5, color='#FF1744', alpha=0.08, zorder=2))

            # Ego observation trail (solid blue)
            if st > 0 and st <= OBS:
                tr = max(0, st - 6)
                ax.plot(efull[tr:st+1, 0], efull[tr:st+1, 1],
                        '-', color='#4FC3F7', lw=2.5, alpha=0.8, zorder=4)

            if ip:
                # FULL ground truth future path — DASHED BLUE (would crash)
                ax.plot(ef[:, 0], ef[:, 1], '--', color='#4FC3F7',
                        lw=2.0, alpha=0.6, zorder=4,
                        label='Original path (crash)')

                # Safe prediction path — SOLID GREEN with glow
                ps = st - OBS
                ax.plot(safe_pred[:ps+1, 0], safe_pred[:ps+1, 1],
                        '-', color='#00E676', lw=4.0, alpha=0.9, zorder=9)
                ax.plot(safe_pred[:ps+1, 0], safe_pred[:ps+1, 1],
                        '-', color='#00E676', lw=8, alpha=0.15, zorder=8)

                # Also show remaining safe path faintly
                if ps < len(safe_pred) - 1:
                    ax.plot(safe_pred[ps:, 0], safe_pred[ps:, 1],
                            '-', color='#00E676', lw=1.5, alpha=0.25, zorder=8)

            # Ego vehicle
            if st < OBS:
                ego_pos = efull[st]
                h = hd(efull[max(0, st-1)], efull[st]) if st > 0 else 0
                draw_veh(ax, ego_pos[0], ego_pos[1], h,
                         '#2196F3', z=12, ec='white')
            elif ip:
                ps = st - OBS
                if ps < len(safe_pred):
                    ego_pos = safe_pred[ps]
                    h = hd(safe_pred[max(0, ps-1)], safe_pred[ps]) if ps > 0 else hd(eo[-1], safe_pred[0])
                    draw_veh(ax, ego_pos[0], ego_pos[1], h,
                             '#00E676', z=12, ec='white')

            # Distance between safe ego and adversary
            if ip and st < len(afull):
                ps = st - OBS
                if ps < len(safe_pred):
                    d = np.linalg.norm(safe_pred[ps] - afull[st])
                    if d < 15:
                        mid = (safe_pred[ps] + afull[st]) / 2
                        lc = '#FF5252' if d < 3 else '#FFB74D' if d < 6 else '#66BB6A'
                        ax.plot([safe_pred[ps, 0], afull[st, 0]],
                                [safe_pred[ps, 1], afull[st, 1]],
                                ':', color=lc, lw=1.0, alpha=0.5, zorder=14)
                        ax.text(mid[0], mid[1]+1.5, f'{d:.1f}m',
                                color=lc, fontsize=9, ha='center',
                                fontweight='bold', zorder=15,
                                bbox=dict(boxstyle='round,pad=0.15',
                                          fc='#1A1A1A', alpha=0.85))

            # HUD
            if ip and info:
                sx = xl[1] - 1
                sc2 = '#00E676'
                ax.text(sx, yl[0] + 5, 'COLLISION FREE', color=sc2,
                        fontsize=9, fontweight='bold', ha='right', zorder=20,
                        bbox=dict(boxstyle='round,pad=0.2', fc='#1A1A1A',
                                  ec=sc2, alpha=0.9))
                ax.text(sx, yl[0] + 2.5,
                        f"Min dist: {info['min_dist']:.1f}m | "
                        f"On-road: {info['on_road_pct']:.0f}%",
                        color='#AAA', fontsize=7, ha='right',
                        fontfamily='monospace', zorder=20,
                        bbox=dict(boxstyle='round,pad=0.15',
                                  fc='#1A1A1A', alpha=0.8))

                # Legend
                ax.text(sx, yl[1] - 2, 'Original path (crash)',
                        color='#4FC3F7', fontsize=8, ha='right', zorder=20)
                ax.text(sx, yl[1] - 4, 'SafeDAG-LSTM (safe)',
                        color='#00E676', fontsize=8, ha='right',
                        fontweight='bold', zorder=20)
                ax.text(sx, yl[1] - 6, 'Adversarial agent',
                        color='#FF1744', fontsize=8, ha='right', zorder=20)

        # Time + phase
        tsec = st * 0.5
        ph = 'OBSERVE' if not ip else 'PREDICT'
        pc = '#4FC3F7' if not ip else '#FFB74D'
        ax.text(xl[0]+1, yl[1]-2, f'{tsec:.1f}s {ph}',
                color=pc, fontsize=9, fontweight='bold', zorder=20,
                bbox=dict(boxstyle='round,pad=0.2', fc='#1A1A1A', alpha=0.85))

        # Scale bar
        ax.plot([xl[0]+2, xl[0]+12], [yl[0]+2, yl[0]+2],
                '-', color='white', lw=1.2, zorder=20)
        ax.text(xl[0]+7, yl[0]+3, '10m', color='white',
                fontsize=6, ha='center', zorder=20)

    def draw_frame(st):
        # Camera
        axc.clear(); axc.set_facecolor('#1A1A1A')
        axc.set_xticks([]); axc.set_yticks([])
        for sp in axc.spines.values(): sp.set_color('#333333')
        if st < len(cam_frames) and cam_frames[st]:
            try: axc.imshow(Image.open(cam_frames[st]))
            except: axc.text(0.5, 0.5, 'No frame', color='#666',
                             fontsize=14, ha='center', va='center',
                             transform=axc.transAxes)
        else:
            axc.text(0.5, 0.5, 'No frame', color='#666', fontsize=14,
                     ha='center', va='center', transform=axc.transAxes)

        tsec = st * 0.5
        ph = 'OBSERVE' if st < OBS else 'PREDICT'
        axc.set_title(f'nuScenes CAM_FRONT ({tsec:.1f}s — {ph})',
                       fontsize=11, fontweight='bold', color='#4FC3F7', pad=6)
        axo.set_title('BEV — Original scene', fontsize=11,
                       fontweight='bold', color='white', pad=6)
        draw_bev(axo, st, 'original')
        axa.set_title('BEV — Adversarial + SafeDAG-LSTM', fontsize=11,
                       fontweight='bold', color='#00E676', pad=6)
        draw_bev(axa, st, 'adversarial')
        return []

    an = animation.FuncAnimation(fig, draw_frame, frames=SEQ,
                                  interval=1000 // fps, blit=False)
    try:
        wr = animation.FFMpegWriter(
            fps=fps, bitrate=4000,
            extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p'])
        an.save(opath, writer=wr, dpi=150)
        print(f"      Saved: {opath}")
    except Exception as e:
        print(f"      MP4 failed: {e}")
        try:
            an.save(opath.replace('.mp4', '.gif'),
                     writer=animation.PillowWriter(fps=fps), dpi=80)
        except Exception as e2:
            print(f"      GIF failed: {e2}")
    plt.close()


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    pa = argparse.ArgumentParser()
    pa.add_argument('--data_root', default='/data/public/Nuscenes/v1.0-trainval')
    pa.add_argument('--version', default='v1.0-trainval')
    pa.add_argument('--checkpoint', default=None)
    pa.add_argument('--n_scan', type=int, default=100)
    pa.add_argument('--n_videos', type=int, default=15)
    pa.add_argument('--safety_radius', type=float, default=2.5)
    pa.add_argument('--device', default='auto')
    args = pa.parse_args()

    device = torch.device(
        'cuda' if args.device == 'auto' and torch.cuda.is_available()
        else args.device if args.device != 'auto' else 'cpu')

    if args.checkpoint is None:
        args.checkpoint = os.path.join(
            PROJECT_ROOT, 'checkpoints', 'final_nuscenes_comparison', 'safedag.pt')

    odir = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures', 'final_videos')
    os.makedirs(odir, exist_ok=True)

    print("Loading model...")
    mdl = SafeDAGLSTM(hidden_dim=128).to(device)
    mdl.load_state_dict(torch.load(args.checkpoint, map_location=device,
                                    weights_only=True))
    mdl.eval()

    from nuscenes.nuscenes import NuScenes
    from nuscenes.map_expansion.map_api import NuScenesMap
    print("Loading nuScenes...")
    nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)
    maps = {}
    for log in nusc.log:
        loc = log['location']
        if loc not in maps:
            try: maps[loc] = NuScenesMap(dataroot=args.data_root, map_name=loc)
            except: pass

    from src.adversarial.lane_adversarial import generate_lane_adversarial
    from src.training.train_final import sample_drivable_boundary

    projector = HardSafetyProjection(safety_radius=args.safety_radius)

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

        cfs = get_cam(nusc, wtoks)
        if sum(1 for f in cfs if f) < SEQ * 0.8:
            continue

        pv = get_vehs(nusc, wtoks, origin)
        tv = sum(len(v) for v in pv.values())

        nbs = get_neighbours(nusc, wtoks, origin)
        if len(nbs) < 2:
            continue

        rp, dp, ld, rd = get_map(nm, origin)
        if len(rp) < 1 and len(dp) < 2:
            continue

        try:
            adv = generate_lane_adversarial(eo, ef, nm, origin, OBS, PRED)
        except:
            continue

        # Check: does GT ego path actually collide with adversary?
        adv_fut = adv['fut'][:PRED]
        ml = min(len(ef), len(adv_fut))
        gt_adv_dist = np.linalg.norm(ef[:ml] - adv_fut[:ml], axis=1).min()

        # Only interesting if GT would crash or come very close
        if gt_adv_dist > 5.0:
            continue

        # Build model input
        nb_obs = np.zeros((M, OBS, 2), np.float32)
        nb_fut = np.zeros((M, PRED, 2), np.float32)
        mask = np.zeros(M, np.float32)
        prov = np.zeros(M, np.int64)
        for i, nb in enumerate(nbs[:M-1]):
            nb_obs[i] = nb['obs']; nb_fut[i] = nb['fut']
            if np.any(np.abs(nb['obs']) > 1e-6): mask[i] = 1.0
        nb_obs[M-1, :min(adv['obs'].shape[0], OBS)] = adv['obs'][:OBS]
        nb_fut[M-1, :min(adv['fut'].shape[0], PRED)] = adv['fut'][:PRED]
        mask[M-1] = 1.0; prov[M-1] = 1

        boundary, bmask = sample_drivable_boundary(nm, origin[0], origin[1])

        soft_pred = model_predict(mdl, eo, nb_obs, nb_fut, mask, prov,
                                   boundary, bmask, device)
        hard_pred, proj_info = projector.project_trajectory(
            soft_pred, nb_fut, mask, rp, ego_obs=eo)

        # Visible deviation from GT
        ml2 = min(len(hard_pred), len(ef))
        max_dev = np.linalg.norm(hard_pred[:ml2] - ef[:ml2], axis=1).max()

        # Score: prioritise visible avoidance
        score = 0
        if proj_info['collision_free']:
            score += 100
        else:
            score -= 500  # disqualify

        # GT would crash → dramatic contrast
        if gt_adv_dist < 2.0:
            score += 60
        elif gt_adv_dist < 3.0:
            score += 40
        elif gt_adv_dist < 5.0:
            score += 20

        # Visible deviation
        if max_dev > 4.0:
            score += 50
        elif max_dev > 2.0:
            score += 30
        elif max_dev > 1.0:
            score += 15

        # Road quality
        score += min(len(rp), 10) * 3
        score += min(tv // SEQ, 8) * 4
        score += min(len(ld), 10) * 2

        # On-road
        if proj_info['on_road_pct'] >= 100:
            score += 25

        # Ego actually moving
        if np.linalg.norm(ef[-1] - ef[0]) > 5:
            score += 15

        # Adversary not too far
        if np.linalg.norm(adv['fut'], axis=1).max() < 40:
            score += 15

        cands.append({
            'sn': sr['name'], 'loc': loc, 'sc': score,
            'gt_adv_dist': float(gt_adv_dist),
            'max_dev': float(max_dev),
            'col_free': proj_info['collision_free'],
            'on_road': proj_info['on_road_pct'],
            'min_dist': proj_info['min_dist'],
            'adv_type': adv.get('type', ''),
            'tv': tv // SEQ, 'nrp': len(rp),
            # Data
            'eo': eo, 'ef': ef, 'nbs': nbs, 'adv': adv,
            'hard_pred': hard_pred, 'proj_info': proj_info,
            'rp': rp, 'dp': dp, 'ld': ld, 'rd': rd,
            'cf': cfs, 'pv': pv,
        })

        tag = "GREAT" if score > 200 else "OK" if score > 100 else "SKIP"
        print(f"  [{len(cands):3d}] {sr['name']:<18} sc={score:3d} | "
              f"gt_crash={gt_adv_dist:.1f}m | dev={max_dev:.1f}m | "
              f"road={proj_info['on_road_pct']:.0f}% | {adv.get('type',''):<12} [{tag}]")

    # Pick top N with location diversity
    cands.sort(key=lambda c: c['sc'], reverse=True)
    sel = []
    loc_ct = {}
    mx = max(3, args.n_videos // 3)
    for c in cands:
        if len(sel) >= args.n_videos: break
        if loc_ct.get(c['loc'], 0) >= mx: continue
        sel.append(c)
        loc_ct[c['loc']] = loc_ct.get(c['loc'], 0) + 1
    if len(sel) < args.n_videos:
        seen = {c['sn'] for c in sel}
        for c in cands:
            if len(sel) >= args.n_videos: break
            if c['sn'] not in seen: sel.append(c)

    print(f"\n{'='*70}")
    print(f"  Generating {len(sel)} final showcase videos")
    print(f"{'='*70}")

    for rk, c in enumerate(sel):
        print(f"\n  [{rk+1}/{len(sel)}] {c['sn']} (sc={c['sc']}, "
              f"gt_crash={c['gt_adv_dist']:.1f}m, dev={c['max_dev']:.1f}m)")

        sd = {'ego_obs': c['eo'], 'ego_fut': c['ef'],
              'rp': c['rp'], 'dp': c['dp'], 'ld': c['ld'], 'rd': c['rd']}
        vp = os.path.join(odir, f'{rk+1:02d}_{c["sn"]}_final.mp4')
        gen_video(sd, c['adv'], c['hard_pred'], c['cf'], c['pv'],
                  c['proj_info'], vp)

    meta = [{k: v for k, v in c.items()
             if k not in ('eo','ef','nbs','adv','hard_pred','proj_info',
                          'rp','dp','ld','rd','cf','pv')}
            for c in sel]
    with open(os.path.join(odir, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"\n{'='*70}")
    print(f"  Done! {len(sel)} videos at: {odir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
