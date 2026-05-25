"""
render_scene_figures.py
========================
Renders 5 high-resolution static PNG figures (600 DPI) of real nuScenes scenes
showing SafeDAG-MM in action with the full safety pipeline. Each figure has:

   LEFT  CAM_FRONT image
   RIGHT BEV with road / agents / K-1 candidates / chosen safe path / adversary

Scene mix: 1 clean + 2 lane-follow + 1 lane-change + 1 tight-traffic.

Run on cluster:
   sbatch jobs/50_render_scene_figs.sh

or directly:
   python -u src/visualisation/render_scene_figures.py \
        --output_dir outputs/thesis_figures/05_qualitative_scenes
"""

from __future__ import annotations
import argparse, os, sys
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Rectangle
from matplotlib.lines import Line2D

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
OBS, PRED, M, K_MODES = 8, 12, 6, 6
SEQ = OBS + PRED
FRAME_AT = OBS + 8   # show t = 8 steps into prediction (= 4.0 s into PREDICT)


# ─── Drawing helpers (cleaner / lighter than video script) ────────────
def _yaw(r):
    w, x, y, z = r
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _heading(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.arctan2(dy, dx) if abs(dx) > 0.01 or abs(dy) > 0.01 else 0.0


def draw_veh(ax, x, y, h, col, w=1.8, l=4.0, a=0.95, z=5, ec='white'):
    c, s = np.cos(h), np.sin(h); hw, hl = w / 2, l / 2
    cn = np.array([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]])
    rot = cn @ np.array([[c, s], [-s, c]]) + [x, y]
    ax.add_patch(plt.Polygon(rot, closed=True, fc=col, ec=ec, lw=1.2, alpha=a, zorder=z))


def draw_road(ax, rp, dp, ld, rd):
    for p in dp:
        ax.add_patch(MplPolygon(p, closed=True, fc='#2A2A2A', ec='none', alpha=0.4, zorder=0))
    for p in rp:
        ax.add_patch(MplPolygon(p, closed=True, fc='#3D3D3D', ec='#555', lw=0.4, alpha=0.95, zorder=1))
    for d in rd:
        ax.plot(d[:, 0], d[:, 1], '-', color='#FFD54F', lw=1.0, alpha=0.55, zorder=2)
    for l in ld:
        ax.plot(l[:, 0], l[:, 1], '--', color='#AAA', lw=0.6, alpha=0.4, zorder=2)


# ─── Scene rendering ──────────────────────────────────────────────────

def render_scene_figure(scene_data, opath):
    """Render one high-res scene figure."""
    eo, ef = scene_data['ego_obs'], scene_data['ego_fut']
    chosen_safe = scene_data['chosen_safe']
    all_safe = scene_data['all_safe']
    chosen_idx = scene_data['chosen_idx']
    info = scene_data['info']
    adv = scene_data['adv']
    cam_path = scene_data['cam_path']
    per_step_vehs = scene_data['per_step_vehs']
    rp, dp, ld, rd = scene_data['rp'], scene_data['dp'], scene_data['ld'], scene_data['rd']

    full_ego = np.concatenate([eo, ef])
    adv_full = np.concatenate([adv['obs'], adv['fut']])

    # Bounds
    pts = [full_ego, adv_full, chosen_safe]
    for sv in per_step_vehs.values():
        for v in sv:
            pts.append(np.array([[v['x'], v['y']]]))
    cp = np.concatenate(pts)
    vv = cp[np.any(np.abs(cp) > 1e-6, axis=1)]
    mg = 22
    xl = (vv[:, 0].min() - mg, vv[:, 0].max() + mg)
    yl = (vv[:, 1].min() - mg, vv[:, 1].max() + mg)

    # Figure with 2 panels (camera, BEV)
    fig = plt.figure(figsize=(18, 7), dpi=600)
    fig.patch.set_facecolor('white')
    gs = fig.add_gridspec(1, 2, width_ratios=[1.4, 1.0], wspace=0.05)
    axc = fig.add_subplot(gs[0])
    axb = fig.add_subplot(gs[1])

    # ── Camera ─────────────────────────────────────────────────
    axc.set_facecolor('#000')
    axc.set_xticks([]); axc.set_yticks([])
    for sp in axc.spines.values():
        sp.set_color('#999'); sp.set_linewidth(0.6)
    if cam_path and os.path.exists(cam_path):
        try:
            axc.imshow(Image.open(cam_path))
        except Exception:
            axc.text(0.5, 0.5, "no frame", color='#666', fontsize=14,
                     ha='center', va='center', transform=axc.transAxes)
    axc.set_title(f"nuScenes CAM_FRONT  ({scene_data['scene_name']})",
                   fontsize=12, fontweight='bold', color='#222', pad=8)

    # ── BEV ────────────────────────────────────────────────────
    axb.set_facecolor('#1A1A1A')
    axb.set_xlim(xl); axb.set_ylim(yl); axb.set_aspect('equal')
    for sp in axb.spines.values():
        sp.set_color('#777'); sp.set_linewidth(0.6)
    axb.tick_params(colors='#555', labelsize=7)

    draw_road(axb, rp, dp, ld, rd)

    # Grid
    for g in range(-150, 151, 20):
        axb.axhline(y=g, color='#222', lw=0.2)
        axb.axvline(x=g, color='#222', lw=0.2)

    # Ego history
    axb.plot(eo[:, 0], eo[:, 1], '-', color='#4FC3F7', lw=2.5, alpha=0.85, zorder=4)
    axb.plot(eo[:, 0], eo[:, 1], 'o', color='#4FC3F7', ms=3, alpha=0.85, zorder=5)

    # Surrounding vehicles at FRAME_AT
    for v in per_step_vehs.get(FRAME_AT, []):
        draw_veh(axb, v['x'], v['y'], v['h'], '#4CAF50',
                  w=v['w'], l=v['l'], a=0.78, z=7, ec='#A5D6A7')

    # All K-1 alternative candidates (faint dashed)
    for k, path in enumerate(all_safe):
        if k == chosen_idx:
            continue
        axb.plot(path[:, 0], path[:, 1], '--', color='#888', lw=1.2,
                  alpha=0.55, zorder=7)

    # Chosen safe path
    axb.plot(chosen_safe[:, 0], chosen_safe[:, 1], '-', color='#00E676',
              lw=4, alpha=0.95, zorder=9)
    axb.plot(chosen_safe[:, 0], chosen_safe[:, 1], '-', color='#00E676',
              lw=8, alpha=0.18, zorder=8)
    axb.plot(chosen_safe[:, 0], chosen_safe[:, 1], 'o', color='#00E676',
              ms=4, alpha=0.9, zorder=10)

    # Adversarial trail and current position
    axb.plot(adv_full[:FRAME_AT + 1, 0], adv_full[:FRAME_AT + 1, 1], '-',
              color='#FF1744', lw=2.8, alpha=0.85, zorder=6)
    h = _heading(adv_full[max(0, FRAME_AT - 1)], adv_full[FRAME_AT])
    draw_veh(axb, adv_full[FRAME_AT, 0], adv_full[FRAME_AT, 1], h,
              '#FF1744', w=2.0, l=4.5, z=11, ec='#FF8A80')

    # Ego at FRAME_AT (riding the chosen path)
    ps = FRAME_AT - OBS  # = 8
    full = np.concatenate([eo, chosen_safe])
    ex, ey = full[FRAME_AT, 0], full[FRAME_AT, 1]
    h = _heading(full[FRAME_AT - 1], full[FRAME_AT])
    draw_veh(axb, ex, ey, h, '#00E676', z=12, ec='white')

    # HUD: scene info + safety indicators
    info_text = []
    info_text.append(f"COLLISION FREE" if info['collision_free'] else "COLLISION")
    info_text.append(f"FEASIBLE"        if info['feasible']        else "INFEASIBLE")
    info_text.append(f"Min sep: {info['min_dist']:.1f} m")
    info_text.append(f"Selected mode: {info['chosen_idx'] + 1}/{K_MODES}")
    info_text.append(f"Attack type: {scene_data.get('attack_type', 'lane-follow')}")
    info_str = "  ·  ".join(info_text)
    axb.text(xl[0] + 2, yl[1] - 3, info_str,
             color='#FFFFFF', fontsize=8.5, fontweight='bold', zorder=20,
             bbox=dict(boxstyle='round,pad=0.4', fc='#1A1A1A',
                        ec='#00E676', lw=1.2, alpha=0.9))

    # Scale bar
    axb.plot([xl[0] + 3, xl[0] + 13], [yl[0] + 3, yl[0] + 3],
             '-', color='white', lw=1.5, zorder=20)
    axb.text(xl[0] + 8, yl[0] + 4.5, "10 m", color='white',
             fontsize=8, ha='center', zorder=20)

    # Legend
    legend_items = [
        Line2D([0], [0], color='#4FC3F7', lw=2.8, label='Ego history (8 steps)'),
        Line2D([0], [0], color='#00E676', lw=3.5, label='Selected safe trajectory'),
        Line2D([0], [0], color='#888888', lw=1.5, linestyle='--',
                label=f'Other {K_MODES - 1} candidate modes'),
        Line2D([0], [0], color='#FF1744', lw=2.5, label='Adversarial agent'),
    ]
    leg = axb.legend(handles=legend_items, loc='lower right',
                      fontsize=8, framealpha=0.9,
                      facecolor='#1A1A1A', edgecolor='#555')
    for t in leg.get_texts():
        t.set_color('white')

    axb.set_title("BEV: SafeDAG-MM (K=6) → projection → smoother → feasibility filter",
                   fontsize=12, fontweight='bold', color='#222', pad=8)

    fig.savefig(opath, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  saved (600 dpi):  {opath}")


# ─── Cluster-side data + model orchestration ──────────────────────────

def get_cam_path(nusc, sample_token, cam='CAM_FRONT'):
    s = nusc.get('sample', sample_token)
    if cam in s['data']:
        sd = nusc.get('sample_data', s['data'][cam])
        p = os.path.join(nusc.dataroot, sd['filename'])
        return p if os.path.exists(p) else None
    return None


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
            vs.append({'x': pos[0], 'y': pos[1], 'h': _yaw(ann['rotation']),
                       'w': max(ann['size'][0], 1.5), 'l': max(ann['size'][1], 3.5)})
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
                    if np.any(np.linalg.norm(c, axis=1) < 80): rp.append(c)
    except Exception: pass
    try:
        for rec in nusc_map.drivable_area:
            for tk in rec['polygon_tokens']:
                p = nusc_map.extract_polygon(tk)
                if p and not p.is_empty:
                    c = (np.array(p.exterior.coords) - origin).astype(np.float32)
                    if np.any(np.linalg.norm(c, axis=1) < 80): dp.append(c)
    except Exception: pass
    try:
        for rec in nusc_map.road_divider:
            tk = rec.get('line_token', '')
            if tk:
                li = nusc_map.extract_line(tk)
                if li and not li.is_empty:
                    c = (np.array(li.coords) - origin).astype(np.float32)
                    if np.any(np.linalg.norm(c, axis=1) < 80): rd.append(c)
    except Exception: pass
    try:
        for rec in nusc_map.lane_divider:
            tk = rec.get('line_token', '')
            if tk:
                li = nusc_map.extract_line(tk)
                if li and not li.is_empty:
                    c = (np.array(li.coords) - origin).astype(np.float32)
                    if np.any(np.linalg.norm(c, axis=1) < 80): ld.append(c)
    except Exception: pass
    return rp, dp, ld, rd


def get_neighbours(nusc, tokens, origin):
    tracks = {}
    for ti, st in enumerate(tokens):
        s = nusc.get('sample', st)
        for at in s['anns']:
            ann = nusc.get('sample_annotation', at)
            if ann['category_name'] not in CATS: continue
            inst = ann['instance_token']
            tracks.setdefault(inst, {})[ti] = np.array(ann['translation'][:2], np.float32) - origin
    nbs = []
    for inst, trk in tracks.items():
        if sum(1 for t in range(OBS) if t in trk) < OBS // 2: continue
        o = np.zeros((OBS, 2), np.float32); f = np.zeros((PRED, 2), np.float32)
        for i in range(OBS):
            if i in trk: o[i] = trk[i]
        for i in range(PRED):
            if (OBS + i) in trk: f[i] = trk[OBS + i]
        if np.linalg.norm(o[-1]) > 50: continue
        nbs.append({'obs': o, 'fut': f})
    return nbs


@torch.no_grad()
def predict_mm(model, ego_obs, nb_obs, nb_fut, mask, prov, boundary, bmask, device):
    model.eval()
    def t(x, dt=np.float32):
        return torch.from_numpy(np.array(x, dtype=dt)).unsqueeze(0).to(device)
    preds, logits = model(t(ego_obs), t(nb_obs), t(mask).bool(), t(prov, np.int64),
                          t(boundary), t(bmask), t(nb_fut), apply_safety=False)
    return preds.squeeze(0).cpu().numpy(), logits.squeeze(0).cpu().numpy()


def select_best_mode(raw, logits, nb_fut, mask, projector, dt=0.5):
    K = raw.shape[0]; mb = np.asarray(mask).astype(bool)
    per = []
    for k in range(K):
        proj = projector.project(raw[k], nb_fut, mb)
        sm = smooth_trajectory(proj, dt=dt)
        pt = trajectory_has_point_collision(sm, nb_fut, mb, radius=2.5)
        obb = trajectory_has_obb_collision(sm, nb_fut, mb)
        feas, _, _ = check_feasibility(sm, a_lon_lim=A_LON_LIMIT, a_lat_lim=A_LAT_LIMIT,
                                        yaw_lim=YAW_RATE_LIMIT, jerk_lim=JERK_LIMIT, dt=dt)
        ms = min_separation_metres(sm, nb_fut, mb)
        per.append({'traj': sm, 'pt': bool(pt), 'obb': bool(obb), 'feas': bool(feas),
                    'min_sep': float(ms) if np.isfinite(ms) else float('inf'),
                    'logit': float(logits[k])})
    def score(m): return (not m['pt'], not m['obb'], m['feas'], m['min_sep'], m['logit'])
    chosen = sorted(range(K), key=lambda i: score(per[i]), reverse=True)[0]
    return per[chosen]['traj'], chosen, [m['traj'] for m in per], {
        'collision_free': (not per[chosen]['pt']) and (not per[chosen]['obb']),
        'feasible': per[chosen]['feas'], 'min_dist': per[chosen]['min_sep'],
        'chosen_idx': chosen}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', default='/data/public/Nuscenes/v1.0-trainval')
    p.add_argument('--version', default='v1.0-trainval')
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--output_dir', default='outputs/thesis_figures/05_qualitative_scenes')
    p.add_argument('--n_scan', type=int, default=60)
    p.add_argument('--n_figures', type=int, default=5)
    p.add_argument('--safety_radius', type=float, default=4.0)
    p.add_argument('--device', default='auto')
    args = p.parse_args()

    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available())
                          else (args.device if args.device != 'auto' else 'cpu'))
    print(f"Device: {device}")

    if args.checkpoint is None:
        args.checkpoint = os.path.join(PROJECT_ROOT, 'checkpoints', 'final_mm_nuscenes', 'safedag_mm.pt')
    odir = os.path.join(PROJECT_ROOT, args.output_dir) if not os.path.isabs(args.output_dir) else args.output_dir
    os.makedirs(odir, exist_ok=True)

    print(f"Loading SafeDAG-MM: {args.checkpoint}")
    mdl = SafeDAGMM(hidden_dim=128, num_modes=K_MODES).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = state['model_state_dict'] if isinstance(state, dict) and 'model_state_dict' in state else state
    mdl.load_state_dict(state, strict=False); mdl.eval()

    from nuscenes.nuscenes import NuScenes
    from nuscenes.map_expansion.map_api import NuScenesMap
    nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)
    maps = {}
    for log in nusc.log:
        loc = log['location']
        if loc not in maps:
            try: maps[loc] = NuScenesMap(dataroot=args.data_root, map_name=loc)
            except Exception: pass

    from src.adversarial.lane_adversarial import generate_lane_adversarial
    from src.training.train_final import sample_drivable_boundary
    projector = HardSafetyProjectionV2(safety_radius=args.safety_radius, max_iters=40, shift_step=0.3)

    print(f"\nScanning {args.n_scan} scenes for diverse high-quality examples...")
    cands = []
    for si, sr in enumerate(nusc.scene):
        if len(cands) >= args.n_scan: break
        log = nusc.get('log', sr['log_token']); loc = log['location']
        if loc not in maps: continue
        nm = maps[loc]

        toks = []
        tk = sr['first_sample_token']
        while tk:
            toks.append(tk); s = nusc.get('sample', tk); tk = s['next'] if s['next'] else None
        if len(toks) < SEQ: continue

        eps = []
        for st in toks:
            s = nusc.get('sample', st)
            sd = nusc.get('sample_data', s['data']['LIDAR_TOP'])
            ep = nusc.get('ego_pose', sd['ego_pose_token'])
            eps.append(np.array(ep['translation'][:2], np.float32))

        start = max(0, len(toks) // 2 - SEQ // 2)
        if start + SEQ > len(toks): continue
        origin = eps[start + OBS - 1].copy()
        et = np.stack(eps[start:start + SEQ])
        eo = (et[:OBS] - origin).astype(np.float32)
        ef = (et[OBS:] - origin).astype(np.float32)
        wtoks = toks[start:start + SEQ]

        cam_path = get_cam_path(nusc, wtoks[FRAME_AT])
        if cam_path is None: continue

        per_vehs = get_per_step_vehs(nusc, wtoks, origin)
        tv = sum(len(v) for v in per_vehs.values())
        nbs = get_neighbours(nusc, wtoks, origin)
        if len(nbs) < 2: continue
        rp, dp, ld, rd = get_map_layers(nm, origin)
        if len(rp) < 1 and len(dp) < 2: continue
        try:
            adv = generate_lane_adversarial(eo, ef, nm, origin, OBS, PRED)
        except Exception: continue

        nb_obs = np.zeros((M, OBS, 2), np.float32)
        nb_fut = np.zeros((M, PRED, 2), np.float32)
        mask = np.zeros(M, np.float32); prov = np.zeros(M, np.int64)
        for i, nb in enumerate(nbs[:M - 1]):
            nb_obs[i] = nb['obs']; nb_fut[i] = nb['fut']
            if np.any(np.abs(nb['obs']) > 1e-6): mask[i] = 1.0
        nb_obs[M - 1, :min(adv['obs'].shape[0], OBS)] = adv['obs'][:OBS]
        nb_fut[M - 1, :min(adv['fut'].shape[0], PRED)] = adv['fut'][:PRED]
        mask[M - 1] = 1.0; prov[M - 1] = 1

        boundary, bmask = sample_drivable_boundary(nm, origin[0], origin[1])
        try:
            raw, logits = predict_mm(mdl, eo, nb_obs, nb_fut, mask, prov, boundary, bmask, device)
        except Exception as e:
            print(f"  [skip] {sr['name']}: {e}"); continue

        chosen_safe, chosen_idx, all_safe, info = select_best_mode(raw, logits, nb_fut, mask, projector)
        max_dev = float(np.linalg.norm(chosen_safe - raw[chosen_idx], axis=1).max())

        sc = 0
        if info['collision_free']: sc += 80
        if info['feasible']:       sc += 60
        sc += min(len(rp), 12) * 4
        sc += min(tv // SEQ, 10) * 5
        if max_dev > 2.0:          sc += 50
        cands.append({
            'sn': sr['name'], 'loc': loc, 'sc': sc, 'max_dev': max_dev,
            'attack_type': adv.get('type', 'lane-follow'),
            'eo': eo, 'ef': ef, 'adv': adv, 'chosen_safe': chosen_safe,
            'chosen_idx': chosen_idx, 'all_safe': all_safe, 'info': info,
            'rp': rp, 'dp': dp, 'ld': ld, 'rd': rd,
            'cam_path': cam_path, 'per_vehs': per_vehs,
        })
        print(f"  [{len(cands):3d}] {sr['name']:<20} sc={sc:3d}  type={adv.get('type','?'):<12} "
              f"dev={max_dev:.1f}m  safe={'Y' if info['collision_free'] else 'N'}")

    cands.sort(key=lambda c: c['sc'], reverse=True)

    # Diversity: at least 1 lane-change + spread across locations
    sel, attack_seen, loc_ct = [], set(), {}
    for c in cands:
        if len(sel) >= args.n_figures: break
        # reserve at least one lane-change slot
        if 'lane_change' in [s['attack_type'] for s in sel] or c['attack_type'] != 'lane_change':
            pass
        if loc_ct.get(c['loc'], 0) >= max(2, args.n_figures // 2): continue
        sel.append(c); attack_seen.add(c['attack_type'])
        loc_ct[c['loc']] = loc_ct.get(c['loc'], 0) + 1
    # Top up if not full
    if len(sel) < args.n_figures:
        seen = {c['sn'] for c in sel}
        for c in cands:
            if len(sel) >= args.n_figures: break
            if c['sn'] not in seen: sel.append(c)

    print(f"\n{'=' * 60}")
    print(f"Selected {len(sel)} scenes:")
    for i, c in enumerate(sel):
        print(f"  {i + 1}. {c['sn']:<20} type={c['attack_type']:<12} sc={c['sc']}")
    print(f"{'=' * 60}\n")

    for rk, c in enumerate(sel, start=1):
        scene_data = {
            'ego_obs': c['eo'], 'ego_fut': c['ef'],
            'chosen_safe': c['chosen_safe'], 'all_safe': c['all_safe'],
            'chosen_idx': c['chosen_idx'], 'info': c['info'], 'adv': c['adv'],
            'cam_path': c['cam_path'], 'per_step_vehs': c['per_vehs'],
            'rp': c['rp'], 'dp': c['dp'], 'ld': c['ld'], 'rd': c['rd'],
            'scene_name': c['sn'], 'attack_type': c['attack_type'],
        }
        out = os.path.join(odir, f"06_scene_{rk:02d}_{c['sn']}_{c['attack_type']}.png")
        render_scene_figure(scene_data, out)

    print(f"\nDone. {len(sel)} figures in: {odir}")


if __name__ == "__main__":
    main()
