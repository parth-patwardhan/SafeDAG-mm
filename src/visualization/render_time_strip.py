"""
render_time_strip.py
=====================
Renders a 1×4 horizontal time-strip figure for a single nuScenes scene.

Panels at t = 0 s (observe), +2 s, +4 s, +6 s (end of prediction).
Each panel shows: HD map background, ego (red), adversary (orange),
other agents (grey), chosen safe path progress, K-1 candidates faint,
and GT dashed.

Uses the shared bev_style.py module for consistent palette.

Output: one 600-DPI PNG, ~6.875 × 2.5 in (double-column thesis width).

Run on cluster:
  python -u src/visualization/render_time_strip.py \
      --output_dir outputs/thesis_figures/06_time_strips

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

from __future__ import annotations
import argparse, os, sys, json
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

# Shared style
try:
    from src.visualization.bev_style import (
        apply_style, P, MODE_COLORS,
        heading, draw_vehicle, draw_road_argoverse, draw_trajectory,
        draw_modes_with_confidence, add_scale_bar, add_scene_id,
        add_horizon_caption, add_timestep_ticks, build_legend_handles,
        setup_bev_axes,
    )
except ImportError:
    from bev_style import (
        apply_style, P, MODE_COLORS,
        heading, draw_vehicle, draw_road_argoverse, draw_trajectory,
        draw_modes_with_confidence, add_scale_bar, add_scene_id,
        add_horizon_caption, add_timestep_ticks, build_legend_handles,
        setup_bev_axes,
    )

from src.models.safe_dag_mm import SafeDAGMM
from src.safety.hard_safety_v2 import (
    HardSafetyProjectionV2, trajectory_has_point_collision,
    trajectory_has_obb_collision, min_separation_metres,
)
from src.safety.kinematic_smoother import smooth_trajectory
from src.evaluation.feasibility_check import (
    check_feasibility, A_LON_LIMIT, A_LAT_LIMIT, YAW_RATE_LIMIT, JERK_LIMIT,
)

CATS = {'vehicle.car', 'vehicle.truck', 'vehicle.bus.rigid',
        'vehicle.bus.bendy', 'vehicle.motorcycle'}
OBS, PRED, M, K_MODES = 8, 12, 6, 6
SEQ = OBS + PRED
STRIP_TIMES = [0, 4, 8, 12]  # indices into the 20-step sequence (0=start, 12=end of pred)
STRIP_LABELS = ['t = 0 s\n(start observe)', 't = 2 s\n(mid observe)',
                't = 4 s\n(start predict)', 't = 6 s\n(mid predict)']


# ── nuScenes helpers (reuse from render_scene_figures) ────────────

def _yaw(r):
    w, x, y, z = r
    return np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))

def get_per_step_vehs(nusc, tokens, origin):
    per = {}
    for ti, st in enumerate(tokens):
        s = nusc.get('sample', st); vs = []
        for at in s['anns']:
            ann = nusc.get('sample_annotation', at)
            if ann['category_name'] not in CATS: continue
            pos = np.array(ann['translation'][:2], np.float32) - origin
            if np.linalg.norm(pos) > 60: continue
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
    except: pass
    try:
        for rec in nusc_map.drivable_area:
            for tk in rec['polygon_tokens']:
                p = nusc_map.extract_polygon(tk)
                if p and not p.is_empty:
                    c = (np.array(p.exterior.coords) - origin).astype(np.float32)
                    if np.any(np.linalg.norm(c, axis=1) < 80): dp.append(c)
    except: pass
    try:
        for rec in nusc_map.road_divider:
            tk = rec.get('line_token', '')
            if tk:
                li = nusc_map.extract_line(tk)
                if li and not li.is_empty:
                    c = (np.array(li.coords) - origin).astype(np.float32)
                    if np.any(np.linalg.norm(c, axis=1) < 80): rd.append(c)
    except: pass
    try:
        for rec in nusc_map.lane_divider:
            tk = rec.get('line_token', '')
            if tk:
                li = nusc_map.extract_line(tk)
                if li and not li.is_empty:
                    c = (np.array(li.coords) - origin).astype(np.float32)
                    if np.any(np.linalg.norm(c, axis=1) < 80): ld.append(c)
    except: pass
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
def predict_mm(model, eo, nb_obs, nb_fut, mask, prov, boundary, bmask, device):
    model.eval()
    def t(x, dt=np.float32):
        return torch.from_numpy(np.array(x, dtype=dt)).unsqueeze(0).to(device)
    preds, logits = model(t(eo), t(nb_obs), t(mask).bool(), t(prov, np.int64),
                          t(boundary), t(bmask), t(nb_fut), apply_safety=False)
    return preds.squeeze(0).cpu().numpy(), logits.squeeze(0).cpu().numpy()

def select_best(raw, logits, nb_fut, mask, proj, dt=0.5):
    K = raw.shape[0]; mb = np.asarray(mask).astype(bool)
    per = []
    for k in range(K):
        p = proj.project(raw[k], nb_fut, mb)
        sm = smooth_trajectory(p, dt=dt)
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


# ── Render the time strip ──────────────────────────────────────────

def render_time_strip(scene, opath):
    apply_style()
    eo, ef = scene['eo'], scene['ef']
    full_ego = np.concatenate([eo, ef])
    chosen = scene['chosen_safe']
    all_safe = scene['all_safe']
    chosen_idx = scene['chosen_idx']
    adv = scene['adv']
    adv_full = np.concatenate([adv['obs'], adv['fut']])
    pv = scene['per_vehs']
    rp, dp, ld, rd = scene['rp'], scene['dp'], scene['ld'], scene['rd']

    # Bounds
    pts = np.concatenate([full_ego, adv_full, chosen])
    mg = 25
    xl = (pts[:, 0].min() - mg, pts[:, 0].max() + mg)
    yl = (pts[:, 1].min() - mg, pts[:, 1].max() + mg)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    fig.patch.set_facecolor('white')

    full_chosen = np.concatenate([eo, chosen])

    for panel_idx, (step, label) in enumerate(zip(STRIP_TIMES, STRIP_LABELS)):
        ax = axes[panel_idx]
        setup_bev_axes(ax, xl, yl, bg='white')
        draw_road_argoverse(ax, rp, dp, ld, rd)

        in_predict = step >= OBS

        # Ego history up to current step
        hist_end = min(step + 1, len(full_ego))
        if hist_end > 1:
            draw_trajectory(ax, full_ego[:hist_end], P['history'], lw=2.0,
                            alpha=0.7, zorder=4, ms=2.5)

        # GT future (dashed) — only during predict phase
        if in_predict:
            draw_trajectory(ax, ef[:step - OBS + 1], P['gt'], lw=1.2,
                            ls='--', alpha=0.5, zorder=3, ms=0, marker=None)

        # K-1 candidate modes (faint, during predict)
        if in_predict:
            for k, path in enumerate(all_safe):
                if k == chosen_idx: continue
                show = path[:step - OBS + 1]
                ax.plot(show[:, 0], show[:, 1], '--',
                        color=MODE_COLORS[k % len(MODE_COLORS)],
                        lw=0.9, alpha=0.3, zorder=5)

        # Chosen safe path (bright green, during predict)
        if in_predict:
            show = full_chosen[OBS:step + 1]
            draw_trajectory(ax, show, P['chosen'], lw=3.0, alpha=0.9,
                            zorder=9, ms=3, time_gradient=False)
            # Glow
            ax.plot(show[:, 0], show[:, 1], '-', color=P['chosen'],
                    lw=7, alpha=0.12, zorder=8)

        # Surrounding vehicles at this timestep
        for v in pv.get(step, []):
            draw_vehicle(ax, v['x'], v['y'], v['h'], P['other'],
                          w=v['w'], l=v['l'], alpha=0.6, zorder=5, ec='#BBB')

        # Adversary
        if step < len(adv_full):
            h = heading(adv_full[max(0, step-1)], adv_full[step]) if step > 0 else 0
            draw_vehicle(ax, adv_full[step, 0], adv_full[step, 1], h,
                          P['adv'], w=2.0, l=4.5, zorder=11, ec='white')
            if step > 1:
                tr = max(0, step - 4)
                ax.plot(adv_full[tr:step+1, 0], adv_full[tr:step+1, 1],
                        '-', color=P['adv'], lw=1.8, alpha=0.7, zorder=6)

        # Ego vehicle
        if in_predict:
            ex, ey = full_chosen[step, 0], full_chosen[step, 1]
            h = heading(full_chosen[step-1], full_chosen[step])
        else:
            ex, ey = full_ego[step, 0], full_ego[step, 1]
            h = heading(full_ego[max(0,step-1)], full_ego[step]) if step > 0 else 0
        draw_vehicle(ax, ex, ey, h, P['ego'], zorder=12, ec='white')

        # Panel label
        ax.set_title(label, fontsize=9, fontweight='bold', pad=6)

        # Scale bar only on first panel
        if panel_idx == 0:
            add_scale_bar(ax, xl, yl)

    # Single legend below the strip
    handles = build_legend_handles()
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=7.5,
               frameon=True, facecolor='white', edgecolor='#ccc',
               bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(f"Time-strip rollout — {scene['scene_name']}  "
                  f"({scene.get('attack_type', 'lane-follow')} attack)",
                  fontsize=11, fontweight='bold', y=1.02)
    fig.tight_layout()
    fig.savefig(opath, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  saved: {opath}")


# ── Main (reuses the same scene-finding logic as render_scene_figures) ──

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', default='/data/public/Nuscenes/v1.0-trainval')
    p.add_argument('--version', default='v1.0-trainval')
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--output_dir', default='outputs/thesis_figures/06_time_strips')
    p.add_argument('--n_scan', type=int, default=40)
    p.add_argument('--n_figures', type=int, default=3)
    p.add_argument('--safety_radius', type=float, default=4.0)
    p.add_argument('--device', default='auto')
    args = p.parse_args()

    device = torch.device('cuda' if (args.device == 'auto' and torch.cuda.is_available())
                          else (args.device if args.device != 'auto' else 'cpu'))
    if args.checkpoint is None:
        args.checkpoint = os.path.join(PROJECT_ROOT, 'checkpoints/final_mm_nuscenes/safedag_mm.pt')
    odir = os.path.join(PROJECT_ROOT, args.output_dir) if not os.path.isabs(args.output_dir) else args.output_dir
    os.makedirs(odir, exist_ok=True)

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
            except: pass

    from src.adversarial.lane_adversarial import generate_lane_adversarial
    from src.training.train_final import sample_drivable_boundary
    proj = HardSafetyProjectionV2(safety_radius=args.safety_radius, max_iters=40, shift_step=0.3)

    print(f"Scanning {args.n_scan} scenes for time-strip candidates...")
    cands = []
    for si, sr in enumerate(nusc.scene):
        if len(cands) >= args.n_scan: break
        log = nusc.get('log', sr['log_token']); loc = log['location']
        if loc not in maps: continue
        nm = maps[loc]
        toks = []; tk = sr['first_sample_token']
        while tk: toks.append(tk); s = nusc.get('sample', tk); tk = s['next'] if s['next'] else None
        if len(toks) < SEQ: continue
        eps = []
        for st in toks:
            s = nusc.get('sample', st)
            sd = nusc.get('sample_data', s['data']['LIDAR_TOP'])
            ep = nusc.get('ego_pose', sd['ego_pose_token'])
            eps.append(np.array(ep['translation'][:2], np.float32))
        start = max(0, len(toks)//2 - SEQ//2)
        if start + SEQ > len(toks): continue
        origin = eps[start + OBS - 1].copy()
        et = np.stack(eps[start:start+SEQ])
        eo = (et[:OBS] - origin).astype(np.float32)
        ef = (et[OBS:] - origin).astype(np.float32)
        wtoks = toks[start:start+SEQ]
        nbs = get_neighbours(nusc, wtoks, origin)
        if len(nbs) < 2: continue
        rp, dp, ld, rd = get_map_layers(nm, origin)
        if len(rp) < 1 and len(dp) < 2: continue
        try: adv = generate_lane_adversarial(eo, ef, nm, origin, OBS, PRED)
        except: continue

        nb_obs = np.zeros((M, OBS, 2), np.float32); nb_fut = np.zeros((M, PRED, 2), np.float32)
        mask = np.zeros(M, np.float32); prov = np.zeros(M, np.int64)
        for i, nb in enumerate(nbs[:M-1]):
            nb_obs[i]=nb['obs']; nb_fut[i]=nb['fut']
            if np.any(np.abs(nb['obs'])>1e-6): mask[i]=1.0
        nb_obs[M-1,:min(adv['obs'].shape[0],OBS)]=adv['obs'][:OBS]
        nb_fut[M-1,:min(adv['fut'].shape[0],PRED)]=adv['fut'][:PRED]
        mask[M-1]=1.0; prov[M-1]=1
        boundary, bmask = sample_drivable_boundary(nm, origin[0], origin[1])
        try: raw, logits = predict_mm(mdl, eo, nb_obs, nb_fut, mask, prov, boundary, bmask, device)
        except: continue
        chosen_safe, chosen_idx, all_safe, info = select_best(raw, logits, nb_fut, mask, proj)
        max_dev = float(np.linalg.norm(chosen_safe - raw[chosen_idx], axis=1).max())
        sc = (80 if info['collision_free'] else 0) + (60 if info['feasible'] else 0) + min(max_dev*20, 60)
        pv = get_per_step_vehs(nusc, wtoks, origin)
        cands.append({'sn': sr['name'], 'sc': sc, 'eo': eo, 'ef': ef, 'adv': adv,
                      'chosen_safe': chosen_safe, 'chosen_idx': chosen_idx,
                      'all_safe': all_safe, 'info': info, 'rp': rp, 'dp': dp, 'ld': ld, 'rd': rd,
                      'per_vehs': pv, 'attack_type': adv.get('type','lane-follow'),
                      'scene_name': sr['name']})
        print(f"  [{len(cands)}] {sr['name']}  sc={sc:.0f}  dev={max_dev:.1f}m")

    cands.sort(key=lambda c: c['sc'], reverse=True)
    sel = cands[:args.n_figures]
    print(f"\nRendering {len(sel)} time-strip figures...")
    for i, c in enumerate(sel, 1):
        opath = os.path.join(odir, f"06_timestrip_{i:02d}_{c['sn']}_{c['attack_type']}.png")
        render_time_strip(c, opath)
    print("Done.")


if __name__ == "__main__":
    main()
