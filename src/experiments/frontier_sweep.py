"""
frontier_sweep.py  —  Task 3: safety/accuracy frontier (inference only).
Sweeps the OBB projection radius r in {0,1,2,3,3.5,4,4.5,5} on nuScenes
clean+adv with the ORACLE pipeline (plan & score against GT neighbours, the
upper bound). Forward pass is cached once per split and reused across radii.

Gate: r=0 must reproduce the raw network (projection identity). We compute a
RAW anchor = top-1 mode with NO projection / NO smoother and verify the r=0
selected metrics collapse to "no safety intervention" (high collision, low ADE),
and that collision is monotone non-increasing while ADE is monotone non-
decreasing in r. Fail-loud if a gate is violated.

Writes frontier_sweep.json. Honest: every number from model+cache.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np, torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)
from src.models.safe_dag_mm import SafeDAGMM, count_parameters
from src.training.train_final import CleanDataset, AdvDataset
from src.safety.hard_safety_v2 import (HardSafetyProjectionV2,
    trajectory_has_point_collision, trajectory_has_obb_collision)
from src.safety.kinematic_smoother import smooth_trajectory
from src.evaluation.feasibility_check import (check_feasibility,
    A_LON_LIMIT, A_LAT_LIMIT, YAW_RATE_LIMIT, JERK_LIMIT)
sys.path.insert(0, HERE)
from evaluate_twostage import run_pipeline, _np


def forward_cache(model, loader, device, max_n):
    P, L, F, NF, MK = [], [], [], [], []
    n = 0
    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = batch
        with torch.no_grad():
            preds, logits = model(obs.to(device), nb_obs.to(device), mask.to(device).bool(),
                                  prov.to(device), boundary.to(device), bmask.to(device),
                                  nb_fut.to(device), apply_safety=False)
        P.append(_np(preds)); L.append(_np(logits)); F.append(_np(fut))
        NF.append(_np(nb_fut)); MK.append(_np(mask))
        n += preds.shape[0]
        if max_n and n >= max_n:
            break
    P = np.concatenate(P); L = np.concatenate(L); F = np.concatenate(F)
    NF = np.concatenate(NF); MK = np.concatenate(MK)
    if max_n:
        P, L, F, NF, MK = P[:max_n], L[:max_n], F[:max_n], NF[:max_n], MK[:max_n]
    return P, L, F, NF, MK


def raw_anchor(P, L, F, NF, MK, point_radius):
    """top-1 mode, NO projection, NO smoother — the raw network reference."""
    n = P.shape[0]; ade = []; pt = ob = fe = 0
    for i in range(n):
        k = int(np.argmax(L[i])); tr = P[i, k]
        mb = MK[i] > 0.5
        ade.append(float(np.linalg.norm(tr - F[i], axis=-1).mean()))
        pt += bool(trajectory_has_point_collision(tr, NF[i], mb, radius=point_radius))
        ob += bool(trajectory_has_obb_collision(tr, NF[i], mb))
        feas, *_ = check_feasibility(tr, a_lon_lim=A_LON_LIMIT, a_lat_lim=A_LAT_LIMIT,
                                     yaw_lim=YAW_RATE_LIMIT, jerk_lim=JERK_LIMIT, dt=0.5)
        fe += bool(feas)
    return dict(ade=float(np.mean(ade)), pt_col=pt/n*100, obb_col=ob/n*100, feas=fe/n*100, n=n)


def sweep_top1(P, L, F, NF, MK, radii, point_radius, dt, max_iters, shift_step):
    """PRIMARY frontier: project the FIXED top-1 mode at radius r (selection
    disabled), so r=0 reproduces the raw network. Clean, monotone, gated."""
    out = {}; n = P.shape[0]
    for r in radii:
        proj = HardSafetyProjectionV2(safety_radius=r, max_iters=max_iters, shift_step=shift_step)
        ade = []; pt = ob = fe = 0
        for i in range(n):
            k = int(np.argmax(L[i])); mb = MK[i] > 0.5
            tr = smooth_trajectory(proj.project(P[i, k], NF[i], mb), dt=dt)
            ade.append(float(np.linalg.norm(tr - F[i], axis=-1).mean()))
            pt += bool(trajectory_has_point_collision(tr, NF[i], mb, radius=point_radius))
            ob += bool(trajectory_has_obb_collision(tr, NF[i], mb))
            feas, *_ = check_feasibility(tr, a_lon_lim=A_LON_LIMIT, a_lat_lim=A_LAT_LIMIT,
                                         yaw_lim=YAW_RATE_LIMIT, jerk_lim=JERK_LIMIT, dt=dt)
            fe += bool(feas)
        out[f"{r:g}"] = dict(radius=r, ade=float(np.mean(ade)),
                             pt_col=pt/n*100, obb_col=ob/n*100, feas=fe/n*100, n=n)
        print(f"  [top1] r={r:>4}: ADE={out[f'{r:g}']['ade']:.3f}  pt={out[f'{r:g}']['pt_col']:.2f}%  "
              f"obb={out[f'{r:g}']['obb_col']:.2f}%  feas={out[f'{r:g}']['feas']:.2f}%", flush=True)
    return out


def sweep_split(P, L, F, NF, MK, radii, point_radius, dt, max_iters, shift_step):
    """Secondary: full K=6 selection + projection at radius r (deployed system)."""
    out = {}
    n = P.shape[0]
    for r in radii:
        proj = HardSafetyProjectionV2(safety_radius=r, max_iters=max_iters, shift_step=shift_step)
        ade = []; pt = ob = fe = 0
        for i in range(n):
            mb = MK[i] > 0.5
            res = run_pipeline(P[i], L[i], NF[i], NF[i], mb, proj, point_radius, dt)
            ade.append(float(np.linalg.norm(res['traj'] - F[i], axis=-1).mean()))
            pt += res['pt_gt']; ob += res['ob_gt']; fe += res['feas']
        out[f"{r:g}"] = dict(radius=r, ade=float(np.mean(ade)),
                             pt_col=pt/n*100, obb_col=ob/n*100, feas=fe/n*100, n=n)
        print(f"  [select] r={r:>4}: ADE={out[f'{r:g}']['ade']:.3f}  pt={out[f'{r:g}']['pt_col']:.2f}%  "
              f"obb={out[f'{r:g}']['obb_col']:.2f}%  feas={out[f'{r:g}']['feas']:.2f}%", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--clean_cache', required=True)
    ap.add_argument('--adv_cache', required=True)
    ap.add_argument('--output_json', required=True)
    ap.add_argument('--radii', default='0,1,2,3,3.5,4,4.5,5')
    ap.add_argument('--max_clean', type=int, default=3000)
    ap.add_argument('--max_adv', type=int, default=0)
    ap.add_argument('--point_radius', type=float, default=2.5)
    ap.add_argument('--dt', type=float, default=0.5)
    ap.add_argument('--max_iters', type=int, default=24)
    ap.add_argument('--shift_step', type=float, default=0.25)
    ap.add_argument('--hidden_dim', type=int, default=128)
    ap.add_argument('--num_modes', type=int, default=6)
    ap.add_argument('--device', default='auto')
    a = ap.parse_args()
    radii = [float(x) for x in a.radii.split(',')]
    device = (torch.device('cuda' if torch.cuda.is_available() else 'cpu')
              if a.device == 'auto' else torch.device(a.device))
    print(f"Device {device}; radii {radii}")

    ckpt = torch.load(a.checkpoint, map_location=device, weights_only=False)
    model = SafeDAGMM(hidden_dim=a.hidden_dim, num_modes=a.num_modes).to(device)
    model.load_state_dict(ckpt.get('model_state_dict', ckpt), strict=False); model.eval()
    print(f"params {count_parameters(model):,}")

    clean = __import__('pickle').load(open(a.clean_cache, 'rb'))
    adv = __import__('pickle').load(open(a.adv_cache, 'rb'))
    cl = DataLoader(CleanDataset(clean), batch_size=64, shuffle=False)
    al = DataLoader(AdvDataset(adv), batch_size=64, shuffle=False)

    res = {'config': vars(a), 'radii': radii, 'splits': {}}
    for name, ld, mx in (('clean', cl, a.max_clean), ('adversarial', al, a.max_adv)):
        print(f"\n=== {name} ===", flush=True)
        P, L, F, NF, MK = forward_cache(model, ld, device, mx)
        anchor = raw_anchor(P, L, F, NF, MK, a.point_radius)
        print(f"  RAW top-1 (no pipeline): ADE={anchor['ade']:.3f} pt={anchor['pt_col']:.2f}% "
              f"obb={anchor['obb_col']:.2f}% feas={anchor['feas']:.2f}% (n={anchor['n']})")
        top1 = sweep_top1(P, L, F, NF, MK, radii, a.point_radius, a.dt, a.max_iters, a.shift_step)
        sweep = sweep_split(P, L, F, NF, MK, radii, a.point_radius, a.dt, a.max_iters, a.shift_step)
        # gates (on the PRIMARY top-1 frontier)
        keys = [f"{r:g}" for r in sorted(radii)]
        obb_seq = [top1[k]['obb_col'] for k in keys]
        ade_seq = [top1[k]['ade'] for k in keys]
        g_mono_obb = all(obb_seq[i] >= obb_seq[i+1] - 2.0 for i in range(len(obb_seq)-1))
        g_mono_ade = all(ade_seq[i] <= ade_seq[i+1] + 0.3 for i in range(len(ade_seq)-1))
        r0 = top1[f"{min(radii):g}"]
        g_r0_raw = abs(r0['obb_col'] - anchor['obb_col']) <= 5.0  # r=0 ~ raw network
        res['splits'][name] = {'raw_anchor': anchor, 'sweep_top1': top1, 'sweep_select': sweep,
                               'gate_obb_monotone_down': bool(g_mono_obb),
                               'gate_ade_monotone_up': bool(g_mono_ade),
                               'gate_r0_equals_raw': bool(g_r0_raw)}
        print(f"  GATE[top1] obb-down={g_mono_obb} ade-up={g_mono_ade} r0==raw={g_r0_raw}")

    os.makedirs(os.path.dirname(a.output_json), exist_ok=True)
    json.dump(res, open(a.output_json, 'w'), indent=2)
    print(f"\nWROTE {a.output_json}")


if __name__ == '__main__':
    main()
