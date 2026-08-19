"""
pipeline_ablation.py  —  Task 4: value of multimodality.
The safety pipeline (OBB projection + kinematic smoother + feasibility filter)
is model-agnostic. We show:
  (1) it lowers collision for a UNIMODAL baseline too (Baseline LSTM, K=1);
  (2) but only K=6 gives the filter a candidate that is SIMULTANEOUSLY
      collision-free AND feasible — so multimodality is what makes the filter
      succeed. We compare, on the same nuScenes clean+adv samples and the same
      r=4 m projection:
        - Baseline LSTM raw        (no pipeline)
        - Baseline LSTM + pipeline (K=1, filter has no choice)
        - SafeDAG-MM  top-1 + pipeline (K=1 ablation of the SAME model)
        - SafeDAG-MM  K=6   + pipeline (full filter)
Honest: all numbers from checkpoints + caches; collisions scored vs GT.
"""
from __future__ import annotations
import argparse, json, os, pickle, sys
import numpy as np, torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)
from src.models.safe_dag_mm import SafeDAGMM, count_parameters
from src.training.train_final import CleanDataset, AdvDataset, BaselineLSTM
from src.safety.hard_safety_v2 import (HardSafetyProjectionV2,
    trajectory_has_point_collision, trajectory_has_obb_collision, min_separation_metres)
from src.safety.kinematic_smoother import smooth_trajectory
from src.evaluation.feasibility_check import (check_feasibility,
    A_LON_LIMIT, A_LAT_LIMIT, YAW_RATE_LIMIT, JERK_LIMIT)
sys.path.insert(0, HERE)
from evaluate_twostage import run_pipeline, _np


def metrics_single(traj, fut, nbr, mb, point_radius, dt, projector=None):
    """Optionally pipeline a single trajectory, then score vs GT neighbours."""
    if projector is not None:
        traj = smooth_trajectory(projector.project(traj, nbr, mb), dt=dt)
    pt = bool(trajectory_has_point_collision(traj, nbr, mb, radius=point_radius))
    ob = bool(trajectory_has_obb_collision(traj, nbr, mb))
    feas, *_ = check_feasibility(traj, a_lon_lim=A_LON_LIMIT, a_lat_lim=A_LAT_LIMIT,
                                 yaw_lim=YAW_RATE_LIMIT, jerk_lim=JERK_LIMIT, dt=dt)
    ade = float(np.linalg.norm(traj - fut, axis=-1).mean())
    return pt, ob, bool(feas), ade


def agg(rows):
    n = max(len(rows['ade']), 1)
    return dict(n=n, ade=float(np.mean(rows['ade'])),
                pt_col=rows['pt']/n*100, obb_col=rows['ob']/n*100, feas=rows['feas']/n*100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mm_checkpoint', required=True)
    ap.add_argument('--baseline_checkpoint', required=True)
    ap.add_argument('--clean_cache', required=True)
    ap.add_argument('--adv_cache', required=True)
    ap.add_argument('--output_json', required=True)
    ap.add_argument('--safety_radius', type=float, default=4.0)
    ap.add_argument('--point_radius', type=float, default=2.5)
    ap.add_argument('--dt', type=float, default=0.5)
    ap.add_argument('--max_clean', type=int, default=0)
    ap.add_argument('--max_adv', type=int, default=0)
    ap.add_argument('--hidden_dim', type=int, default=128)
    ap.add_argument('--num_modes', type=int, default=6)
    ap.add_argument('--max_iters', type=int, default=24)
    ap.add_argument('--shift_step', type=float, default=0.25)
    ap.add_argument('--device', default='auto')
    a = ap.parse_args()
    device = (torch.device('cuda' if torch.cuda.is_available() else 'cpu')
              if a.device == 'auto' else torch.device(a.device))
    proj = HardSafetyProjectionV2(safety_radius=a.safety_radius, max_iters=a.max_iters, shift_step=a.shift_step)

    mm = SafeDAGMM(hidden_dim=a.hidden_dim, num_modes=a.num_modes).to(device)
    ck = torch.load(a.mm_checkpoint, map_location=device, weights_only=False)
    mm.load_state_dict(ck.get('model_state_dict', ck), strict=False); mm.eval()
    base = BaselineLSTM(obs_len=8, pred_len=12, hidden_dim=a.hidden_dim).to(device)
    cb = torch.load(a.baseline_checkpoint, map_location=device, weights_only=False)
    base.load_state_dict(cb.get('model_state_dict', cb), strict=False); base.eval()
    print(f"MM params {count_parameters(mm):,}  baseline params {sum(p.numel() for p in base.parameters()):,}")

    clean = pickle.load(open(a.clean_cache, 'rb')); adv = pickle.load(open(a.adv_cache, 'rb'))
    loaders = (('clean', DataLoader(CleanDataset(clean), batch_size=64, shuffle=False), a.max_clean),
               ('adversarial', DataLoader(AdvDataset(adv), batch_size=64, shuffle=False), a.max_adv))

    variants = ['baseline_raw', 'baseline_pipeline', 'mm_top1_pipeline', 'mm_K6_pipeline']
    out = {'config': vars(a), 'splits': {}}
    for name, ld, mx in loaders:
        acc = {v: {'ade': [], 'pt': 0, 'ob': 0, 'feas': 0} for v in variants}
        n = 0
        for batch in ld:
            obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = batch
            with torch.no_grad():
                preds, logits = mm(obs.to(device), nb_obs.to(device), mask.to(device).bool(),
                                   prov.to(device), boundary.to(device), bmask.to(device),
                                   nb_fut.to(device), apply_safety=False)
                bpred = base(obs.to(device))
            preds = _np(preds); logits = _np(logits); bpred = _np(bpred)
            fut_n = _np(fut); nbf = _np(nb_fut); mk = _np(mask)
            B = preds.shape[0]
            for i in range(B):
                if mx and n >= mx:
                    break
                mb = mk[i] > 0.5
                # baseline raw / + pipeline
                for v, pj in (('baseline_raw', None), ('baseline_pipeline', proj)):
                    pt, ob, fe, ade = metrics_single(bpred[i], fut_n[i], nbf[i], mb, a.point_radius, a.dt, pj)
                    acc[v]['ade'].append(ade); acc[v]['pt'] += pt; acc[v]['ob'] += ob; acc[v]['feas'] += fe
                # MM top-1 + pipeline (K=1 ablation)
                k = int(np.argmax(logits[i]))
                pt, ob, fe, ade = metrics_single(preds[i, k], fut_n[i], nbf[i], mb, a.point_radius, a.dt, proj)
                acc['mm_top1_pipeline']['ade'].append(ade); acc['mm_top1_pipeline']['pt'] += pt
                acc['mm_top1_pipeline']['ob'] += ob; acc['mm_top1_pipeline']['feas'] += fe
                # MM K=6 full filter
                r = run_pipeline(preds[i], logits[i], nbf[i], nbf[i], mb, proj, a.point_radius, a.dt)
                ade6 = float(np.linalg.norm(r['traj'] - fut_n[i], axis=-1).mean())
                acc['mm_K6_pipeline']['ade'].append(ade6); acc['mm_K6_pipeline']['pt'] += r['pt_gt']
                acc['mm_K6_pipeline']['ob'] += r['ob_gt']; acc['mm_K6_pipeline']['feas'] += r['feas']
                n += 1
            if mx and n >= mx:
                break
        out['splits'][name] = {v: agg(acc[v]) for v in variants}
        print(f"\n[{name}] n={out['splits'][name]['mm_K6_pipeline']['n']}")
        for v in variants:
            m = out['splits'][name][v]
            print(f"  {v:20s} ADE={m['ade']:.2f} pt={m['pt_col']:.2f}% obb={m['obb_col']:.2f}% feas={m['feas']:.2f}%")
    os.makedirs(os.path.dirname(a.output_json), exist_ok=True)
    json.dump(out, open(a.output_json, 'w'), indent=2)
    print(f"\nWROTE {a.output_json}")


if __name__ == '__main__':
    main()
