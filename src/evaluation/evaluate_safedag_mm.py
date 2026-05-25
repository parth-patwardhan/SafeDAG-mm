"""
evaluate_safedag_mm.py
=======================
Full evaluation of SafeDAG-MM with the integrated safety pipeline.

Per-sample inference (matches Khaled's design — "feasibility filter as
last step"):

   1. SafeDAG-MM predicts K=6 candidate trajectories + mode confidences
   2. For each candidate:
        - apply OBB hard safety projection (radius 4.0 m)
        - apply kinematic smoother (yaw/a_lon/a_lat/jerk clipped)
        - compute (collision_free, feasible, mode_logit)
   3. Pick the best candidate by:
        score = collision_free * feasible * sigmoid(mode_logit)
      ties broken by mode_logit.

Reports both per-pipeline metrics and the multi-modal min-of-K diagnostics:
  - ADE_minK / ADE_top1 / ADE_selected
  - point_col%, obb_col%, feasibility%
  - min_separation_min, mean

Run on cluster:
   python -u src/evaluation/evaluate_safedag_mm.py \
        --checkpoint $P/checkpoints/final_mm_nuscenes/safedag_mm.pt \
        --clean_cache $P/data/adversarial_cache/final_mm_nuscenes/base_with_road.pkl \
        --adv_cache   $P/data/adversarial_cache/final_mm_nuscenes/adv_val.pkl \
        --output_json $P/results/eval_mm_nuscenes.json

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

from __future__ import annotations

import argparse, json, os, pickle, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.safe_dag_mm import SafeDAGMM, count_parameters
from src.training.train_final import CleanDataset, AdvDataset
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


def _to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def select_best_mode(preds_KT2, mode_logits_K, nbr_fut, nbr_mask,
                     projector, point_radius=2.5, dt=0.5):
    """Apply safety pipeline to all K modes and pick the best one.

    Returns:
        chosen_traj    (T, 2)  — final trajectory (post-projection, post-smoother)
        chosen_index   int     — which of K modes won
        per_mode_info  list[dict] — per-mode diagnostics
        agg            dict    — aggregated metrics (best min sep, etc.)
    """
    K, T, _ = preds_KT2.shape
    per_mode = []
    nbr_mask_bool = np.asarray(nbr_mask).astype(bool)

    for k in range(K):
        raw = preds_KT2[k]
        proj = projector.project(raw, nbr_fut, nbr_mask_bool)
        smooth = smooth_trajectory(proj, dt=dt)

        pt_col = trajectory_has_point_collision(smooth, nbr_fut, nbr_mask_bool,
                                                 radius=point_radius)
        obb_col = trajectory_has_obb_collision(smooth, nbr_fut, nbr_mask_bool)
        feas, _, peaks = check_feasibility(
            smooth, a_lon_lim=A_LON_LIMIT, a_lat_lim=A_LAT_LIMIT,
            yaw_lim=YAW_RATE_LIMIT, jerk_lim=JERK_LIMIT, dt=dt,
        )
        min_sep = min_separation_metres(smooth, nbr_fut, nbr_mask_bool)

        per_mode.append({
            'traj': smooth,
            'point_col': bool(pt_col),
            'obb_col': bool(obb_col),
            'feasible': bool(feas),
            'min_sep': float(min_sep) if np.isfinite(min_sep) else float('inf'),
            'logit': float(mode_logits_K[k]),
            'peaks': peaks,
        })

    # Scoring: prefer collision-free + feasible + high-confidence.
    # Tie-break by min_sep then logit.
    def score(m):
        return (
            not m['point_col'],   # bool prefer True
            not m['obb_col'],
            m['feasible'],
            m['min_sep'],
            m['logit'],
        )

    ranked = sorted(range(K), key=lambda i: score(per_mode[i]), reverse=True)
    chosen = ranked[0]

    chosen_info = per_mode[chosen]
    agg = {
        'any_feasible':  any(m['feasible'] for m in per_mode),
        'any_safe_pt':   any(not m['point_col'] for m in per_mode),
        'any_safe_obb':  any(not m['obb_col'] for m in per_mode),
        'best_min_sep':  max(m['min_sep'] for m in per_mode),
    }
    return chosen_info['traj'], chosen, per_mode, agg


@torch.no_grad()
def run_model_batch(model, batch, device):
    obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = \
        [b.to(device, non_blocking=True) for b in batch]
    preds, logits = model(obs, nb_obs, mask.bool(), prov,
                           boundary, bmask, nb_fut, apply_safety=False)
    return (_to_np(preds), _to_np(logits),
            _to_np(obs), _to_np(fut),
            _to_np(nb_fut), _to_np(mask))


def evaluate(model, loader, projector, device, label,
             point_radius=2.5, dt=0.5, max_samples=0):
    print(f"\n[{label}]")
    n_done = 0
    ades_minK = []
    ades_top1 = []
    ades_chosen = []
    fdes_chosen = []
    pt_col_chosen = 0
    obb_col_chosen = 0
    feas_chosen = 0
    minsep_chosen = []
    any_feas = 0
    any_safe = 0
    t0 = time.time()

    for batch_idx, batch in enumerate(loader):
        preds, logits, obs, fut, nb_fut, mask = run_model_batch(model, batch, device)
        B = preds.shape[0]
        for i in range(B):
            if max_samples and n_done >= max_samples:
                break
            # min-K and top-1 diagnostics
            err = np.linalg.norm(preds[i] - fut[i:i+1], axis=-1)   # (K, T)
            ades_minK.append(float(err.mean(axis=-1).min()))
            top1 = int(np.argmax(logits[i]))
            ades_top1.append(float(err[top1].mean()))

            # Safety pipeline + selection
            chosen_traj, chosen_idx, per_mode, agg = select_best_mode(
                preds[i], logits[i], nb_fut[i], mask[i] > 0.5,
                projector, point_radius=point_radius, dt=dt,
            )
            err_chosen = np.linalg.norm(chosen_traj - fut[i], axis=-1)
            ades_chosen.append(float(err_chosen.mean()))
            fdes_chosen.append(float(err_chosen[-1]))
            chosen_info = per_mode[chosen_idx]
            if chosen_info['point_col']: pt_col_chosen += 1
            if chosen_info['obb_col']:   obb_col_chosen += 1
            if chosen_info['feasible']:  feas_chosen += 1
            if np.isfinite(chosen_info['min_sep']):
                minsep_chosen.append(chosen_info['min_sep'])
            if agg['any_feasible']: any_feas += 1
            if agg['any_safe_pt']:  any_safe += 1
            n_done += 1

        if (batch_idx + 1) % 5 == 0:
            rate = n_done / max(time.time() - t0, 1e-9)
            print(f"  [{n_done}] {rate:.1f}/s  "
                  f"chosen_ADE={np.mean(ades_chosen):.3f}m  "
                  f"chosen_feas={feas_chosen/n_done*100:.1f}%  "
                  f"chosen_obb_col={obb_col_chosen/n_done*100:.1f}%")
        if max_samples and n_done >= max_samples:
            break

    n_done = max(n_done, 1)
    result = {
        'label': label,
        'n_samples': n_done,
        'ade_minK_mean': float(np.mean(ades_minK)),
        'ade_top1_mean': float(np.mean(ades_top1)),
        'ade_chosen_mean': float(np.mean(ades_chosen)),
        'fde_chosen_mean': float(np.mean(fdes_chosen)),
        'chosen_point_col_pct': pt_col_chosen / n_done * 100.0,
        'chosen_obb_col_pct':   obb_col_chosen / n_done * 100.0,
        'chosen_feasible_pct':  feas_chosen / n_done * 100.0,
        'chosen_min_sep_mean':  float(np.mean(minsep_chosen)) if minsep_chosen else 0.0,
        'chosen_min_sep_min':   float(np.min(minsep_chosen))  if minsep_chosen else 0.0,
        'any_safe_pt_pct':      any_safe / n_done * 100.0,
        'any_feasible_pct':     any_feas / n_done * 100.0,
        'elapsed_seconds':      float(time.time() - t0),
    }
    print(f"  -> chosen ADE={result['ade_chosen_mean']:.3f}m  "
          f"FDE={result['fde_chosen_mean']:.3f}m  "
          f"point_col={result['chosen_point_col_pct']:.2f}%  "
          f"obb_col={result['chosen_obb_col_pct']:.2f}%  "
          f"feas={result['chosen_feasible_pct']:.2f}%  "
          f"min_sep_min={result['chosen_min_sep_min']:.2f}m")
    print(f"     minK ADE={result['ade_minK_mean']:.3f}m  "
          f"top1 ADE={result['ade_top1_mean']:.3f}m  "
          f"any_safe={result['any_safe_pt_pct']:.1f}%  "
          f"any_feas={result['any_feasible_pct']:.1f}%")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--clean_cache', required=True,
                   help='base_with_road.pkl (tuple format)')
    p.add_argument('--adv_cache', required=True,
                   help='adv_val.pkl (adversarial tuple format)')
    p.add_argument('--output_json', required=True)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--safety_radius', type=float, default=4.0)
    p.add_argument('--point_radius', type=float, default=2.5)
    p.add_argument('--max_iters', type=int, default=24)
    p.add_argument('--shift_step', type=float, default=0.25)
    p.add_argument('--dt', type=float, default=0.5)
    p.add_argument('--hidden_dim', type=int, default=128)
    p.add_argument('--num_modes', type=int, default=6)
    p.add_argument('--max_samples', type=int, default=0)
    p.add_argument('--device', default='auto', choices=('auto', 'cuda', 'cpu'))
    args = p.parse_args()

    device = (torch.device('cuda' if torch.cuda.is_available() else 'cpu')
              if args.device == 'auto' else torch.device(args.device))
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = SafeDAGMM(hidden_dim=args.hidden_dim, num_modes=args.num_modes).to(device)
    state = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=False)
    model.eval()
    print(f"  parameters: {count_parameters(model):,}")

    projector = HardSafetyProjectionV2(
        safety_radius=args.safety_radius,
        max_iters=args.max_iters,
        shift_step=args.shift_step,
    )
    print(f"Projection: radius={args.safety_radius}m  smoother dt={args.dt}s")

    # Load caches
    print(f"\nLoading clean cache: {args.clean_cache}")
    with open(args.clean_cache, 'rb') as f:
        clean_samples = pickle.load(f)
    print(f"  {len(clean_samples)} samples")

    print(f"Loading adv cache: {args.adv_cache}")
    with open(args.adv_cache, 'rb') as f:
        adv_samples = pickle.load(f)
    print(f"  {len(adv_samples)} samples")

    # Datasets
    clean_ds = CleanDataset(clean_samples)
    adv_ds   = AdvDataset(adv_samples)
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=0,
                         pin_memory=(device.type == 'cuda'))
    clean_loader = DataLoader(clean_ds, shuffle=False, **loader_kwargs)
    adv_loader   = DataLoader(adv_ds,   shuffle=False, **loader_kwargs)

    results = {'config': vars(args), 'splits': []}
    results['splits'].append(evaluate(
        model, clean_loader, projector, device,
        label='clean', point_radius=args.point_radius, dt=args.dt,
        max_samples=args.max_samples,
    ))
    results['splits'].append(evaluate(
        model, adv_loader, projector, device,
        label='adversarial', point_radius=args.point_radius, dt=args.dt,
        max_samples=args.max_samples,
    ))

    # Summary
    print("\n" + "=" * 100)
    print(f"{'split':<14} {'n':>6} {'ADEsel':>8} {'FDEsel':>8} "
          f"{'pt%':>6} {'obb%':>6} {'feas%':>7} {'minsep':>8} {'anysafe%':>9}")
    print("-" * 100)
    for s in results['splits']:
        print(f"{s['label']:<14} {s['n_samples']:>6} "
              f"{s['ade_chosen_mean']:>7.2f}m "
              f"{s['fde_chosen_mean']:>7.2f}m "
              f"{s['chosen_point_col_pct']:>5.2f}% "
              f"{s['chosen_obb_col_pct']:>5.2f}% "
              f"{s['chosen_feasible_pct']:>6.2f}% "
              f"{s['chosen_min_sep_min']:>7.2f}m "
              f"{s['any_safe_pt_pct']:>8.1f}%")
    print("=" * 100)

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults: {args.output_json}")


if __name__ == "__main__":
    main()
