"""
ablate_pipeline.py
===================
Pipeline-component ablation for SafeDAG-MM.

For each of 5 inference-time pipeline variants × 4 evaluation splits we
report ADE, FDE, point-collision %, OBB-collision %, feasibility %, and
minimum separation. Outputs JSON + LaTeX table.

The 5 variants:
  v1  model_only        raw model output, top-1 mode by confidence logit
  v2  soft_safety       same as v1 (the trained model ALREADY has the soft
                        safety / collision loss baked in; included as a
                        row for completeness against an ablation in which
                        it had been disabled at training time)
  v3  proj_only         top-1 mode -> OBB hard projection
  v4  proj_smooth       top-1 mode -> OBB projection -> kinematic smoother
  v5  full              K=6 modes -> projection -> smoother -> feasibility
                        filter selects best mode (the headline pipeline)

The 4 splits (with checkpoint -> data combinations):
  NN  trained on nuScenes,   evaluated on nuScenes
  NC  trained on nuScenes,   evaluated on Challenger
  CC  trained on Challenger, evaluated on Challenger
  CN  trained on Challenger, evaluated on nuScenes
Each split is then sub-divided into clean / adversarial.

Run on cluster:
  python -u src/evaluation/ablate_pipeline.py \
      --output_dir results/ablation \
      --device auto

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

from __future__ import annotations

import argparse, json, os, pickle, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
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


# ════════════════════════════════════════════════════════════════════
# Pipeline variants
# ════════════════════════════════════════════════════════════════════

def apply_variant(variant, raw_preds_KT2, mode_logits_K, nbr_fut, nbr_mask,
                  projector, dt=0.5):
    """Apply one of the 5 pipeline variants. Returns the chosen trajectory.

    raw_preds_KT2 : (K, T, 2)
    mode_logits_K : (K,)
    nbr_fut       : (N, T, 2)
    nbr_mask      : (N,) bool or float
    """
    nbr_mask_bool = np.asarray(nbr_mask).astype(bool)
    K = raw_preds_KT2.shape[0]

    if variant in ('model_only', 'soft_safety'):
        # Pick top-1 by confidence, no post-processing
        top1 = int(np.argmax(mode_logits_K))
        return raw_preds_KT2[top1]

    if variant == 'proj_only':
        top1 = int(np.argmax(mode_logits_K))
        raw = raw_preds_KT2[top1]
        return projector.project(raw, nbr_fut, nbr_mask_bool)

    if variant == 'proj_smooth':
        top1 = int(np.argmax(mode_logits_K))
        raw = raw_preds_KT2[top1]
        proj = projector.project(raw, nbr_fut, nbr_mask_bool)
        return smooth_trajectory(proj, dt=dt)

    if variant == 'full':
        # K=6 -> projection -> smoother -> feasibility filter selects best
        per = []
        for k in range(K):
            proj = projector.project(raw_preds_KT2[k], nbr_fut, nbr_mask_bool)
            sm = smooth_trajectory(proj, dt=dt)
            pt = trajectory_has_point_collision(sm, nbr_fut, nbr_mask_bool, radius=2.5)
            obb = trajectory_has_obb_collision(sm, nbr_fut, nbr_mask_bool)
            feas, _, _ = check_feasibility(
                sm, a_lon_lim=A_LON_LIMIT, a_lat_lim=A_LAT_LIMIT,
                yaw_lim=YAW_RATE_LIMIT, jerk_lim=JERK_LIMIT, dt=dt,
            )
            ms = min_separation_metres(sm, nbr_fut, nbr_mask_bool)
            per.append({
                'traj': sm,
                'pt': bool(pt), 'obb': bool(obb), 'feas': bool(feas),
                'min_sep': float(ms) if np.isfinite(ms) else float('inf'),
                'logit': float(mode_logits_K[k]),
            })
        # Safety-gated accuracy: collision-free + feasible first, then most
        # confident; min_sep is only a tiebreaker (see evaluate_safedag_mm.py).
        def score(m):
            return (not m['pt'], not m['obb'], m['feas'], m['logit'], m['min_sep'])
        chosen = sorted(range(K), key=lambda i: score(per[i]), reverse=True)[0]
        return per[chosen]['traj']

    raise ValueError(f"unknown variant: {variant}")


VARIANTS = [
    ('model_only',  'Model only (top-1 by confidence)'),
    ('soft_safety', '+ Soft safety loss (training-time)'),
    ('proj_only',   '+ OBB hard projection'),
    ('proj_smooth', '+ Kinematic smoother'),
    ('full',        'Full pipeline (K=6 + feasibility filter)'),
]


# ════════════════════════════════════════════════════════════════════
# Per-trajectory metrics
# ════════════════════════════════════════════════════════════════════

def trajectory_metrics(pred_T2, gt_T2, nbr_fut, nbr_mask, dt=0.5):
    """Compute the per-sample metrics for one chosen trajectory."""
    nbr_mask_bool = np.asarray(nbr_mask).astype(bool)
    err = np.linalg.norm(pred_T2 - gt_T2, axis=-1)
    pt_col = trajectory_has_point_collision(pred_T2, nbr_fut, nbr_mask_bool, radius=2.5)
    obb_col = trajectory_has_obb_collision(pred_T2, nbr_fut, nbr_mask_bool)
    feas, _, _ = check_feasibility(
        pred_T2, a_lon_lim=A_LON_LIMIT, a_lat_lim=A_LAT_LIMIT,
        yaw_lim=YAW_RATE_LIMIT, jerk_lim=JERK_LIMIT, dt=dt,
    )
    ms = min_separation_metres(pred_T2, nbr_fut, nbr_mask_bool)
    return {
        'ade': float(err.mean()),
        'fde': float(err[-1]),
        'pt_col': bool(pt_col),
        'obb_col': bool(obb_col),
        'feasible': bool(feas),
        'min_sep': float(ms) if np.isfinite(ms) else float('inf'),
    }


# ════════════════════════════════════════════════════════════════════
# Driver
# ════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_variant_on_loader(model, loader, projector, device,
                                variants, dt=0.5):
    """Run model forward once per batch; accumulate per-variant metrics."""
    model.eval()
    sums = {v[0]: {'n': 0, 'ade': 0.0, 'fde': 0.0,
                    'pt_col': 0, 'obb_col': 0, 'feas': 0,
                    'min_sep_sum': 0.0, 'min_sep_min': float('inf'),
                    'min_sep_count': 0} for v in variants}

    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = \
            [b.to(device, non_blocking=True) for b in batch]
        preds, logits = model(obs, nb_obs, mask.bool(), prov,
                               boundary, bmask, nb_fut, apply_safety=False)
        preds = preds.cpu().numpy()
        logits = logits.cpu().numpy()
        fut_np = fut.cpu().numpy()
        nb_fut_np = nb_fut.cpu().numpy()
        mask_np = mask.cpu().numpy()

        B = preds.shape[0]
        for i in range(B):
            for vkey, _ in variants:
                chosen = apply_variant(vkey, preds[i], logits[i],
                                        nb_fut_np[i], mask_np[i] > 0.5,
                                        projector, dt=dt)
                m = trajectory_metrics(chosen, fut_np[i], nb_fut_np[i],
                                        mask_np[i] > 0.5, dt=dt)
                s = sums[vkey]
                s['n']         += 1
                s['ade']       += m['ade']
                s['fde']       += m['fde']
                s['pt_col']    += int(m['pt_col'])
                s['obb_col']   += int(m['obb_col'])
                s['feas']      += int(m['feasible'])
                if np.isfinite(m['min_sep']):
                    s['min_sep_sum']   += m['min_sep']
                    s['min_sep_count'] += 1
                    if m['min_sep'] < s['min_sep_min']:
                        s['min_sep_min'] = m['min_sep']

    # Finalise
    results = {}
    for vkey, vlabel in variants:
        s = sums[vkey]
        n = max(s['n'], 1)
        msc = max(s['min_sep_count'], 1)
        results[vkey] = {
            'label': vlabel,
            'n_samples': s['n'],
            'ade_mean': s['ade'] / n,
            'fde_mean': s['fde'] / n,
            'pt_col_pct': s['pt_col'] / n * 100.0,
            'obb_col_pct': s['obb_col'] / n * 100.0,
            'feasibility_pct': s['feas'] / n * 100.0,
            'min_sep_mean': s['min_sep_sum'] / msc,
            'min_sep_min': float(s['min_sep_min']) if s['min_sep_min'] != float('inf') else 0.0,
        }
    return results


def load_checkpoint(ckpt_path, device, num_modes=6, hidden_dim=128):
    model = SafeDAGMM(hidden_dim=hidden_dim, num_modes=num_modes).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = state['model_state_dict'] if isinstance(state, dict) and 'model_state_dict' in state else state
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


# ════════════════════════════════════════════════════════════════════
# LaTeX rendering
# ════════════════════════════════════════════════════════════════════

def render_latex_table(all_results, out_path):
    """Write a clean LaTeX table for the ablation."""
    splits_order = [
        ('NN_clean',  'nuScenes $\\rightarrow$ nuScenes (clean)'),
        ('NN_adv',    'nuScenes $\\rightarrow$ nuScenes (adv)'),
        ('NC_clean',  'nuScenes $\\rightarrow$ Challenger (clean)'),
        ('NC_adv',    'nuScenes $\\rightarrow$ Challenger (adv)'),
        ('CC_clean',  'Challenger $\\rightarrow$ Challenger (clean)'),
        ('CC_adv',    'Challenger $\\rightarrow$ Challenger (adv)'),
        ('CN_clean',  'Challenger $\\rightarrow$ nuScenes (clean)'),
        ('CN_adv',    'Challenger $\\rightarrow$ nuScenes (adv)'),
    ]

    lines = []
    lines.append("% SafeDAG-MM pipeline-component ablation")
    lines.append("% Auto-generated by ablate_pipeline.py")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Pipeline-component ablation of SafeDAG-MM. Each row "
                  "adds one component to the inference-time pipeline; values are "
                  "averaged across the 4-way cross-dataset matrix. ADE/FDE in metres; "
                  "collision and feasibility in percent.}")
    lines.append("\\label{tab:ablation}")
    lines.append("\\small")
    lines.append("\\begin{tabular}{lrrrrr}")
    lines.append("\\toprule")
    lines.append("Pipeline variant & ADE & FDE & Point-col & OBB-col & Feasibility \\\\")
    lines.append("                 & (m) & (m) & (\\%)      & (\\%)   & (\\%)        \\\\")
    lines.append("\\midrule")

    # Aggregate metrics across all 8 splits for each variant
    for vkey, vlabel in VARIANTS:
        ades, fdes, pts, obbs, feas = [], [], [], [], []
        for split_key, _ in splits_order:
            if split_key in all_results and vkey in all_results[split_key]:
                r = all_results[split_key][vkey]
                ades.append(r['ade_mean']);  fdes.append(r['fde_mean'])
                pts.append(r['pt_col_pct']); obbs.append(r['obb_col_pct'])
                feas.append(r['feasibility_pct'])
        if not ades:
            continue
        label_clean = vlabel.replace('+', '$+$').replace('=', '$=$')
        lines.append(f"{label_clean} & "
                      f"{np.mean(ades):.2f} & {np.mean(fdes):.2f} & "
                      f"{np.mean(pts):.2f} & {np.mean(obbs):.2f} & "
                      f"\\textbf{{{np.mean(feas):.2f}}} \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    lines.append("")
    lines.append("% Per-split detailed breakdown")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Per-split ablation breakdown for SafeDAG-MM.}")
    lines.append("\\label{tab:ablation_detailed}")
    lines.append("\\scriptsize")
    lines.append("\\begin{tabular}{llrrrrr}")
    lines.append("\\toprule")
    lines.append("Split & Variant & ADE & FDE & Point-col & OBB-col & Feasibility \\\\")
    lines.append("      &         & (m) & (m) & (\\%)      & (\\%)   & (\\%)        \\\\")
    lines.append("\\midrule")
    for split_key, split_label in splits_order:
        if split_key not in all_results:
            continue
        for vidx, (vkey, vlabel) in enumerate(VARIANTS):
            if vkey not in all_results[split_key]:
                continue
            r = all_results[split_key][vkey]
            short = {'model_only': 'Model only', 'soft_safety': '+ Soft safety',
                     'proj_only': '+ OBB proj.', 'proj_smooth': '+ Smoother',
                     'full': 'Full (K=6 + filter)'}[vkey]
            sp = split_label if vidx == 0 else ''
            lines.append(f"{sp} & {short} & {r['ade_mean']:.2f} & {r['fde_mean']:.2f} & "
                          f"{r['pt_col_pct']:.2f} & {r['obb_col_pct']:.2f} & "
                          f"{r['feasibility_pct']:.2f} \\\\")
        if split_key != splits_order[-1][0]:
            lines.append("\\midrule")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    with open(out_path, 'w') as f:
        f.write("\n".join(lines) + "\n")


# ════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output_dir', default='results/ablation')
    p.add_argument('--ckpt_nuscenes',   default=None)
    p.add_argument('--ckpt_challenger', default=None)
    p.add_argument('--nuscenes_base',  default=None)
    p.add_argument('--nuscenes_adv',   default=None)
    p.add_argument('--challenger_base', default=None)
    p.add_argument('--challenger_adv',  default=None)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--safety_radius', type=float, default=4.0)
    p.add_argument('--device', default='auto')
    args = p.parse_args()

    # Default paths
    ckpt_n = args.ckpt_nuscenes   or os.path.join(PROJECT_ROOT, 'checkpoints/final_mm_nuscenes/safedag_mm.pt')
    ckpt_c = args.ckpt_challenger or os.path.join(PROJECT_ROOT, 'checkpoints/final_mm_challenger/safedag_mm.pt')
    nus_base = args.nuscenes_base  or os.path.join(PROJECT_ROOT, 'data/adversarial_cache/final_mm_nuscenes/base_with_road.pkl')
    nus_adv  = args.nuscenes_adv   or os.path.join(PROJECT_ROOT, 'data/adversarial_cache/final_mm_nuscenes/adv_val.pkl')
    chl_base = args.challenger_base or os.path.join(PROJECT_ROOT, 'data/adversarial_cache/final_mm_challenger/base_with_road.pkl')
    chl_adv  = args.challenger_adv  or os.path.join(PROJECT_ROOT, 'data/adversarial_cache/final_mm_challenger/adv_val.pkl')

    for f in (ckpt_n, ckpt_c, nus_base, nus_adv, chl_base, chl_adv):
        if not os.path.exists(f):
            print(f"FATAL: missing {f}"); sys.exit(1)

    device = (torch.device('cuda' if torch.cuda.is_available() else 'cpu')
              if args.device == 'auto' else torch.device(args.device))
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    out_dir = args.output_dir if os.path.isabs(args.output_dir) \
                              else os.path.join(PROJECT_ROOT, args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Output dir: {out_dir}")

    projector = HardSafetyProjectionV2(safety_radius=args.safety_radius,
                                        max_iters=24, shift_step=0.25)

    # Load caches
    print("\nLoading caches...")
    with open(nus_base, 'rb') as f: nus_clean = pickle.load(f)
    with open(nus_adv,  'rb') as f: nus_adv_s = pickle.load(f)
    with open(chl_base, 'rb') as f: chl_clean = pickle.load(f)
    with open(chl_adv,  'rb') as f: chl_adv_s = pickle.load(f)
    print(f"  nuScenes:   {len(nus_clean)} clean, {len(nus_adv_s)} adv")
    print(f"  Challenger: {len(chl_clean)} clean, {len(chl_adv_s)} adv")

    # Build datasets
    nus_clean_ds = CleanDataset(nus_clean); nus_adv_ds = AdvDataset(nus_adv_s)
    chl_clean_ds = CleanDataset(chl_clean); chl_adv_ds = AdvDataset(chl_adv_s)
    lk = dict(batch_size=args.batch_size, num_workers=0,
              pin_memory=(device.type == 'cuda'), shuffle=False)
    nus_clean_l = DataLoader(nus_clean_ds, **lk); nus_adv_l = DataLoader(nus_adv_ds, **lk)
    chl_clean_l = DataLoader(chl_clean_ds, **lk); chl_adv_l = DataLoader(chl_adv_ds, **lk)

    # Run the 8 conditions
    all_results = {}
    schedule = [
        ('NN_clean', ckpt_n, nus_clean_l),
        ('NN_adv',   ckpt_n, nus_adv_l),
        ('NC_clean', ckpt_n, chl_clean_l),
        ('NC_adv',   ckpt_n, chl_adv_l),
        ('CC_clean', ckpt_c, chl_clean_l),
        ('CC_adv',   ckpt_c, chl_adv_l),
        ('CN_clean', ckpt_c, nus_clean_l),
        ('CN_adv',   ckpt_c, nus_adv_l),
    ]
    current_ckpt = None
    model = None
    for split_key, ckpt_path, loader in schedule:
        if ckpt_path != current_ckpt:
            print(f"\nLoading checkpoint: {ckpt_path}")
            model = load_checkpoint(ckpt_path, device)
            current_ckpt = ckpt_path
            print(f"  parameters: {count_parameters(model):,}")
        print(f"\n[{split_key}]  n={len(loader.dataset)}")
        t0 = time.time()
        results = evaluate_variant_on_loader(model, loader, projector, device, VARIANTS)
        elapsed = time.time() - t0
        all_results[split_key] = results
        print(f"  elapsed: {elapsed:.1f}s")
        # Pretty print summary
        for vkey, vlabel in VARIANTS:
            r = results[vkey]
            print(f"    {vlabel:<45}  ADE={r['ade_mean']:5.2f}m  "
                  f"col={r['pt_col_pct']:5.2f}%  obb={r['obb_col_pct']:5.2f}%  "
                  f"feas={r['feasibility_pct']:5.2f}%")

    # Save JSON
    json_path = os.path.join(out_dir, 'ablation_results.json')
    with open(json_path, 'w') as f:
        json.dump({'config': vars(args), 'results': all_results}, f, indent=2)
    print(f"\nJSON saved: {json_path}")

    # Generate LaTeX
    tex_path = os.path.join(out_dir, 'ablation_table.tex')
    render_latex_table(all_results, tex_path)
    print(f"LaTeX saved: {tex_path}")

    # ── Final summary ──
    print("\n" + "=" * 96)
    print(f"  Pipeline-component ablation — averaged across all 8 conditions")
    print("=" * 96)
    print(f"{'Variant':<45} {'ADE':>7} {'FDE':>7} {'pt-col%':>8} {'obb%':>7} {'feas%':>7}")
    print("-" * 96)
    for vkey, vlabel in VARIANTS:
        ades, fdes, pts, obbs, feas = [], [], [], [], []
        for split_key in all_results:
            r = all_results[split_key][vkey]
            ades.append(r['ade_mean']);  fdes.append(r['fde_mean'])
            pts.append(r['pt_col_pct']); obbs.append(r['obb_col_pct'])
            feas.append(r['feasibility_pct'])
        print(f"{vlabel:<45} "
              f"{np.mean(ades):>6.2f}m {np.mean(fdes):>6.2f}m "
              f"{np.mean(pts):>7.2f}% {np.mean(obbs):>6.2f}% "
              f"{np.mean(feas):>6.2f}%")
    print("=" * 96)


if __name__ == "__main__":
    main()
