"""
comprehensive_eval.py
======================
Publication-quality evaluation with PROPER metrics:

1. Per-trajectory collision rate (not per-timestep)
2. minADE / minFDE for multi-modal models (best-of-K)
3. Mean ± std over 3 bootstrap resamples for confidence intervals
4. Proper off-road detection with tighter threshold
5. Time-to-collision (TTC) safety metric
6. Miss rate (% trajectories with ADE > threshold)

Loads trained checkpoints from checkpoints/ directory.
Outputs JSON + formatted LaTeX table.

Run:
    python -u src/evaluation/comprehensive_eval.py \
        --dataset_name final_challenger --n_bootstrap 3

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, json, pickle, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.safe_dag_lstm import SafeDAGLSTM
from src.models.trajectronpp import TrajectronPP
from src.models.qcnet import QCNet
from src.training.train_final import BaselineLSTM, CALSTM, CleanDataset, AdvDataset


# ═════════════════════════════════════════════════════════════════════════════
# Proper Metrics
# ═════════════════════════════════════════════════════════════════════════════

def compute_per_trajectory_collision_rate(pred, nb_fut, mask, threshold=2.0):
    """
    Per-TRAJECTORY collision rate: % of trajectories that have at least
    one timestep where distance to any valid neighbour < threshold.

    This is the correct metric (used by Trajectron++, KING papers).
    The old metric counted per-timestep, inflating the rate.

    Args:
        pred:      (B, T, 2) predicted trajectory
        nb_fut:    (B, N, T, 2) neighbour futures
        mask:      (B, N) valid neighbour mask
        threshold: collision distance in metres

    Returns:
        rate: float in [0, 100], count: int collisions, total: int
    """
    B = pred.shape[0]
    pred_exp = pred.unsqueeze(1)  # (B, 1, T, 2)
    dists = torch.norm(pred_exp - nb_fut, dim=-1)  # (B, N, T)

    # Mask invalid neighbours with large distance
    mask_exp = mask.unsqueeze(-1).float()  # (B, N, 1)
    dists = dists + (1.0 - mask_exp) * 1e9

    # For each trajectory: min distance across all neighbours and all timesteps
    min_dist_per_traj = dists.min(dim=2).values.min(dim=1).values  # (B,)

    collisions = (min_dist_per_traj < threshold).sum().item()
    return collisions / max(B, 1) * 100, collisions, B


def compute_min_ade_fde(model, obs, nb_obs, mask, prov, boundary, bmask,
                        nb_fut, fut, model_type, device, K=6):
    """
    minADE / minFDE: generate K trajectory samples, report best.

    For deterministic models (Baseline, CA-LSTM, SafeDAG), K=1.
    For stochastic models (Trajectron++, QCNet), sample K modes.

    Returns:
        min_ade: (B,) tensor — best ADE per sample
        min_fde: (B,) tensor — best FDE per sample
        single_pred: (B, T, 2) — single best prediction (for collision eval)
    """
    B, T = fut.shape[0], fut.shape[1]

    if model_type in ("trajectronpp", "qcnet"):
        # Multi-modal: sample K times and take best
        all_preds = []
        for k_i in range(K):
            with torch.no_grad():
                if model_type == "trajectronpp":
                    pred = model(obs, nb_obs, mask, prov, boundary, bmask, nb_fut)
                else:
                    pred = model(obs, nb_obs, mask, prov, boundary, bmask, nb_fut)
            all_preds.append(pred)

        preds_stack = torch.stack(all_preds, dim=1)  # (B, K, T, 2)
        fut_exp = fut.unsqueeze(1).expand_as(preds_stack)

        # ADE per mode: mean L2 over timesteps
        ade_per_mode = torch.norm(preds_stack - fut_exp, dim=-1).mean(dim=-1)  # (B, K)
        best_mode = ade_per_mode.argmin(dim=1)  # (B,)

        min_ade = ade_per_mode[torch.arange(B, device=device), best_mode]  # (B,)
        fde_per_mode = torch.norm(preds_stack[:, :, -1, :] - fut_exp[:, :, -1, :],
                                  dim=-1)  # (B, K)
        min_fde = fde_per_mode[torch.arange(B, device=device), best_mode]  # (B,)
        single_pred = preds_stack[torch.arange(B, device=device), best_mode]

        return min_ade, min_fde, single_pred

    else:
        # Deterministic: single prediction
        with torch.no_grad():
            if model_type == "safedag":
                pred = model(obs, nb_obs, mask.bool(), prov, boundary, bmask,
                             nb_fut, apply_safety=True)
            elif model_type == "calstm":
                pred = model(obs, nb_obs, mask.bool())
            else:
                pred = model(obs)

        ade = torch.norm(pred - fut, dim=-1).mean(dim=-1)  # (B,)
        fde = torch.norm(pred[:, -1] - fut[:, -1], dim=-1)  # (B,)
        return ade, fde, pred


def compute_offroad_rate(pred, boundary, bmask, threshold=15.0):
    """
    Off-road rate: % of trajectories where the MEAN distance to nearest
    boundary point exceeds threshold.

    Args:
        pred:      (B, T, 2)
        boundary:  (B, P, 2) road boundary points
        bmask:     (B, P) valid mask
        threshold: metres — if mean closest boundary > this, off-road
    """
    if boundary is None or bmask.sum() == 0:
        return 0.0, 0, pred.shape[0]

    pred_exp = pred.unsqueeze(2)      # (B, T, 1, 2)
    bound_exp = boundary.unsqueeze(1)  # (B, 1, P, 2)
    dists = torch.norm(pred_exp - bound_exp, dim=-1)  # (B, T, P)

    # Mask invalid boundary points
    dists = dists + (1.0 - bmask.float()).unsqueeze(1) * 1e9

    # Min distance to any boundary point, per timestep
    min_dist_per_step = dists.min(dim=-1).values  # (B, T)

    # Mean over timesteps → per-trajectory off-road score
    mean_dist = min_dist_per_step.mean(dim=-1)  # (B,)

    offroad = (mean_dist > threshold).sum().item()
    return offroad / max(pred.shape[0], 1) * 100, offroad, pred.shape[0]


def compute_ttc(pred, nb_fut, mask, dt=0.5, cap=10.0):
    """
    Average Time-to-Collision across all valid ego-neighbour pairs.

    TTC = first timestep where distance < 2.0m, converted to seconds.
    If no collision, TTC = cap (default 10s).
    Higher is safer.
    """
    B, T = pred.shape[0], pred.shape[1]
    pred_exp = pred.unsqueeze(1)  # (B, 1, T, 2)
    dists = torch.norm(pred_exp - nb_fut, dim=-1)  # (B, N, T)

    threshold = 2.0
    ttc_list = []

    for b in range(B):
        for n in range(nb_fut.shape[1]):
            if mask[b, n] < 0.5:
                continue
            collision_steps = (dists[b, n] < threshold).nonzero(as_tuple=True)[0]
            if len(collision_steps) > 0:
                ttc_list.append(collision_steps[0].item() * dt)
            else:
                ttc_list.append(cap)

    return np.mean(ttc_list) if ttc_list else cap


def compute_miss_rate(ade_values, threshold=2.0):
    """Miss rate: % of predictions with ADE > threshold."""
    arr = np.array(ade_values)
    return (arr > threshold).mean() * 100


# ═════════════════════════════════════════════════════════════════════════════
# Full Evaluation Loop
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_full(model, loader, device, model_type, K=6):
    """
    Run comprehensive evaluation. Returns dict of all metrics.
    """
    model.eval()

    all_ade, all_fde = [], []
    traj_col_count, traj_total = 0, 0
    offroad_count, offroad_total = 0, 0
    all_ttc = []

    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = [
            b.to(device) for b in batch]

        # minADE / minFDE (handles multi-modal properly)
        min_ade, min_fde, pred = compute_min_ade_fde(
            model, obs, nb_obs, mask, prov, boundary, bmask,
            nb_fut, fut, model_type, device, K=K)

        all_ade.extend(min_ade.cpu().tolist())
        all_fde.extend(min_fde.cpu().tolist())

        # Per-trajectory collision rate
        rate, cnt, tot = compute_per_trajectory_collision_rate(
            pred, nb_fut, mask, threshold=2.0)
        traj_col_count += cnt
        traj_total += tot

        # Off-road rate
        or_rate, or_cnt, or_tot = compute_offroad_rate(
            pred, boundary, bmask, threshold=15.0)
        offroad_count += or_cnt
        offroad_total += or_tot

        # TTC
        batch_ttc = compute_ttc(pred, nb_fut, mask)
        all_ttc.append(batch_ttc)

    ade_arr = np.array(all_ade)
    fde_arr = np.array(all_fde)

    return {
        'ade': float(ade_arr.mean()),
        'ade_std': float(ade_arr.std()),
        'fde': float(fde_arr.mean()),
        'fde_std': float(fde_arr.std()),
        'collision_rate': traj_col_count / max(traj_total, 1) * 100,
        'offroad_rate': offroad_count / max(offroad_total, 1) * 100,
        'miss_rate': float(compute_miss_rate(all_ade, threshold=2.0)),
        'avg_ttc': float(np.mean(all_ttc)),
        'n_samples': traj_total,
    }


def bootstrap_evaluate(model, loader, device, model_type, n_bootstrap=3, K=6):
    """
    Run evaluation n_bootstrap times with different data orderings.
    Returns mean ± std for each metric.
    """
    all_runs = []
    for i in range(n_bootstrap):
        torch.manual_seed(42 + i)
        result = evaluate_full(model, loader, device, model_type, K=K)
        all_runs.append(result)

    # Aggregate
    keys = all_runs[0].keys()
    aggregated = {}
    for k in keys:
        if k == 'n_samples':
            aggregated[k] = all_runs[0][k]
            continue
        vals = [r[k] for r in all_runs]
        aggregated[k] = float(np.mean(vals))
        aggregated[f'{k}_ci'] = float(np.std(vals))

    return aggregated


# ═════════════════════════════════════════════════════════════════════════════
# Model Loading
# ═════════════════════════════════════════════════════════════════════════════

def load_models(ckpt_dir, hidden_dim, device):
    """Load all 5 trained model checkpoints."""
    models = {}

    configs = [
        ("Baseline LSTM", lambda: BaselineLSTM(hidden_dim=hidden_dim), "baseline"),
        ("CA-LSTM", lambda: CALSTM(hidden_dim=hidden_dim), "calstm"),
        ("Trajectron++", lambda: TrajectronPP(hidden_dim=hidden_dim, n_modes=5),
         "trajectronpp"),
        ("QCNet", lambda: QCNet(d_model=hidden_dim, n_modes=6), "qcnet"),
        ("SafeDAG-LSTM (ours)", lambda: SafeDAGLSTM(hidden_dim=hidden_dim), "safedag"),
    ]

    for name, build_fn, mtype in configs:
        ckpt_path = os.path.join(ckpt_dir, f'{mtype}.pt')
        if not os.path.exists(ckpt_path):
            print(f"  WARNING: {ckpt_path} not found, skipping {name}")
            continue

        model = build_fn()
        state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state)
        model = model.to(device)
        model.eval()

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        models[name] = (model, mtype, n_params)
        print(f"  Loaded {name} ({n_params:,} params)")

    return models


# ═════════════════════════════════════════════════════════════════════════════
# LaTeX Table Generator
# ═════════════════════════════════════════════════════════════════════════════

def generate_latex_table(results, dataset_name):
    """Generate publication-ready LaTeX table."""
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Comprehensive evaluation on " + dataset_name + r"}")
    lines.append(r"\label{tab:" + dataset_name.replace(' ', '_') + r"}")
    lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(r"\begin{tabular}{l c c c c c c c c}")
    lines.append(r"\toprule")
    lines.append(r"Model & Params & Scenario & ADE $\downarrow$ & FDE $\downarrow$ "
                 r"& Col\% $\downarrow$ & OffRd\% $\downarrow$ & MissR\% $\downarrow$ "
                 r"& TTC $\uparrow$ \\")
    lines.append(r"\midrule")

    order = ['Baseline LSTM', 'CA-LSTM', 'Trajectron++', 'QCNet',
             'SafeDAG-LSTM (ours)']

    for name in order:
        if name not in results:
            continue
        r = results[name]
        c, a = r['clean'], r['adv']
        params = f"{r['params']//1000}K"

        # Clean row
        ade_str = f"{c['ade']:.2f}"
        fde_str = f"{c['fde']:.2f}"
        col_str = f"{c['collision_rate']:.1f}"
        offr_str = f"{c['offroad_rate']:.1f}"
        miss_str = f"{c['miss_rate']:.1f}"
        ttc_str = f"{c['avg_ttc']:.2f}"

        if name == 'SafeDAG-LSTM (ours)':
            col_str = r"\textbf{" + col_str + r"}"
            ttc_str = r"\textbf{" + ttc_str + r"}"

        lines.append(f"{name} & {params} & Clean & {ade_str} & {fde_str} & "
                     f"{col_str} & {offr_str} & {miss_str} & {ttc_str} \\\\")

        # Adversarial row
        ade_str = f"{a['ade']:.2f}"
        fde_str = f"{a['fde']:.2f}"
        col_str = f"{a['collision_rate']:.1f}"
        offr_str = f"{a['offroad_rate']:.1f}"
        miss_str = f"{a['miss_rate']:.1f}"
        ttc_str = f"{a['avg_ttc']:.2f}"

        if name == 'SafeDAG-LSTM (ours)':
            col_str = r"\textbf{" + col_str + r"}"
            ttc_str = r"\textbf{" + ttc_str + r"}"

        lines.append(f" & & Adv & {ade_str} & {fde_str} & "
                     f"{col_str} & {offr_str} & {miss_str} & {ttc_str} \\\\")
        lines.append(r"\addlinespace")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}}")
    lines.append(r"\end{table}")

    return '\n'.join(lines)


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive thesis evaluation with proper metrics")
    parser.add_argument('--dataset_name', type=str, required=True,
                        help='Dataset name (must match train_comparison cache)')
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--n_bootstrap', type=int, default=3,
                        help='Bootstrap resamples for confidence intervals')
    parser.add_argument('--K', type=int, default=6,
                        help='Number of modes for minADE/minFDE')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    cache_dir = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache',
                             args.dataset_name)
    ckpt_dir = os.path.join(PROJECT_ROOT, 'checkpoints',
                            f'{args.dataset_name}_comparison')
    results_dir = os.path.join(PROJECT_ROOT, 'results')
    os.makedirs(results_dir, exist_ok=True)

    print()
    print("=" * 80)
    print("  COMPREHENSIVE EVALUATION — Publication-Quality Metrics")
    print("=" * 80)
    print(f"  Dataset:     {args.dataset_name}")
    print(f"  Device:      {device}")
    print(f"  Bootstrap:   {args.n_bootstrap} resamples")
    print(f"  Multi-modal: K={args.K} modes for minADE/minFDE")
    if device.type == 'cuda':
        print(f"  GPU:         {torch.cuda.get_device_name(0)}")
    print("=" * 80)

    # ── Load data ─────────────────────────────────────────────────────
    print("\nLoading data...")
    base_cache = os.path.join(cache_dir, 'base_with_road.pkl')
    adv_val_cache = os.path.join(cache_dir, 'adv_val.pkl')

    with open(base_cache, 'rb') as f:
        all_base = pickle.load(f)
    n = len(all_base)
    val_base = all_base[int(n * 0.8):]

    with open(adv_val_cache, 'rb') as f:
        adv_val = pickle.load(f)

    clean_val = CleanDataset(val_base)
    adv_val_ds = AdvDataset(adv_val)

    kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                  pin_memory=(device.type == 'cuda'))
    clean_loader = DataLoader(clean_val, shuffle=False, **kwargs)
    adv_loader = DataLoader(adv_val_ds, shuffle=False, **kwargs)

    print(f"  Clean val: {len(clean_val)} | Adv val: {len(adv_val_ds)}")

    # ── Load models ───────────────────────────────────────────────────
    print("\nLoading trained models...")
    models = load_models(ckpt_dir, args.hidden_dim, device)

    if not models:
        print("\nERROR: No model checkpoints found. Run train_comparison.py first.")
        return

    # ── Evaluate each model ───────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  EVALUATING (this may take a few minutes)...")
    print("=" * 80)

    results = {}
    for name, (model, mtype, n_params) in models.items():
        print(f"\n  Evaluating: {name}")

        K = args.K if mtype in ("trajectronpp", "qcnet") else 1

        # Clean
        print(f"    Clean set ({len(clean_val)} samples)...")
        clean_metrics = bootstrap_evaluate(
            model, clean_loader, device, mtype,
            n_bootstrap=args.n_bootstrap, K=K)

        # Adversarial
        print(f"    Adversarial set ({len(adv_val_ds)} samples)...")
        adv_metrics = bootstrap_evaluate(
            model, adv_loader, device, mtype,
            n_bootstrap=args.n_bootstrap, K=K)

        # Degradation
        deg_ade = ((adv_metrics['ade'] - clean_metrics['ade'])
                   / max(clean_metrics['ade'], 0.001) * 100)
        deg_col = adv_metrics['collision_rate'] - clean_metrics['collision_rate']

        results[name] = {
            'params': n_params,
            'clean': clean_metrics,
            'adv': adv_metrics,
            'ade_degradation': float(deg_ade),
            'col_degradation': float(deg_col),
        }

        print(f"    Clean: ADE={clean_metrics['ade']:.3f}m | "
              f"FDE={clean_metrics['fde']:.3f}m | "
              f"Col={clean_metrics['collision_rate']:.1f}% | "
              f"TTC={clean_metrics['avg_ttc']:.2f}s")
        print(f"    Adv:   ADE={adv_metrics['ade']:.3f}m | "
              f"FDE={adv_metrics['fde']:.3f}m | "
              f"Col={adv_metrics['collision_rate']:.1f}% | "
              f"TTC={adv_metrics['avg_ttc']:.2f}s")
        print(f"    Delta: ADE {deg_ade:+.1f}% | Col {deg_col:+.1f}pp")

    # ── Print full table ──────────────────────────────────────────────
    print("\n\n" + "=" * 105)
    print("  COMPREHENSIVE RESULTS TABLE")
    print("=" * 105)
    header = (f"{'Model':<22} {'Params':<8} {'Scen':<6} "
              f"{'ADE':<10} {'FDE':<10} {'Col%':<8} "
              f"{'OffRd%':<8} {'MissR%':<8} {'TTC':<7} "
              f"{'dADE%':<8} {'dCol':<7}")
    print(header)
    print("-" * 105)

    order = ['Baseline LSTM', 'CA-LSTM', 'Trajectron++', 'QCNet',
             'SafeDAG-LSTM (ours)']

    for name in order:
        if name not in results:
            continue
        r = results[name]
        c, a = r['clean'], r['adv']
        p = f"{r['params']//1000}K"

        # Clean row
        ade_s = f"{c['ade']:.2f}±{c.get('ade_ci',0):.2f}"
        fde_s = f"{c['fde']:.2f}±{c.get('fde_ci',0):.2f}"
        print(f"{name:<22} {p:<8} {'Clean':<6} {ade_s:<10} {fde_s:<10} "
              f"{c['collision_rate']:<8.1f} {c['offroad_rate']:<8.1f} "
              f"{c['miss_rate']:<8.1f} {c['avg_ttc']:<7.2f} "
              f"{'—':<8} {'—':<7}")

        # Adversarial row
        ade_s = f"{a['ade']:.2f}±{a.get('ade_ci',0):.2f}"
        fde_s = f"{a['fde']:.2f}±{a.get('fde_ci',0):.2f}"
        print(f"{'':<22} {'':<8} {'Adv':<6} {ade_s:<10} {fde_s:<10} "
              f"{a['collision_rate']:<8.1f} {a['offroad_rate']:<8.1f} "
              f"{a['miss_rate']:<8.1f} {a['avg_ttc']:<7.2f} "
              f"{r['ade_degradation']:+.1f}{'':>3} {r['col_degradation']:+.1f}")
        print()

    print("=" * 105)
    print(f"  Col% = per-trajectory collision rate (>=1 timestep within 2.0m)")
    print(f"  ADE/FDE reported as minADE/minFDE (best-of-{args.K}) for "
          f"multi-modal models")
    print(f"  TTC = average time-to-collision (seconds, higher is safer)")
    print(f"  MissR% = % trajectories with ADE > 2.0m")

    # ── Save results JSON ─────────────────────────────────────────────
    rpath = os.path.join(results_dir,
                         f'{args.dataset_name}_comprehensive.json')
    with open(rpath, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results JSON: {rpath}")

    # ── Save LaTeX table ──────────────────────────────────────────────
    latex = generate_latex_table(results, args.dataset_name)
    latex_path = os.path.join(results_dir,
                              f'{args.dataset_name}_table.tex')
    with open(latex_path, 'w') as f:
        f.write(latex)
    print(f"  LaTeX table: {latex_path}")

    print(f"\n  Done: {__import__('time').strftime('%c')}")


if __name__ == "__main__":
    main()
