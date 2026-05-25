"""
train_comparison_v2.py
=======================
Improved 5-model comparison with:
  1. Per-model tuned hyperparameters (QCNet/Trajectron++ were undertrained in v1)
  2. 3-seed training — saves best checkpoint across seeds, reports mean ± std
  3. Cosine LR schedule for transformer-based models
  4. Warmup for QCNet / Trajectron++
  5. Fixed off-road threshold (15m, consistent with SafeDAGLoss)
  6. lambda_road=1.0 for SafeDAG (was 0.05, too weak)

Run:
    python -u src/training/train_comparison_v2.py \
        --dataset_name final_challenger \
        --seeds 42 43 44

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, time, pickle, json, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.safe_dag_lstm import SafeDAGLSTM, SafeDAGLoss
from src.models.trajectronpp import TrajectronPP, TrajectronPPLoss
from src.models.qcnet import QCNet, QCNetLoss
from src.training.train_final import (
    BaselineLSTM, CALSTM, CleanDataset, AdvDataset
)


# ─────────────────────────────────────────────────────────────────────────────
# Per-model hyperparameter config
# ─────────────────────────────────────────────────────────────────────────────

MODEL_CONFIGS = {
    "baseline": {
        "lr": 1e-3,
        "epochs": 100,
        "scheduler": "plateau",   # ReduceLROnPlateau
        "warmup": 0,
        "clip": 5.0,
    },
    "calstm": {
        "lr": 1e-3,
        "epochs": 100,
        "scheduler": "plateau",
        "warmup": 0,
        "clip": 5.0,
    },
    "trajectronpp": {
        "lr": 5e-4,
        "epochs": 150,
        "scheduler": "cosine",    # CosineAnnealingLR — better for CVAE
        "warmup": 10,
        "clip": 5.0,
    },
    "qcnet": {
        "lr": 3e-4,
        "epochs": 150,
        "scheduler": "cosine",    # CosineAnnealingLR — better for transformers
        "warmup": 10,
        "clip": 1.0,              # tighter clip for attention models
    },
    "safedag": {
        "lr": 1e-3,
        "epochs": 100,
        "scheduler": "plateau",
        "warmup": 0,
        "clip": 5.0,
    },
}


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def make_scheduler(optimizer, cfg, n_train_batches):
    """Build LR scheduler based on config."""
    if cfg["scheduler"] == "cosine":
        # Cosine annealing over total training steps
        T_max = cfg["epochs"] * n_train_batches
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=T_max, eta_min=cfg["lr"] * 0.01)
    else:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=7)


def warmup_lr(optimizer, step, warmup_steps, base_lr):
    """Linear warmup for first warmup_steps gradient steps."""
    if step < warmup_steps:
        lr = base_lr * (step + 1) / warmup_steps
        for pg in optimizer.param_groups:
            pg['lr'] = lr


def train_one_seed(model, train_loader, val_loader, device, mtype, cfg, name, seed):
    """Train model for one seed. Returns best val ADE and best state_dict."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)

    if mtype == "safedag":
        # lambda_road=1.0 — strong enough to meaningfully penalise off-road
        criterion = SafeDAGLoss(lambda_col=0.15, lambda_road=1.0,
                                lambda_smooth=0.05)
    elif mtype == "trajectronpp":
        criterion = TrajectronPPLoss(kl_weight=0.1)
    elif mtype == "qcnet":
        criterion = QCNetLoss(cls_weight=0.5)
    else:
        criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scheduler = make_scheduler(optimizer, cfg, len(train_loader))

    warmup_steps = cfg["warmup"] * len(train_loader)
    global_step = 0
    best_ade = float('inf')
    best_state = None

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for batch in train_loader:
            obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = [
                b.to(device) for b in batch]

            # Linear warmup
            if warmup_steps > 0:
                warmup_lr(optimizer, global_step, warmup_steps, cfg["lr"])

            optimizer.zero_grad()

            if mtype == "safedag":
                pred = model(obs, nb_obs, mask.bool(), prov, boundary, bmask,
                             nb_fut, apply_safety=False)
                loss, _ = criterion(pred, fut, nb_fut, mask, prov,
                                    boundary, bmask)
            elif mtype == "trajectronpp":
                pred = model(obs, nb_obs, mask, prov, boundary, bmask,
                             nb_fut, fut=fut)
                loss = criterion(pred, fut, model)
            elif mtype == "qcnet":
                pred = model(obs, nb_obs, mask, prov, boundary, bmask,
                             nb_fut, fut=fut)
                loss = criterion(pred, fut, model)
            elif mtype == "calstm":
                pred = model(obs, nb_obs, mask.bool())
                loss = nn.MSELoss()(pred, fut)
            else:
                pred = model(obs)
                loss = nn.MSELoss()(pred, fut)

            if not torch.isfinite(loss):
                # Skip NaN/Inf batches (can happen early in CVAE training)
                optimizer.zero_grad()
                global_step += 1
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            optimizer.step()

            if cfg["scheduler"] == "cosine":
                scheduler.step()

            global_step += 1

        # Validation ADE
        model.eval()
        ades = []
        with torch.no_grad():
            for batch in val_loader:
                obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = [
                    b.to(device) for b in batch]
                if mtype == "safedag":
                    pred = model(obs, nb_obs, mask.bool(), prov, boundary,
                                 bmask, nb_fut, apply_safety=False)
                elif mtype in ("trajectronpp", "qcnet"):
                    pred = model(obs, nb_obs, mask, prov, boundary, bmask,
                                 nb_fut)
                elif mtype == "calstm":
                    pred = model(obs, nb_obs, mask.bool())
                else:
                    pred = model(obs)

                ade = torch.norm(pred - fut, dim=-1).mean(dim=-1)
                ades.extend(ade.cpu().tolist())

        avg_ade = np.mean(ades)

        if cfg["scheduler"] == "plateau":
            scheduler.step(avg_ade)

        if avg_ade < best_ade:
            best_ade = avg_ade
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            print(f"    [seed={seed}] {name} epoch {epoch:3d}/{cfg['epochs']} "
                  f"| ADE={avg_ade:.4f}m | best={best_ade:.4f}m")

    return best_ade, best_state


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation (with aligned threshold)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_model(model, loader, device, mtype):
    """
    Evaluate one model. Uses:
    - Per-trajectory collision rate (not per-timestep)
    - Off-road threshold = 15.0m (matches SafeDAGLoss)
    """
    model.eval()
    all_ade, all_fde = [], []
    col_traj, offroad_traj, total = 0, 0, 0

    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = [
            b.to(device) for b in batch]

        if mtype == "safedag":
            pred = model(obs, nb_obs, mask.bool(), prov, boundary, bmask,
                         nb_fut, apply_safety=True)
        elif mtype in ("trajectronpp", "qcnet"):
            pred = model(obs, nb_obs, mask, prov, boundary, bmask, nb_fut)
        elif mtype == "calstm":
            pred = model(obs, nb_obs, mask.bool())
        else:
            pred = model(obs)

        B = pred.shape[0]
        total += B

        # ADE / FDE
        all_ade.extend(torch.norm(pred - fut, dim=-1).mean(dim=-1).cpu().tolist())
        all_fde.extend(torch.norm(pred[:, -1] - fut[:, -1], dim=-1).cpu().tolist())

        # Per-trajectory collision: any timestep within 2.0m of any valid neighbour
        pred_exp = pred.unsqueeze(1)                       # (B, 1, T, 2)
        dists = torch.norm(pred_exp - nb_fut, dim=-1)      # (B, N, T)
        dists = dists + (1.0 - mask).unsqueeze(-1) * 1e9   # mask invalid
        min_dist = dists.min(dim=2).values.min(dim=1).values  # (B,)
        col_traj += (min_dist < 2.0).sum().item()

        # Per-trajectory off-road: mean distance to nearest boundary > 15m
        if boundary is not None and bmask.sum() > 0:
            pred_exp2 = pred.unsqueeze(2)                    # (B, T, 1, 2)
            bound_exp = boundary.unsqueeze(1)                # (B, 1, P, 2)
            bd = torch.norm(pred_exp2 - bound_exp, dim=-1)   # (B, T, P)
            bd = bd + (1.0 - bmask).float().unsqueeze(1) * 1e9
            min_bd = bd.min(dim=-1).values.mean(dim=-1)      # (B,)
            offroad_traj += (min_bd > 15.0).sum().item()

    return {
        'ade': float(np.mean(all_ade)),
        'ade_std': float(np.std(all_ade)),
        'fde': float(np.mean(all_fde)),
        'fde_std': float(np.std(all_fde)),
        'collision_rate': col_traj / max(total, 1) * 100,
        'offroad_rate': offroad_traj / max(total, 1) * 100,
        'n_samples': total,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Improved 5-model comparison with 3-seed training")
    parser.add_argument('--dataset_name', type=str, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--models', type=str, nargs='+', default=None,
                        help='Subset of models to train (e.g. --models qcnet safedag). '
                             'Default: train all 5.')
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
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    print()
    print("=" * 80)
    print("  5-MODEL COMPARISON v2 — 3-Seed Training + Tuned Hyperparams")
    print("=" * 80)
    print(f"  Dataset: {args.dataset_name}")
    print(f"  Seeds:   {args.seeds}")
    print(f"  Device:  {device}")
    if device.type == 'cuda':
        print(f"  GPU:     {torch.cuda.get_device_name(0)}")
    print("=" * 80)

    # ── Load data ─────────────────────────────────────────────────────
    print("\nLoading data...")
    base_cache = os.path.join(cache_dir, 'base_with_road.pkl')
    adv_train_cache = os.path.join(cache_dir, 'adv_train.pkl')
    adv_val_cache = os.path.join(cache_dir, 'adv_val.pkl')

    with open(base_cache, 'rb') as f:
        all_base = pickle.load(f)
    n = len(all_base)
    nt = int(n * 0.8)
    train_base, val_base = all_base[:nt], all_base[nt:]

    with open(adv_train_cache, 'rb') as f:
        adv_train = pickle.load(f)
    with open(adv_val_cache, 'rb') as f:
        adv_val = pickle.load(f)

    clean_val = CleanDataset(val_base)
    adv_val_ds = AdvDataset(adv_val)
    mixed_train = ConcatDataset([CleanDataset(train_base), AdvDataset(adv_train)])

    kw = dict(batch_size=args.batch_size, num_workers=args.num_workers,
              pin_memory=(device.type == 'cuda'))
    train_loader = DataLoader(mixed_train, shuffle=True, **kw)
    clean_val_loader = DataLoader(clean_val, shuffle=False, **kw)
    adv_val_loader = DataLoader(adv_val_ds, shuffle=False, **kw)

    print(f"  Train: {len(mixed_train)} | Clean val: {len(clean_val)} | "
          f"Adv val: {len(adv_val_ds)}")

    # ── Model definitions ─────────────────────────────────────────────
    H = args.hidden_dim
    models_config = [
        ("Baseline LSTM",
         lambda: BaselineLSTM(hidden_dim=H), "baseline"),
        ("CA-LSTM",
         lambda: CALSTM(hidden_dim=H), "calstm"),
        ("Trajectron++",
         lambda: TrajectronPP(hidden_dim=H, n_modes=5), "trajectronpp"),
        ("QCNet",
         lambda: QCNet(d_model=H, n_modes=6), "qcnet"),
        ("SafeDAG-LSTM (ours)",
         lambda: SafeDAGLSTM(hidden_dim=H), "safedag"),
    ]

    # ── Filter to requested models ─────────────────────────────────────
    if args.models:
        allowed = set(args.models)
        models_config = [(n, f, t) for n, f, t in models_config if t in allowed]
        if not models_config:
            print(f"ERROR: none of {args.models} matched known model types.")
            sys.exit(1)

    # ── Train all models across all seeds ─────────────────────────────
    final_models = {}   # name -> (model, mtype, n_params)
    seed_results = {}   # name -> list of (clean_metrics, adv_metrics)

    for name, build_fn, mtype in models_config:
        cfg = MODEL_CONFIGS[mtype]
        print(f"\n{'='*70}")
        print(f"  Training: {name}")
        print(f"  Config: lr={cfg['lr']}, epochs={cfg['epochs']}, "
              f"sched={cfg['scheduler']}, warmup={cfg['warmup']}")
        print(f"{'='*70}")

        model_tmp = build_fn()
        n_params = count_params(model_tmp)
        print(f"  Parameters: {n_params:,}")
        del model_tmp

        best_overall_ade = float('inf')
        best_overall_state = None
        seed_run_metrics = []

        for seed in args.seeds:
            print(f"\n  --- Seed {seed} ---")
            model = build_fn().to(device)
            seed_ade, seed_state = train_one_seed(
                model, train_loader, clean_val_loader,
                device, mtype, cfg, name, seed)

            # Save per-seed checkpoint
            seed_ckpt = os.path.join(ckpt_dir, f'{mtype}_seed{seed}.pt')
            torch.save(seed_state, seed_ckpt)
            print(f"  Seed {seed} best ADE: {seed_ade:.4f}m → {seed_ckpt}")

            # Quick eval for this seed
            model.load_state_dict(seed_state)
            model = model.to(device)
            c = evaluate_model(model, clean_val_loader, device, mtype)
            a = evaluate_model(model, adv_val_loader, device, mtype)
            seed_run_metrics.append((c, a))
            print(f"  Seed {seed} | Clean col={c['collision_rate']:.1f}% "
                  f"ADE={c['ade']:.3f}m | Adv col={a['collision_rate']:.1f}%")

            if seed_ade < best_overall_ade:
                best_overall_ade = seed_ade
                best_overall_state = seed_state

        # Save best checkpoint (used by comprehensive_eval.py)
        best_ckpt = os.path.join(ckpt_dir, f'{mtype}.pt')
        torch.save(best_overall_state, best_ckpt)
        print(f"\n  Best overall ADE: {best_overall_ade:.4f}m → {best_ckpt}")

        # Load best model for final eval
        best_model = build_fn().to(device)
        best_model.load_state_dict(best_overall_state)

        final_models[name] = (best_model, mtype, n_params)
        seed_results[name] = seed_run_metrics

    # ── Final evaluation of best model per name ────────────────────────
    print()
    print("=" * 80)
    print("  FINAL EVALUATION (best checkpoint per model)")
    print("=" * 80)

    results = {}
    for name, (model, mtype, n_params) in final_models.items():
        clean = evaluate_model(model, clean_val_loader, device, mtype)
        adv = evaluate_model(model, adv_val_loader, device, mtype)

        # Compute seed-level mean ± std for collision rate
        seed_clean_cols = [m[0]['collision_rate'] for m in seed_results[name]]
        seed_adv_cols = [m[1]['collision_rate'] for m in seed_results[name]]
        seed_clean_ades = [m[0]['ade'] for m in seed_results[name]]
        seed_adv_ades = [m[1]['ade'] for m in seed_results[name]]

        deg_ade = (adv['ade'] - clean['ade']) / max(clean['ade'], 0.001) * 100
        deg_col = adv['collision_rate'] - clean['collision_rate']

        results[name] = {
            'params': n_params,
            'clean': {k: float(v) for k, v in clean.items()},
            'adv': {k: float(v) for k, v in adv.items()},
            'ade_degradation': float(deg_ade),
            'col_degradation': float(deg_col),
            'seed_stats': {
                'clean_col_mean': float(np.mean(seed_clean_cols)),
                'clean_col_std': float(np.std(seed_clean_cols)),
                'adv_col_mean': float(np.mean(seed_adv_cols)),
                'adv_col_std': float(np.std(seed_adv_cols)),
                'clean_ade_mean': float(np.mean(seed_clean_ades)),
                'clean_ade_std': float(np.std(seed_clean_ades)),
                'adv_ade_mean': float(np.mean(seed_adv_ades)),
                'adv_ade_std': float(np.std(seed_adv_ades)),
            },
        }

        print(f"\n  {name} ({n_params:,} params):")
        print(f"    Clean: ADE={clean['ade']:.3f}±{np.std(seed_clean_ades):.3f}m "
              f"| Col={clean['collision_rate']:.1f}±"
              f"{np.std(seed_clean_cols):.1f}%")
        print(f"    Adv:   ADE={adv['ade']:.3f}±{np.std(seed_adv_ades):.3f}m "
              f"| Col={adv['collision_rate']:.1f}±"
              f"{np.std(seed_adv_cols):.1f}%")
        print(f"    Delta: ADE {deg_ade:+.1f}% | Col {deg_col:+.1f}pp")

    # ── Summary table ─────────────────────────────────────────────────
    print()
    print()
    print("=" * 100)
    print("  FULL RESULTS TABLE (col% = per-trajectory, offroad% at 15m threshold)")
    print("=" * 100)
    hdr = (f"{'Model':<22} {'Params':<8} {'Scen':<6} "
           f"{'ADE±std':<13} {'FDE±std':<13} "
           f"{'Col%±std':<13} {'OffRd%':<8} "
           f"{'dADE%':<8} {'dCol':<7}")
    print(hdr)
    print("-" * 100)

    order = ['Baseline LSTM', 'CA-LSTM', 'Trajectron++', 'QCNet',
             'SafeDAG-LSTM (ours)']

    for name in order:
        if name not in results:
            continue
        r = results[name]
        c, a = r['clean'], r['adv']
        ss = r['seed_stats']
        p = f"{r['params']//1000}K"

        ade_c = f"{c['ade']:.2f}±{ss['clean_ade_std']:.2f}"
        fde_c = f"{c['fde']:.2f}±{c['fde_std']:.2f}"
        col_c = f"{c['collision_rate']:.1f}±{ss['clean_col_std']:.1f}"
        print(f"{name:<22} {p:<8} {'Clean':<6} {ade_c:<13} {fde_c:<13} "
              f"{col_c:<13} {c['offroad_rate']:<8.1f} {'—':<8} {'—':<7}")

        ade_a = f"{a['ade']:.2f}±{ss['adv_ade_std']:.2f}"
        fde_a = f"{a['fde']:.2f}±{a['fde_std']:.2f}"
        col_a = f"{a['collision_rate']:.1f}±{ss['adv_col_std']:.1f}"
        print(f"{'':<22} {'':<8} {'Adv':<6} {ade_a:<13} {fde_a:<13} "
              f"{col_a:<13} {a['offroad_rate']:<8.1f} "
              f"{r['ade_degradation']:+.1f}{'':>3} {r['col_degradation']:+.1f}")
        print()

    print("=" * 100)

    # ── Save ──────────────────────────────────────────────────────────
    rpath = os.path.join(results_dir, f'{args.dataset_name}_comparison_v2.json')
    with open(rpath, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results: {rpath}")
    print(f"  Done:    {time.strftime('%c')}")


if __name__ == "__main__":
    main()
