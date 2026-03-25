"""
train_comparison.py
====================
Train ALL 5 models on the same data for fair thesis comparison:
  1. Baseline LSTM
  2. CA-LSTM
  3. Trajectron++ (CVAE + social attention + map)
  4. QCNet (query-centric transformer)
  5. SafeDAG-LSTM (ours)

Same data, same splits, same evaluation metrics.
Uses pre-built adversarial caches from train_final.py.

Run:
    python -u src/training/train_comparison.py \
        --dataset_name final_challenger --epochs 100

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, time, pickle, json, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.safe_dag_lstm import SafeDAGLSTM, SafeDAGLoss
from src.models.trajectronpp import TrajectronPP, TrajectronPPLoss
from src.models.qcnet import QCNet, QCNetLoss
from src.training.train_final import (
    BaselineLSTM, CALSTM, CleanDataset, AdvDataset
)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ═════════════════════════════════════════════════════════════════════════════
# Training
# ═════════════════════════════════════════════════════════════════════════════

def train_model(model, train_loader, val_loader, device, epochs, lr, name,
                model_type):
    """Train any model type."""

    if model_type == "safedag":
        criterion = SafeDAGLoss(lambda_col=0.15, lambda_road=0.05, lambda_smooth=0.05)
    elif model_type == "trajectronpp":
        criterion = TrajectronPPLoss(kl_weight=0.1)
    elif model_type == "qcnet":
        criterion = QCNetLoss(cls_weight=0.5)
    else:
        criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)

    best_ade, best_state = float('inf'), None

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = [
                b.to(device) for b in batch]
            optimizer.zero_grad()

            if model_type == "safedag":
                pred = model(obs, nb_obs, mask.bool(), prov, boundary, bmask,
                             nb_fut, apply_safety=False)
                loss, _ = criterion(pred, fut, nb_fut, mask, prov, boundary, bmask)
            elif model_type == "trajectronpp":
                pred = model(obs, nb_obs, mask, prov, boundary, bmask,
                             nb_fut, fut=fut)
                loss = criterion(pred, fut, model)
            elif model_type == "qcnet":
                pred = model(obs, nb_obs, mask, prov, boundary, bmask,
                             nb_fut, fut=fut)
                loss = criterion(pred, fut, model)
            elif model_type == "calstm":
                pred = model(obs, nb_obs, mask.bool())
                loss = nn.MSELoss()(pred, fut)
            else:
                pred = model(obs)
                loss = nn.MSELoss()(pred, fut)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        # Validate
        model.eval()
        ades = []
        with torch.no_grad():
            for batch in val_loader:
                obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = [
                    b.to(device) for b in batch]

                if model_type == "safedag":
                    pred = model(obs, nb_obs, mask.bool(), prov, boundary, bmask,
                                 nb_fut, apply_safety=False)
                elif model_type in ("trajectronpp", "qcnet"):
                    pred = model(obs, nb_obs, mask, prov, boundary, bmask,
                                 nb_fut, fut=fut)
                elif model_type == "calstm":
                    pred = model(obs, nb_obs, mask.bool())
                else:
                    pred = model(obs)

                ade = torch.norm(pred - fut, dim=-1).mean(dim=-1)
                ades.extend(ade.cpu().tolist())

        avg = np.mean(ades)
        scheduler.step(avg)
        if avg < best_ade:
            best_ade = avg
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            print(f"    {name} epoch {epoch:3d}/{epochs} | ADE={avg:.4f}m | "
                  f"best={best_ade:.4f}m")

    model.load_state_dict(best_state)
    print(f"    {name} done. Best ADE: {best_ade:.4f}m")
    return best_ade


# ═════════════════════════════════════════════════════════════════════════════
# Evaluation
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_model(model, loader, device, model_type):
    model.eval()
    all_ade, all_fde = [], []
    collisions, offroad, total = 0, 0, 0

    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = [
            b.to(device) for b in batch]

        if model_type == "safedag":
            pred = model(obs, nb_obs, mask.bool(), prov, boundary, bmask,
                         nb_fut, apply_safety=True)
        elif model_type in ("trajectronpp", "qcnet"):
            pred = model(obs, nb_obs, mask, prov, boundary, bmask, nb_fut)
        elif model_type == "calstm":
            pred = model(obs, nb_obs, mask.bool())
        else:
            pred = model(obs)

        all_ade.extend(torch.norm(pred - fut, dim=-1).mean(dim=-1).cpu().tolist())
        all_fde.extend(torch.norm(pred[:, -1] - fut[:, -1], dim=-1).cpu().tolist())

        # Collision rate
        pe = pred.unsqueeze(1)
        d = torch.norm(pe - nb_fut, dim=-1).min(dim=-1).values
        dm = d + (1 - mask) * 1e9
        collisions += (dm.min(dim=1).values < 2.0).sum().item()

        # Off-road rate
        if boundary is not None and bmask.sum() > 0:
            pred_exp = pred.unsqueeze(2)
            bound_exp = boundary.unsqueeze(1)
            bd = torch.norm(pred_exp - bound_exp, dim=-1)
            bd = bd + (1 - bmask).unsqueeze(1) * 1e9
            min_bd = bd.min(dim=-1).values.mean(dim=-1)
            offroad += (min_bd > 20.0).sum().item()

        total += obs.size(0)

    return {
        'ade': np.mean(all_ade),
        'fde': np.mean(all_fde),
        'collision_rate': collisions / max(total, 1) * 100,
        'offroad_rate': offroad / max(total, 1) * 100,
    }


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    cache_dir = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache', args.dataset_name)
    ckpt_dir = os.path.join(PROJECT_ROOT, 'checkpoints', f'{args.dataset_name}_comparison')
    results_dir = os.path.join(PROJECT_ROOT, 'results')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    print()
    print("=" * 75)
    print("  5-MODEL COMPARISON: Baseline / CA-LSTM / Trajectron++ / QCNet / SafeDAG")
    print("=" * 75)
    print(f"  Dataset: {args.dataset_name}")
    print(f"  Device:  {device}")
    if device.type == 'cuda':
        print(f"  GPU:     {torch.cuda.get_device_name(0)}")
    print("=" * 75)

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

    clean_train = CleanDataset(train_base)
    clean_val = CleanDataset(val_base)
    adv_train_ds = AdvDataset(adv_train)
    adv_val_ds = AdvDataset(adv_val)
    mixed_train = ConcatDataset([clean_train, adv_train_ds])

    print(f"  Train: {len(mixed_train)} mixed | Val: {len(clean_val)} clean, "
          f"{len(adv_val_ds)} adv")

    kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                  pin_memory=(device.type == 'cuda'))
    train_loader = DataLoader(mixed_train, shuffle=True, **kwargs)
    clean_val_loader = DataLoader(clean_val, shuffle=False, **kwargs)
    adv_val_loader = DataLoader(adv_val_ds, shuffle=False, **kwargs)

    # ── Define all models ─────────────────────────────────────────────
    H = args.hidden_dim
    models_config = [
        ("Baseline LSTM", lambda: BaselineLSTM(hidden_dim=H), "baseline"),
        ("CA-LSTM", lambda: CALSTM(hidden_dim=H), "calstm"),
        ("Trajectron++", lambda: TrajectronPP(hidden_dim=H, n_modes=5), "trajectronpp"),
        ("QCNet", lambda: QCNet(d_model=H, n_modes=6), "qcnet"),
        ("SafeDAG-LSTM (ours)", lambda: SafeDAGLSTM(hidden_dim=H), "safedag"),
    ]

    # ── Train all ─────────────────────────────────────────────────────
    trained = {}
    for name, build_fn, mtype in models_config:
        print(f"\n{'='*60}")
        print(f"  Training: {name}")
        print(f"{'='*60}")

        model = build_fn().to(device)
        n_params = count_params(model)
        print(f"  Parameters: {n_params:,}")

        model_lr = args.lr * 0.3 if mtype == "qcnet" else args.lr
        train_model(model, train_loader, clean_val_loader, device,
                     args.epochs, model_lr, name, mtype)

        torch.save(model.state_dict(), os.path.join(ckpt_dir, f'{mtype}.pt'))
        trained[name] = (model, mtype, n_params)

    # ── Evaluate all ──────────────────────────────────────────────────
    print()
    print("=" * 75)
    print("  EVALUATION")
    print("=" * 75)

    results = {}
    for name, (model, mtype, n_params) in trained.items():
        clean = evaluate_model(model, clean_val_loader, device, mtype)
        adv = evaluate_model(model, adv_val_loader, device, mtype)
        deg_ade = (adv['ade'] - clean['ade']) / max(clean['ade'], 0.001) * 100
        deg_col = adv['collision_rate'] - clean['collision_rate']

        results[name] = {
            'params': n_params,
            'clean': {k: float(v) for k, v in clean.items()},
            'adv': {k: float(v) for k, v in adv.items()},
            'ade_degradation': float(deg_ade),
            'col_degradation': float(deg_col),
        }

        print(f"\n  {name} ({n_params:,} params):")
        print(f"    Clean: ADE={clean['ade']:.3f}m | FDE={clean['fde']:.3f}m | "
              f"Col={clean['collision_rate']:.1f}%")
        print(f"    Adv:   ADE={adv['ade']:.3f}m | FDE={adv['fde']:.3f}m | "
              f"Col={adv['collision_rate']:.1f}%")
        print(f"    Δ ADE: {deg_ade:+.1f}% | Δ Col: {deg_col:+.1f}pp")

    # ── Results table ─────────────────────────────────────────────────
    print()
    print()
    print("=" * 95)
    print("  FULL COMPARISON TABLE")
    print("=" * 95)
    print(f"{'Model':<22} {'Params':<10} {'Scen':<6} {'ADE':<7} {'FDE':<7} "
          f"{'Col%':<7} {'OffRd%':<7} {'ΔADE%':<7} {'ΔCol':<7}")
    print("-" * 90)

    for name in ['Baseline LSTM', 'CA-LSTM', 'Trajectron++', 'QCNet',
                  'SafeDAG-LSTM (ours)']:
        r = results[name]
        c, a = r['clean'], r['adv']
        p = f"{r['params']//1000}K"
        print(f"{name:<22} {p:<10} {'Clean':<6} {c['ade']:<7.3f} {c['fde']:<7.3f} "
              f"{c['collision_rate']:<7.1f} {c['offroad_rate']:<7.1f} {'—':<7} {'—':<7}")
        print(f"{'':<22} {'':<10} {'Adv':<6} {a['ade']:<7.3f} {a['fde']:<7.3f} "
              f"{a['collision_rate']:<7.1f} {a['offroad_rate']:<7.1f} "
              f"{r['ade_degradation']:+.1f}{'':>2} {r['col_degradation']:+.1f}")
        print()

    print("=" * 95)

    # Save
    rpath = os.path.join(results_dir, f'{args.dataset_name}_comparison.json')
    with open(rpath, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results: {rpath}")
    print(f"\n  Done: {time.strftime('%c')}")


if __name__ == "__main__":
    main()