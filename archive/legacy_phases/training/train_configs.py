"""
train_configs.py
=================
Train SafeDAG-LSTM + all baselines across multiple data configurations:

Config A: Train 100% clean nuScenes → eval clean + eval adversarial
Config B: Train 100% adversarial nuScenes → eval clean + eval adversarial  
Config C: Train 100% clean nuScenes → test on Challenger (cross-dataset)
Config D: Train ALL models on 100% adversarial → compare

Uses pre-built caches from train_final.py (base_with_road.pkl, adv_train.pkl, adv_val.pkl)

Run:
    python -u src/training/train_configs.py \
        --nuscenes_cache final_nuscenes \
        --challenger_cache final_challenger \
        --epochs 100 --device auto

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, time, pickle, json, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.safe_dag_lstm import SafeDAGLSTM, SafeDAGLoss, count_parameters
from src.training.train_final import BaselineLSTM, CALSTM, CleanDataset, AdvDataset
from src.models.trajectronpp import TrajectronPP, TrajectronPPLoss
from src.models.qcnet import QCNet, QCNetLoss


# ═════════════════════════════════════════════════════════════════════════════
# Training function (supports all model types)
# ═════════════════════════════════════════════════════════════════════════════

def train_model(model, train_loader, val_loader, device, epochs, lr, name,
                model_type, seed=42):
    """Train any model type with proper seeding."""
    torch.manual_seed(seed)
    np.random.seed(seed)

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

            if torch.isnan(loss):
                continue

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
            print(f"    {name} epoch {epoch:3d}/{epochs} | ADE={avg:.4f}m | best={best_ade:.4f}m")

    if best_state is not None:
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

        # Off-road
        if boundary is not None and bmask.sum() > 0:
            pred_exp = pred.unsqueeze(2)
            bound_exp = boundary.unsqueeze(1)
            bd = torch.norm(pred_exp - bound_exp, dim=-1)
            bd = bd + (1 - bmask).unsqueeze(1) * 1e9
            min_bd = bd.min(dim=-1).values.mean(dim=-1)
            offroad += (min_bd > 20.0).sum().item()

        total += obs.size(0)

    return {
        'ade': round(np.mean(all_ade), 4),
        'fde': round(np.mean(all_fde), 4),
        'col_rate': round(collisions / max(total, 1) * 100, 2),
        'offroad': round(offroad / max(total, 1) * 100, 2),
        'n_samples': total,
    }


def print_eval(name, clean, adv=None):
    """Print evaluation results."""
    print(f"    {name}:")
    print(f"      Clean: ADE={clean['ade']:.3f}m | FDE={clean['fde']:.3f}m | "
          f"Col={clean['col_rate']:.1f}% | OffRd={clean['offroad']:.1f}%")
    if adv:
        dcol = adv['col_rate'] - clean['col_rate']
        print(f"      Adv:   ADE={adv['ade']:.3f}m | FDE={adv['fde']:.3f}m | "
              f"Col={adv['col_rate']:.1f}% | OffRd={adv['offroad']:.1f}%")
        print(f"      ΔCol: {dcol:+.1f}pp")


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--nuscenes_cache', default='final_nuscenes',
                        help='Cache dir name for nuScenes data')
    parser.add_argument('--challenger_cache', default='final_challenger',
                        help='Cache dir name for Challenger data')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    results_dir = os.path.join(PROJECT_ROOT, 'results')
    ckpt_dir = os.path.join(PROJECT_ROOT, 'checkpoints', 'configs')
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    print()
    print("=" * 80)
    print("  MULTI-CONFIG TRAINING PIPELINE")
    print("=" * 80)
    print(f"  Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU:    {torch.cuda.get_device_name(0)}")
    print("=" * 80)

    # ── Load all cached data ──────────────────────────────────────────
    print("\nLoading cached data...")

    nu_cache = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache', args.nuscenes_cache)
    ch_cache = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache', args.challenger_cache)

    # nuScenes
    with open(os.path.join(nu_cache, 'base_with_road.pkl'), 'rb') as f:
        nu_base = pickle.load(f)
    n = len(nu_base)
    nt = int(n * 0.8)
    nu_train_base, nu_val_base = nu_base[:nt], nu_base[nt:]

    with open(os.path.join(nu_cache, 'adv_train.pkl'), 'rb') as f:
        nu_adv_train = pickle.load(f)
    with open(os.path.join(nu_cache, 'adv_val.pkl'), 'rb') as f:
        nu_adv_val = pickle.load(f)

    # Challenger
    with open(os.path.join(ch_cache, 'base_with_road.pkl'), 'rb') as f:
        ch_base = pickle.load(f)
    cn = len(ch_base)
    cnt = int(cn * 0.8)
    ch_val_base = ch_base[cnt:]

    with open(os.path.join(ch_cache, 'adv_val.pkl'), 'rb') as f:
        ch_adv_val = pickle.load(f)

    print(f"  nuScenes:   {nt} train, {n-nt} val")
    print(f"  Challenger: {cn-cnt} val (cross-dataset test)")

    # Build datasets
    nu_clean_train_ds = CleanDataset(nu_train_base)
    nu_clean_val_ds = CleanDataset(nu_val_base)
    nu_adv_train_ds = AdvDataset(nu_adv_train)
    nu_adv_val_ds = AdvDataset(nu_adv_val)
    ch_clean_val_ds = CleanDataset(ch_val_base)
    ch_adv_val_ds = AdvDataset(ch_adv_val)

    kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                  pin_memory=(device.type == 'cuda'))

    # Loaders
    nu_clean_train_loader = DataLoader(nu_clean_train_ds, shuffle=True, **kwargs)
    nu_adv_train_loader = DataLoader(nu_adv_train_ds, shuffle=True, **kwargs)
    nu_clean_val_loader = DataLoader(nu_clean_val_ds, shuffle=False, **kwargs)
    nu_adv_val_loader = DataLoader(nu_adv_val_ds, shuffle=False, **kwargs)
    ch_clean_val_loader = DataLoader(ch_clean_val_ds, shuffle=False, **kwargs)
    ch_adv_val_loader = DataLoader(ch_adv_val_ds, shuffle=False, **kwargs)

    all_results = {}
    H = args.hidden_dim

    # ══════════════════════════════════════════════════════════════════
    # CONFIG A: Train 100% CLEAN nuScenes → eval clean + adversarial
    # ══════════════════════════════════════════════════════════════════
    print()
    print("=" * 80)
    print("  CONFIG A: SafeDAG-LSTM trained on 100% CLEAN nuScenes")
    print("=" * 80)

    model_a = SafeDAGLSTM(hidden_dim=H).to(device)
    print(f"  Parameters: {count_parameters(model_a):,}")
    train_model(model_a, nu_clean_train_loader, nu_clean_val_loader, device,
                args.epochs, 1e-3, "SafeDAG (clean-train)", "safedag")
    torch.save(model_a.state_dict(), os.path.join(ckpt_dir, 'safedag_clean_train.pt'))

    a_clean = evaluate_model(model_a, nu_clean_val_loader, device, "safedag")
    a_adv = evaluate_model(model_a, nu_adv_val_loader, device, "safedag")
    print_eval("SafeDAG (train=clean)", a_clean, a_adv)
    all_results['config_a'] = {'clean': a_clean, 'adv': a_adv}

    # ══════════════════════════════════════════════════════════════════
    # CONFIG B: Train 100% ADVERSARIAL nuScenes → eval clean + adv
    # ══════════════════════════════════════════════════════════════════
    print()
    print("=" * 80)
    print("  CONFIG B: SafeDAG-LSTM trained on 100% ADVERSARIAL nuScenes")
    print("=" * 80)

    model_b = SafeDAGLSTM(hidden_dim=H).to(device)
    train_model(model_b, nu_adv_train_loader, nu_clean_val_loader, device,
                args.epochs, 1e-3, "SafeDAG (adv-train)", "safedag")
    torch.save(model_b.state_dict(), os.path.join(ckpt_dir, 'safedag_adv_train.pt'))

    b_clean = evaluate_model(model_b, nu_clean_val_loader, device, "safedag")
    b_adv = evaluate_model(model_b, nu_adv_val_loader, device, "safedag")
    print_eval("SafeDAG (train=adv)", b_clean, b_adv)
    all_results['config_b'] = {'clean': b_clean, 'adv': b_adv}

    # ══════════════════════════════════════════════════════════════════
    # CONFIG C: Train 100% CLEAN nuScenes → test on Challenger
    # ══════════════════════════════════════════════════════════════════
    print()
    print("=" * 80)
    print("  CONFIG C: SafeDAG-LSTM (clean nuScenes) → Challenger cross-test")
    print("=" * 80)

    # Reuse model_a (already trained on clean nuScenes)
    c_ch_clean = evaluate_model(model_a, ch_clean_val_loader, device, "safedag")
    c_ch_adv = evaluate_model(model_a, ch_adv_val_loader, device, "safedag")
    print_eval("SafeDAG (nuScenes→Challenger)", c_ch_clean, c_ch_adv)
    all_results['config_c'] = {'clean': c_ch_clean, 'adv': c_ch_adv}

    # ══════════════════════════════════════════════════════════════════
    # CONFIG D: Train ALL models on 100% adversarial → compare
    # ══════════════════════════════════════════════════════════════════
    print()
    print("=" * 80)
    print("  CONFIG D: ALL models trained on 100% ADVERSARIAL nuScenes")
    print("=" * 80)

    models_config = [
        ("Baseline LSTM", lambda: BaselineLSTM(hidden_dim=H), "baseline", 1e-3),
        ("CA-LSTM", lambda: CALSTM(hidden_dim=H), "calstm", 1e-3),
        ("Trajectron++", lambda: TrajectronPP(hidden_dim=H, n_modes=5), "trajectronpp", 5e-4),
        ("QCNet", lambda: QCNet(d_model=H, n_modes=6), "qcnet", 3e-4),
        ("SafeDAG-LSTM", lambda: SafeDAGLSTM(hidden_dim=H), "safedag", 1e-3),
    ]

    config_d = {}
    for name, build_fn, mtype, lr in models_config:
        print(f"\n  Training {name} on 100% adversarial...")
        model = build_fn().to(device)
        print(f"    Parameters: {count_parameters(model):,}")

        train_model(model, nu_adv_train_loader, nu_clean_val_loader, device,
                    args.epochs, lr, name, mtype)
        torch.save(model.state_dict(),
                   os.path.join(ckpt_dir, f'{mtype}_adv_only.pt'))

        d_clean = evaluate_model(model, nu_clean_val_loader, device, mtype)
        d_adv = evaluate_model(model, nu_adv_val_loader, device, mtype)
        print_eval(f"{name} (adv-train)", d_clean, d_adv)
        config_d[name] = {'clean': d_clean, 'adv': d_adv}

    all_results['config_d'] = config_d

    # ══════════════════════════════════════════════════════════════════
    # SUMMARY TABLES
    # ══════════════════════════════════════════════════════════════════
    print()
    print()
    print("=" * 95)
    print("  SUMMARY: SafeDAG-LSTM across training configurations")
    print("=" * 95)
    print(f"{'Config':<45} {'Eval':<7} {'ADE':<8} {'FDE':<8} {'Col%':<8} {'OffRd%':<8}")
    print("-" * 84)

    configs_summary = [
        ("A: Train clean → eval clean (nuScenes)", all_results['config_a']['clean']),
        ("A: Train clean → eval adv (nuScenes)", all_results['config_a']['adv']),
        ("B: Train adv → eval clean (nuScenes)", all_results['config_b']['clean']),
        ("B: Train adv → eval adv (nuScenes)", all_results['config_b']['adv']),
        ("C: Train clean nuSc → eval clean (Chall)", all_results['config_c']['clean']),
        ("C: Train clean nuSc → eval adv (Chall)", all_results['config_c']['adv']),
    ]

    for label, r in configs_summary:
        print(f"  {label:<43} {r['ade']:<8.3f} {r['fde']:<8.3f} "
              f"{r['col_rate']:<8.1f} {r['offroad']:<8.1f}")

    print()
    print("=" * 95)
    print("  CONFIG D: All models trained on 100% adversarial nuScenes")
    print("=" * 95)
    print(f"{'Model':<22} {'Eval':<6} {'ADE':<8} {'FDE':<8} {'Col%':<8} {'OffRd%':<8}")
    print("-" * 60)

    for name in ['Baseline LSTM', 'CA-LSTM', 'Trajectron++', 'QCNet', 'SafeDAG-LSTM']:
        r = config_d[name]
        c, a = r['clean'], r['adv']
        dcol = a['col_rate'] - c['col_rate']
        print(f"  {name:<20} {'Clean':<6} {c['ade']:<8.3f} {c['fde']:<8.3f} "
              f"{c['col_rate']:<8.1f} {c['offroad']:<8.1f}")
        print(f"  {'':<20} {'Adv':<6} {a['ade']:<8.3f} {a['fde']:<8.3f} "
              f"{a['col_rate']:<8.1f} {a['offroad']:<8.1f}  ΔCol={dcol:+.1f}pp")

    print()
    print("=" * 95)

    # Save
    rpath = os.path.join(results_dir, 'config_experiments.json')
    with open(rpath, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results: {rpath}")
    print(f"  Done: {time.strftime('%c')}")


if __name__ == "__main__":
    main()
