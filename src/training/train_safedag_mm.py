"""
train_safedag_mm.py
====================
Training pipeline for SafeDAG-MM (multi-modal, K=6).

Mirrors train_final.py's data extraction, adversarial generation, and dataset
infrastructure, but trains only the SafeDAG-MM model using GMM-NLL + WTA
losses with early-stopping on validation ADE-min-of-K.

Run (cluster):
    python -u src/training/train_safedag_mm.py \
        --data_root /data/public/Nuscenes/v1.0-trainval \
        --version v1.0-trainval \
        --epochs 150 --patience 15 \
        --dataset_name final_mm_nuscenes

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, time, pickle, json, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

# Re-use ALL infrastructure from train_final.py — extraction, adversarial gen,
# datasets — only the model and loss differ.
from src.training.train_final import (
    extract_with_map, build_adversarial_cache,
    CleanDataset, AdvDataset,
)
from src.models.safe_dag_mm import SafeDAGMM, SafeDAGMMLoss, count_parameters


# ────────────────────────────────────────────────────────────────────────
# Training loop — early stopping on min-of-K validation ADE
# ────────────────────────────────────────────────────────────────────────

def _move(batch, device):
    return [b.to(device, non_blocking=True) for b in batch]


def train_mm(model, train_loader, val_loader, device,
             epochs=150, lr=1e-3, patience=15, ckpt_path=None, name="SafeDAG-MM"):
    """Train with early stopping. Best checkpoint kept in memory and on disk."""
    criterion = SafeDAGMMLoss(
        lambda_wta=1.0, lambda_gmm=0.5, lambda_div=0.05,
        lambda_col=0.15, lambda_road=0.05, lambda_smooth=0.05,
        lambda_ce=0.5, safety_radius=2.0,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)

    best_minK_ade = float('inf')
    best_state = None
    bad_epochs = 0

    history = []

    for epoch in range(1, epochs + 1):
        # ── Train ─────────────────────────────────────────────────
        model.train()
        train_losses = []
        train_parts_sum = {}
        t0 = time.time()
        for batch in train_loader:
            obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = _move(batch, device)
            optimizer.zero_grad()
            preds, logits = model(obs, nb_obs, mask.bool(), prov,
                                   boundary, bmask, nb_fut, apply_safety=False)
            loss, parts = criterion(preds, logits, fut, nb_fut, mask, prov,
                                     boundary, bmask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_losses.append(parts['total'])
            for k, v in parts.items():
                train_parts_sum[k] = train_parts_sum.get(k, 0.0) + v

        n_batches = max(len(train_losses), 1)
        train_parts_avg = {k: v / n_batches for k, v in train_parts_sum.items()}

        # ── Validate: min-of-K ADE ────────────────────────────────
        model.eval()
        ade_minK = []
        ade_top1 = []  # ADE of the highest-confidence mode
        fde_minK = []
        with torch.no_grad():
            for batch in val_loader:
                obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = _move(batch, device)
                preds, logits = model(obs, nb_obs, mask.bool(), prov,
                                       boundary, bmask, nb_fut, apply_safety=False)
                # preds: (B, K, T, 2)  fut: (B, T, 2)
                err = torch.norm(preds - fut.unsqueeze(1), dim=-1)  # (B, K, T)
                per_mode_ade = err.mean(dim=-1)                      # (B, K)
                per_mode_fde = err[:, :, -1]                          # (B, K)
                minK = per_mode_ade.min(dim=-1).values                # (B,)
                ade_minK.extend(minK.cpu().tolist())
                fde_minK.extend(per_mode_fde.min(dim=-1).values.cpu().tolist())
                top1_idx = logits.argmax(dim=-1)                       # (B,)
                top1 = per_mode_ade[torch.arange(per_mode_ade.shape[0],
                                                 device=device), top1_idx]
                ade_top1.extend(top1.cpu().tolist())

        val_minK_ade = float(np.mean(ade_minK))
        val_minK_fde = float(np.mean(fde_minK))
        val_top1_ade = float(np.mean(ade_top1))

        scheduler.step(val_minK_ade)

        improved = val_minK_ade < best_minK_ade - 1e-4
        if improved:
            best_minK_ade = val_minK_ade
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
            if ckpt_path:
                torch.save({
                    'model_state_dict': best_state,
                    'epoch': epoch,
                    'val_minK_ade': val_minK_ade,
                    'val_top1_ade': val_top1_ade,
                }, ckpt_path)
        else:
            bad_epochs += 1

        elapsed = time.time() - t0
        history.append({
            'epoch': epoch,
            'train_total': float(np.mean(train_losses)),
            'train_parts': train_parts_avg,
            'val_minK_ade': val_minK_ade,
            'val_top1_ade': val_top1_ade,
            'val_minK_fde': val_minK_fde,
            'best_minK_ade': best_minK_ade,
            'bad_epochs': bad_epochs,
            'elapsed_seconds': elapsed,
        })

        tag = "*" if improved else " "
        if epoch % 1 == 0 or epoch == 1 or improved:
            print(f"  {name} ep{epoch:3d}/{epochs} | "
                  f"train={np.mean(train_losses):.3f} "
                  f"(wta={train_parts_avg.get('wta_mse',0):.2f} "
                  f"gmm={train_parts_avg.get('gmm_nll',0):.2f} "
                  f"col={train_parts_avg.get('collision',0):.2f}) | "
                  f"valK={val_minK_ade:.3f}m top1={val_top1_ade:.3f}m | "
                  f"best={best_minK_ade:.3f}m {tag} | "
                  f"{elapsed:.0f}s")

        if bad_epochs >= patience:
            print(f"  Early stopping at epoch {epoch} (patience={patience} hit)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  {name} done. Best val min-K ADE: {best_minK_ade:.4f}m")
    return best_minK_ade, history


# ────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', type=str, default='/data/public/Nuscenes/v1.0-trainval')
    p.add_argument('--version', type=str, default='v1.0-trainval')
    p.add_argument('--epochs', type=int, default=150)
    p.add_argument('--patience', type=int, default=15)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--hidden_dim', type=int, default=128)
    p.add_argument('--num_modes', type=int, default=6)
    p.add_argument('--num_workers', type=int, default=0,
                   help='Keep 0 for the cluster (CUDA fork issues).')
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--dataset_name', type=str, default='final_mm_nuscenes')
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    cache_dir = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache', args.dataset_name)
    ckpt_dir = os.path.join(PROJECT_ROOT, 'checkpoints', args.dataset_name)
    results_dir = os.path.join(PROJECT_ROOT, 'results')
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 70)
    print("  SafeDAG-MM TRAINING")
    print("=" * 70)
    print(f"  Data:        {args.data_root}")
    print(f"  Device:      {device}")
    if device.type == 'cuda':
        print(f"  GPU:         {torch.cuda.get_device_name(0)}")
    print(f"  Epochs:      {args.epochs}  (patience={args.patience})")
    print(f"  K modes:     {args.num_modes}")
    print(f"  Hidden dim:  {args.hidden_dim}")
    print(f"  Batch size:  {args.batch_size}")
    print(f"  Seed:        {args.seed}")
    print(f"  Cache dir:   {cache_dir}")
    print("=" * 70)

    # ── Step 1: Extract data with road boundaries ─────────────────
    base_cache = os.path.join(cache_dir, 'base_with_road.pkl')
    nusc_maps = {}

    if not os.path.exists(base_cache):
        print("\nSTEP 1: Extracting trajectories + road boundaries...")
        from nuscenes.nuscenes import NuScenes
        from nuscenes.map_expansion.map_api import NuScenesMap
        nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)
        print(f"  {len(nusc.scene)} scenes")

        for log in nusc.log:
            loc = log['location']
            if loc not in nusc_maps:
                try:
                    nusc_maps[loc] = NuScenesMap(dataroot=args.data_root, map_name=loc)
                    print(f"  ok map: {loc}")
                except Exception as e:
                    print(f"  warn map {loc}: {e}")
                    nusc_maps[loc] = None

        all_samples = extract_with_map(nusc, nusc_maps)
        with open(base_cache, 'wb') as f:
            pickle.dump(all_samples, f)
    else:
        print("\nSTEP 1: Loading cached data...")
        with open(base_cache, 'rb') as f:
            all_samples = pickle.load(f)
        print(f"  loaded {len(all_samples)} samples")

        # Reload maps for adv gen
        try:
            from nuscenes.map_expansion.map_api import NuScenesMap
            map_locations = set()
            for s in all_samples:
                if len(s) > 7 and s[7] is not None:
                    map_locations.add(s[7])
            for loc in map_locations:
                try:
                    nusc_maps[loc] = NuScenesMap(dataroot=args.data_root, map_name=loc)
                except Exception:
                    pass
        except Exception:
            pass

    n = len(all_samples)
    nt = int(n * 0.8)
    train_base, val_base = all_samples[:nt], all_samples[nt:]
    print(f"  Split: {nt} train, {n - nt} val")

    # ── Step 2: Adversarial cache ─────────────────────────────────
    print("\nSTEP 2: Adversarial generation...")
    adv_train = build_adversarial_cache(
        train_base, os.path.join(cache_dir, 'adv_train.pkl'), nusc_maps=nusc_maps)
    adv_val = build_adversarial_cache(
        val_base, os.path.join(cache_dir, 'adv_val.pkl'), nusc_maps=nusc_maps)

    # ── Datasets / loaders ────────────────────────────────────────
    clean_train = CleanDataset(train_base)
    clean_val = CleanDataset(val_base)
    adv_train_ds = AdvDataset(adv_train)
    adv_val_ds = AdvDataset(adv_val)
    mixed_train = ConcatDataset([clean_train, adv_train_ds])

    print(f"  Clean: {len(clean_train)} train, {len(clean_val)} val")
    print(f"  Mixed train: {len(mixed_train)}")
    print(f"  Adv val: {len(adv_val_ds)}")

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda'),
    )
    train_loader = DataLoader(mixed_train, shuffle=True, **loader_kwargs)
    clean_val_loader = DataLoader(clean_val, shuffle=False, **loader_kwargs)

    # ── Step 3: Build + train model ───────────────────────────────
    print("\nSTEP 3: Building SafeDAG-MM...")
    model = SafeDAGMM(
        hidden_dim=args.hidden_dim,
        num_modes=args.num_modes,
    ).to(device)
    print(f"  Parameters: {count_parameters(model):,}")

    ckpt_path = os.path.join(ckpt_dir, 'safedag_mm.pt')
    print(f"\nSTEP 4: Training (early stopping on val min-K ADE)...")
    best_ade, history = train_mm(
        model, train_loader, clean_val_loader, device,
        epochs=args.epochs, lr=1e-3, patience=args.patience,
        ckpt_path=ckpt_path, name="SafeDAG-MM",
    )

    # ── Save history ──────────────────────────────────────────────
    hist_path = os.path.join(results_dir, f'{args.dataset_name}_history.json')
    with open(hist_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\nHistory:    {hist_path}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Best min-K ADE: {best_ade:.4f}m")

    print("\n" + "=" * 70)
    print(f"  Training complete: {time.strftime('%c')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
