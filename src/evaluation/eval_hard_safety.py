"""
eval_hard_safety.py
====================
Evaluate SafeDAG-LSTM with hard safety projection.

Cache formats:
  Clean (base_with_road.pkl):
    (ego_obs, ego_fut, nb_obs, nb_fut, boundary, bmask, origin, location)
    8 elements, index 7 is a string like 'boston-seaport'

  Adversarial (adv_val.pkl):
    (ego_obs, ego_fut, nb_obs, nb_fut, mask, prov, boundary, bmask)
    8 elements, index 4 is mask array, index 5 is prov array

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, pickle, argparse, json, time
import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.safe_dag_lstm import SafeDAGLSTM
from src.safety.hard_safety import HardSafetyProjection

M = 6
OBS_LEN, PRED_LEN = 8, 12


def is_clean_sample(sample):
    """Clean samples have a location string at index 7."""
    return isinstance(sample[7], str)


def extract_clean(sample):
    """Clean: (ego_obs, ego_fut, nb_obs, nb_fut, boundary, bmask, origin, location)"""
    ego_obs = np.array(sample[0], dtype=np.float32)
    ego_fut = np.array(sample[1], dtype=np.float32)
    nb_obs_raw = np.array(sample[2], dtype=np.float32)
    nb_fut_raw = np.array(sample[3], dtype=np.float32)
    boundary = np.array(sample[4], dtype=np.float32)
    bmask = np.array(sample[5], dtype=np.float32)
    # sample[6] = origin (numpy), sample[7] = location (string) — not needed

    nb_obs = np.zeros((M, OBS_LEN, 2), dtype=np.float32)
    nb_fut = np.zeros((M, PRED_LEN, 2), dtype=np.float32)
    mask = np.zeros(M, dtype=np.float32)
    prov = np.zeros(M, dtype=np.int64)

    n = min(nb_obs_raw.shape[0], M)
    nb_obs[:n] = nb_obs_raw[:n]
    nb_fut[:n] = nb_fut_raw[:n]
    for i in range(n):
        if np.any(np.abs(nb_obs_raw[i]) > 1e-6):
            mask[i] = 1.0

    return ego_obs, ego_fut, nb_obs, nb_fut, mask, prov, boundary, bmask


def extract_adv(sample):
    """Adv: (ego_obs, ego_fut, nb_obs, nb_fut, mask, prov, boundary, bmask)"""
    ego_obs = np.array(sample[0], dtype=np.float32)
    ego_fut = np.array(sample[1], dtype=np.float32)
    nb_obs_raw = np.array(sample[2], dtype=np.float32)
    nb_fut_raw = np.array(sample[3], dtype=np.float32)
    mask_raw = np.array(sample[4], dtype=np.float32)
    prov_raw = np.array(sample[5], dtype=np.int64)
    boundary = np.array(sample[6], dtype=np.float32)
    bmask = np.array(sample[7], dtype=np.float32)

    nb_obs = np.zeros((M, OBS_LEN, 2), dtype=np.float32)
    nb_fut = np.zeros((M, PRED_LEN, 2), dtype=np.float32)
    mask = np.zeros(M, dtype=np.float32)
    prov = np.zeros(M, dtype=np.int64)

    n = min(nb_obs_raw.shape[0], M)
    nb_obs[:n] = nb_obs_raw[:n]
    nb_fut[:n] = nb_fut_raw[:n]
    mask[:min(len(mask_raw), M)] = mask_raw[:M]
    prov[:min(len(prov_raw), M)] = prov_raw[:M]

    return ego_obs, ego_fut, nb_obs, nb_fut, mask, prov, boundary, bmask


@torch.no_grad()
def get_prediction(model, ego_obs, nb_obs, nb_fut, mask, prov, boundary, bmask, device):
    """Get model prediction."""
    model.eval()
    def t(x, dt=np.float32):
        return torch.from_numpy(np.array(x, dtype=dt)).unsqueeze(0).to(device)

    pred = model(
        t(ego_obs), t(nb_obs), t(mask).bool(),
        t(prov, np.int64),
        t(boundary), t(bmask), t(nb_fut),
        apply_safety=True)
    return pred.squeeze(0).cpu().numpy()


def check_collision(pred, nb_fut, mask, radius=2.0):
    """Check if any predicted point is within radius of any neighbour."""
    for t in range(len(pred)):
        for i in range(len(mask)):
            if mask[i] < 0.5:
                continue
            ts = min(t, nb_fut.shape[1] - 1)
            nb_pos = nb_fut[i, ts]
            if np.all(np.abs(nb_pos) < 1e-6):
                continue
            if np.linalg.norm(pred[t] - nb_pos) < radius:
                return True
    return False


def min_distance(pred, nb_fut, mask):
    """Get minimum distance between prediction and any neighbour."""
    md = float('inf')
    for t in range(len(pred)):
        for i in range(len(mask)):
            if mask[i] < 0.5:
                continue
            ts = min(t, nb_fut.shape[1] - 1)
            nb_pos = nb_fut[i, ts]
            if np.all(np.abs(nb_pos) < 1e-6):
                continue
            d = np.linalg.norm(pred[t] - nb_pos)
            if d < md:
                md = d
    return md


def evaluate_set(model, samples, projector, device, set_name, is_adv=False):
    """Evaluate a full dataset."""
    print(f"\n  Evaluating: {set_name} ({len(samples)} samples)")

    soft_col, hard_col = 0, 0
    soft_ades, hard_ades = [], []
    hard_min_dists = []
    hard_dest_dists = []
    total = 0

    for si, sample in enumerate(samples):
        # Extract based on format
        if is_adv:
            ego_obs, ego_fut, nb_obs, nb_fut, mask, prov, boundary, bmask = extract_adv(sample)
        else:
            ego_obs, ego_fut, nb_obs, nb_fut, mask, prov, boundary, bmask = extract_clean(sample)

        # Model prediction (soft safety)
        soft_pred = get_prediction(model, ego_obs, nb_obs, nb_fut, mask, prov,
                                    boundary, bmask, device)

        # Soft metrics
        soft_ade = np.linalg.norm(soft_pred - ego_fut, axis=1).mean()
        soft_ades.append(soft_ade)
        if check_collision(soft_pred, nb_fut, mask):
            soft_col += 1

        # Hard safety projection (no road polys in cache — collision-only)
        hard_pred, info = projector.project_trajectory(
            soft_pred, nb_fut, mask, road_polys=[], ego_obs=ego_obs)

        # Hard metrics
        hard_ade = np.linalg.norm(hard_pred - ego_fut, axis=1).mean()
        hard_ades.append(hard_ade)

        if check_collision(hard_pred, nb_fut, mask):
            hard_col += 1

        md = min_distance(hard_pred, nb_fut, mask)
        hard_min_dists.append(md)

        dest_d = np.linalg.norm(hard_pred[-1] - ego_fut[-1])
        hard_dest_dists.append(dest_d)

        total += 1

        if (si + 1) % 300 == 0:
            print(f"    {si+1}/{len(samples)} | soft_col={soft_col}/{total} "
                  f"({soft_col/total*100:.1f}%) | hard_col={hard_col}/{total} "
                  f"({hard_col/total*100:.2f}%)")

    results = {
        'n_samples': total,
        'soft_ade': round(float(np.mean(soft_ades)), 4),
        'soft_col_rate': round(soft_col / max(total, 1) * 100, 4),
        'hard_ade': round(float(np.mean(hard_ades)), 4),
        'hard_col_rate': round(hard_col / max(total, 1) * 100, 4),
        'hard_avg_min_dist': round(float(np.mean(hard_min_dists)), 3),
        'hard_avg_dest_dist': round(float(np.mean(hard_dest_dists)), 3),
        'hard_col_count': hard_col,
    }

    print(f"\n    {set_name} — {total} samples:")
    print(f"    {'Metric':<28} {'Soft (model)':<18} {'Hard (projected)':<18}")
    print(f"    {'-'*64}")
    print(f"    {'ADE':<28} {results['soft_ade']:<18.3f} {results['hard_ade']:<18.3f}")
    print(f"    {'Collision rate':<28} {results['soft_col_rate']:<17.3f}% {results['hard_col_rate']:<17.4f}%")
    print(f"    {'Avg min distance':<28} {'—':<18} {results['hard_avg_min_dist']:<18.3f}m")
    print(f"    {'Avg dest proximity':<28} {'—':<18} {results['hard_avg_dest_dist']:<18.3f}m")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', default='final_nuscenes')
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--safety_radius', type=float, default=2.5)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                           else args.device if args.device != 'auto' else 'cpu')

    if args.checkpoint is None:
        args.checkpoint = os.path.join(PROJECT_ROOT, 'checkpoints',
                                        f'{args.dataset_name}_comparison', 'safedag.pt')

    print("=" * 80)
    print("  SafeDAG-LSTM + Hard Safety Projection")
    print("=" * 80)
    print(f"  Dataset:       {args.dataset_name}")
    print(f"  Checkpoint:    {args.checkpoint}")
    print(f"  Safety radius: {args.safety_radius}m")
    print(f"  Device:        {device}")

    # Load model
    print("\nLoading model...")
    model = SafeDAGLSTM(hidden_dim=128).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print("  Model loaded.")

    # Load data
    cache_dir = os.path.join(PROJECT_ROOT, 'data', 'adversarial_cache', args.dataset_name)
    print("Loading data...")

    with open(os.path.join(cache_dir, 'base_with_road.pkl'), 'rb') as f:
        all_base = pickle.load(f)
    n = len(all_base)
    val_base = all_base[int(n * 0.8):]

    with open(os.path.join(cache_dir, 'adv_val.pkl'), 'rb') as f:
        adv_val = pickle.load(f)

    print(f"  Clean val: {len(val_base)} | Adv val: {len(adv_val)}")

    # Verify format
    print(f"  Clean sample length: {len(val_base[0])} | type[7]: {type(val_base[0][7])}")
    print(f"  Adv sample length: {len(adv_val[0])} | type[4]: {type(adv_val[0][4])}")

    projector = HardSafetyProjection(safety_radius=args.safety_radius)

    # Evaluate
    clean_results = evaluate_set(model, val_base, projector, device,
                                  "Clean", is_adv=False)
    adv_results = evaluate_set(model, adv_val, projector, device,
                                "Adversarial", is_adv=True)

    # Summary
    print()
    print("=" * 80)
    print("  FINAL RESULTS")
    print("=" * 80)
    print(f"  {'Scenario':<15} {'Soft Col%':<12} {'Hard Col%':<12} "
          f"{'Hard ADE':<12} {'Min Dist':<12} {'Dest Prox':<12}")
    print(f"  {'-'*75}")
    print(f"  {'Clean':<15} {clean_results['soft_col_rate']:<12.3f}"
          f"{clean_results['hard_col_rate']:<12.4f}"
          f"{clean_results['hard_ade']:<12.3f}"
          f"{clean_results['hard_avg_min_dist']:<12.3f}"
          f"{clean_results['hard_avg_dest_dist']:<12.3f}")
    print(f"  {'Adversarial':<15} {adv_results['soft_col_rate']:<12.3f}"
          f"{adv_results['hard_col_rate']:<12.4f}"
          f"{adv_results['hard_ade']:<12.3f}"
          f"{adv_results['hard_avg_min_dist']:<12.3f}"
          f"{adv_results['hard_avg_dest_dist']:<12.3f}")
    print("=" * 80)

    # Save
    all_results = {
        'dataset': args.dataset_name,
        'safety_radius': args.safety_radius,
        'clean': clean_results,
        'adversarial': adv_results,
        'timestamp': time.strftime('%c'),
    }
    rpath = os.path.join(PROJECT_ROOT, 'results',
                          f'{args.dataset_name}_hard_safety.json')
    os.makedirs(os.path.dirname(rpath), exist_ok=True)
    with open(rpath, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Results: {rpath}")
    print(f"  Done: {time.strftime('%c')}")


if __name__ == "__main__":
    main()
