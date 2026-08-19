"""
Evaluation metrics for trajectory prediction.

Two families live here:
  * torch helpers (compute_ade / compute_fde / count_collisions) — legacy, batch-level.
  * numpy per-sample multi-modal helpers (min_ade / min_fde / is_miss) — the canonical
    definitions used by the SafeDAG-MM evaluator so every script reports the same numbers.
"""
import numpy as np
import torch

# Standard nuScenes/Argoverse miss threshold on final displacement (metres).
MISS_THRESHOLD_M = 2.0


def _mode_errors(preds_KT2, gt_T2):
    """Per-mode L2 error over time. preds:(K,T,2) gt:(T,2) -> (K,T)."""
    preds = np.asarray(preds_KT2, dtype=np.float64)
    gt = np.asarray(gt_T2, dtype=np.float64)
    return np.linalg.norm(preds - gt[None], axis=-1)        # (K, T)


def min_ade(preds_KT2, gt_T2):
    """minADE_K: best (over K modes) average displacement error."""
    err = _mode_errors(preds_KT2, gt_T2)                    # (K, T)
    return float(err.mean(axis=-1).min())


def min_fde(preds_KT2, gt_T2):
    """minFDE_K: best (over K modes) final displacement error."""
    err = _mode_errors(preds_KT2, gt_T2)                    # (K, T)
    return float(err[:, -1].min())


def is_miss(preds_KT2, gt_T2, threshold=MISS_THRESHOLD_M):
    """Miss@threshold: True if even the best mode's FDE exceeds `threshold` m."""
    return bool(min_fde(preds_KT2, gt_T2) > threshold)


def compute_ade(pred, gt):
    """Average Displacement Error"""
    errors = torch.norm(pred - gt, dim=-1)
    return errors.mean().item()

def compute_fde(pred, gt):
    """Final Displacement Error"""
    final_error = torch.norm(pred[:, -1] - gt[:, -1], dim=-1)
    return final_error.mean().item()

def count_collisions(trajectories, threshold=2.0):
    """Count collisions in trajectories"""
    N, T, _ = trajectories.shape
    collisions = 0
    
    for t in range(T):
        positions = trajectories[:, t, :]
        for i in range(N):
            for j in range(i+1, N):
                dist = torch.norm(positions[i] - positions[j])
                if dist < threshold:
                    collisions += 1
    
    return collisions

if __name__ == "__main__":
    pred = torch.randn(5, 12, 2)
    gt = torch.randn(5, 12, 2)
    
    ade = compute_ade(pred, gt)
    fde = compute_fde(pred, gt)
    cols = count_collisions(pred)
    
    print(f"✅ ADE: {ade:.3f}m")
    print(f"✅ FDE: {fde:.3f}m")
    print(f"✅ Collisions: {cols}")