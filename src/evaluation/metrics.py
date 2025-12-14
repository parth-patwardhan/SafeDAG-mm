"""
Evaluation metrics for trajectory prediction.
"""
import torch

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