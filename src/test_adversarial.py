"""
test_adversarial.py
===================
Self-contained test suite for the adversarial insertion pipeline.

Runs entirely on synthetic data — no nuScenes required.
Designed for Mac Intel i7 (CPU only).

Run this FIRST to verify zero errors before touching real data:
    cd ~/Downloads/MastersThesis/d1551
    source env/bin/activate
    python src/test_adversarial.py

If all tests pass with ✅, your pipeline is ready.
"""

import sys
import os
import torch
import numpy as np

# Add src to path so imports work
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from adversarial_inserter import (
    AdversarialInserter,
    generate_kinematic_trajectory,
    collision_objective,
    visualize_insertion,
    InsertionResult
)
from modified_dataset import AdversariallyModifiedDataset, build_modified_dataset
from torch.utils.data import Dataset


# ─────────────────────────────────────────────────────────────────────────────
# Minimal synthetic dataset for testing
# ─────────────────────────────────────────────────────────────────────────────

class SyntheticTrajDataset(Dataset):
    """
    Generates simple synthetic ego trajectories — straight lines, curves.
    Used purely for unit testing without any real data dependency.
    """

    def __init__(self, n_samples: int = 50, obs_len: int = 8, pred_len: int = 12):
        self.n_samples = n_samples
        self.obs_len = obs_len
        self.pred_len = pred_len
        torch.manual_seed(42)

        self.samples = []
        for i in range(n_samples):
            # Ego: drives mostly forward with slight random curve
            speed = 3.0 + torch.rand(1).item() * 4.0
            curve = (torch.rand(1).item() - 0.5) * 0.1

            obs_x = torch.arange(obs_len, dtype=torch.float32) * speed * 0.5
            obs_y = obs_x ** 2 * curve
            obs = torch.stack([obs_x, obs_y], dim=1)

            fut_x = (obs_len + torch.arange(pred_len, dtype=torch.float32)) * speed * 0.5
            fut_y = fut_x ** 2 * curve
            fut = torch.stack([fut_x, fut_y], dim=1)

            # 3 original neighbors — slightly randomized
            n_neighbors = 3
            nb_obs = torch.zeros(n_neighbors, obs_len, 2)
            nb_fut = torch.zeros(n_neighbors, pred_len, 2)
            for j in range(n_neighbors):
                offset = torch.randn(2) * 5
                nb_obs[j] = obs + offset
                nb_fut[j] = fut + offset

            self.samples.append((obs, fut, nb_obs, nb_fut))

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        return self.samples[idx]


# ─────────────────────────────────────────────────────────────────────────────
# Test utilities
# ─────────────────────────────────────────────────────────────────────────────

PASS = "✅"
FAIL = "❌"
results = []


def run_test(name: str, fn):
    try:
        fn()
        print(f"{PASS} {name}")
        results.append((name, True))
    except Exception as e:
        print(f"{FAIL} {name}")
        print(f"     Error: {e}")
        import traceback
        traceback.print_exc()
        results.append((name, False))


# ─────────────────────────────────────────────────────────────────────────────
# Individual tests
# ─────────────────────────────────────────────────────────────────────────────

def test_kinematic_model():
    """generate_kinematic_trajectory produces correct shape and is differentiable."""
    x0 = torch.nn.Parameter(torch.tensor(0.0))
    y0 = torch.nn.Parameter(torch.tensor(0.0))
    h  = torch.nn.Parameter(torch.tensor(0.0))
    v  = torch.nn.Parameter(torch.tensor(5.0))

    traj = generate_kinematic_trajectory(x0, y0, h, v, num_steps=12, dt=0.5)

    assert traj.shape == (12, 2), f"Expected (12,2), got {traj.shape}"

    # Verify it's differentiable — backprop should work
    loss = traj.sum()
    loss.backward()
    assert x0.grad is not None, "Gradient did not flow to x0"
    assert v.grad is not None, "Gradient did not flow to speed"


def test_kinematic_constant_velocity():
    """Constant velocity: x should increase linearly."""
    traj = generate_kinematic_trajectory(
        torch.tensor(0.0), torch.tensor(0.0),
        torch.tensor(0.0),  # heading = 0 → moves along x axis
        torch.tensor(2.0),  # speed = 2 m/s
        num_steps=5, dt=0.5
    )
    expected_x = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
    assert torch.allclose(traj[:, 0], expected_x, atol=1e-5), \
        f"X positions wrong: {traj[:, 0]}"
    assert torch.allclose(traj[:, 1], torch.zeros(5), atol=1e-5), \
        f"Y should be 0 when heading=0: {traj[:, 1]}"


def test_collision_objective_gradient():
    """Collision objective gradient should point toward ego."""
    ego = torch.zeros(12, 2)  # ego sitting at origin

    x0 = torch.nn.Parameter(torch.tensor(10.0))
    y0 = torch.nn.Parameter(torch.tensor(0.0))
    h  = torch.nn.Parameter(torch.tensor(np.pi))  # heading left = toward origin
    v  = torch.nn.Parameter(torch.tensor(3.0))

    traj = generate_kinematic_trajectory(x0, y0, h, v, 12, 0.5)
    loss = collision_objective(traj, ego)
    loss.backward()

    # x0 gradient: should be negative (move x0 left, toward ego at origin)
    assert x0.grad is not None
    assert x0.grad.item() < 0, \
        f"x0 gradient should push x0 toward ego: {x0.grad.item()}"


def test_single_optimization_runs():
    """Full optimization run completes and returns valid InsertionResult."""
    inserter = AdversarialInserter(num_steps=12, num_iterations=50, num_restarts=1)
    ego = torch.linspace(0, 10, 12).unsqueeze(1).repeat(1, 2)  # straight line

    result = inserter.optimize(ego, verbose=False)

    assert isinstance(result, InsertionResult)
    assert result.trajectory.shape == (12, 2)
    assert not torch.isnan(result.trajectory).any(), "NaN in trajectory"
    assert not torch.isinf(result.trajectory).any(), "Inf in trajectory"
    assert result.min_distance >= 0.0, "Distance must be non-negative"
    assert result.speed >= 0.5, f"Speed unrealistically low: {result.speed}"


def test_adversarial_reduces_distance():
    """
    The optimizer should actually bring the agent closer to ego compared to
    a random agent. This is the core claim of the adversarial inserter.
    """
    inserter = AdversarialInserter(
        num_steps=12, num_iterations=150, num_restarts=2, lr=0.08
    )
    ego = torch.zeros(12, 2)  # ego at origin

    # Optimized result
    result = inserter.optimize(ego, verbose=False)

    # Random agent placed at same initial distance
    torch.manual_seed(999)
    random_traj = generate_kinematic_trajectory(
        torch.tensor(15.0), torch.tensor(0.0),
        torch.tensor(0.0),   # heading away from ego
        torch.tensor(5.0),
        12, 0.5
    ).detach()
    random_min_dist = torch.norm(random_traj - ego, dim=1).min().item()

    assert result.min_distance < random_min_dist, (
        f"Adversarial agent ({result.min_distance:.2f}m) should be closer than "
        f"random agent ({random_min_dist:.2f}m)"
    )


def test_multi_agent_insertion():
    """insert_n_agents returns correct number of results."""
    inserter = AdversarialInserter(num_steps=12, num_iterations=50, num_restarts=1)
    ego = torch.linspace(0, 8, 12).unsqueeze(1).repeat(1, 2)

    results = inserter.insert_n_agents(ego, n=2, verbose=False)

    assert len(results) == 2, f"Expected 2 results, got {len(results)}"
    for r in results:
        assert isinstance(r, InsertionResult)
        assert r.trajectory.shape == (12, 2)


def test_modified_dataset_init():
    """AdversariallyModifiedDataset initializes and returns correct length."""
    base = SyntheticTrajDataset(n_samples=5)
    modified = AdversariallyModifiedDataset(
        base_dataset=base,
        num_insertions=1,
        max_neighbors=4,
        obs_len=8,
        pred_len=12,
        inserter_config={'num_iterations': 30, 'num_restarts': 1}
    )
    assert len(modified) == 5


def test_modified_dataset_sample_shape():
    """Each sample from modified dataset has correct tensor shapes."""
    base = SyntheticTrajDataset(n_samples=3)
    modified = AdversariallyModifiedDataset(
        base_dataset=base,
        num_insertions=1,
        max_neighbors=4,
        obs_len=8,
        pred_len=12,
        inserter_config={'num_iterations': 30, 'num_restarts': 1}
    )

    obs, fut, nb_obs, nb_fut, mask, prov = modified[0]

    assert obs.shape  == (8, 2),    f"obs shape: {obs.shape}"
    assert fut.shape  == (12, 2),   f"fut shape: {fut.shape}"
    assert nb_obs.shape == (4, 8, 2), f"nb_obs shape: {nb_obs.shape}"
    assert nb_fut.shape == (4, 12, 2), f"nb_fut shape: {nb_fut.shape}"
    assert mask.shape == (4,),      f"mask shape: {mask.shape}"
    assert prov.shape == (4,),      f"prov shape: {prov.shape}"


def test_provenance_flag_correct():
    """Last neighbor slot should have provenance=1 (adversarial)."""
    base = SyntheticTrajDataset(n_samples=3)
    modified = AdversariallyModifiedDataset(
        base_dataset=base,
        num_insertions=1,
        max_neighbors=4,
        obs_len=8,
        pred_len=12,
        inserter_config={'num_iterations': 30, 'num_restarts': 1}
    )

    _, _, _, _, mask, prov = modified[0]

    # Last slot = adversarial
    assert prov[-1].item() == 1.0, \
        f"Last slot should be adversarial (1), got {prov[-1].item()}"

    # First slots = original (or 0 padding)
    assert prov[0].item() == 0.0, \
        f"First slot should be original (0), got {prov[0].item()}"


def test_no_nans_in_dataset():
    """No NaN or Inf values in any returned tensor."""
    base = SyntheticTrajDataset(n_samples=5)
    modified = AdversariallyModifiedDataset(
        base_dataset=base,
        num_insertions=1,
        max_neighbors=4,
        obs_len=8,
        pred_len=12,
        inserter_config={'num_iterations': 30, 'num_restarts': 1}
    )

    for i in range(5):
        tensors = modified[i]
        for t_idx, t in enumerate(tensors):
            assert not torch.isnan(t).any(), f"NaN in sample {i}, tensor {t_idx}"
            assert not torch.isinf(t).any(), f"Inf in sample {i}, tensor {t_idx}"


def test_dataloader_compatible():
    """Modified dataset works inside a PyTorch DataLoader."""
    from torch.utils.data import DataLoader

    base = SyntheticTrajDataset(n_samples=8)
    modified = AdversariallyModifiedDataset(
        base_dataset=base,
        num_insertions=1,
        max_neighbors=4,
        obs_len=8,
        pred_len=12,
        inserter_config={'num_iterations': 20, 'num_restarts': 1}
    )

    loader = DataLoader(modified, batch_size=4, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    assert len(batch) == 6, "DataLoader batch should have 6 tensors"
    obs_batch = batch[0]
    assert obs_batch.shape == (4, 8, 2), f"Batch obs shape: {obs_batch.shape}"


def test_visualization_saves():
    """Visualization function saves a PNG file without error."""
    ego = torch.linspace(0, 10, 12).unsqueeze(1) * torch.tensor([[1.0, 0.5]])

    inserter = AdversarialInserter(num_steps=12, num_iterations=80, num_restarts=1)
    result = inserter.optimize(ego, verbose=False)

    # Original neighbors
    neighbors = torch.randn(2, 12, 2) * 3

    save_path = "/tmp/test_adversarial_vis.png"
    visualize_insertion(
        ego_trajectory=ego,
        original_neighbors=neighbors,
        insertion_results=[result],
        save_path=save_path,
        title="Test Visualization"
    )

    assert os.path.exists(save_path), "Visualization file was not saved"
    assert os.path.getsize(save_path) > 1000, "Saved file is suspiciously small"


def test_build_modified_dataset_convenience():
    """build_modified_dataset convenience function works."""
    base = SyntheticTrajDataset(n_samples=4)
    modified = build_modified_dataset(
        base_dataset=base,
        num_insertions=1,
        max_neighbors=4,
        obs_len=8,
        pred_len=12
    )
    assert len(modified) == 4
    sample = modified[0]
    assert len(sample) == 6


# ─────────────────────────────────────────────────────────────────────────────
# Run all tests
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Adversarial Insertion Pipeline — Test Suite")
    print("Mac Intel i7 | CPU-only | PyTorch", torch.__version__)
    print("=" * 60)
    print()

    print("── Kinematic Model ─────────────────────────────────────────")
    run_test("Kinematic model output shape + differentiability",  test_kinematic_model)
    run_test("Kinematic constant velocity (heading=0)",           test_kinematic_constant_velocity)

    print()
    print("── Collision Objective ─────────────────────────────────────")
    run_test("Collision objective gradient direction",            test_collision_objective_gradient)

    print()
    print("── Adversarial Optimizer ───────────────────────────────────")
    run_test("Single optimization run completes",                 test_single_optimization_runs)
    run_test("Optimization reduces distance vs random agent",     test_adversarial_reduces_distance)
    run_test("Multi-agent insertion (n=2)",                       test_multi_agent_insertion)

    print()
    print("── Modified Dataset ────────────────────────────────────────")
    run_test("Dataset initializes correctly",                     test_modified_dataset_init)
    run_test("Sample tensor shapes are correct",                  test_modified_dataset_sample_shape)
    run_test("Provenance flag: last slot = adversarial (1)",      test_provenance_flag_correct)
    run_test("No NaN or Inf values in any sample",                test_no_nans_in_dataset)
    run_test("DataLoader compatibility (batch_size=4)",           test_dataloader_compatible)

    print()
    print("── Visualization ───────────────────────────────────────────")
    run_test("Visualization saves PNG without error",             test_visualization_saves)

    # ── Summary ───────────────────────────────────────────────────────────
    print()
    print("=" * 60)
    passed = sum(1 for _, ok in results if ok)
    total  = len(results)
    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print()
        print("🎉 All tests passed! Pipeline is ready.")
        print()
        print("Next step — run on real nuScenes data:")
        print("  python src/run_adversarial_nuscenes.py")
    else:
        print()
        print("⚠️  Some tests failed. Fix errors above before proceeding.")
        failed = [name for name, ok in results if not ok]
        for f in failed:
            print(f"  ✗ {f}")
        sys.exit(1)
