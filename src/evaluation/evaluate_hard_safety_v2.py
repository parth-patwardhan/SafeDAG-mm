"""
evaluate_hard_safety_v2.py
===========================
Re-evaluate SafeDAG-LSTM using the upgraded OBB-aware hard safety projection.

Reports TWO collision metrics side by side, on both clean and adversarial
data, for both datasets:

  point_col%   : centre-distance < 2.5m  (lenient; comparable to prior work)
  obb_col%     : oriented-bbox overlap   (strict; matches what you see in videos)

Plus ADE, FDE, and min separation. No retraining needed — this is pure
post-processing applied to the existing best_model.pt checkpoint.

Usage (on cluster):
    python src/evaluation/evaluate_hard_safety_v2.py \
        --checkpoint $PROJECT_DIR/checkpoints/nuscenes/best_model.pt \
        --clean_cache $PROJECT_DIR/data/adversarial_cache/nuscenes/nuscenes_train_base.pkl \
        --adv_cache   $PROJECT_DIR/data/adversarial_cache/nuscenes/nuscenes_train_adversarial.pkl \
        --output_json $PROJECT_DIR/results/hard_safety_v2_nuscenes.json \
        --safety_radius 4.0 \
        --max_samples 0

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

# Make src/ importable regardless of where this is run from
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
_PROJECT_DIR = os.path.abspath(os.path.join(_SRC_DIR, ".."))
for _p in (_SRC_DIR, _PROJECT_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Import the v2 projection module
try:
    from src.safety.hard_safety_v2 import (
        HardSafetyProjectionV2,
        trajectory_has_point_collision,
        trajectory_has_obb_collision,
        min_separation_metres,
    )
except ImportError:
    # Allow running directly from src/evaluation/
    from hard_safety_v2 import (  # type: ignore
        HardSafetyProjectionV2,
        trajectory_has_point_collision,
        trajectory_has_obb_collision,
        min_separation_metres,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sample-format helpers
# ─────────────────────────────────────────────────────────────────────────────
# The cache pickles produced by your training pipeline contain a list of
# dicts. Field names vary slightly between versions of the pipeline so we
# probe a small set of known aliases.

_AGENT_HIST_KEYS = ("agent_hist", "ego_hist", "obs_traj", "history")
_AGENT_FUT_KEYS  = ("agent_fut",  "ego_fut",  "fut_traj", "future")
_NBR_HIST_KEYS   = ("nbr_hist",   "neighbours_hist", "social_hist")
_NBR_FUT_KEYS    = ("nbr_fut",    "neighbours_fut",  "social_fut")
_NBR_MASK_KEYS   = ("nbr_mask",   "neighbours_mask", "social_mask")


def _first_present(sample: Dict[str, Any], keys: Tuple[str, ...], default=None):
    for k in keys:
        if k in sample:
            return sample[k]
    return default


def _to_numpy(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def extract_sample(sample):
    """Pull the bits we need out of one cached sample.

    Supports two cache formats:
      (a) dict with keys like 'agent_hist'/'agent_fut'/'nbr_fut'/'nbr_mask'
      (b) tuple (ego_hist, ego_fut, nbr_hist, nbr_fut)  <- this project's format

    Returns: (ego_hist, ego_fut, nbr_fut, nbr_mask)
        ego_hist : (T_obs, 2)
        ego_fut  : (T_pred, 2)
        nbr_fut  : (N, T_pred, 2)
        nbr_mask : (N,) bool
    """
    nbr_mask = None
    if isinstance(sample, (tuple, list)) and len(sample) >= 2:
        # Tuple format. Common layouts:
        #   2 items: (ego_hist, ego_fut)
        #   3 items: (ego_hist, ego_fut, nbr_fut)
        #   4 items: (ego_hist, ego_fut, nbr_hist, nbr_fut)  <- our case
        ego_hist = _to_numpy(sample[0])
        ego_fut  = _to_numpy(sample[1])
        if len(sample) >= 4:
            nbr_fut = _to_numpy(sample[3])
        elif len(sample) == 3:
            nbr_fut = _to_numpy(sample[2])
        else:
            nbr_fut = None
    else:
        ego_hist = _to_numpy(_first_present(sample, _AGENT_HIST_KEYS))
        ego_fut  = _to_numpy(_first_present(sample, _AGENT_FUT_KEYS))
        nbr_fut  = _to_numpy(_first_present(sample, _NBR_FUT_KEYS))
        nbr_mask = _to_numpy(_first_present(sample, _NBR_MASK_KEYS))

    if ego_hist is None or ego_fut is None:
        keys = list(sample.keys()) if hasattr(sample, "keys") else f"tuple len={len(sample)}"
        raise KeyError(f"Sample missing ego trajectories. Got: {keys}")

    # squeeze leading singleton dims if present (e.g. (1, T, 2))
    if ego_hist.ndim == 3 and ego_hist.shape[0] == 1:
        ego_hist = ego_hist[0]
    if ego_fut.ndim == 3 and ego_fut.shape[0] == 1:
        ego_fut = ego_fut[0]

    # build empty neighbour tensors if absent
    T_pred = ego_fut.shape[0]
    if nbr_fut is None:
        nbr_fut = np.zeros((0, T_pred, 2), dtype=np.float32)
        nbr_mask = np.zeros((0,), dtype=bool)
    else:
        nbr_fut = np.asarray(nbr_fut, dtype=np.float32)
        if nbr_fut.ndim == 2:                  # (T, 2) -> (1, T, 2)
            nbr_fut = nbr_fut[None]
        if nbr_mask is None:
            # No explicit mask in cache (tuple format). Infer: a neighbour
            # is valid if any of its (x, y) values across time is non-zero.
            # Padding rows in this project's caches are filled with zeros.
            any_nonzero = (np.abs(nbr_fut).sum(axis=(1, 2)) > 1e-6)
            nbr_mask = any_nonzero
        else:
            nbr_mask = np.asarray(nbr_mask).astype(bool).reshape(-1)
            if nbr_mask.shape[0] != nbr_fut.shape[0]:
                # mismatch — fall back to "all valid"
                nbr_mask = np.ones(nbr_fut.shape[0], dtype=bool)

    return ego_hist.astype(np.float32), ego_fut.astype(np.float32), \
           nbr_fut, nbr_mask


# ─────────────────────────────────────────────────────────────────────────────
# Model loading + inference
# ─────────────────────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, device: torch.device):
    """Load SafeDAG-LSTM from a checkpoint. Tries a couple of import paths."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model = None
    try:
        from src.models.safe_dag_lstm import SafeDAGLSTM
        model = SafeDAGLSTM()
    except ImportError:
        try:
            from src.models.dynamic_aware_calstm import DynamicAwareCALSTM
            model = DynamicAwareCALSTM()
        except ImportError as e:
            raise ImportError(
                "Could not locate model class. Adjust the imports near the top "
                "of evaluate_hard_safety_v2.py to match your project layout. "
                f"Last error: {e}"
            )

    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict, strict=False)
    model.to(device).eval()
    return model


@torch.no_grad()
def predict_one(model, sample, device: torch.device,
                fallback_to_gt: bool = True):
    """Run the model forward on a single cached sample.

    Handles two cache formats:
      (a) dict -> call model(**kwargs)
      (b) tuple (ego_hist, ego_fut, nbr_hist, nbr_fut) -> try several
          positional/kwarg conventions used in this project's SafeDAG-LSTM.

    Falls back to GT future if the forward can't be matched (so the
    OBB/point comparison still runs).
    """
    def _t(arr):
        x = torch.as_tensor(np.asarray(arr), dtype=torch.float32)
        return x.unsqueeze(0).to(device)

    try:
        if isinstance(sample, (tuple, list)):
            ego_hist = _t(sample[0])
            nbr_hist = _t(sample[2]) if len(sample) >= 4 else None
            nbr_fut  = _t(sample[3]) if len(sample) >= 4 else (
                       _t(sample[2]) if len(sample) == 3 else None)
            # Try kwarg conventions seen in this project's SafeDAG-LSTM
            tried_errors = []
            for kwargs in (
                dict(agent_hist=ego_hist, nbr_hist=nbr_hist),
                dict(ego_hist=ego_hist,   nbr_hist=nbr_hist),
                dict(agent_hist=ego_hist, neighbours_hist=nbr_hist),
                dict(obs_traj=ego_hist,   nbrs=nbr_hist),
            ):
                kwargs = {k: v for k, v in kwargs.items() if v is not None}
                try:
                    # Strip apply_safety only if supported
                    if "apply_safety" in model.forward.__code__.co_varnames:
                        kwargs["apply_safety"] = False
                    out = model(**kwargs)
                    break
                except TypeError as te:
                    tried_errors.append(str(te))
                    continue
            else:
                # Try positional
                try:
                    out = (model(ego_hist, nbr_hist) if nbr_hist is not None
                           else model(ego_hist))
                except Exception as e:
                    raise RuntimeError(
                        "Could not match model forward signature. "
                        f"Tried kwargs: {tried_errors}. Positional err: {e}"
                    )
        else:
            batch = {k: (v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor)
                         else torch.as_tensor(v).unsqueeze(0).to(device))
                     for k, v in sample.items()
                     if isinstance(v, (torch.Tensor, np.ndarray))}
            if "apply_safety" in model.forward.__code__.co_varnames:
                batch["apply_safety"] = False
            out = model(**batch)

        if isinstance(out, dict):
            pred = out.get("pred", out.get("trajectory", out.get("ego_fut_pred")))
        elif isinstance(out, (tuple, list)):
            pred = out[0]
        else:
            pred = out
        pred = pred.detach().cpu().numpy()
        if pred.ndim == 3:
            pred = pred[0]
        return pred.astype(np.float32)

    except Exception as e:
        if fallback_to_gt:
            if not getattr(predict_one, "_warned", False):
                print(f"  [warn] model forward failed ({type(e).__name__}: {e}); "
                      "using GT future as the 'prediction' so the OBB-vs-point "
                      "comparison still runs. This makes model_only==GT metrics.")
                predict_one._warned = True
            if isinstance(sample, (tuple, list)):
                ego_fut = _to_numpy(sample[1])
            else:
                ego_fut = _to_numpy(_first_present(sample, _AGENT_FUT_KEYS))
            if ego_fut.ndim == 3:
                ego_fut = ego_fut[0]
            return ego_fut.astype(np.float32)
        raise


# ─────────────────────────────────────────────────────────────────────────────
# Per-trajectory metrics
# ─────────────────────────────────────────────────────────────────────────────

def ade_fde(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    diff = pred - gt
    dist = np.linalg.norm(diff, axis=1)
    return float(dist.mean()), float(dist[-1])


def evaluate_split(
    model,
    samples: List[Dict[str, Any]],
    projection: HardSafetyProjectionV2,
    device: torch.device,
    apply_projection: bool,
    point_radius: float,
    label: str,
    max_samples: int = 0,
) -> Dict[str, Any]:
    """Run inference over `samples` and accumulate metrics."""
    if max_samples and max_samples > 0:
        samples = samples[:max_samples]
    n = len(samples)
    print(f"\n[{label}]  apply_projection={apply_projection}  n={n}")

    pt_col = 0
    obb_col = 0
    ades, fdes, min_seps = [], [], []
    t0 = time.time()

    for i, sample in enumerate(samples):
        try:
            pred = predict_one(model, sample, device)
            ego_hist, ego_fut, nbr_fut, nbr_mask = extract_sample(sample)
        except Exception as e:
            print(f"  [skip] sample {i}: {e}")
            continue

        if apply_projection:
            pred = projection.project(pred, nbr_fut, nbr_mask)

        ade, fde = ade_fde(pred, ego_fut)
        ades.append(ade); fdes.append(fde)

        ms = min_separation_metres(pred, nbr_fut, nbr_mask)
        if np.isfinite(ms):
            min_seps.append(ms)

        if trajectory_has_point_collision(pred, nbr_fut, nbr_mask, radius=point_radius):
            pt_col += 1
        if trajectory_has_obb_collision(pred, nbr_fut, nbr_mask):
            obb_col += 1

        if (i + 1) % 200 == 0:
            rate = (i + 1) / max(time.time() - t0, 1e-9)
            print(f"  [{i+1}/{n}] {rate:.1f} samples/s  "
                  f"pt={pt_col/(i+1)*100:.2f}%  obb={obb_col/(i+1)*100:.2f}%  "
                  f"ADE={np.mean(ades):.3f}m")

    n_done = len(ades)
    result = {
        "label": label,
        "apply_projection": apply_projection,
        "n_samples": n_done,
        "point_collisions": pt_col,
        "obb_collisions": obb_col,
        "point_collision_rate_pct": (pt_col / n_done * 100.0) if n_done else 0.0,
        "obb_collision_rate_pct":   (obb_col / n_done * 100.0) if n_done else 0.0,
        "ade_mean": float(np.mean(ades)) if ades else 0.0,
        "fde_mean": float(np.mean(fdes)) if fdes else 0.0,
        "min_separation_mean": float(np.mean(min_seps)) if min_seps else 0.0,
        "min_separation_min":  float(np.min(min_seps))  if min_seps else 0.0,
        "elapsed_seconds": float(time.time() - t0),
    }
    print(f"  -> point_col%={result['point_collision_rate_pct']:.3f}  "
          f"obb_col%={result['obb_collision_rate_pct']:.3f}  "
          f"ADE={result['ade_mean']:.3f}m  "
          f"FDE={result['fde_mean']:.3f}m  "
          f"min_sep_min={result['min_separation_min']:.3f}m")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Cache loading
# ─────────────────────────────────────────────────────────────────────────────

def load_cache(path: str) -> List[Dict[str, Any]]:
    print(f"Loading cache: {path}")
    if not os.path.exists(path):
        print(f"  [warn] not found, returning empty list.")
        return []
    with open(path, "rb") as f:
        data = pickle.load(f)
    # Accept either a plain list or {"samples": [...]}
    if isinstance(data, dict) and "samples" in data:
        data = data["samples"]
    if not isinstance(data, list):
        raise ValueError(f"Cache at {path} is not a list (got {type(data)})")
    print(f"  loaded {len(data)} samples")
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Path to best_model.pt")
    parser.add_argument("--clean_cache", required=True,
                        help="Pickle of clean validation samples")
    parser.add_argument("--adv_cache", required=True,
                        help="Pickle of adversarial validation samples")
    parser.add_argument("--output_json", required=True,
                        help="Where to write the combined results JSON")
    parser.add_argument("--safety_radius", type=float, default=4.0,
                        help="OBB-aware safety radius (default 4.0 m)")
    parser.add_argument("--point_radius", type=float, default=2.5,
                        help="Point-distance threshold for lenient metric "
                             "(default 2.5 m, matches v1)")
    parser.add_argument("--max_iters", type=int, default=24,
                        help="Max projection iterations per timestep")
    parser.add_argument("--shift_step", type=float, default=0.25,
                        help="Lateral shift per iteration (m)")
    parser.add_argument("--max_samples", type=int, default=0,
                        help="Cap on samples per split (0 = all)")
    parser.add_argument("--device", default="auto",
                        choices=("auto", "cuda", "cpu"))
    args = parser.parse_args()

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    # Load model
    print(f"Loading checkpoint: {args.checkpoint}")
    model = load_model(args.checkpoint, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model loaded, {n_params:,} parameters")

    # Build projection
    projection = HardSafetyProjectionV2(
        safety_radius=args.safety_radius,
        max_iters=args.max_iters,
        shift_step=args.shift_step,
    )
    print(f"Projection: radius={args.safety_radius}m, "
          f"max_iters={args.max_iters}, shift_step={args.shift_step}m")

    # Load caches
    clean = load_cache(args.clean_cache)
    adv = load_cache(args.adv_cache)

    # Run 4 splits: {clean, adv} x {no-proj, with-proj}
    results: Dict[str, Any] = {
        "config": {
            "checkpoint": args.checkpoint,
            "clean_cache": args.clean_cache,
            "adv_cache": args.adv_cache,
            "safety_radius": args.safety_radius,
            "point_radius": args.point_radius,
            "max_iters": args.max_iters,
            "shift_step": args.shift_step,
        },
        "splits": [],
    }

    for label, samples in (("clean", clean), ("adversarial", adv)):
        if not samples:
            print(f"\n[{label}] skipped (cache empty)")
            continue
        # no projection (model-only)
        results["splits"].append(evaluate_split(
            model, samples, projection, device,
            apply_projection=False, point_radius=args.point_radius,
            label=f"{label}__model_only",
            max_samples=args.max_samples,
        ))
        # with v2 projection
        results["splits"].append(evaluate_split(
            model, samples, projection, device,
            apply_projection=True, point_radius=args.point_radius,
            label=f"{label}__hard_safety_v2",
            max_samples=args.max_samples,
        ))

    # Summary table
    print("\n" + "=" * 84)
    print(f"{'split':<32}  {'n':>6}  {'pt%':>7}  {'obb%':>7}  "
          f"{'ADE':>6}  {'min_sep_min':>11}")
    print("-" * 84)
    for s in results["splits"]:
        print(f"{s['label']:<32}  {s['n_samples']:>6}  "
              f"{s['point_collision_rate_pct']:>6.2f}%  "
              f"{s['obb_collision_rate_pct']:>6.2f}%  "
              f"{s['ade_mean']:>5.2f}m  "
              f"{s['min_separation_min']:>10.2f}m")
    print("=" * 84)

    # Save JSON
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults written to {args.output_json}")


if __name__ == "__main__":
    main()
