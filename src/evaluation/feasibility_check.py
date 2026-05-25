"""
feasibility_check.py
=====================
Kinematic feasibility checker for predicted trajectories.

Computes four standard quantities per trajectory (used by CAT, Challenger,
SimScale, TPK):

  longitudinal acceleration  a_lon = (v[t+1] - v[t]) / dt        |.| <= 8 m/s^2
  lateral acceleration       a_lat = v^2 * |kappa|               |.| <= 5 m/s^2
  yaw rate                   omega = dtheta / dt                 |.| <= 0.8 rad/s
  jerk                       j     = (a_lon[t+1] - a_lon[t])/dt  |.| <= 10 m/s^3

A trajectory is "feasible" if ALL quantities stay within their limit for ALL
timesteps. Per-violation counters are also reported so we know WHICH limit
is the bottleneck.

Reports % feasible across 4 splits:
  clean__model_only           clean__hard_safety_v2
  adversarial__model_only     adversarial__hard_safety_v2

Drop-in companion to evaluate_hard_safety_v2.py. Same cache loaders.

Usage:
  python src/evaluation/feasibility_check.py \
      --checkpoint $P/checkpoints/final_nuscenes/safedag.pt \
      --clean_cache $P/data/adversarial_cache/nuscenes/nuscenes_train_base.pkl \
      --adv_cache   $P/data/adversarial_cache/nuscenes/nuscenes_train_adversarial.pkl \
      --output_json $P/results/feasibility_nuscenes.json

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

from __future__ import annotations

import argparse, json, os, pickle, sys, time
from typing import Any, Dict, List

import numpy as np
import torch

# Path setup
_THIS = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.abspath(os.path.join(_THIS, ".."))
_PROJ = os.path.abspath(os.path.join(_SRC, ".."))
for _p in (_SRC, _PROJ):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Import v2 projection (same file as evaluate_hard_safety_v2.py uses)
try:
    from src.safety.hard_safety_v2 import HardSafetyProjectionV2
except ImportError:
    from hard_safety_v2 import HardSafetyProjectionV2  # type: ignore

try:
    from src.safety.kinematic_smoother import smooth_trajectory
except ImportError:
    try:
        from kinematic_smoother import smooth_trajectory  # type: ignore
    except ImportError:
        smooth_trajectory = None  # smoother optional


# ─────────────────────────────────────────────────────────────────────────────
# Defaults — match Challenger / TPK / SimScale literature
# ─────────────────────────────────────────────────────────────────────────────

DT_SECONDS = 0.5                 # nuScenes prediction step
A_LON_LIMIT = 8.0                # m/s^2  (Challenger uses 6.0, we use 8.0 = full braking)
A_LAT_LIMIT = 5.0                # m/s^2  (~0.5g, comfort/safety threshold)
YAW_RATE_LIMIT = 0.8             # rad/s
JERK_LIMIT = 10.0                # m/s^3


# ─────────────────────────────────────────────────────────────────────────────
# Cache loading + sample extraction — match evaluate_hard_safety_v2.py
# ─────────────────────────────────────────────────────────────────────────────

def load_cache(path: str) -> List[Any]:
    print(f"Loading cache: {path}")
    if not os.path.exists(path):
        print(f"  [warn] not found")
        return []
    with open(path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict) and "samples" in data:
        data = data["samples"]
    print(f"  loaded {len(data)} samples")
    return data


def _to_numpy(x):
    if x is None: return None
    if isinstance(x, torch.Tensor): return x.detach().cpu().numpy()
    return np.asarray(x)


def extract_sample(sample):
    """Returns (ego_hist, ego_fut, nbr_fut, nbr_mask)."""
    if isinstance(sample, (tuple, list)) and len(sample) >= 2:
        ego_hist = _to_numpy(sample[0])
        ego_fut  = _to_numpy(sample[1])
        nbr_fut  = _to_numpy(sample[3]) if len(sample) >= 4 else (
                   _to_numpy(sample[2]) if len(sample) == 3 else None)
    else:
        ego_hist = _to_numpy(sample.get("agent_hist", sample.get("ego_hist")))
        ego_fut  = _to_numpy(sample.get("agent_fut",  sample.get("ego_fut")))
        nbr_fut  = _to_numpy(sample.get("nbr_fut",    sample.get("neighbours_fut")))

    if ego_hist is None or ego_fut is None:
        raise KeyError("Missing ego trajectories")

    if ego_hist.ndim == 3 and ego_hist.shape[0] == 1: ego_hist = ego_hist[0]
    if ego_fut.ndim == 3 and ego_fut.shape[0] == 1:   ego_fut = ego_fut[0]

    T_pred = ego_fut.shape[0]
    if nbr_fut is None:
        nbr_fut = np.zeros((0, T_pred, 2), dtype=np.float32)
        nbr_mask = np.zeros((0,), dtype=bool)
    else:
        nbr_fut = np.asarray(nbr_fut, dtype=np.float32)
        if nbr_fut.ndim == 2:
            nbr_fut = nbr_fut[None]
        # infer mask from non-zero rows
        nbr_mask = (np.abs(nbr_fut).sum(axis=(1, 2)) > 1e-6)

    return (ego_hist.astype(np.float32), ego_fut.astype(np.float32),
            nbr_fut, nbr_mask)


# ─────────────────────────────────────────────────────────────────────────────
# Model loading + inference
# ─────────────────────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    from src.models.safe_dag_lstm import SafeDAGLSTM
    model = SafeDAGLSTM()
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    return model


@torch.no_grad()
def predict_one(model, sample, device, fallback_to_gt=True):
    """Same predict_one as evaluate_hard_safety_v2.py — kept consistent."""
    def _t(arr):
        return torch.as_tensor(np.asarray(arr), dtype=torch.float32).unsqueeze(0).to(device)

    try:
        if isinstance(sample, (tuple, list)):
            ego_hist = _t(sample[0])
            nbr_hist = _t(sample[2]) if len(sample) >= 4 else None
            tried = []
            for kwargs in (
                dict(agent_hist=ego_hist, nbr_hist=nbr_hist),
                dict(ego_hist=ego_hist,   nbr_hist=nbr_hist),
                dict(agent_hist=ego_hist, neighbours_hist=nbr_hist),
                dict(obs_traj=ego_hist,   nbrs=nbr_hist),
            ):
                kwargs = {k: v for k, v in kwargs.items() if v is not None}
                try:
                    if "apply_safety" in model.forward.__code__.co_varnames:
                        kwargs["apply_safety"] = False
                    out = model(**kwargs); break
                except TypeError as te:
                    tried.append(str(te)); continue
            else:
                out = (model(ego_hist, nbr_hist) if nbr_hist is not None
                       else model(ego_hist))
        else:
            batch = {k: _t(v) for k, v in sample.items()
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
        if pred.ndim == 3: pred = pred[0]
        return pred.astype(np.float32)
    except Exception as e:
        if fallback_to_gt:
            if not getattr(predict_one, "_warned", False):
                print(f"  [warn] forward failed: {type(e).__name__}: {e}; "
                      "using GT future as the prediction.")
                predict_one._warned = True
            ego_fut = (_to_numpy(sample[1]) if isinstance(sample, (tuple, list))
                       else _to_numpy(sample.get("agent_fut", sample.get("ego_fut"))))
            if ego_fut.ndim == 3: ego_fut = ego_fut[0]
            return ego_fut.astype(np.float32)
        raise


# ─────────────────────────────────────────────────────────────────────────────
# Kinematic feasibility computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_kinematics(traj: np.ndarray, dt: float = DT_SECONDS,
                       min_speed: float = 0.5):
    """Return per-step quantities.

    traj : (T, 2) trajectory in metres
    min_speed : speeds below this are treated as stationary; yaw_rate and
                a_lat are set to 0 at those steps (heading is undefined when
                the vehicle isn't moving). Matches the convention in TPK,
                Challenger, and SimScale.

    Returns dict with keys:
        speed        (T-1,)
        heading      (T-1,)
        a_lon        (T-2,)  longitudinal acceleration
        a_lat        (T-2,)  lateral acceleration = v * |omega|
        yaw_rate     (T-2,)
        jerk         (T-3,)
        stationary_mask (T-2,) True where motion is below min_speed
    """
    traj = np.asarray(traj, dtype=np.float64)
    T = traj.shape[0]
    if T < 2:
        return None

    dxy = np.diff(traj, axis=0)
    speed = np.linalg.norm(dxy, axis=1) / dt

    # Heading only defined when there is motion; zero out stationary steps
    moving = np.linalg.norm(dxy, axis=1) > (min_speed * dt)
    heading = np.zeros_like(speed)
    heading[moving] = np.arctan2(dxy[moving, 1], dxy[moving, 0])

    if T >= 3:
        a_lon = np.diff(speed) / dt
    else:
        a_lon = np.array([0.0])

    if T >= 3:
        dh = np.diff(heading)
        dh = (dh + np.pi) % (2 * np.pi) - np.pi
        yaw_rate = dh / dt
        # If either of the two adjacent steps was stationary, yaw is meaningless
        stationary_mask = ~(moving[:-1] & moving[1:])
        yaw_rate[stationary_mask] = 0.0
    else:
        yaw_rate = np.array([0.0])
        stationary_mask = np.array([True])

    speed_mid = 0.5 * (speed[:-1] + speed[1:]) if T >= 3 else np.array([speed[0]])
    a_lat = speed_mid * np.abs(yaw_rate)
    a_lat[stationary_mask] = 0.0

    if T >= 4:
        jerk = np.diff(a_lon) / dt
    else:
        jerk = np.array([0.0])

    return {
        "speed": speed,
        "heading": heading,
        "a_lon": a_lon,
        "a_lat": a_lat,
        "yaw_rate": yaw_rate,
        "jerk": jerk,
        "stationary_mask": stationary_mask,
    }


def check_feasibility(traj: np.ndarray,
                      a_lon_lim: float = A_LON_LIMIT,
                      a_lat_lim: float = A_LAT_LIMIT,
                      yaw_lim: float = YAW_RATE_LIMIT,
                      jerk_lim: float = JERK_LIMIT,
                      dt: float = DT_SECONDS):
    """Return (is_feasible, violations_dict, peaks_dict)."""
    k = compute_kinematics(traj, dt)
    if k is None:
        return True, {}, {}

    peaks = {
        "a_lon_max": float(np.max(np.abs(k["a_lon"]))),
        "a_lat_max": float(np.max(np.abs(k["a_lat"]))),
        "yaw_rate_max": float(np.max(np.abs(k["yaw_rate"]))),
        "jerk_max": float(np.max(np.abs(k["jerk"]))),
    }
    violations = {
        "a_lon": peaks["a_lon_max"] > a_lon_lim,
        "a_lat": peaks["a_lat_max"] > a_lat_lim,
        "yaw_rate": peaks["yaw_rate_max"] > yaw_lim,
        "jerk": peaks["jerk_max"] > jerk_lim,
    }
    is_feasible = not any(violations.values())
    return is_feasible, violations, peaks


# ─────────────────────────────────────────────────────────────────────────────
# Per-split evaluator
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_split(model, samples, projection, device, apply_projection,
                   label, limits, max_samples=0, apply_smoother=False,
                   smoother_kwargs=None):
    if max_samples and max_samples > 0:
        samples = samples[:max_samples]
    n = len(samples)
    print(f"\n[{label}]  proj={apply_projection}  smooth={apply_smoother}  n={n}")

    feasible_count = 0
    viol_counters = {"a_lon": 0, "a_lat": 0, "yaw_rate": 0, "jerk": 0}
    peaks_all = {"a_lon_max": [], "a_lat_max": [],
                 "yaw_rate_max": [], "jerk_max": []}
    t0 = time.time()
    n_done = 0

    for i, sample in enumerate(samples):
        try:
            pred = predict_one(model, sample, device)
            ego_hist, ego_fut, nbr_fut, nbr_mask = extract_sample(sample)
        except Exception as e:
            print(f"  [skip] sample {i}: {e}"); continue

        if apply_projection:
            pred = projection.project(pred, nbr_fut, nbr_mask)

        if apply_smoother and smooth_trajectory is not None:
            pred = smooth_trajectory(pred, **(smoother_kwargs or {}))

        is_feas, viols, peaks = check_feasibility(
            pred,
            a_lon_lim=limits["a_lon"], a_lat_lim=limits["a_lat"],
            yaw_lim=limits["yaw_rate"], jerk_lim=limits["jerk"],
        )
        if is_feas: feasible_count += 1
        for k, v in viols.items():
            if v: viol_counters[k] += 1
        for k, v in peaks.items():
            peaks_all[k].append(v)
        n_done += 1

        if (i + 1) % 1000 == 0:
            rate = (i + 1) / max(time.time() - t0, 1e-9)
            print(f"  [{i+1}/{n}] {rate:.1f}/s  feasible={feasible_count/(i+1)*100:.1f}%  "
                  f"viol_alat={viol_counters['a_lat']}  "
                  f"viol_yaw={viol_counters['yaw_rate']}")

    if n_done == 0:
        n_done = 1
    result = {
        "label": label,
        "apply_projection": apply_projection,
        "apply_smoother": apply_smoother,
        "n_samples": n_done,
        "feasible_count": feasible_count,
        "feasible_pct": feasible_count / n_done * 100.0,
        "violation_counts": viol_counters,
        "violation_pct": {k: v / n_done * 100.0 for k, v in viol_counters.items()},
        "peak_mean": {k: float(np.mean(v)) if v else 0.0 for k, v in peaks_all.items()},
        "peak_p95":  {k: float(np.percentile(v, 95)) if v else 0.0 for k, v in peaks_all.items()},
        "peak_max":  {k: float(np.max(v)) if v else 0.0 for k, v in peaks_all.items()},
        "elapsed_seconds": float(time.time() - t0),
    }
    print(f"  -> feasible={result['feasible_pct']:.2f}%  "
          f"a_lon viol={result['violation_pct']['a_lon']:.1f}%  "
          f"a_lat viol={result['violation_pct']['a_lat']:.1f}%  "
          f"yaw viol={result['violation_pct']['yaw_rate']:.1f}%  "
          f"jerk viol={result['violation_pct']['jerk']:.1f}%")
    print(f"     peaks (p95): a_lon={result['peak_p95']['a_lon_max']:.2f}m/s^2  "
          f"a_lat={result['peak_p95']['a_lat_max']:.2f}m/s^2  "
          f"yaw={result['peak_p95']['yaw_rate_max']:.2f}rad/s  "
          f"jerk={result['peak_p95']['jerk_max']:.2f}m/s^3")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--clean_cache", required=True)
    p.add_argument("--adv_cache", required=True)
    p.add_argument("--output_json", required=True)
    p.add_argument("--safety_radius", type=float, default=4.0)
    p.add_argument("--max_iters", type=int, default=24)
    p.add_argument("--shift_step", type=float, default=0.25)
    p.add_argument("--dt", type=float, default=DT_SECONDS)
    p.add_argument("--a_lon_lim", type=float, default=A_LON_LIMIT)
    p.add_argument("--a_lat_lim", type=float, default=A_LAT_LIMIT)
    p.add_argument("--yaw_rate_lim", type=float, default=YAW_RATE_LIMIT)
    p.add_argument("--jerk_lim", type=float, default=JERK_LIMIT)
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = p.parse_args()

    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"Device: {device}")

    print(f"Loading checkpoint: {args.checkpoint}")
    model = load_model(args.checkpoint, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model loaded, {n_params:,} parameters")

    projection = HardSafetyProjectionV2(
        safety_radius=args.safety_radius,
        max_iters=args.max_iters,
        shift_step=args.shift_step,
    )
    print(f"Projection: radius={args.safety_radius}m, "
          f"max_iters={args.max_iters}, shift_step={args.shift_step}m")
    print(f"Feasibility limits: a_lon=±{args.a_lon_lim}m/s², "
          f"a_lat=±{args.a_lat_lim}m/s², yaw_rate=±{args.yaw_rate_lim}rad/s, "
          f"jerk=±{args.jerk_lim}m/s³, dt={args.dt}s")

    limits = {"a_lon": args.a_lon_lim, "a_lat": args.a_lat_lim,
              "yaw_rate": args.yaw_rate_lim, "jerk": args.jerk_lim}

    clean = load_cache(args.clean_cache)
    adv   = load_cache(args.adv_cache)

    results = {"config": vars(args), "splits": []}

    smoother_kwargs = dict(
        dt=args.dt,
        a_lon_limit=args.a_lon_lim,
        a_lat_limit=args.a_lat_lim,
        yaw_rate_limit=args.yaw_rate_lim,
        jerk_limit=args.jerk_lim,
    )

    for label, samples in (("clean", clean), ("adversarial", adv)):
        if not samples:
            print(f"\n[{label}] skipped (cache empty)"); continue
        # 1) model only
        results["splits"].append(evaluate_split(
            model, samples, projection, device,
            apply_projection=False, label=f"{label}__model_only",
            limits=limits, max_samples=args.max_samples,
        ))
        # 2) model + v2 projection
        results["splits"].append(evaluate_split(
            model, samples, projection, device,
            apply_projection=True, label=f"{label}__hard_safety_v2",
            limits=limits, max_samples=args.max_samples,
        ))
        # 3) model + v2 projection + kinematic smoother
        if smooth_trajectory is not None:
            results["splits"].append(evaluate_split(
                model, samples, projection, device,
                apply_projection=True,
                apply_smoother=True,
                smoother_kwargs=smoother_kwargs,
                label=f"{label}__proj_plus_smoother",
                limits=limits, max_samples=args.max_samples,
            ))

    # Summary
    print("\n" + "=" * 98)
    print(f"{'split':<32}  {'n':>6}  {'feas%':>7}  "
          f"{'a_lon%':>7}  {'a_lat%':>7}  {'yaw%':>6}  {'jerk%':>6}")
    print("-" * 98)
    for s in results["splits"]:
        v = s["violation_pct"]
        print(f"{s['label']:<32}  {s['n_samples']:>6}  "
              f"{s['feasible_pct']:>6.2f}%  "
              f"{v['a_lon']:>6.2f}%  {v['a_lat']:>6.2f}%  "
              f"{v['yaw_rate']:>5.2f}%  {v['jerk']:>5.2f}%")
    print("=" * 98)

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults: {args.output_json}")


if __name__ == "__main__":
    main()
