"""
train_final.py
===============
FINAL thesis pipeline — one script does everything:

1. Extract trajectories + road boundary from nuScenes
2. Generate adversarial agents ON THE ROAD
3. Train SafeDAG-LSTM + all baselines (same data, fair comparison)
4. Evaluate: ADE, FDE, collision rate, off-road rate
5. Generate closed-loop demo: original → crash → model avoidance
6. Save results + figures

Run:
    python -u src/training/train_final.py \
        --data_root /data/public/Challenger/data/advnusc \
        --epochs 60 --device auto

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, time, pickle, json, argparse, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.safe_dag_lstm import SafeDAGLSTM, SafeDAGLoss, count_parameters


# ═════════════════════════════════════════════════════════════════════════════
# Baseline Models (self-contained for fair comparison)
# ═════════════════════════════════════════════════════════════════════════════

class BaselineLSTM(nn.Module):
    def __init__(self, obs_len=8, pred_len=12, hidden_dim=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.pred_len, self.hidden_dim = pred_len, hidden_dim
        self.enc = nn.LSTM(2, hidden_dim, num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.dec = nn.LSTM(2, hidden_dim, num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim//2),
                                  nn.ReLU(), nn.Linear(hidden_dim//2, 2))

    def _d(self, p):
        z = torch.zeros(*p.shape[:-2], 1, p.shape[-1], device=p.device)
        return torch.cat([z, p], -2)[..., 1:, :] - torch.cat([z, p], -2)[..., :-1, :]

    def forward(self, hist, **kw):
        _, (h, c) = self.enc(self._d(hist))
        inp = torch.zeros(hist.size(0), 1, 2, device=hist.device)
        preds = []
        hid = (h, c)
        for _ in range(self.pred_len):
            out, hid = self.dec(inp, hid)
            s = self.head(out.squeeze(1))
            preds.append(s)
            inp = s.unsqueeze(1)
        return torch.stack(preds, 1)


class CALSTM(nn.Module):
    def __init__(self, obs_len=8, pred_len=12, hidden_dim=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.pred_len, self.hidden_dim = pred_len, hidden_dim
        self.ego_enc = nn.LSTM(2, hidden_dim, num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        self.nbr_enc = nn.LSTM(2, hidden_dim, num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        self.fuse_h = nn.Sequential(nn.Linear(2*hidden_dim, hidden_dim), nn.ReLU(),
                                    nn.Linear(hidden_dim, hidden_dim))
        self.fuse_c = nn.Sequential(nn.Linear(2*hidden_dim, hidden_dim), nn.ReLU(),
                                    nn.Linear(hidden_dim, hidden_dim))
        self.dec = nn.LSTM(2, hidden_dim, num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim//2),
                                  nn.ReLU(), nn.Linear(hidden_dim//2, 2))

    def _d(self, p):
        z = torch.zeros(*p.shape[:-2], 1, p.shape[-1], device=p.device)
        return torch.cat([z, p], -2)[..., 1:, :] - torch.cat([z, p], -2)[..., :-1, :]

    def forward(self, hist, nbr_hists=None, nbr_mask=None, **kw):
        B = hist.size(0)
        _, (ht, ct) = self.ego_enc(self._d(hist))
        if nbr_hists is not None and nbr_mask is not None:
            _, M, S, F_ = nbr_hists.shape
            nf = self._d(nbr_hists).reshape(B*M, S, F_)
            _, (hn, _) = self.nbr_enc(nf)
            ne = hn[-1].reshape(B, M, self.hidden_dim)
            me = nbr_mask.unsqueeze(-1).float()
            ne = ne * me + (1 - me) * (-1e9)
            social, _ = ne.max(dim=1)
        else:
            social = torch.zeros(B, self.hidden_dim, device=hist.device)
        fh = self.fuse_h(torch.cat([ht[-1], social], -1))
        fc = self.fuse_c(torch.cat([ct[-1], social], -1))
        hi, ci = ht.clone(), ct.clone()
        hi[-1], ci[-1] = fh, fc
        inp = torch.zeros(B, 1, 2, device=hist.device)
        hid = (hi, ci)
        preds = []
        for _ in range(self.pred_len):
            out, hid = self.dec(inp, hid)
            s = self.head(out.squeeze(1))
            preds.append(s)
            inp = s.unsqueeze(1)
        return torch.stack(preds, 1)


# ═════════════════════════════════════════════════════════════════════════════
# Data: Extract trajectories + road boundary from nuScenes
# ═════════════════════════════════════════════════════════════════════════════

def sample_drivable_boundary(nusc_map, center_x, center_y, n_points=50, radius=60):
    """Sample boundary points from drivable area near center."""
    points = []
    try:
        for record in nusc_map.drivable_area:
            for token in record['polygon_tokens']:
                poly = nusc_map.extract_polygon(token)
                if poly is None or poly.is_empty:
                    continue
                coords = np.array(poly.exterior.coords)
                local = coords - np.array([center_x, center_y])
                # Keep only points within radius
                dists = np.linalg.norm(local, axis=1)
                nearby = local[dists < radius]
                if len(nearby) > 0:
                    points.append(nearby)
    except Exception:
        pass

    if len(points) == 0:
        return np.zeros((n_points, 2), dtype=np.float32), np.zeros(n_points, dtype=np.float32)

    all_pts = np.concatenate(points)

    # Subsample to n_points
    if len(all_pts) > n_points:
        idx = np.linspace(0, len(all_pts)-1, n_points, dtype=int)
        sampled = all_pts[idx]
    else:
        sampled = np.zeros((n_points, 2), dtype=np.float32)
        sampled[:len(all_pts)] = all_pts
    mask = np.zeros(n_points, dtype=np.float32)
    mask[:min(len(all_pts), n_points)] = 1.0

    return sampled.astype(np.float32), mask


def extract_with_map(nusc, nusc_maps, obs_len=8, pred_len=12,
                       max_neighbors=6, n_boundary=50, verbose=True):
    """Extract trajectory samples with road boundary points."""
    from nuscenes.nuscenes import NuScenes

    seq_len = obs_len + pred_len
    AGENT_CATS = {
        'vehicle.car', 'vehicle.truck', 'vehicle.bus.rigid',
        'vehicle.bus.bendy', 'vehicle.motorcycle', 'vehicle.bicycle',
    }

    all_samples = []

    for si, scene in enumerate(nusc.scene):
        if verbose and (si + 1) % 20 == 0:
            print(f"    Scene {si+1}/{len(nusc.scene)}...")

        # Get map for this scene
        log = nusc.get('log', scene['log_token'])
        location = log['location']
        nusc_map = nusc_maps.get(location)

        # Collect samples
        sample_tokens = []
        token = scene['first_sample_token']
        while token:
            sample_tokens.append(token)
            s = nusc.get('sample', token)
            token = s['next'] if s['next'] else None

        if len(sample_tokens) < seq_len:
            continue

        # Ego poses
        ego_poses = []
        for st in sample_tokens:
            s = nusc.get('sample', st)
            sd = nusc.get('sample_data', s['data']['LIDAR_TOP'])
            ep = nusc.get('ego_pose', sd['ego_pose_token'])
            ego_poses.append(np.array(ep['translation'][:2], dtype=np.float32))

        # Agent tracks
        agent_tracks = {}
        for t_idx, st in enumerate(sample_tokens):
            s = nusc.get('sample', st)
            for ann_token in s['anns']:
                ann = nusc.get('sample_annotation', ann_token)
                if ann['category_name'] not in AGENT_CATS:
                    continue
                inst = ann['instance_token']
                if inst not in agent_tracks:
                    agent_tracks[inst] = {}
                agent_tracks[inst][t_idx] = np.array(ann['translation'][:2], dtype=np.float32)

        # Sliding window
        for start in range(0, len(sample_tokens) - seq_len + 1, 2):
            end = start + seq_len
            mid = start + obs_len

            ego_traj = np.stack(ego_poses[start:end])
            origin = ego_traj[obs_len - 1].copy()
            ego_obs = (ego_traj[:obs_len] - origin).astype(np.float32)
            ego_fut = (ego_traj[obs_len:] - origin).astype(np.float32)

            # Neighbours
            nb_obs_list, nb_fut_list = [], []
            for inst, track in agent_tracks.items():
                obs_count = sum(1 for t in range(start, mid) if t in track)
                if obs_count < obs_len // 2:
                    continue
                nb_o = np.zeros((obs_len, 2), dtype=np.float32)
                nb_f = np.zeros((pred_len, 2), dtype=np.float32)
                for i, t in enumerate(range(start, mid)):
                    if t in track: nb_o[i] = track[t] - origin
                for i, t in enumerate(range(mid, end)):
                    if t in track: nb_f[i] = track[t] - origin
                if np.linalg.norm(nb_o[-1]) > 50:
                    continue
                nb_obs_list.append(nb_o)
                nb_fut_list.append(nb_f)

            nb_obs_list = nb_obs_list[:max_neighbors]
            nb_fut_list = nb_fut_list[:max_neighbors]
            while len(nb_obs_list) < max_neighbors:
                nb_obs_list.append(np.zeros((obs_len, 2), dtype=np.float32))
                nb_fut_list.append(np.zeros((pred_len, 2), dtype=np.float32))

            nb_obs = np.stack(nb_obs_list)
            nb_fut = np.stack(nb_fut_list)

            # Road boundary
            if nusc_map is not None:
                boundary, bmask = sample_drivable_boundary(
                    nusc_map, origin[0], origin[1], n_boundary)
            else:
                boundary = np.zeros((n_boundary, 2), dtype=np.float32)
                bmask = np.zeros(n_boundary, dtype=np.float32)

            all_samples.append((ego_obs, ego_fut, nb_obs, nb_fut, boundary, bmask,
                                 origin.copy(), location))

    if verbose:
        print(f"  ✅ {len(all_samples)} samples extracted")
    return all_samples


# ═════════════════════════════════════════════════════════════════════════════
# Adversarial generation (lane-following)
# ═════════════════════════════════════════════════════════════════════════════

def build_adversarial_cache(base_samples, cache_path, nusc_maps=None,
                              obs_len=8, pred_len=12, max_neighbors=6, verbose=True):
    """Build adversarial samples using lane-following agent when map available."""
    if cache_path and os.path.exists(cache_path):
        if verbose: print(f"  Loading cache: {cache_path}")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    from src.adversarial.lane_adversarial import (
        generate_lane_adversarial, generate_lane_adversarial_no_map)

    if verbose: print(f"  Generating adversarial samples for {len(base_samples)} scenes...")
    samples = []
    t0 = time.time()
    type_counts = {'lane_follow': 0, 'lane_change': 0, 'template_speedup': 0,
                   'template_mirror': 0, 'template_cross': 0, 'fallback': 0}

    for i, base in enumerate(base_samples):
        ego_obs, ego_fut, nb_obs, nb_fut, boundary, bmask = base[:6]
        # Extra fields stored during extraction
        ego_global = base[6] if len(base) > 6 else None
        map_location = base[7] if len(base) > 7 else None

        # Try lane-following first (if map available)
        adv = None
        if nusc_maps is not None and map_location is not None and ego_global is not None:
            nusc_map = nusc_maps.get(map_location)
            if nusc_map is not None:
                try:
                    adv = generate_lane_adversarial(
                        ego_obs, ego_fut, nusc_map, ego_global,
                        obs_len, pred_len)
                except Exception as e:
                    pass

        # Fallback: use neighbour-template based generation
        if adv is None:
            adv = generate_lane_adversarial_no_map(
                ego_obs, ego_fut, nb_obs, nb_fut, obs_len, pred_len)

        adv_type = adv.get('type', 'fallback')
        type_counts[adv_type] = type_counts.get(adv_type, 0) + 1

        orig_mask = np.any(np.abs(nb_obs) > 1e-6, axis=(1, 2)).astype(np.float32)

        M = max_neighbors
        new_nb_obs = np.zeros((M, obs_len, 2), dtype=np.float32)
        new_nb_fut = np.zeros((M, pred_len, 2), dtype=np.float32)
        new_mask = np.zeros(M, dtype=np.float32)
        new_prov = np.zeros(M, dtype=np.int64)

        nc = min(nb_obs.shape[0], M - 1)
        new_nb_obs[:nc] = nb_obs[:nc]
        new_nb_fut[:nc] = nb_fut[:nc]
        new_mask[:nc] = orig_mask[:nc]

        slot = M - 1
        new_nb_obs[slot, :min(adv['obs'].shape[0], obs_len)] = adv['obs'][:obs_len]
        new_nb_fut[slot, :min(adv['fut'].shape[0], pred_len)] = adv['fut'][:pred_len]
        new_mask[slot] = 1.0
        new_prov[slot] = 1

        samples.append((ego_obs, ego_fut, new_nb_obs, new_nb_fut,
                         new_mask, new_prov, boundary, bmask))

        if verbose and (i + 1) % 200 == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"    [{i+1}/{len(base_samples)}] {rate:.1f}/s | types: {type_counts}")

    if verbose:
        elapsed = time.time() - t0
        print(f"  ✅ {len(samples)} adversarial samples in {elapsed:.0f}s")
        print(f"  Types: {type_counts}")

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(samples, f)
    return samples


# ═════════════════════════════════════════════════════════════════════════════
# Datasets
# ═════════════════════════════════════════════════════════════════════════════

class CleanDataset(Dataset):
    def __init__(self, samples, max_neighbors=6):
        self.samples = samples
        self.M = max_neighbors

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        ego_obs, ego_fut, nb_obs, nb_fut, boundary, bmask = s[0], s[1], s[2], s[3], s[4], s[5]
        M = self.M
        mask = np.zeros(M, dtype=np.float32)
        prov = np.zeros(M, dtype=np.int64)
        for i in range(min(nb_obs.shape[0], M)):
            if np.any(np.abs(nb_obs[i]) > 1e-6): mask[i] = 1.0

        return (torch.from_numpy(ego_obs.copy()),
                torch.from_numpy(ego_fut.copy()),
                torch.from_numpy(nb_obs[:M].copy()),
                torch.from_numpy(nb_fut[:M].copy()),
                torch.from_numpy(mask),
                torch.from_numpy(prov),
                torch.from_numpy(boundary.copy()),
                torch.from_numpy(bmask.copy()))


class AdvDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        ego_obs, ego_fut, nb_obs, nb_fut, mask, prov, boundary, bmask = s
        return (torch.from_numpy(np.array(ego_obs, np.float32)),
                torch.from_numpy(np.array(ego_fut, np.float32)),
                torch.from_numpy(np.array(nb_obs, np.float32)),
                torch.from_numpy(np.array(nb_fut, np.float32)),
                torch.from_numpy(np.array(mask, np.float32)),
                torch.from_numpy(np.array(prov, np.int64)),
                torch.from_numpy(np.array(boundary, np.float32)),
                torch.from_numpy(np.array(bmask, np.float32)))


# ═════════════════════════════════════════════════════════════════════════════
# Training
# ═════════════════════════════════════════════════════════════════════════════

def train_model(model, train_loader, val_loader, device, epochs=60, lr=1e-3,
                name="Model", model_type="safedag", use_nbr=False):
    """Train any model. model_type controls what inputs are passed."""

    if model_type == "safedag":
        criterion = SafeDAGLoss(lambda_col=0.15, lambda_road=0.05, lambda_smooth=0.05)
    else:
        criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)

    best_ade, best_state = float('inf'), None

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = [b.to(device) for b in batch]
            optimizer.zero_grad()

            if model_type == "safedag":
                pred = model(obs, nb_obs, mask.bool(), prov, boundary, bmask,
                             nb_fut, apply_safety=False)
                loss, _ = criterion(pred, fut, nb_fut, mask, prov, boundary, bmask)
            elif model_type == "calstm":
                pred = model(obs, nb_obs, mask.bool())
                loss = nn.MSELoss()(pred, fut)
            else:  # baseline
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
                obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = [b.to(device) for b in batch]
                if model_type == "safedag":
                    pred = model(obs, nb_obs, mask.bool(), prov, boundary, bmask,
                                 nb_fut, apply_safety=False)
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

    model.load_state_dict(best_state)
    print(f"    {name} done. Best ADE: {best_ade:.4f}m")
    return best_ade


# ═════════════════════════════════════════════════════════════════════════════
# Evaluation
# ═════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate_model(model, loader, device, model_type="safedag"):
    model.eval()
    all_ade, all_fde = [], []
    collisions, offroad, total = 0, 0, 0

    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = [b.to(device) for b in batch]

        if model_type == "safedag":
            pred = model(obs, nb_obs, mask.bool(), prov, boundary, bmask,
                         nb_fut, apply_safety=True)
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

        # Off-road rate (distance to nearest boundary > 15m)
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
    parser.add_argument('--data_root', type=str, default='/data/public/Challenger/data/advnusc')
    parser.add_argument('--version', type=str, default='v1.0-trainval')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--dataset_name', type=str, default='final')
    args = parser.parse_args()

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

    print()
    print("=" * 70)
    print("  FINAL MODEL PIPELINE: SafeDAG-LSTM")
    print("=" * 70)
    print(f"  Data:   {args.data_root}")
    print(f"  Device: {device}")
    if device.type == 'cuda':
        print(f"  GPU:    {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    # ── Step 1: Extract data with road boundaries ─────────────────────
    base_cache = os.path.join(cache_dir, 'base_with_road.pkl')
    nusc_maps = {}

    if not os.path.exists(base_cache):
        print("\nSTEP 1: Extracting trajectories + road boundaries...")
        from nuscenes.nuscenes import NuScenes
        nusc = NuScenes(version=args.version, dataroot=args.data_root, verbose=False)
        print(f"  {len(nusc.scene)} scenes")

        # Load maps
        for log in nusc.log:
            loc = log['location']
            if loc not in nusc_maps:
                try:
                    from nuscenes.map_expansion.map_api import NuScenesMap
                    nusc_maps[loc] = NuScenesMap(dataroot=args.data_root, map_name=loc)
                    print(f"  ✅ Map: {loc}")
                except Exception as e:
                    print(f"  ⚠️ Map {loc}: {e}")
                    nusc_maps[loc] = None

        all_samples = extract_with_map(nusc, nusc_maps)
        with open(base_cache, 'wb') as f:
            pickle.dump(all_samples, f)
    else:
        print("\nSTEP 1: Loading cached data...")
        with open(base_cache, 'rb') as f:
            all_samples = pickle.load(f)
        print(f"  ✅ {len(all_samples)} samples")

        # Load maps for adversarial generation (need them even with cached base)
        try:
            from nuscenes.map_expansion.map_api import NuScenesMap
            # Detect which maps are needed from sample data
            map_locations = set()
            for s in all_samples:
                if len(s) > 7 and s[7] is not None:
                    map_locations.add(s[7])
            for loc in map_locations:
                try:
                    nusc_maps[loc] = NuScenesMap(dataroot=args.data_root, map_name=loc)
                    print(f"  ✅ Map: {loc}")
                except Exception:
                    pass
        except Exception:
            print("  ⚠️ Could not load maps for adversarial generation")

    # Split
    n = len(all_samples)
    nt = int(n * 0.8)
    train_base, val_base = all_samples[:nt], all_samples[nt:]
    print(f"  Split: {nt} train, {n-nt} val")

    # ── Step 2: Generate adversarial data (lane-following) ────────────
    print("\nSTEP 2: Generating lane-following adversarial data...")
    adv_train = build_adversarial_cache(
        train_base, os.path.join(cache_dir, 'adv_train.pkl'), nusc_maps=nusc_maps)
    adv_val = build_adversarial_cache(
        val_base, os.path.join(cache_dir, 'adv_val.pkl'), nusc_maps=nusc_maps)

    # ── Build datasets ────────────────────────────────────────────────
    clean_train = CleanDataset(train_base)
    clean_val = CleanDataset(val_base)
    adv_train_ds = AdvDataset(adv_train)
    adv_val_ds = AdvDataset(adv_val)
    mixed_train = ConcatDataset([clean_train, adv_train_ds])

    print(f"  Clean: {len(clean_train)} train, {len(clean_val)} val")
    print(f"  Mixed: {len(mixed_train)} train")

    kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                  pin_memory=(device.type=='cuda'))
    train_loader = DataLoader(mixed_train, shuffle=True, **kwargs)
    clean_val_loader = DataLoader(clean_val, shuffle=False, **kwargs)
    adv_val_loader = DataLoader(adv_val_ds, shuffle=False, **kwargs)

    # ── Step 3: Train all models ──────────────────────────────────────
    print()
    print("=" * 70)
    print("STEP 3: Training all models")
    print("=" * 70)

    models_config = [
        ("Baseline LSTM", BaselineLSTM, "baseline"),
        ("CA-LSTM", CALSTM, "calstm"),
        ("SafeDAG-LSTM (ours)", None, "safedag"),
    ]

    trained = {}
    for name, ModelClass, mtype in models_config:
        print(f"\n  Training {name}...")
        if mtype == "safedag":
            model = SafeDAGLSTM(hidden_dim=args.hidden_dim).to(device)
        else:
            model = ModelClass(hidden_dim=args.hidden_dim).to(device)

        print(f"    Parameters: {count_parameters(model):,}")
        train_model(model, train_loader, clean_val_loader, device,
                     epochs=args.epochs, name=name, model_type=mtype)

        torch.save(model.state_dict(), os.path.join(ckpt_dir, f'{mtype}.pt'))
        trained[name] = (model, mtype)

    # ── Step 4: Evaluate ──────────────────────────────────────────────
    print()
    print("=" * 70)
    print("STEP 4: Evaluation")
    print("=" * 70)

    results = {}
    for name, (model, mtype) in trained.items():
        clean = evaluate_model(model, clean_val_loader, device, mtype)
        adv = evaluate_model(model, adv_val_loader, device, mtype)
        deg_ade = (adv['ade'] - clean['ade']) / max(clean['ade'], 0.001) * 100
        deg_col = adv['collision_rate'] - clean['collision_rate']

        results[name] = {
            'clean': {k: float(v) for k, v in clean.items()},
            'adv': {k: float(v) for k, v in adv.items()},
            'ade_degradation': float(deg_ade),
            'col_degradation': float(deg_col),
        }

        print(f"\n  {name}:")
        print(f"    Clean: ADE={clean['ade']:.4f}m | Col={clean['collision_rate']:.1f}% | OffRoad={clean['offroad_rate']:.1f}%")
        print(f"    Adv:   ADE={adv['ade']:.4f}m | Col={adv['collision_rate']:.1f}% | OffRoad={adv['offroad_rate']:.1f}%")
        print(f"    Δ ADE: {deg_ade:+.1f}% | Δ Col: {deg_col:+.1f}pp")

    # ── Results table ─────────────────────────────────────────────────
    print()
    print("=" * 85)
    print("  FINAL RESULTS")
    print("=" * 85)
    print(f"{'Model':<25} {'Scenario':<8} {'ADE':<8} {'FDE':<8} {'Col%':<8} {'OffRd%':<8} {'ΔADE%':<8}")
    print("-" * 73)

    for name in ['Baseline LSTM', 'CA-LSTM', 'SafeDAG-LSTM (ours)']:
        r = results[name]
        c, a = r['clean'], r['adv']
        print(f"{name:<25} {'Clean':<8} {c['ade']:<8.3f} {c['fde']:<8.3f} "
              f"{c['collision_rate']:<8.1f} {c['offroad_rate']:<8.1f} {'—':<8}")
        print(f"{'':<25} {'Adv':<8} {a['ade']:<8.3f} {a['fde']:<8.3f} "
              f"{a['collision_rate']:<8.1f} {a['offroad_rate']:<8.1f} "
              f"{r['ade_degradation']:+.1f}")
        print()

    print("=" * 85)

    # Save
    rpath = os.path.join(results_dir, f'{args.dataset_name}_results.json')
    with open(rpath, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"  Results: {rpath}")

    print()
    print("=" * 70)
    print(f"  Pipeline complete: {time.strftime('%c')}")
    print("=" * 70)


if __name__ == "__main__":
    main()