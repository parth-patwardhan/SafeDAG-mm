"""
cross_dataset_pipeline.py
==========================
Complete pipeline for any nuScenes-format dataset:
  1. Extract trajectories → cache as .pkl
  2. Generate adversarial variants → cache
  3. Train Baseline LSTM, CA-LSTM, DA-CA-LSTM (mixed) on this dataset
  4. Evaluate all models on clean + adversarial data
  5. Save results JSON + print thesis table

Works with: nuScenes, Challenger advnusc, Challenger escape, etc.

Author: Parth (st188889), University of Stuttgart
"""

import os, sys, time, pickle, json, argparse, math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.dynamic_aware_calstm import DynamicAwareCALSTM, count_parameters


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1: Trajectory extraction from nuScenes-format datasets
# ═════════════════════════════════════════════════════════════════════════════

def extract_trajectories(data_root, version='v1.0-trainval', obs_len=8,
                          pred_len=12, max_neighbors=5, verbose=True):
    """Extract trajectory samples from any nuScenes-format dataset."""
    from nuscenes.nuscenes import NuScenes

    if verbose:
        print(f"  Loading {version} from {data_root}...")
    nusc = NuScenes(version=version, dataroot=data_root, verbose=False)

    if verbose:
        print(f"  Found {len(nusc.scene)} scenes, {len(nusc.sample)} samples")

    seq_len = obs_len + pred_len
    all_samples = []

    VEHICLE_CATS = {
        'vehicle.car', 'vehicle.truck', 'vehicle.bus.rigid',
        'vehicle.bus.bendy', 'vehicle.motorcycle', 'vehicle.bicycle',
        'vehicle.trailer', 'vehicle.construction',
        'vehicle.emergency.ambulance', 'vehicle.emergency.police',
    }
    PEDESTRIAN_CATS = {
        'human.pedestrian.adult', 'human.pedestrian.child',
        'human.pedestrian.wheelchair', 'human.pedestrian.stroller',
    }
    AGENT_CATS = VEHICLE_CATS | PEDESTRIAN_CATS

    for si, scene in enumerate(nusc.scene):
        if verbose and (si + 1) % 20 == 0:
            print(f"    Processing scene {si+1}/{len(nusc.scene)}...")

        # Collect all sample tokens and ego poses for this scene
        sample_tokens = []
        token = scene['first_sample_token']
        while token:
            sample_tokens.append(token)
            s = nusc.get('sample', token)
            token = s['next'] if s['next'] else None

        if len(sample_tokens) < seq_len:
            continue

        # Get ego poses for all samples
        ego_poses = []
        for st in sample_tokens:
            s = nusc.get('sample', st)
            sd = nusc.get('sample_data', s['data']['LIDAR_TOP'])
            ep = nusc.get('ego_pose', sd['ego_pose_token'])
            ego_poses.append(np.array(ep['translation'][:2], dtype=np.float32))

        # Get agent annotations
        agent_tracks = {}
        for t_idx, st in enumerate(sample_tokens):
            s = nusc.get('sample', st)
            for ann_token in s['anns']:
                ann = nusc.get('sample_annotation', ann_token)
                cat = ann['category_name']
                if cat not in AGENT_CATS:
                    continue
                inst = ann['instance_token']
                if inst not in agent_tracks:
                    agent_tracks[inst] = {}
                agent_tracks[inst][t_idx] = np.array(
                    ann['translation'][:2], dtype=np.float32)

        # Sliding window extraction
        for start in range(len(sample_tokens) - seq_len + 1):
            end = start + seq_len
            mid = start + obs_len

            # Ego trajectory
            ego_traj = np.stack(ego_poses[start:end])

            # Centre on ego position at observation end
            origin = ego_traj[obs_len - 1].copy()
            ego_obs = (ego_traj[:obs_len] - origin).astype(np.float32)
            ego_fut = (ego_traj[obs_len:] - origin).astype(np.float32)

            # Neighbour trajectories
            nb_obs_list = []
            nb_fut_list = []

            for inst, track in agent_tracks.items():
                # Check if agent present in observation window
                obs_present = sum(1 for t in range(start, mid) if t in track)
                if obs_present < obs_len // 2:
                    continue

                nb_obs = np.zeros((obs_len, 2), dtype=np.float32)
                nb_fut = np.zeros((pred_len, 2), dtype=np.float32)

                for i, t in enumerate(range(start, mid)):
                    if t in track:
                        nb_obs[i] = track[t] - origin

                for i, t in enumerate(range(mid, end)):
                    if t in track:
                        nb_fut[i] = track[t] - origin

                # Skip if too far from ego
                if np.linalg.norm(nb_obs[-1]) > 50.0:
                    continue

                nb_obs_list.append(nb_obs)
                nb_fut_list.append(nb_fut)

            # Pad/trim neighbors
            nb_obs_list = nb_obs_list[:max_neighbors]
            nb_fut_list = nb_fut_list[:max_neighbors]
            while len(nb_obs_list) < max_neighbors:
                nb_obs_list.append(np.zeros((obs_len, 2), dtype=np.float32))
                nb_fut_list.append(np.zeros((pred_len, 2), dtype=np.float32))

            nb_obs_arr = np.stack(nb_obs_list)
            nb_fut_arr = np.stack(nb_fut_list)

            all_samples.append((ego_obs, ego_fut, nb_obs_arr, nb_fut_arr))

    if verbose:
        print(f"  ✅ Extracted {len(all_samples)} trajectory samples")
    return all_samples


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2: Adversarial agent generation
# ═════════════════════════════════════════════════════════════════════════════

def generate_adversarial_agent(ego_future, obs_len=8, pred_len=12, dt=0.5,
                                num_restarts=5, num_iters=150, lr=0.05):
    ego_fut = ego_future.detach().float()
    T = ego_fut.shape[0]
    best_result, best_min_dist = None, float('inf')

    for restart in range(num_restarts):
        torch.manual_seed(restart * 137 + 42)
        mid = ego_fut[T // 2]
        a = torch.rand(1).item() * 2 * math.pi
        d = 5.0 + torch.rand(1).item() * 15.0

        sx = nn.Parameter(torch.tensor(mid[0].item() + d * math.cos(a)))
        sy = nn.Parameter(torch.tensor(mid[1].item() + d * math.sin(a)))
        h = nn.Parameter(torch.tensor(a + math.pi))
        sp = nn.Parameter(torch.tensor(5.0))
        opt = torch.optim.Adam([sx, sy, h, sp], lr=lr)

        for _ in range(num_iters):
            opt.zero_grad()
            s = torch.clamp(sp, 1.0, 12.0)
            vx, vy = s * torch.cos(h), s * torch.sin(h)
            times = torch.arange(T, dtype=torch.float32) * dt
            traj = torch.stack([sx + vx * times, sy + vy * times], dim=1)
            dists = torch.norm(traj - ego_fut, dim=1)
            loss = -1.0 * torch.logsumexp(-dists / 1.0, dim=0)
            loss.backward()
            opt.step()

        with torch.no_grad():
            s = torch.clamp(sp, 1.0, 12.0)
            vx, vy = s * torch.cos(h), s * torch.sin(h)
            tf = torch.arange(T, dtype=torch.float32) * dt
            fut = torch.stack([sx + vx * tf, sy + vy * tf], dim=1)
            to = -torch.arange(obs_len, 0, -1, dtype=torch.float32) * dt
            obs = torch.stack([sx + vx * to, sy + vy * to], dim=1)
            md = torch.norm(fut - ego_fut, dim=1).min().item()

        if md < best_min_dist:
            best_min_dist = md
            best_result = {'obs': obs.numpy().astype(np.float32),
                           'fut': fut.numpy().astype(np.float32),
                           'min_dist': md}
    return best_result


def build_adversarial_samples(base_samples, obs_len=8, pred_len=12,
                               max_neighbors=6, cache_path=None, verbose=True):
    if cache_path and os.path.exists(cache_path):
        if verbose:
            print(f"  Loading adversarial cache: {cache_path}")
        with open(cache_path, 'rb') as f:
            samples = pickle.load(f)
        if verbose:
            print(f"  ✅ {len(samples)} adversarial samples loaded")
        return samples

    if verbose:
        print(f"  Generating adversarial samples for {len(base_samples)} scenes...")

    samples = []
    t0 = time.time()
    for i, base in enumerate(base_samples):
        obs, fut, nb_obs, nb_fut = base[:4]
        obs = np.array(obs, dtype=np.float32)
        fut = np.array(fut, dtype=np.float32)
        nb_obs = np.array(nb_obs, dtype=np.float32)
        nb_fut = np.array(nb_fut, dtype=np.float32)

        orig_mask = np.any(np.abs(nb_obs) > 1e-6, axis=(1, 2))
        adv = generate_adversarial_agent(torch.from_numpy(fut), obs_len, pred_len)

        M = max_neighbors
        new_nb_obs = np.zeros((M, obs_len, 2), dtype=np.float32)
        new_nb_fut = np.zeros((M, pred_len, 2), dtype=np.float32)
        new_mask = np.zeros(M, dtype=np.float32)
        new_prov = np.zeros(M, dtype=np.int64)

        nc = min(nb_obs.shape[0], M - 1)
        new_nb_obs[:nc] = nb_obs[:nc]
        new_nb_fut[:nc] = nb_fut[:nc]
        new_mask[:nc] = orig_mask[:nc].astype(np.float32)

        slot = M - 1
        new_nb_obs[slot, :min(adv['obs'].shape[0], obs_len)] = adv['obs'][:obs_len]
        new_nb_fut[slot, :min(adv['fut'].shape[0], pred_len)] = adv['fut'][:pred_len]
        new_mask[slot] = 1.0
        new_prov[slot] = 1

        samples.append((obs, fut, new_nb_obs, new_nb_fut, new_mask, new_prov))

        if verbose and (i + 1) % 500 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(base_samples) - i - 1) / max(rate, 0.001)
            print(f"    [{i+1}/{len(base_samples)}] {rate:.1f}/s, ETA: {eta/60:.1f}m")

    if verbose:
        print(f"  ✅ Generated {len(samples)} adversarial samples in {time.time()-t0:.0f}s")

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(samples, f)
        if verbose:
            print(f"  Saved: {cache_path}")
    return samples


# ═════════════════════════════════════════════════════════════════════════════
# Dataset wrappers
# ═════════════════════════════════════════════════════════════════════════════

class CleanDataset(Dataset):
    def __init__(self, samples, obs_len=8, pred_len=12, max_neighbors=6):
        self.samples = samples
        self.O, self.P, self.M = obs_len, pred_len, max_neighbors

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        obs, fut, nb_obs, nb_fut = self.samples[idx][:4]
        obs = np.array(obs, dtype=np.float32)
        fut = np.array(fut, dtype=np.float32)
        nb_obs = np.array(nb_obs, dtype=np.float32)
        nb_fut = np.array(nb_fut, dtype=np.float32)

        M = self.M
        no = np.zeros((M, self.O, 2), dtype=np.float32)
        nf = np.zeros((M, self.P, 2), dtype=np.float32)
        mask = np.zeros(M, dtype=np.float32)
        prov = np.zeros(M, dtype=np.int64)

        nc = min(nb_obs.shape[0], M)
        no[:nc] = nb_obs[:nc]
        nf[:nc] = nb_fut[:nc]
        for i in range(nc):
            if np.any(np.abs(nb_obs[i]) > 1e-6): mask[i] = 1.0

        return (torch.from_numpy(obs), torch.from_numpy(fut),
                torch.from_numpy(no), torch.from_numpy(nf),
                torch.from_numpy(mask), torch.from_numpy(prov))


class AdvDataset(Dataset):
    def __init__(self, samples):
        self.samples = samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        obs, fut, nb_obs, nb_fut, mask, prov = self.samples[idx]
        return (torch.from_numpy(np.array(obs, dtype=np.float32)),
                torch.from_numpy(np.array(fut, dtype=np.float32)),
                torch.from_numpy(np.array(nb_obs, dtype=np.float32)),
                torch.from_numpy(np.array(nb_fut, dtype=np.float32)),
                torch.from_numpy(np.array(mask, dtype=np.float32)),
                torch.from_numpy(np.array(prov, dtype=np.int64)))


# ═════════════════════════════════════════════════════════════════════════════
# Models (self-contained)
# ═════════════════════════════════════════════════════════════════════════════

class BaselineLSTM(nn.Module):
    def __init__(self, obs_len=8, pred_len=12, input_dim=2, hidden_dim=128,
                 num_layers=2, dropout=0.1):
        super().__init__()
        self.pred_len, self.input_dim, self.hidden_dim = pred_len, input_dim, hidden_dim
        self.encoder = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        self.decoder = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim//2), nn.ReLU(),
                                  nn.Linear(hidden_dim//2, input_dim))

    def _disp(self, p):
        z = torch.zeros(*p.shape[:-2], 1, p.shape[-1], device=p.device, dtype=p.dtype)
        cat = torch.cat([z, p], dim=-2)
        return cat[..., 1:, :] - cat[..., :-1, :]

    def forward(self, hist, **kw):
        _, (h, c) = self.encoder(self._disp(hist))
        inp = torch.zeros(hist.size(0), 1, self.input_dim, device=hist.device)
        hid = (h, c)
        preds = []
        for _ in range(self.pred_len):
            out, hid = self.decoder(inp, hid)
            s = self.head(out.squeeze(1))
            preds.append(s)
            inp = s.unsqueeze(1)
        return torch.stack(preds, dim=1)


class CALSTM(nn.Module):
    def __init__(self, obs_len=8, pred_len=12, input_dim=2, hidden_dim=128,
                 num_layers=2, dropout=0.1):
        super().__init__()
        self.pred_len, self.input_dim, self.hidden_dim = pred_len, input_dim, hidden_dim
        self.tgt_enc = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        self.nbr_enc = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        self.fuse_h = nn.Sequential(nn.Linear(2*hidden_dim, hidden_dim), nn.ReLU(),
                                    nn.Linear(hidden_dim, hidden_dim))
        self.fuse_c = nn.Sequential(nn.Linear(2*hidden_dim, hidden_dim), nn.ReLU(),
                                    nn.Linear(hidden_dim, hidden_dim))
        self.decoder = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True,
                               dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim//2), nn.ReLU(),
                                  nn.Linear(hidden_dim//2, input_dim))

    def _disp(self, p):
        z = torch.zeros(*p.shape[:-2], 1, p.shape[-1], device=p.device, dtype=p.dtype)
        cat = torch.cat([z, p], dim=-2)
        return cat[..., 1:, :] - cat[..., :-1, :]

    def forward(self, hist, nbr_hists=None, nbr_mask=None, **kw):
        B = hist.size(0)
        _, (ht, ct) = self.tgt_enc(self._disp(hist))

        if nbr_hists is not None and nbr_mask is not None:
            _, M, S, F = nbr_hists.shape
            nf = self._disp(nbr_hists).reshape(B*M, S, F)
            _, (hn, _) = self.nbr_enc(nf)
            ne = hn[-1].reshape(B, M, self.hidden_dim)
            me = nbr_mask.unsqueeze(-1).float()
            ne = ne * me + (1 - me) * (-1e9)
            social, _ = ne.max(dim=1)
        else:
            social = torch.zeros(B, self.hidden_dim, device=hist.device)

        fh = self.fuse_h(torch.cat([ht[-1], social], dim=-1))
        fc = self.fuse_c(torch.cat([ct[-1], social], dim=-1))
        hi, ci = ht.clone(), ct.clone()
        hi[-1], ci[-1] = fh, fc

        inp = torch.zeros(B, 1, self.input_dim, device=hist.device)
        hid = (hi, ci)
        preds = []
        for _ in range(self.pred_len):
            out, hid = self.decoder(inp, hid)
            s = self.head(out.squeeze(1))
            preds.append(s)
            inp = s.unsqueeze(1)
        return torch.stack(preds, dim=1)


# ═════════════════════════════════════════════════════════════════════════════
# Training and evaluation
# ═════════════════════════════════════════════════════════════════════════════

class CombinedLoss(nn.Module):
    def __init__(self, lam=0.3, margin=3.0, adv_weight=2.0):
        super().__init__()
        self.lam, self.margin, self.aw = lam, margin, adv_weight
        self.mse = nn.MSELoss()

    def forward(self, pred, target, nbr_fut, mask, prov):
        mse = self.mse(pred, target)
        if self.lam == 0: return mse
        pe = pred.unsqueeze(1)
        d = torch.norm(pe - nbr_fut, dim=-1)
        v = torch.clamp(self.margin - d, min=0)
        w = (1 + prov.float() * (self.aw - 1.0)) * mask
        cl = (v * w.unsqueeze(-1)).sum() / (mask.sum().clamp(1) * pred.shape[1])
        return mse + self.lam * cl


def train_model(model, train_loader, val_loader, device, epochs=50,
                lr=1e-3, name="Model", use_nbr=False, use_prov=False,
                use_collision_loss=False):
    if use_collision_loss:
        criterion = CombinedLoss(lam=0.3).to(device)
    else:
        criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)

    best_ade, best_state = float('inf'), None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]
            optimizer.zero_grad()
            if use_prov:
                pred = model(obs, nb_obs, mask.bool(), prov)
            elif use_nbr:
                pred = model(obs, nb_obs, mask.bool())
            else:
                pred = model(obs)

            if use_collision_loss:
                loss = criterion(pred, fut, nb_fut, mask, prov)
            else:
                loss = criterion(pred, fut)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        # Validate
        model.eval()
        all_ade = []
        with torch.no_grad():
            for batch in val_loader:
                obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]
                if use_prov:
                    pred = model(obs, nb_obs, mask.bool(), prov)
                elif use_nbr:
                    pred = model(obs, nb_obs, mask.bool())
                else:
                    pred = model(obs)
                ade = torch.norm(pred - fut, dim=-1).mean(dim=-1)
                all_ade.extend(ade.cpu().tolist())

        avg = np.mean(all_ade)
        scheduler.step(avg)

        if avg < best_ade:
            best_ade = avg
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        history.append({'epoch': epoch, 'ade': avg})

        if epoch % 10 == 0 or epoch == 1:
            print(f"    {name} epoch {epoch:3d}/{epochs} | ADE={avg:.4f}m | best={best_ade:.4f}m")

    model.load_state_dict(best_state)
    print(f"    {name} done. Best ADE: {best_ade:.4f}m")
    return best_ade, history


@torch.no_grad()
def evaluate_model(model, loader, device, use_nbr=False, use_prov=False):
    model.eval()
    all_ade, all_fde = [], []
    collisions, total = 0, 0

    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov = [b.to(device) for b in batch]
        if use_prov:
            pred = model(obs, nb_obs, mask.bool(), prov)
        elif use_nbr:
            pred = model(obs, nb_obs, mask.bool())
        else:
            pred = model(obs)

        all_ade.extend(torch.norm(pred - fut, dim=-1).mean(dim=-1).cpu().tolist())
        all_fde.extend(torch.norm(pred[:, -1] - fut[:, -1], dim=-1).cpu().tolist())

        pe = pred.unsqueeze(1)
        d = torch.norm(pe - nb_fut, dim=-1).min(dim=-1).values
        dm = d + (1 - mask) * 1e9
        collisions += (dm.min(dim=1).values < 2.0).sum().item()
        total += obs.size(0)

    return {'ade': np.mean(all_ade), 'fde': np.mean(all_fde),
            'collision_rate': collisions / max(total, 1) * 100}


# ═════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', type=str, required=True,
                        help='Name for this dataset (e.g. nuscenes, challenger_advnusc)')
    parser.add_argument('--data_root', type=str, required=True,
                        help='Path to nuScenes-format data root')
    parser.add_argument('--version', type=str, default='v1.0-trainval')
    parser.add_argument('--obs_len', type=int, default=8)
    parser.add_argument('--pred_len', type=int, default=12)
    parser.add_argument('--max_neighbors', type=int, default=6)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--train_epochs', type=int, default=60)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--skip_extract', action='store_true',
                        help='Skip extraction, load from cache')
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
    print(f"  CROSS-DATASET PIPELINE: {args.dataset_name}")
    print("=" * 70)
    print(f"  Data root:  {args.data_root}")
    print(f"  Device:     {device}")
    if device.type == 'cuda':
        print(f"  GPU:        {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    # ── Step 1: Extract trajectories ──────────────────────────────────────
    base_cache = os.path.join(cache_dir, f'{args.dataset_name}_base.pkl')

    if not args.skip_extract and not os.path.exists(base_cache):
        print()
        print("STEP 1: Extracting trajectories...")
        all_samples = extract_trajectories(
            args.data_root, args.version, args.obs_len, args.pred_len,
            args.max_neighbors)

        with open(base_cache, 'wb') as f:
            pickle.dump(all_samples, f)
        print(f"  Saved: {base_cache}")
    else:
        print()
        print("STEP 1: Loading cached trajectories...")
        with open(base_cache, 'rb') as f:
            all_samples = pickle.load(f)
        print(f"  ✅ {len(all_samples)} samples loaded")

    # Split train/val
    n = len(all_samples)
    nt = int(n * 0.8)
    train_base, val_base = all_samples[:nt], all_samples[nt:]
    print(f"  Split: {nt} train, {n - nt} val")

    # ── Step 2: Generate adversarial variants ─────────────────────────────
    print()
    print("STEP 2: Generating adversarial variants...")
    adv_train = build_adversarial_samples(
        train_base, args.obs_len, args.pred_len, args.max_neighbors,
        cache_path=os.path.join(cache_dir, f'{args.dataset_name}_adv_train.pkl'))
    adv_val = build_adversarial_samples(
        val_base, args.obs_len, args.pred_len, args.max_neighbors,
        cache_path=os.path.join(cache_dir, f'{args.dataset_name}_adv_val.pkl'))

    # ── Build datasets ────────────────────────────────────────────────────
    clean_train = CleanDataset(train_base, args.obs_len, args.pred_len, args.max_neighbors)
    clean_val = CleanDataset(val_base, args.obs_len, args.pred_len, args.max_neighbors)
    adv_train_ds = AdvDataset(adv_train)
    adv_val_ds = AdvDataset(adv_val)
    mixed_train = ConcatDataset([clean_train, adv_train_ds])

    print(f"  Clean train: {len(clean_train)} | Adv train: {len(adv_train_ds)}")
    print(f"  Mixed train: {len(mixed_train)} | Clean val: {len(clean_val)} | Adv val: {len(adv_val_ds)}")

    train_loader = DataLoader(mixed_train, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=(device.type=='cuda'))
    clean_val_loader = DataLoader(clean_val, batch_size=args.batch_size, shuffle=False,
                                  num_workers=args.num_workers)
    adv_val_loader = DataLoader(adv_val_ds, batch_size=args.batch_size, shuffle=False,
                                num_workers=args.num_workers)

    # ── Step 3: Train all models ──────────────────────────────────────────
    print()
    print("=" * 70)
    print("STEP 3: Training all models")
    print("=" * 70)

    models_config = [
        ("Baseline LSTM", BaselineLSTM, False, False, False),
        ("CA-LSTM", CALSTM, True, False, True),
        ("DA-CA-LSTM (ours)", None, True, True, True),  # special handling
    ]

    trained_models = {}

    for name, ModelClass, use_nbr, use_prov, use_col in models_config:
        print(f"\n  Training {name}...")

        if name == "DA-CA-LSTM (ours)":
            model = DynamicAwareCALSTM(
                obs_len=args.obs_len, pred_len=args.pred_len,
                hidden_dim=args.hidden_dim, provenance_dim=32).to(device)
        else:
            model = ModelClass(obs_len=args.obs_len, pred_len=args.pred_len,
                               hidden_dim=args.hidden_dim).to(device)

        best_ade, history = train_model(
            model, train_loader, clean_val_loader, device,
            epochs=args.train_epochs, name=name,
            use_nbr=use_nbr, use_prov=use_prov,
            use_collision_loss=use_col)

        # Save checkpoint
        torch.save({'model_state_dict': model.state_dict(),
                     'best_ade': best_ade, 'history': history},
                    os.path.join(ckpt_dir, f'{name.replace(" ", "_").replace("(", "").replace(")", "")}.pt'))

        trained_models[name] = (model, use_nbr, use_prov)

    # ── Step 4: Evaluate all models ───────────────────────────────────────
    print()
    print("=" * 70)
    print("STEP 4: Evaluation")
    print("=" * 70)

    results = {}
    for name, (model, use_nbr, use_prov) in trained_models.items():
        clean = evaluate_model(model, clean_val_loader, device, use_nbr, use_prov)
        adv = evaluate_model(model, adv_val_loader, device, use_nbr, use_prov)
        deg_ade = (adv['ade'] - clean['ade']) / max(clean['ade'], 0.001) * 100
        deg_col = adv['collision_rate'] - clean['collision_rate']

        results[name] = {'clean': clean, 'adv': adv,
                         'ade_degradation_pct': deg_ade,
                         'col_degradation_pp': deg_col}

        print(f"\n  {name}:")
        print(f"    Clean: ADE={clean['ade']:.4f}m | FDE={clean['fde']:.4f}m | Col={clean['collision_rate']:.1f}%")
        print(f"    Adv:   ADE={adv['ade']:.4f}m | FDE={adv['fde']:.4f}m | Col={adv['collision_rate']:.1f}%")
        print(f"    Δ ADE: {deg_ade:+.1f}% | Δ Col: {deg_col:+.1f}pp")

    # ── Step 5: Print thesis table ────────────────────────────────────────
    print()
    print()
    print("=" * 70)
    print(f"  RESULTS TABLE — {args.dataset_name}")
    print("=" * 70)
    print(f"{'Model':<25} {'Scenario':<10} {'ADE(m)':<10} {'FDE(m)':<10} "
          f"{'ColRate%':<10} {'ΔADE%':<10} {'ΔCol(pp)':<10}")
    print("-" * 85)

    for name in ['Baseline LSTM', 'CA-LSTM', 'DA-CA-LSTM (ours)']:
        r = results[name]
        c, a = r['clean'], r['adv']
        print(f"{name:<25} {'Clean':<10} {c['ade']:<10.4f} {c['fde']:<10.4f} "
              f"{c['collision_rate']:<10.1f} {'—':<10} {'—':<10}")
        print(f"{'':<25} {'Adv':<10} {a['ade']:<10.4f} {a['fde']:<10.4f} "
              f"{a['collision_rate']:<10.1f} {r['ade_degradation_pct']:+<10.1f} "
              f"{r['col_degradation_pp']:+<10.1f}")
        print()

    print("=" * 70)

    # Save results
    save_results = {}
    for k, v in results.items():
        save_results[k] = {
            'clean': {kk: float(vv) for kk, vv in v['clean'].items()},
            'adv': {kk: float(vv) for kk, vv in v['adv'].items()},
            'ade_degradation_pct': float(v['ade_degradation_pct']),
            'col_degradation_pp': float(v['col_degradation_pp']),
        }

    rpath = os.path.join(results_dir, f'{args.dataset_name}_results.json')
    with open(rpath, 'w') as f:
        json.dump(save_results, f, indent=2)
    print(f"  Results saved: {rpath}")

    print()
    print("=" * 70)
    print(f"  Pipeline complete for {args.dataset_name}: {time.strftime('%c')}")
    print("=" * 70)


if __name__ == "__main__":
    main()
