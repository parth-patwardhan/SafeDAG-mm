"""
evaluate_twostage.py  —  Task 1 of the 1.0 push (DEPLOYABLE two-stage eval)
===========================================================================
Removes the oracle caveat. The existing pipeline checks the ego against
GROUND-TRUTH neighbour futures. Here we PLAN against PREDICTED neighbour
futures and JUDGE collisions against the TRUE futures.

Two first-stage predictors:
  * cv      : constant-velocity extrapolation of each neighbour's last step
              (mandatory floor; cannot fail; needs no re-centring because the
              cache is already in one shared ego-centred metric frame).
  * learned : SafeDAG-MM itself predicts each neighbour. Re-centring on a
              neighbour is a PURE TRANSLATION (extraction is translation-only,
              no rotation — train_final.extract_with_map L217-219), so the
              re-centring is clean for every valid agent (fallback frac ~0).
              Fallbacks (degenerate history) are counted and reported.

Honesty: every number is computed from the model + caches; selection uses what
the planner can see (predictions), scoring uses reality (GT). The two-stage
collision rate WILL be >= the oracle rate — that is the correct deployable
figure and is reported as-is.

Writes one JSON per (predictor, route, split) plus an --also_oracle paired
oracle block for an exact, sample-matched sanity gate.

Author: Parth Patwardhan (st188889) — reuses existing src/ read-only.
"""
from __future__ import annotations
import argparse, json, os, pickle, sys, time
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from src.models.safe_dag_mm import SafeDAGMM, count_parameters
from src.training.train_final import CleanDataset, AdvDataset
from src.safety.hard_safety_v2 import (
    HardSafetyProjectionV2,
    trajectory_has_point_collision,
    trajectory_has_obb_collision,
    min_separation_metres,
)
from src.safety.kinematic_smoother import smooth_trajectory
from src.evaluation.feasibility_check import (
    check_feasibility, A_LON_LIMIT, A_LAT_LIMIT, YAW_RATE_LIMIT, JERK_LIMIT,
)
from src.evaluation.metrics import min_ade, min_fde, is_miss, MISS_THRESHOLD_M


def _np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


# ───────────────────────── first-stage predictors ─────────────────────────
def cv_predict(nb_obs, mask, T):
    """Constant-velocity neighbour futures. nb_obs (M,8,2) -> (M,T,2).
    Frame is already shared/ego-centred, so no re-centring is needed."""
    nb_obs = np.asarray(nb_obs, dtype=np.float64)
    v = nb_obs[:, -1] - nb_obs[:, -2]                 # (M,2) last-step velocity
    last = nb_obs[:, -1]                              # (M,2)
    steps = np.arange(1, T + 1, dtype=np.float64)[None, :, None]   # (1,T,1)
    fut = last[:, None, :] + v[:, None, :] * steps    # (M,T,2)
    fut = fut * np.asarray(mask, dtype=np.float64)[:, None, None]
    return fut.astype(np.float32)


def learned_predict_batch(model, device, obs, nb_obs, mask, boundary, bmask,
                          pred_len, M, num_modes):
    """Predict every valid neighbour's future with SafeDAG-MM by re-centring the
    scene on that neighbour (pure translation). Returns:
        nbr_fut_pred (B,M,T,2), n_fallback (int), n_pred (int)
    For each (sample b, neighbour j): pseudo-ego = neighbour j; its neighbours =
    {ego} ∪ {other valid neighbours}, all translated by -origin_j; road boundary
    translated by -origin_j; take the top-1 (argmax-confidence) mode; translate
    the predicted future back to the shared frame.
    """
    obs = _np(obs); nb_obs = _np(nb_obs); mask = _np(mask)
    boundary = _np(boundary); bmask = _np(bmask)
    B = obs.shape[0]
    T = pred_len
    out = np.zeros((B, M, T, 2), dtype=np.float32)

    # collect pseudo-ego samples to batch in one forward
    ph_obs, ph_nb, ph_mask, ph_prov, ph_bnd, ph_bmask = [], [], [], [], [], []
    index = []          # (b, j, origin_j)
    n_fallback = 0
    for b in range(B):
        for j in range(M):
            if mask[b, j] <= 0.5:
                continue
            hist_j = nb_obs[b, j]                       # (8,2)
            # degenerate history (no motion info for CV-style velocity) -> fallback
            if not np.any(np.abs(hist_j) > 1e-6):
                n_fallback += 1
                continue
            origin_j = hist_j[-1].copy()               # j current position
            ego_hist_j = (hist_j - origin_j).astype(np.float32)

            # neighbours of j: ego first, then other valid neighbours k!=j
            neigh = [obs[b] - origin_j]                 # ego becomes a neighbour of j
            for k in range(M):
                if k == j or mask[b, k] <= 0.5:
                    continue
                neigh.append(nb_obs[b, k] - origin_j)
            neigh = neigh[:M]
            nmask = np.zeros(M, dtype=np.float32)
            nmask[:len(neigh)] = 1.0
            while len(neigh) < M:
                neigh.append(np.zeros((hist_j.shape[0], 2), dtype=np.float32))
            nb_arr = np.stack(neigh).astype(np.float32)  # (M,8,2)

            ph_obs.append(ego_hist_j)
            ph_nb.append(nb_arr)
            ph_mask.append(nmask)
            ph_prov.append(np.zeros(M, dtype=np.int64))
            ph_bnd.append((boundary[b] - origin_j).astype(np.float32))
            ph_bmask.append(bmask[b].astype(np.float32))
            index.append((b, j, origin_j))

    n_pred = len(index)
    if n_pred == 0:
        return out, n_fallback, 0

    # one (chunked) forward over all pseudo-egos
    CH = 4096
    tops = np.zeros((n_pred, T, 2), dtype=np.float32)
    for s in range(0, n_pred, CH):
        e = min(s + CH, n_pred)
        h  = torch.from_numpy(np.stack(ph_obs[s:e])).to(device)
        nb = torch.from_numpy(np.stack(ph_nb[s:e])).to(device)
        mk = torch.from_numpy(np.stack(ph_mask[s:e])).to(device)
        pv = torch.from_numpy(np.stack(ph_prov[s:e])).to(device)
        bd = torch.from_numpy(np.stack(ph_bnd[s:e])).to(device)
        bm = torch.from_numpy(np.stack(ph_bmask[s:e])).to(device)
        with torch.no_grad():
            preds, logits = model(h, nb, mk.bool(), pv, bd, bm, None, apply_safety=False)
        preds = _np(preds); logits = _np(logits)
        top1 = np.argmax(logits, axis=1)               # (chunk,)
        tops[s:e] = preds[np.arange(e - s), top1]      # (chunk,T,2) in j-frame

    for idx, (b, j, origin_j) in enumerate(index):
        out[b, j] = (tops[idx] + origin_j).astype(np.float32)
    return out, n_fallback, n_pred


# ───────────────────────── pipeline (plan vs score split) ─────────────────────────
def run_pipeline(preds_KT2, logits_K, nbr_plan, nbr_score, mask_bool, projector,
                 point_radius, dt):
    """Select a mode by ranking against `nbr_plan`, then SCORE the chosen
    trajectory against `nbr_score`. Returns dict of per-sample outcomes.
    Oracle == call with nbr_plan==nbr_score==GT."""
    K, T, _ = preds_KT2.shape
    per = []
    for k in range(K):
        proj = projector.project(preds_KT2[k], nbr_plan, mask_bool)
        smooth = smooth_trajectory(proj, dt=dt)
        feas, *_ = check_feasibility(smooth, a_lon_lim=A_LON_LIMIT, a_lat_lim=A_LAT_LIMIT,
                                     yaw_lim=YAW_RATE_LIMIT, jerk_lim=JERK_LIMIT, dt=dt)
        pt = trajectory_has_point_collision(smooth, nbr_plan, mask_bool, radius=point_radius)
        ob = trajectory_has_obb_collision(smooth, nbr_plan, mask_bool)
        ms = min_separation_metres(smooth, nbr_plan, mask_bool)
        per.append({'traj': smooth, 'pt': bool(pt), 'ob': bool(ob), 'feas': bool(feas),
                    'ms': float(ms) if np.isfinite(ms) else float('inf'),
                    'logit': float(logits_K[k])})

    # planner ranks by what it BELIEVES (nbr_plan): safe-pt, safe-obb, feas, conf, sep
    def score(m): return (not m['pt'], not m['ob'], m['feas'], m['logit'], m['ms'])
    chosen = max(range(K), key=lambda i: score(per[i]))
    ct = per[chosen]['traj']

    # SCORE chosen trajectory against reality (nbr_score)
    pt_gt = bool(trajectory_has_point_collision(ct, nbr_score, mask_bool, radius=point_radius))
    ob_gt = bool(trajectory_has_obb_collision(ct, nbr_score, mask_bool))
    ms_gt = min_separation_metres(ct, nbr_score, mask_bool)
    # planner had at least one believed-safe+feasible candidate?
    has_safe_feas = any((not m['ob']) and m['feas'] for m in per)
    return {'traj': ct, 'pt_gt': pt_gt, 'ob_gt': ob_gt, 'feas': per[chosen]['feas'],
            'ms_gt': float(ms_gt) if np.isfinite(ms_gt) else float('inf'),
            'has_safe_feas_candidate': has_safe_feas}


def summarize(acc, n, label):
    n = max(n, 1)
    ms = [m for m in acc['ms'] if np.isfinite(m)]
    return {
        'label': label, 'n_samples': n,
        'ade_chosen_mean': float(np.mean(acc['ade'])),
        'fde_chosen_mean': float(np.mean(acc['fde'])),
        'ade_minK_mean': float(np.mean(acc['minade'])),
        'fde_minK_mean': float(np.mean(acc['minfde'])),
        f'mr_at_{MISS_THRESHOLD_M:g}m_pct': float(np.mean(acc['miss'])) * 100.0,
        'ade_top1_mean': float(np.mean(acc['top1'])),
        'chosen_point_col_pct': acc['pt'] / n * 100.0,
        'chosen_obb_col_pct':   acc['ob'] / n * 100.0,
        'chosen_feasible_pct':  acc['feas'] / n * 100.0,
        'chosen_min_sep_mean':  float(np.mean(ms)) if ms else 0.0,
        'chosen_min_sep_min':   float(np.min(ms)) if ms else 0.0,
        'no_safe_feasible_candidate_pct': acc['no_cand'] / n * 100.0,
    }


def evaluate_split(model, loader, projector, device, label, predictor,
                   point_radius, dt, M, num_modes, pred_len, max_samples, also_oracle):
    ts = {k: [] for k in ('ade', 'fde', 'minade', 'minfde', 'miss', 'top1', 'ms')}
    ts.update({'pt': 0, 'ob': 0, 'feas': 0, 'no_cand': 0})
    orc = {k: list() for k in ('ade', 'fde', 'minade', 'minfde', 'miss', 'top1', 'ms')}
    orc.update({'pt': 0, 'ob': 0, 'feas': 0, 'no_cand': 0})
    n_done = n_fb = n_pr = 0
    t0 = time.time()

    for batch in loader:
        obs, fut, nb_obs, nb_fut, mask, prov, boundary, bmask = batch
        obs_d = obs.to(device); nb_obs_d = nb_obs.to(device); mask_d = mask.to(device)
        prov_d = prov.to(device); bnd_d = boundary.to(device); bm_d = bmask.to(device)
        nbf_d = nb_fut.to(device)
        with torch.no_grad():
            preds, logits = model(obs_d, nb_obs_d, mask_d.bool(), prov_d, bnd_d, bm_d,
                                  nbf_d, apply_safety=False)
        preds = _np(preds); logits = _np(logits)
        obs_n = _np(obs); fut_n = _np(fut); nb_obs_n = _np(nb_obs)
        nb_fut_n = _np(nb_fut); mask_n = _np(mask)
        B = preds.shape[0]

        if predictor == 'cv':
            nbr_pred = np.stack([cv_predict(nb_obs_n[i], mask_n[i], pred_len) for i in range(B)])
        else:
            nbr_pred, fb, pr = learned_predict_batch(
                model, device, obs_n, nb_obs_n, mask_n, _np(boundary), _np(bmask),
                pred_len, M, num_modes)
            n_fb += fb; n_pr += pr

        for i in range(B):
            if max_samples and n_done >= max_samples:
                break
            mb = mask_n[i] > 0.5
            err = np.linalg.norm(preds[i] - fut_n[i:i+1], axis=-1)
            top1 = int(np.argmax(logits[i]))
            # two-stage: plan vs predicted neighbours, score vs GT
            r = run_pipeline(preds[i], logits[i], nbr_pred[i], nb_fut_n[i], mb,
                             projector, point_radius, dt)
            ec = np.linalg.norm(r['traj'] - fut_n[i], axis=-1)
            ts['ade'].append(float(ec.mean())); ts['fde'].append(float(ec[-1]))
            ts['minade'].append(min_ade(preds[i], fut_n[i])); ts['minfde'].append(min_fde(preds[i], fut_n[i]))
            ts['miss'].append(is_miss(preds[i], fut_n[i])); ts['top1'].append(float(err[top1].mean()))
            ts['ms'].append(r['ms_gt'])
            ts['pt'] += r['pt_gt']; ts['ob'] += r['ob_gt']; ts['feas'] += r['feas']
            ts['no_cand'] += (0 if r['has_safe_feas_candidate'] else 1)

            if also_oracle:
                ro = run_pipeline(preds[i], logits[i], nb_fut_n[i], nb_fut_n[i], mb,
                                  projector, point_radius, dt)
                eo = np.linalg.norm(ro['traj'] - fut_n[i], axis=-1)
                orc['ade'].append(float(eo.mean())); orc['fde'].append(float(eo[-1]))
                orc['minade'].append(min_ade(preds[i], fut_n[i])); orc['minfde'].append(min_fde(preds[i], fut_n[i]))
                orc['miss'].append(is_miss(preds[i], fut_n[i])); orc['top1'].append(float(err[top1].mean()))
                orc['ms'].append(ro['ms_gt'])
                orc['pt'] += ro['pt_gt']; orc['ob'] += ro['ob_gt']; orc['feas'] += ro['feas']
                orc['no_cand'] += (0 if ro['has_safe_feas_candidate'] else 1)
            n_done += 1
        if max_samples and n_done >= max_samples:
            break
        print(f"  [{label}] {n_done} done  ts_pt={ts['pt']/max(n_done,1)*100:.2f}%  "
              f"ts_obb={ts['ob']/max(n_done,1)*100:.2f}%  feas={ts['feas']/max(n_done,1)*100:.1f}%  "
              f"({n_done/max(time.time()-t0,1e-9):.1f}/s)", flush=True)

    res = {'two_stage': summarize(ts, n_done, label)}
    if also_oracle:
        res['oracle'] = summarize(orc, n_done, label)
    if predictor == 'learned':
        res['two_stage']['learned_fallback_fraction'] = n_fb / max(n_fb + n_pr, 1)
        res['two_stage']['learned_n_predicted'] = n_pr
        res['two_stage']['learned_n_fallback'] = n_fb
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--clean_cache', required=True)
    ap.add_argument('--adv_cache', required=True)
    ap.add_argument('--output_json', required=True)
    ap.add_argument('--predictor', choices=('cv', 'learned'), required=True)
    ap.add_argument('--route', default='NN')
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--safety_radius', type=float, default=4.0)
    ap.add_argument('--point_radius', type=float, default=2.5)
    ap.add_argument('--max_iters', type=int, default=24)
    ap.add_argument('--shift_step', type=float, default=0.25)
    ap.add_argument('--dt', type=float, default=0.5)
    ap.add_argument('--hidden_dim', type=int, default=128)
    ap.add_argument('--num_modes', type=int, default=6)
    ap.add_argument('--max_neighbors', type=int, default=6)
    ap.add_argument('--max_samples', type=int, default=0)
    ap.add_argument('--also_oracle', action='store_true')
    ap.add_argument('--device', default='auto', choices=('auto', 'cuda', 'cpu'))
    a = ap.parse_args()

    device = (torch.device('cuda' if torch.cuda.is_available() else 'cpu')
              if a.device == 'auto' else torch.device(a.device))
    print(f"Device: {device}  predictor: {a.predictor}  route: {a.route}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    ckpt = torch.load(a.checkpoint, map_location=device, weights_only=False)
    model = SafeDAGMM(hidden_dim=a.hidden_dim, num_modes=a.num_modes).to(device)
    state = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state, strict=False); model.eval()
    print(f"  params: {count_parameters(model):,}")

    projector = HardSafetyProjectionV2(safety_radius=a.safety_radius,
                                       max_iters=a.max_iters, shift_step=a.shift_step)
    with open(a.clean_cache, 'rb') as f: clean = pickle.load(f)
    with open(a.adv_cache, 'rb') as f: adv = pickle.load(f)
    print(f"  clean={len(clean)}  adv={len(adv)}")

    clean_ld = DataLoader(CleanDataset(clean, max_neighbors=a.max_neighbors),
                          batch_size=a.batch_size, shuffle=False, num_workers=0)
    adv_ld = DataLoader(AdvDataset(adv), batch_size=a.batch_size, shuffle=False, num_workers=0)

    out = {'config': vars(a), 'predictor': a.predictor, 'route': a.route, 'splits': {}}
    for name, ld in (('clean', clean_ld), ('adversarial', adv_ld)):
        print(f"\n=== {name} ===", flush=True)
        out['splits'][name] = evaluate_split(
            model, ld, projector, device, name, a.predictor,
            a.point_radius, a.dt, a.max_neighbors, a.num_modes,
            pred_len=clean[0][1].shape[0], max_samples=a.max_samples, also_oracle=a.also_oracle)

    os.makedirs(os.path.dirname(a.output_json), exist_ok=True)
    with open(a.output_json, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nWROTE {a.output_json}")

    # quick gate echo
    for name in out['splits']:
        ts = out['splits'][name]['two_stage']
        line = f"  {name}: two-stage pt={ts['chosen_point_col_pct']:.2f}% obb={ts['chosen_obb_col_pct']:.2f}% feas={ts['chosen_feasible_pct']:.2f}%"
        if 'oracle' in out['splits'][name]:
            orc = out['splits'][name]['oracle']
            gate = "PASS" if orc['chosen_point_col_pct'] <= ts['chosen_point_col_pct'] + 1e-9 else "FAIL"
            line += f" | oracle pt={orc['chosen_point_col_pct']:.2f}% obb={orc['chosen_obb_col_pct']:.2f}%  GATE[oracle<=ts]={gate}"
        print(line)


if __name__ == '__main__':
    main()
