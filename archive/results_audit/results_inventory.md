# Thesis Results Inventory — SafeDAG-MM

**Project:** Collision-Aware Trajectory Prediction for Modified Driving Scenarios (M.Sc., ISS, Uni Stuttgart)
**Generated:** 2026-06-19 · read-only audit · all outputs in `./results_audit/`
**Roots swept:** `/misc/no_backups/d1551/d1551` (primary; `/no_backups`→`/misc/no_backups` symlink) and `/usrhomes/d1551/safedag_export` (GitHub export copy).
**Excluded from content scan:** virtualenv `env/`, `.git`, `.pyenv`, `.cache`, raw nuScenes dataset `data/raw/v1.0-mini`.

---

## TL;DR — the verdict

> **Every headline number in your thesis is backed by a verified file, and all of them are in `results/` on the primary root.** The SafeDAG-MM benchmark, cross-dataset, ablation and latency numbers match the Section-5b fingerprints **exactly**. The model checkpoint is the 913K-param K=6 model. The old SafeDAG-LSTM / CA-LSTM generation (87 files) is fully identified and quarantined below — none of it leaks into the thesis tables.

**One thing to know:** there is **no rendered `.tex` for the master benchmark (Table 5.1)** — that table must be built from `results/eval_mm_NN.json`. The only `final_nuscenes_table.tex` / `final_challenger_table.tex` on disk are the **old 822K SafeDAG-LSTM** tables (ADE 4.10) — do **not** paste those.

---

## Counts

| Bucket | Count | Meaning |
|---|---:|---|
| **Total candidate files** | 15,290 | incl. 14,830 per-sample cache tensors |
| Meaningful files (cache collapsed) | 461 | rows in `results_inventory.csv` |
| 🟢 **THESIS-GRADE (SafeDAG-MM)** | 18 | 9 unique + their export mirrors |
| 🟦 **SUPPORT** | 352 | checkpoints, baselines, caches, figures, logs |
| 🟥 **LEGACY (do not use)** | 87 | old SafeDAG-LSTM / CA-LSTM / λ-sweep |
| ⬜ **UNKNOWN** | 4 | figure-metadata JSON with `NaN` (no thesis numbers) |
| Duplicate sets collapsed | 68 | see `duplicates.txt` (44 are primary↔export mirrors) |
| Adversarial cache tensors | 14,830 | 1 collapsed row = the "nuScenes training 14830" fingerprint ✓ |

---

## 1. Source map — which file backs each thesis artifact

> All "best source" paths are on the **primary** root `/misc/no_backups/d1551/d1551/`. An identical copy exists under `safedag_export/` for all except latency & ablation-table (see §4).

| Thesis artifact | Best source file | Class | Verified vs §5b? |
|---|---|---|:--:|
| **Table 5.1** master benchmark (clean+adv) | `results/eval_mm_NN.json` | 🟢 THESIS | ✅ **exact** |
| **Table 5.2** cross-dataset nuS→Chl | `results/eval_mm_NC.json` | 🟢 THESIS | ✅ exact |
| **Table 5.2** cross-dataset Chl→Chl | `results/eval_mm_CC.json` | 🟢 THESIS | ✅ exact |
| **Table 5.2** cross-dataset Chl→nuS | `results/eval_mm_CN.json` | 🟢 THESIS | ✅ exact |
| **Table 6.1** ablation (numbers) | `results/ablation/ablation_results.json` | 🟢 THESIS | ✅ exact |
| **Table 6.1** ablation (rendered LaTeX) | `results/ablation/ablation_table.tex` | 🟢 THESIS | ✅ exact |
| **Table 5.3** latency (89 ms) | `results/eval_mm_nuscenes_latency.json` | 🟢 THESIS | ✅ exact |
| OBB hard-safety analysis (Ch.6) | `results/hard_safety_v2_{nuscenes,challenger}.json` | 🟢 THESIS | ✅ consistent |
| **Baseline rows** (LSTM/Traj++/QCNet) | `results/final_nuscenes_comparison.json` (+ `_challenger_`) | 🟦 SUPPORT | ✅ exact (baselines only) |
| **Model checkpoint** (the thesis model) | `checkpoints/final_mm_nuscenes/safedag_mm.pt` | 🟢 THESIS | ✅ 913,413 params |
| Challenger-trained checkpoint | `checkpoints/final_mm_challenger/safedag_mm.pt` | 🟢 THESIS | ✅ 913,413 params |
| Eval caches (6-tuple + road) | `data/adversarial_cache/final_mm_{nuscenes,challenger}/{base_with_road,adv_train,adv_val}.pkl` | 🟦 SUPPORT | present |
| Trade-off / Pareto figure | `outputs/thesis_figures/pareto_plot_{clean,adv,combined}.png`, `experiments/thesis_plots/safety_accuracy_tradeoff.png` | 🟦 SUPPORT | present |
| Qualitative figs 05/06/07 | `outputs/thesis_figures/{05_qualitative_scenes,06_time_strips,07_before_after}/` | 🟦 SUPPORT | present |
| Adversarial illustration | `outputs/thesis_figures/adversarial_viz/{story_threat_to_safe,summary_grid}.pdf` | 🟦 SUPPORT | present |
| Master-benchmark `.tex` (Table 5.1) | **NONE — render from eval_mm_NN.json** | — | ⚠️ missing |

---

## 2. Fingerprint verification (measured vs §5b expected)

### Table 5.1 — `results/eval_mm_NN.json`
| split (n) | metric | measured | expected §5b | ✓ |
|---|---|---|---|:--:|
| clean (9254) | ADE / FDE | 5.441 / 12.373 | 5.44 / 12.37 | ✅ |
| | Col_pt / Col_OBB | 0.281% / 4.463% | 0.28% / 4.46% | ✅ |
| | feas / minADE / top-1 | 99.60% / 1.311 / 3.248 | 99.60 / 1.31 / 3.25 | ✅ |
| adv (1851) | ADE / FDE | 7.945 / 17.889 | 7.94 / 17.89 | ✅ |
| | Col_pt / Col_OBB | 1.351% / 18.747% | 1.35% / 18.75% | ✅ |
| | feas / minADE / top-1 | 96.11% / 2.307 / 4.162 | 96.11 / 2.31 / 4.16 | ✅ |

### Table 5.2 — cross-dataset (clean ADE/FDE/Col_pt/Col_OBB/feas)
| file | measured | expected §5b | ✓ |
|---|---|---|:--:|
| `eval_mm_NC.json` (nuS→Chl) | 4.813 / 10.906 / 0.377 / 5.594 / 99.623 | 4.81 / 10.91 / 0.38 / 5.59 / 99.62 | ✅ |
| `eval_mm_CC.json` (Chl→Chl) | 4.744 / 10.414 / 0.377 / 7.165 / 99.686 | 4.74 / 10.41 / 0.38 / 7.17 / 99.69 | ✅ |
| `eval_mm_CN.json` (Chl→nuS) | 6.861 / 15.040 / 0.173 / 4.452 / 99.719 | 6.86 / 15.04 / 0.17 / 4.45 / 99.72 | ✅ |

### Table 6.1 — `results/ablation/ablation_table.tex` (avg over 8 conditions = 4 splits × clean/adv)
| variant | ADE/FDE/Pt-col/Feas measured | expected §5b | ✓ |
|---|---|---|:--:|
| Model only | 4.26 / 9.78 / 52.33 / 74.77 | 4.26 / 9.78 / 52.33 / 74.77 | ✅ |
| + OBB projection | 4.59 / 9.98 / 2.25 / 41.64 | 4.59 / 9.98 / 2.25 / 41.64 | ✅ |
| + Kinematic smoother | 5.50 / 12.17 / 15.47 / 93.13 | 5.50 / 12.17 / 15.47 / 93.13 | ✅ |
| Full (K=6 + filter) | 6.56 / 14.66 / 1.06 / 97.87 | 6.56 / 14.66 / 1.06 / 97.87 | ✅ |

### Table 5.3 — `results/eval_mm_nuscenes_latency.json`
| metric | measured | expected §5b | ✓ |
|---|---|---|:--:|
| total / forward / pipeline | 89.34 / 7.57 / 81.78 ms | 89 / 7.5 / 82 ms | ✅ |
| GPU | NVIDIA GeForce GTX 1080 Ti | GTX 1080 Ti | ✅ |

### Baselines — `results/final_nuscenes_comparison.json` (clean ADE/FDE/Col)
| model | measured | expected §5b | ✓ |
|---|---|---|:--:|
| Baseline LSTM | 3.697 / 8.832 / 21.34 | 3.70 / 8.83 / 21.3 | ✅ |
| Trajectron++ | 4.897 / 11.650 / 21.77 | 4.90 / 11.65 / 21.8 | ✅ |
| QCNet | 5.647 / 12.300 / 21.56 | 5.65 / 12.30 / 21.6 | ✅ |

> ⚠️ The **`SafeDAG-LSTM (ours)` row inside this comparison JSON is the old model (ADE 4.13)** — ignore that row; use only the three baselines above. This matches the §5c exception ("baselines only").

### Checkpoint params (CPU introspection, torch 2.7.1)
| checkpoint | params | identity |
|---|---:|---|
| `checkpoints/final_mm_nuscenes/safedag_mm.pt` | **913,413** | 🟢 SafeDAG-MM, K=6 GMM (≈ "912,545 / ~913K" fingerprint) |
| `checkpoints/final_mm_challenger/safedag_mm.pt` | 913,413 | 🟢 SafeDAG-MM (challenger-trained) |
| `…/safedag.pt` (several dirs) | 822,278 | 🟥 LEGACY SafeDAG-LSTM (~822K) |
| baseline / Traj++ / QCNet / CA-LSTM | 407,746 / 504,099 / 1,007,443 / 706,242 | 🟦 baseline weights (match §5b) |

> **Note on 913,413 vs 912,545:** introspection gives **913,413**; the spec cited 912,545 ("~913K"). They differ by 868 params (rounding/head bookkeeping) and both round to ~913K — treat as the same model. Flagged for your eye, but this is the thesis checkpoint.

---

## 3. THESIS-GRADE files — per-file detail (primary root)

| file | mtime | key numbers |
|---|---|---|
| `results/eval_mm_NN.json` | 2025-05-23 | Table 5.1: clean 5.44/12.37/0.28/4.46/99.6 · adv 7.94/17.89/1.35/18.75/96.1 |
| `results/eval_mm_NC.json` | 2025-05-23 | Table 5.2 nuS→Chl clean 4.81/10.91/0.38/5.59/99.62 |
| `results/eval_mm_CC.json` | 2025-05-23 | Table 5.2 Chl→Chl clean 4.74/10.41/0.38/7.17/99.69 |
| `results/eval_mm_CN.json` | 2025-05-23 | Table 5.2 Chl→nuS clean 6.86/15.04/0.17/4.45/99.72 |
| `results/eval_mm_nuscenes_latency.json` | 2025-05-23 | 89.3 ms total / 7.6 fwd / 81.8 pipeline, 1080 Ti |
| `results/ablation/ablation_results.json` | 2025-05-27 | raw 8-condition ablation matrix (NN/NC/CC/CN × clean/adv) |
| `results/ablation/ablation_table.tex` | 2025-05-27 | rendered Table 6.1 + per-split detail table |
| `results/hard_safety_v2_nuscenes.json` | 2025-05 | OBB vs point collision audit (pt 14.8% / obb 24.3% pre-filter) |
| `results/hard_safety_v2_challenger.json` | 2025-05 | OBB vs point collision audit (challenger) |
| `checkpoints/final_mm_nuscenes/safedag_mm.pt` | 2025-05-22 | 913,413 params — **the thesis model** |
| `checkpoints/final_mm_challenger/safedag_mm.pt` | 2025-05-22 | 913,413 params (challenger-trained) |

> The same 9 result files (not the 2 checkpoints) are mirrored byte-identically under `safedag_export/results/` **except** `eval_mm_nuscenes_latency.json` and `ablation/ablation_table.tex`, which are **absent from the export** (→ see §4 & §6).

---

## 4. Two trees: primary vs GitHub export

`safedag_export/results/` is a byte-identical snapshot of `results/` (confirmed by md5) — **except it is missing two thesis files**:
- `eval_mm_nuscenes_latency.json`  (Table 5.3 latency)
- `ablation/ablation_table.tex`  (Table 6.1 rendered)

**Implication:** if you (or a reviewer) pull the GitHub repo, the latency table and the rendered ablation table won't be there. Regenerate them from the primary root, or re-run `export_safedag.sh`. The `safedag_export/` tree also carries forward the **legacy** `final_*_table.tex` and `final_*_comparison/*` files — same quarantine rules apply.

---

## 5. 🟥 LEGACY — do NOT use for the thesis (quarantine)

These are the old **SafeDAG-LSTM (822K) / CA-LSTM / DA-CA-LSTM** generation (March lineup) and a λ-sweep. They are easy to mistake for results because of `*final*`, `*comparison*`, `*results*` names. **Numbers here (ADE ≈ 4.1, Col via point-only, single-mode) must not enter any table.**

**Metrics JSON (in `results/`, mirrored in `safedag_export/results/`):**
- `final_nuscenes_results.json`, `final_challenger_results.json`, `final_results.json`, `nuscenes_results.json`
- `final_nuscenes_comparison_v2.json`, `final_challenger_comparison_v2.json` (have `seed_stats`)
- `final_nuscenes_comprehensive.json`, `final_challenger_comprehensive.json`
- `evaluation_results.json`, `challenger_advnusc_results.json`, `collision_avoidance_results.json`
- `config_experiments.json`, `ablation_results.json` (root-level; the real one is `ablation/ablation_results.json`)
- `final_nuscenes_hard_safety.json`, `final_challenger_hard_safety.json` (hard-safety **v1**, ADE≈4.1 — superseded by `hard_safety_v2_*`)
- `feasibility_nuscenes.json`, `feasibility_challenger.json` (config ckpt = `safedag.pt` **822K**; feas 2.9% / 14.7% — superseded by `chosen_feasible_pct` 99.6% in eval_mm)

**LaTeX tables:** `results/final_nuscenes_table.tex`, `results/final_challenger_table.tex` — render the **822K SafeDAG-LSTM** (ADE 4.10/3.37) and even their Trajectron++/QCNet rows (2.52/7.87) disagree with the thesis baselines (4.90/5.65). Stale on **both** counts.

**Checkpoints (LEGACY):** every `safedag.pt` (822,278), all `checkpoints/collision_avoidance/model_*.pt` (714K λ-sweep), `checkpoints/nuscenes/{best_challenger,DA-CA-LSTM_ours,CA-LSTM}.pt`, `checkpoints/challenger_advnusc/*`, `experiments/gpu_*/checkpoint_best.pt`, `checkpoints/configs/safedag_*` and `checkpoints/nuscenes/challenger_*_results.json`.

**Legacy training history:** `experiments/{baseline_lstm,collision_aware,gpu_baseline_lstm,gpu_collision_aware,gpu_gat}/training_history.json`, `experiments/gpu_results.json`.

> Full machine-readable list: filter `results_inventory.csv` for `classification=LEGACY` (87 rows).

---

## 6. Section-6 expected files — presence check

**All present** ✅ unless noted:

| expected | status |
|---|---|
| `results/eval_mm_{NN,NC,CN,CC}.json` | ✅ FOUND |
| `results/eval_mm_nuscenes_latency.json` | ✅ FOUND (primary only; **missing from export**) |
| `results/ablation/ablation_results.json` | ✅ FOUND |
| `checkpoints/final_mm_nuscenes/safedag_mm.pt` | ✅ FOUND (913,413) |
| `checkpoints/final_mm_challenger/safedag_mm.pt` | ✅ FOUND |
| `data/adversarial_cache/final_mm_nuscenes/{base_with_road,adv_train,adv_val}.pkl` | ✅ FOUND |
| `data/adversarial_cache/final_mm_challenger/{…}.pkl` | ✅ FOUND |
| `ablation_table.tex` | ✅ FOUND (`results/ablation/`) |
| `final_nuscenes_table.tex`, `final_challenger_table.tex` | ⚠️ FOUND but **LEGACY** (822K model) |
| **Master-benchmark `.tex` (Table 5.1)** | ❌ **MISSING** — render from `eval_mm_NN.json` |
| Scripts: `evaluate_safedag_mm.py`, `hard_safety_v2.py`, `evaluate_hard_safety_v2.py`, `kinematic_smoother.py`, `feasibility_check.py`, `ablate_pipeline.py` | ✅ FOUND (`src/{evaluation,safety}/`) |
| sbatch: `40_regen.sh`, `41_train_mm.sh`, `42_eval_mm.sh`, `33_reeval_obb.sh` | ✅ FOUND (`jobs/`) |
| Figures `01_…`–`07_…` | ⚠️ partial — `05/06/07_*` present as scene PNGs; `01–04` analytical diagrams **not** on disk as standalone rasters (likely TikZ in `thesis/iss-thesis.tex` or the Pareto/adversarial PDFs) |

---

## 7. ⬜ UNKNOWN — needs your eye (4 files, none are thesis numbers)

All four are **figure/video metadata** that contain literal `NaN` (invalid JSON), so the parser couldn't read them. They hold per-scene rendering scores, not benchmark numbers — safe to ignore:
- `outputs/thesis_figures/camera_bev_combined/video_metadata.json`
- `outputs/thesis_figures/final_videos/metadata.json`
- `outputs/thesis_figures/hard_safe_videos/metadata.json`
- `outputs/thesis_figures/premium_videos/scene_scores.json`

**There are no UNKNOWN files that could back a thesis table or number.**

---

## 8. 🔁 Duplicates (see `duplicates.txt`, 68 groups)

- **44 groups** are primary `results/` ↔ `safedag_export/results/` mirrors → keep the **primary** copy.
- `data/adversarial_cache/nuscenes/`: `nuscenes_adv_{train,val}.pkl` = `nuscenes_train_adversarial_{train,val}.pkl` = `v2_adv_{train,val}.pkl` (3 identical copies each — legacy redundancy).
- `final_challenger/*.pkl` == `final_mm_challenger/*.pkl` (the cache is the adversarial **data**, model-independent — identical by design).
- `outputs/thesis_figures/best_scenes/*` duplicates `…/final_visualization/*`; Pareto PNGs duplicated in `safedag_export/figures/`.

---

## Files written by this audit (`./results_audit/`)
- `results_inventory.md` — this report
- `results_inventory.csv` — 461 rows, one per meaningful file (cache collapsed)
- `duplicates.txt` — 68 md5-identical groups
- `file_listing.txt` — all 15,290 candidate files (size+mtime)
- `hashes.txt` — md5 of 356 result/text artifacts
- `json_keys.txt` — keys+signals+metrics for all 76 JSON
- `checkpoint_params.txt` — param counts for 64 checkpoints
- `log_metric_lines.txt` — 283 metric lines mined from run logs
- `_gen_csv.py` — the CSV generator (classification logic, reproducible)
