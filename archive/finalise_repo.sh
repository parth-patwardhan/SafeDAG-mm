#!/bin/bash
# finalise_repo.sh
# ────────────────────────────────────────────────────────────────────
# Three-phase repo finalisation. Run from /no_backups/d1551/d1551.
#
#   ./finalise_repo.sh preview   # show plan, touch nothing
#   ./finalise_repo.sh commit    # archive legacy, write README, commit
#   ./finalise_repo.sh push      # push to origin + tags
#
# Author: Parth Patwardhan (st188889), University of Stuttgart
# ────────────────────────────────────────────────────────────────────

set -euo pipefail
P=/no_backups/d1551/d1551
cd "$P"

# Files that DEFINE the final SafeDAG-MM pipeline (must stay in src/)
KEEP_MODELS=(
    "src/models/safe_dag_mm.py"
    "src/models/safe_dag_lstm.py"      # v1, referenced by docs
    "src/models/lstm_predictor.py"     # baseline
    "src/models/dynamic_aware_calstm.py" # CA-LSTM baseline
    "src/models/trajectronpp.py"       # Trajectron++ baseline
    "src/models/qcnet.py"              # QCNet baseline
    "src/models/collision_aware_predictor.py"
    "src/models/gat_predictor.py"
    "src/models/__init__.py"
)
KEEP_SAFETY=(
    "src/safety/hard_safety_v2.py"
    "src/safety/hard_safety.py"        # v1, kept for narrative
    "src/safety/kinematic_smoother.py"
    "src/safety/__init__.py"
)
KEEP_TRAINING=(
    "src/training/train_final.py"
    "src/training/train_safedag_mm.py"
    "src/training/__init__.py"
)
KEEP_EVAL=(
    "src/evaluation/evaluate_safedag_mm.py"
    "src/evaluation/evaluate_hard_safety_v2.py"
    "src/evaluation/eval_hard_safety.py"
    "src/evaluation/feasibility_check.py"
    "src/evaluation/metrics.py"
    "src/evaluation/comprehensive_eval.py"
    "src/evaluation/evaluate_all_models.py"
    "src/evaluation/evaluate_extended_metrics.py"
    "src/evaluation/__init__.py"
)
KEEP_VIZ=(
    "src/visualization/videos_final_mm.py"
    "src/visualization/videos_final_v2.py"
    "src/visualization/render_scene_figures.py"
    "src/visualization/__init__.py"
)
KEEP_JOBS_GLOB="jobs/3[0-9]_*.sh jobs/4[0-9]_*.sh jobs/5[0-9]_*.sh"

# Files to archive (legacy phases)
ARCHIVE_VIZ=(
    "src/visualization/videos_final.py"
    "src/visualization/visualize_final.py"
    "src/visualization/visualize_final copy.py"
    "src/visualization/visualize_bev_maps.py"
    "src/visualization/bev_closed_loop_demo.py"
    "src/visualization/generate_collision_video.py"
    "src/visualization/camera_bev_combined.py"
    "src/visualization/camera_bev_v2.py"
    "src/visualization/comparison_videos.py"
    "src/visualization/original_vs_adversarial.py"
    "src/visualization/premium_videos.py"
    "src/visualization/videos_hard_safe.py"
    "src/visualization/generate_adversarial_figures.py"
    "src/visualization/generate_story_figure.py"
    "src/visualization/pareto_plot.py"
    "src/visualization/plot_results.py"
    "src/visualization/select_best_scenes.py"
)
ARCHIVE_TRAINING=(
    "src/training/train_challenger.py"
    "src/training/train_challenger_v2.py"
    "src/training/train_collision_avoidance.py"
    "src/training/train_comparison.py"
    "src/training/train_comparison_v2.py"
    "src/training/train_configs.py"
    "src/training/train_dynamic_aware_model.py"
    "src/training/train_phase4_gpu.py"
    "src/training/trainer.py"
    "src/training/cross_dataset_pipeline.py"
    "src/training/run_ablation_study.py"
    "src/training/collision_loss.py"
)
ARCHIVE_EVAL=(
    "src/evaluation/dynamic_insertion_demo.py"
)
ARCHIVE_JOBS_GLOB="jobs/[0-2][0-9]_*.sh"

# ── Helpers ─────────────────────────────────────────────────────────
sep() { echo ""; echo "── $* ────────────────────────────────────"; }
cnt_exists() {
    local n=0
    for f in "$@"; do
        if [ -e "$f" ]; then n=$((n + 1)); fi
    done
    echo "$n"
}

# ── PHASE A: PREVIEW ────────────────────────────────────────────────
phase_preview() {
    echo "════════════════════════════════════════════════════════════"
    echo "  finalise_repo.sh — PREVIEW (no changes will be made)"
    echo "════════════════════════════════════════════════════════════"
    echo ""
    echo "Working directory: $(pwd)"
    echo "Branch:            $(git rev-parse --abbrev-ref HEAD)"
    echo "Remote:            $(git remote get-url origin 2>/dev/null || echo '(none)')"
    echo ""

    sep "Repo size on disk"
    du -sh .
    echo ""
    du -sh data checkpoints outputs logs env 2>/dev/null || true

    sep "Files currently tracked by git"
    echo "  $(git ls-files | wc -l) tracked files"

    sep "Uncommitted changes (git status)"
    git status --short | head -50
    echo "  ($(git status --short | wc -l) total)"

    sep "Final-phase files to KEEP under src/"
    echo "models:    $(cnt_exists "${KEEP_MODELS[@]}") / ${#KEEP_MODELS[@]} present"
    echo "safety:    $(cnt_exists "${KEEP_SAFETY[@]}") / ${#KEEP_SAFETY[@]} present"
    echo "training:  $(cnt_exists "${KEEP_TRAINING[@]}") / ${#KEEP_TRAINING[@]} present"
    echo "eval:      $(cnt_exists "${KEEP_EVAL[@]}") / ${#KEEP_EVAL[@]} present"
    echo "viz:       $(cnt_exists "${KEEP_VIZ[@]}") / ${#KEEP_VIZ[@]} present"
    echo ""
    echo "active sbatch (KEEP_JOBS_GLOB):"
    ls $KEEP_JOBS_GLOB 2>/dev/null | sed 's/^/    /' || echo "    (none found)"

    sep "Files to ARCHIVE under archive/legacy_phases/"
    echo "viz legacy:      $(cnt_exists "${ARCHIVE_VIZ[@]}") / ${#ARCHIVE_VIZ[@]} present"
    echo "training legacy: $(cnt_exists "${ARCHIVE_TRAINING[@]}") / ${#ARCHIVE_TRAINING[@]} present"
    echo "eval legacy:     $(cnt_exists "${ARCHIVE_EVAL[@]}") / ${#ARCHIVE_EVAL[@]} present"
    echo ""
    echo "legacy sbatch (ARCHIVE_JOBS_GLOB):"
    ls $ARCHIVE_JOBS_GLOB 2>/dev/null | sed 's/^/    /' || echo "    (none found)"

    sep "Will be COMMITTED"
    cat <<EOF
  - All final-phase src/, jobs/, and results/ JSONs (eval_mm_*.json, feasibility_*.json)
  - New README.md (model card, results table, reproduction steps)
  - New CHANGELOG.md (Phase 10 → Phase 12 summary)
  - Updated .gitignore (slightly extended)
  - Legacy files moved into archive/legacy_phases/
EOF

    sep "Will be EXCLUDED via .gitignore (already are)"
    cat <<EOF
  data/                   4.7 GB  (raw + cached pickles)
  checkpoints/            198 MB  (.pt weights)
  outputs/                758 MB  (videos, large figures)
  logs/                   85 KB   (cluster .out files)
  env/                    virtualenv
EOF

    sep "Result JSONs that WILL be committed (small, important)"
    if [ -d results ]; then
        find results -maxdepth 2 -name "*.json" -printf "    %p  %s bytes\n" 2>/dev/null | head -20
    else
        echo "    (no results/ directory yet)"
    fi
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  Preview complete. Nothing was modified."
    echo "  Next: ./finalise_repo.sh commit"
    echo "════════════════════════════════════════════════════════════"
}

# ── PHASE B: COMMIT ─────────────────────────────────────────────────
phase_commit() {
    echo "════════════════════════════════════════════════════════════"
    echo "  finalise_repo.sh — COMMIT"
    echo "════════════════════════════════════════════════════════════"

    # Confirm
    read -p "This will move legacy files and create a commit. Continue? [y/N] " ans
    if [ "$ans" != "y" ] && [ "$ans" != "Y" ]; then
        echo "Aborted."; exit 0
    fi

    # 1. Archive legacy
    sep "Moving legacy files to archive/legacy_phases/"
    mkdir -p archive/legacy_phases/{visualization,training,evaluation,jobs}
    for f in "${ARCHIVE_VIZ[@]}";      do [ -e "$f" ] && git mv -f "$f" archive/legacy_phases/visualization/ 2>/dev/null || mv -f "$f" archive/legacy_phases/visualization/ 2>/dev/null || true; done
    for f in "${ARCHIVE_TRAINING[@]}"; do [ -e "$f" ] && git mv -f "$f" archive/legacy_phases/training/      2>/dev/null || mv -f "$f" archive/legacy_phases/training/ 2>/dev/null || true; done
    for f in "${ARCHIVE_EVAL[@]}";     do [ -e "$f" ] && git mv -f "$f" archive/legacy_phases/evaluation/    2>/dev/null || mv -f "$f" archive/legacy_phases/evaluation/ 2>/dev/null || true; done
    for f in $ARCHIVE_JOBS_GLOB; do [ -e "$f" ] && git mv -f "$f" archive/legacy_phases/jobs/ 2>/dev/null || mv -f "$f" archive/legacy_phases/jobs/ 2>/dev/null || true; done
    echo "  done."

    # 2. .gitignore additions
    sep "Updating .gitignore"
    if ! grep -q "outputs/thesis_figures/final_safedag_mm_videos" .gitignore; then
        cat >> .gitignore <<'EOF'

# ─── Phase 12: SafeDAG-MM artifacts ──────────────────────────────
outputs/thesis_figures/final_safedag_mm_videos/
outputs/thesis_figures/final_safe_videos_v2/
outputs/thesis_figures/05_qualitative_scenes/
outputs/thesis_figures/adversarial_viz/
outputs/thesis_figures/camera_bev_combined/
outputs/thesis_figures/final_videos/
outputs/thesis_figures/hard_safe_videos/
outputs/thesis_figures/original_vs_adv/
outputs/thesis_figures/premium_videos/
outputs/thesis_figures/safedag_knockout/
# but keep the small selected thesis PNGs (under outputs/thesis_figures/*.png)
!outputs/thesis_figures/*.png
EOF
        echo "  added Phase-12 exclusions."
    else
        echo "  already up to date."
    fi

    # 3. Write README
    sep "Writing README.md"
    cat > README.md <<'EOF'
# SafeDAG-MM: Collision-Aware Trajectory Prediction for Modified Driving Scenarios

Master's thesis, University of Stuttgart, IPVS / ISS.
Author: **Parth Patwardhan** (st188889) — Supervisor: Prof. Dr.-Ing. B. Yang — Advisor: Khaled Sayem.

---

## Overview

This repository contains the full SafeDAG-MM pipeline: a multi-modal trajectory
prediction model with an inference-time safety pipeline (OBB hard projection +
kinematic smoother + feasibility filter) for the autonomous-driving setting,
evaluated on nuScenes and Challenger under both clean and adversarial conditions.

**Core contributions**

1. A map-aware adversarial scenario generator (lane-follow, lane-change,
   template-perturbation).
2. **SafeDAG-MM** — Safety-Aware Dynamic Agent Graph LSTM, multi-modal (K=6),
   trained with GMM-NLL + winner-takes-all + diversity losses.
3. A four-stage inference pipeline that selects the safest *and* kinematically
   feasible mode from the K candidates.

## Final results (SafeDAG-MM, full pipeline)

| Train → Test                  | Split | ADE (m) | FDE (m) | Point-col % | OBB-col % | Feasibility % | Min sep (m) |
|-------------------------------|:-----:|--------:|--------:|------------:|----------:|--------------:|------------:|
| nuScenes → nuScenes           | clean | 5.44    | 12.37   | **0.28**    | 4.46      | **99.60**     | 1.57        |
| nuScenes → nuScenes           | adv   | 7.94    | 17.89   | **1.35**    | 18.75     | **96.11**     | 0.90        |
| nuScenes → Challenger         | clean | 4.81    | 10.91   | **0.38**    | 5.59      | **99.62**     | 2.02        |
| nuScenes → Challenger         | adv   | 7.17    | 16.43   | 3.13        | 23.51     | **95.92**     | 1.62        |
| Challenger → Challenger       | clean | 4.74    | 10.41   | **0.38**    | 7.17      | **99.69**     | 1.99        |
| Challenger → Challenger       | adv   | 7.07    | 15.86   | **0.94**    | 22.57     | **97.18**     | 1.89        |
| Challenger → nuScenes         | clean | 6.86    | 15.04   | **0.17**    | 4.45      | **99.72**     | 1.54        |
| Challenger → nuScenes         | adv   | 8.42    | 18.37   | 1.84        | 15.67     | **95.14**     | 0.61        |

Headline: collision rate ≤ 3.13 % and feasibility ≥ 95.14 % across every
condition.

## Repository layout

```
src/
  models/
    safe_dag_mm.py         multi-modal K=6 (final model)
    safe_dag_lstm.py       v1 single-modal (reference)
    lstm_predictor.py      baseline LSTM
    dynamic_aware_calstm.py CA-LSTM baseline
    trajectronpp.py        Trajectron++ baseline (from scratch)
    qcnet.py               QCNet baseline (from scratch)
  safety/
    hard_safety_v2.py      OBB-aware projection (radius 4.0 m)
    kinematic_smoother.py  control-clipping post-processor
  training/
    train_final.py         single-modal full pipeline
    train_safedag_mm.py    multi-modal (K=6) training
  evaluation/
    evaluate_safedag_mm.py final eval with feasibility filter
    feasibility_check.py   speed-gated kinematic checker
  visualization/
    videos_final_mm.py     SafeDAG-MM video pipeline
    render_scene_figures.py 600-DPI single-frame figures
jobs/
  3[0-9]_*.sh, 4[0-9]_*.sh, 5[0-9]_*.sh   active sbatch scripts
results/
  eval_mm_{NN,NC,CC,CN}.json   final 4-way matrix
  feasibility_*.json           pipeline-stage feasibility
archive/legacy_phases/         Phase 6–11 superseded files
```

## Reproduction

Tested on University of Stuttgart GPU cluster (GTX 1080 Ti, Slurm, Python 3.12).

```bash
# 0. Environment
source env/bin/activate

# 1. Generate adversarial caches from scratch (~4–6 h)
sbatch jobs/40_regen.sh

# 2. Train SafeDAG-MM on both datasets (~30 min total with early stopping)
sbatch jobs/41_train_mm.sh

# 3. Run the full 4-way evaluation matrix (~2 h)
sbatch jobs/42_eval_mm.sh

# 4. Optional: generate videos and high-DPI scene figures
sbatch jobs/45_mm_videos.sh
sbatch jobs/50_render_scene_figs.sh
```

Pipelines and code paths assume the working tree `/no_backups/d1551/d1551/`.
Data roots: `/data/public/Nuscenes/v1.0-trainval` and
`/data/public/Challenger/data/advnusc`.

## Hard rules (do not change)

- `apply_safety=False` during training, `True` only at inference.
- Loss weights: λ_col=0.15, λ_road=0.05, λ_smooth=0.05.
- OBB safety radius = 4.0 m.
- Kinematic checker is speed-gated (skip yaw/a_lat when speed < 0.5 m/s).
- DataLoader `num_workers=0` on this cluster (CUDA fork issue).
- nuScenes dataroot must point to `v1.0-trainval/` directly, not its parent.

## License & academic note

This is a thesis repository. Data is not redistributed (nuScenes and Challenger
are licensed separately). Cite the thesis when using SafeDAG-MM.

EOF
    echo "  README.md written."

    # 4. CHANGELOG
    sep "Writing CHANGELOG.md"
    cat > CHANGELOG.md <<'EOF'
# Changelog

## v1.0-thesis-final (Phase 12 — final submission)

- New: SafeDAG-MM (multi-modal, K=6) with GMM-NLL + WTA + diversity losses.
- New: OBB hard safety projection (radius 4.0 m, Shapely + SAT fallback).
- New: Kinematic smoother (yaw / a_lon / a_lat / jerk clipping + re-integration).
- New: Feasibility filter — selects safest and feasible mode at inference.
- New: 4-way evaluation matrix (train × test cross-dataset).
- New: 600-DPI real-scene figure renderer.
- Result: collision ≤ 3.13 %, feasibility ≥ 95.14 % across all conditions.

## v0.9 (Phase 10 — single-modal SafeDAG-LSTM, baseline benchmark)

- 5-model benchmark on nuScenes + Challenger.
- v1 hard safety projection (point-distance, 2.5 m).
- Multi-seed ablation and Pareto analysis.

## Earlier phases

See archive/legacy_phases/ for Phase 6–9 code and `git log --all` for full
history.
EOF
    echo "  CHANGELOG.md written."

    # 5. Stage and commit
    sep "Staging files for commit"
    git add .gitignore README.md CHANGELOG.md
    git add -u                            # picks up the deletions + moves
    git add src/ jobs/ archive/ 2>/dev/null || true
    if [ -d results ]; then
        git add results/*.json 2>/dev/null || true
    fi
    echo ""
    echo "Staged changes:"
    git status --short | head -50

    echo ""
    read -p "Create the commit? [y/N] " ans2
    if [ "$ans2" != "y" ] && [ "$ans2" != "Y" ]; then
        echo "Skipped commit. Re-run when ready."; exit 0
    fi

    git commit -m "Phase 12: SafeDAG-MM final pipeline + thesis-grade results

- SafeDAG-MM (multi-modal, K=6) with GMM-NLL + WTA + diversity loss
- OBB hard safety projection (radius 4.0 m)
- Kinematic smoother (yaw/accel/jerk clipping + re-integration)
- Feasibility filter selects best mode at inference
- 4-way cross-dataset evaluation matrix
- 600-DPI scene-figure renderer + video pipeline
- Result: collision <= 3.13%, feasibility >= 95.14% across all conditions
- Archived legacy Phase 6-9 files under archive/legacy_phases/
- Rewrote README.md and added CHANGELOG.md"

    git tag -a v1.0-thesis-final -m "Final thesis-submission state, $(date +%Y-%m-%d)"

    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  Commit + tag created locally."
    echo "  Next: ./finalise_repo.sh push"
    echo "════════════════════════════════════════════════════════════"
}

# ── PHASE C: PUSH ───────────────────────────────────────────────────
phase_push() {
    echo "════════════════════════════════════════════════════════════"
    echo "  finalise_repo.sh — PUSH"
    echo "════════════════════════════════════════════════════════════"
    echo ""
    echo "Will push:"
    echo "  - branch: $(git rev-parse --abbrev-ref HEAD)"
    echo "  - to:     $(git remote get-url origin)"
    echo "  - tag:    v1.0-thesis-final"
    echo ""
    read -p "Push now? [y/N] " ans
    if [ "$ans" != "y" ] && [ "$ans" != "Y" ]; then
        echo "Aborted."; exit 0
    fi
    git push origin master
    git push origin v1.0-thesis-final
    echo ""
    echo "Done."
}

# ── Entry ───────────────────────────────────────────────────────────
case "${1:-preview}" in
    preview) phase_preview ;;
    commit)  phase_commit ;;
    push)    phase_push ;;
    *)
        echo "usage: $0 {preview|commit|push}"; exit 1 ;;
esac
