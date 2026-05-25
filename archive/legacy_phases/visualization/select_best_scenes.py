"""
select_best_scenes.py
======================
Select the 6 most visually compelling thesis scenes from the pre-generated
final_visualization directory and compose a publication-quality summary grid.

Scoring criteria (higher = better scene):
  1. Both crash.png and safe.png exist                    (prerequisite)
  2. File-size ratio crash/safe  > 1 suggests crash panel has more content
  3. Absolute file-size of safe.png (bigger = more complex safe trajectory)
  4. File-size delta |crash - safe| (large delta = visually distinct panels)
  5. Bonus: safe.png AND crash.png are both above a minimum size (no blank)

Selected scenes are:
  • Copied (symlinked) to  outputs/thesis_figures/best_scenes/
  • Assembled into a 6-row × 3-col grid:
        col 0 = original trajectory
        col 1 = crash trajectory (baseline without safety)
        col 2 = safe trajectory  (SafeDAG-LSTM prediction)

Usage:
    python src/visualization/select_best_scenes.py [--n_scenes 6] [--dpi 200]

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os
import sys
import shutil
import argparse
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

VIZ_DIR   = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures', 'final_visualization')
OUT_DIR   = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures', 'best_scenes')
GRID_PATH = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures', 'best_scenes_grid.png')

# Minimum file size (bytes) to consider a PNG non-blank
MIN_SIZE = 10_000


# ─────────────────────────────────────────────────────────────────────────────

def _fsize(path: str) -> int:
    """Return file size in bytes, or 0 if missing."""
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def score_scene(scene_id: int) -> float:
    """
    Compute a quality score for a scene.  Returns -inf if the scene is
    disqualified (missing files or blank panels).
    """
    base = os.path.join(VIZ_DIR, f'scene_{scene_id}')
    crash_path  = base + '_crash.png'
    safe_path   = base + '_safe.png'
    orig_path   = base + '_original.png'

    sc = _fsize(crash_path)
    ss = _fsize(safe_path)
    so = _fsize(orig_path)

    # Disqualify if any panel is missing or looks blank
    if sc < MIN_SIZE or ss < MIN_SIZE or so < MIN_SIZE:
        return float('-inf')

    # Score components
    size_delta   = abs(sc - ss)          # large delta → visually distinct
    safe_richness = ss                   # bigger safe panel = more detail
    crash_ratio  = sc / max(ss, 1)       # crash richer than safe is interesting

    # Normalise and combine (all positive weights)
    score = (
        size_delta * 1.0 +
        safe_richness * 0.5 +
        crash_ratio * 5_000  # scale up small ratio differences
    )
    return score


def select_best(n: int = 6) -> list:
    """Return sorted list of (scene_id, score) for top-n scenes."""
    scored = []
    for sid in range(1, 31):
        orig_path = os.path.join(VIZ_DIR, f'scene_{sid}_original.png')
        if not os.path.exists(orig_path):
            continue
        s = score_scene(sid)
        if s > float('-inf'):
            scored.append((sid, s))

    scored.sort(key=lambda x: x[1], reverse=True)
    best = scored[:n]
    best.sort(key=lambda x: x[0])  # re-sort by scene ID for display order
    return best


def copy_best_scenes(best: list) -> None:
    """Copy the 3 panels for each selected scene into OUT_DIR."""
    os.makedirs(OUT_DIR, exist_ok=True)
    for sid, score in best:
        base = os.path.join(VIZ_DIR, f'scene_{sid}')
        for suffix in ('_original.png', '_crash.png', '_safe.png'):
            src = base + suffix
            dst = os.path.join(OUT_DIR, f'scene_{sid}{suffix}')
            if os.path.exists(src):
                shutil.copy2(src, dst)
        print(f"  scene {sid:2d}  score={score:,.0f}")


def build_grid(best: list, dpi: int = 200) -> None:
    """
    Compose a  n_scenes × 3  figure and save as GRID_PATH.

    Columns:  Original | Crash (no safety) | Safe (SafeDAG-LSTM)
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    n = len(best)
    col_labels = ['Original trajectory', 'Crash trajectory\n(no safety)', 'SafeDAG-LSTM\n(safe prediction)']
    col_colors = ['#4fc3f7', '#ef9a9a', '#a5d6a7']

    fig, axes = plt.subplots(
        n, 3,
        figsize=(14, n * 3.6),
        facecolor='#1a1a2e',
        gridspec_kw=dict(hspace=0.05, wspace=0.04)
    )

    # If only one scene, wrap in list for uniform indexing
    if n == 1:
        axes = [axes]

    for row, (sid, _) in enumerate(best):
        base = os.path.join(OUT_DIR, f'scene_{sid}')
        panels = [
            base + '_original.png',
            base + '_crash.png',
            base + '_safe.png',
        ]
        for col, (path, lc) in enumerate(zip(panels, col_colors)):
            ax = axes[row][col]
            ax.set_facecolor('#0d0d1a')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(lc)
                spine.set_linewidth(2.0)

            if os.path.exists(path):
                img = mpimg.imread(path)
                ax.imshow(img, aspect='auto')
            else:
                ax.text(0.5, 0.5, 'N/A', color='#666', ha='center', va='center',
                        transform=ax.transAxes, fontsize=12)

            # Row label (scene ID) on left edge of first column
            if col == 0:
                ax.set_ylabel(f'Scene {sid}', color='#e0e0e0', fontsize=10,
                              labelpad=6, rotation=0, ha='right', va='center')

    # Column headers
    for col, (label, lc) in enumerate(zip(col_labels, col_colors)):
        axes[0][col].set_title(label, color=lc, fontsize=11, pad=8, fontweight='bold')

    fig.suptitle(
        'Selected Qualitative Scenes — SafeDAG-LSTM Safety Correction',
        color='white', fontsize=13, y=1.01, fontweight='bold'
    )

    plt.savefig(GRID_PATH, dpi=dpi, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\n  Grid saved → {GRID_PATH}")


# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Select best qualitative thesis scenes')
    parser.add_argument('--n_scenes', type=int, default=6,
                        help='Number of scenes to select (default: 6)')
    parser.add_argument('--dpi', type=int, default=200,
                        help='Output DPI for grid image (default: 200)')
    args = parser.parse_args()

    if not os.path.isdir(VIZ_DIR):
        print(f"ERROR: visualization directory not found:\n  {VIZ_DIR}")
        sys.exit(1)

    print(f"\nScoring scenes in:\n  {VIZ_DIR}\n")
    best = select_best(args.n_scenes)

    if not best:
        print("ERROR: no qualifying scenes found (check MIN_SIZE or file paths)")
        sys.exit(1)

    print(f"Top {len(best)} scenes (by visual quality score):\n")
    copy_best_scenes(best)

    print(f"\nBuilding {len(best)}×3 summary grid...")
    build_grid(best, dpi=args.dpi)

    print(f"\nBest scenes directory: {OUT_DIR}")
    print(f"Summary grid:          {GRID_PATH}")
    print("\nDone.")


if __name__ == '__main__':
    main()
