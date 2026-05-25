"""
pareto_plot.py
==============
Publication-quality Pareto plot: ADE (accuracy) vs Collision Rate (safety).

Shows the safety-accuracy trade-off across:
  1. All 5 models on Challenger and nuScenes (clean + adversarial)
  2. Lambda sweep points from collision_avoidance_results.json
  3. Pareto frontier (lower-left convex hull = optimal trade-off)

SafeDAG-LSTM appears closest to the origin (best on both axes).

Run:
    python src/visualization/pareto_plot.py

Output:
    outputs/thesis_figures/pareto_plot.png
    outputs/thesis_figures/pareto_plot_adv_only.png  (adversarial-only version)

Author: Parth Patwardhan (st188889), University of Stuttgart
"""

import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from scipy.spatial import ConvexHull

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
OUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'thesis_figures')
os.makedirs(OUT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Styling
# ─────────────────────────────────────────────────────────────────────────────

DARK_BG   = '#1a1a2e'
GRID_CLR  = '#2a2a4a'
TEXT_CLR  = '#e0e0e0'

MODEL_STYLES = {
    'Baseline LSTM':       {'color': '#8A9BBF', 'marker': 'o', 'ms': 9},
    'CA-LSTM':             {'color': '#4CAF50', 'marker': 's', 'ms': 9},
    'Trajectron++':        {'color': '#FF9800', 'marker': '^', 'ms': 10},
    'QCNet':               {'color': '#9C27B0', 'marker': 'D', 'ms': 9},
    'SafeDAG-LSTM (ours)': {'color': '#00E5FF', 'marker': '*', 'ms': 16},
}

LAMBDA_STYLE = {'color': '#FF4444', 'marker': 'P', 'ms': 10}


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_comparison_results(fname):
    path = os.path.join(RESULTS_DIR, fname)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_lambda_sweep():
    path = os.path.join(RESULTS_DIR, 'collision_avoidance_results.json')
    if not os.path.exists(path):
        return []
    with open(path) as f:
        data = json.load(f)
    points = []
    for label, r in data.items():
        # Use adv_with_safety results — these show the safety layer's benefit
        adv = r.get('adv_with_safety', r.get('adv_raw', {}))
        clean = r.get('clean', {})
        if adv and 'ade' in adv and 'collision_rate_safe' in adv:
            points.append({
                'label': label,
                'ade': adv['ade'],
                'col': adv['collision_rate_safe'],
            })
        elif clean and 'ade' in clean:
            col_key = 'collision_rate_raw' if 'collision_rate_raw' in clean else 'collision_rate'
            points.append({
                'label': label,
                'ade': clean['ade'],
                'col': clean.get(col_key, 0),
            })
    return points


# ─────────────────────────────────────────────────────────────────────────────
# Pareto frontier computation
# ─────────────────────────────────────────────────────────────────────────────

def pareto_frontier(points_xy):
    """
    Given a list of (x, y) points, return the Pareto frontier
    (lower-left: minimise both x and y).
    Sorted by x ascending.
    """
    sorted_pts = sorted(points_xy, key=lambda p: p[0])
    frontier = []
    min_y = float('inf')
    for x, y in sorted_pts:
        if y < min_y:
            min_y = y
            frontier.append((x, y))
    return frontier


# ─────────────────────────────────────────────────────────────────────────────
# Plot
# ─────────────────────────────────────────────────────────────────────────────

def make_pareto_plot(scenario='adv', save_suffix=''):
    """
    scenario: 'clean' or 'adv'
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(DARK_BG)

    # Style axes
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR)
    ax.tick_params(colors=TEXT_CLR, which='both')
    ax.xaxis.label.set_color(TEXT_CLR)
    ax.yaxis.label.set_color(TEXT_CLR)
    ax.title.set_color(TEXT_CLR)
    ax.grid(True, color=GRID_CLR, linewidth=0.7, alpha=0.6)

    all_pareto_pts = []
    plotted_models = set()

    # ── 5-model results ────────────────────────────────────────────────
    datasets = [
        ('final_challenger_comparison.json', 'Challenger', 'solid'),
        ('final_nuscenes_comparison.json',   'nuScenes',   'dashed'),
    ]

    for fname, dset_label, linestyle in datasets:
        data = load_comparison_results(fname)
        if data is None:
            print(f"  Skipping {fname} (not found)")
            continue

        for model_name, r in data.items():
            style = MODEL_STYLES.get(model_name, {'color': '#aaa',
                                                   'marker': 'o', 'ms': 8})
            metrics = r.get(scenario, r.get('adv', {}))
            ade = metrics.get('ade', None)
            col = metrics.get('collision_rate', None)
            if ade is None or col is None:
                continue

            label = f"{model_name}" if model_name not in plotted_models else None
            ax.scatter(ade, col,
                       color=style['color'],
                       marker=style['marker'],
                       s=style['ms'] ** 2,
                       zorder=5,
                       label=label,
                       edgecolors='white' if model_name == 'SafeDAG-LSTM (ours)'
                       else 'none',
                       linewidths=1.5)

            # Dataset marker (solid = Challenger, dashed = nuScenes)
            ax.scatter(ade, col,
                       color='none',
                       marker=style['marker'],
                       s=(style['ms'] + 5) ** 2,
                       edgecolors=style['color'],
                       linewidths=1.0 if linestyle == 'solid' else 2.5,
                       zorder=4,
                       linestyles=linestyle if linestyle != 'solid' else '-')

            # Annotation (offset to avoid overlap)
            offset = (0.08, 1.5)
            if model_name == 'SafeDAG-LSTM (ours)':
                offset = (0.05, -3.5)
            elif model_name == 'QCNet':
                offset = (0.08, 1.5)

            ax.annotate(
                f"{model_name.split(' ')[0]}\n({dset_label})",
                xy=(ade, col),
                xytext=(ade + offset[0], col + offset[1]),
                fontsize=7.5,
                color=style['color'],
                ha='left',
                path_effects=[pe.withStroke(linewidth=2, foreground=DARK_BG)],
            )

            plotted_models.add(model_name)
            all_pareto_pts.append((ade, col))

    # ── Lambda sweep points ────────────────────────────────────────────
    lambda_pts = load_lambda_sweep()
    if lambda_pts:
        for i, pt in enumerate(lambda_pts):
            label = 'SafeDAG λ sweep' if i == 0 else None
            ax.scatter(pt['ade'], pt['col'],
                       color=LAMBDA_STYLE['color'],
                       marker=LAMBDA_STYLE['marker'],
                       s=LAMBDA_STYLE['ms'] ** 2,
                       zorder=5,
                       label=label,
                       alpha=0.8)
            ax.annotate(
                pt['label'],
                xy=(pt['ade'], pt['col']),
                xytext=(pt['ade'] + 0.05, pt['col'] - 2.5),
                fontsize=7,
                color=LAMBDA_STYLE['color'],
                path_effects=[pe.withStroke(linewidth=2, foreground=DARK_BG)],
            )
            all_pareto_pts.append((pt['ade'], pt['col']))

    # ── Pareto frontier ────────────────────────────────────────────────
    if len(all_pareto_pts) >= 2:
        frontier = pareto_frontier(all_pareto_pts)
        if len(frontier) >= 2:
            fx = [p[0] for p in frontier]
            fy = [p[1] for p in frontier]
            ax.plot(fx, fy,
                    color='#FFD700',
                    linewidth=1.5,
                    linestyle='--',
                    alpha=0.7,
                    label='Pareto frontier',
                    zorder=3)

    # ── Ideal region annotation ────────────────────────────────────────
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    ax.annotate(
        '← Better accuracy',
        xy=(0.05, 0.06), xycoords='axes fraction',
        fontsize=9, color=TEXT_CLR, alpha=0.6,
    )
    ax.annotate(
        '↓ Safer',
        xy=(0.05, 0.12), xycoords='axes fraction',
        fontsize=9, color=TEXT_CLR, alpha=0.6,
    )

    # ── Labels ────────────────────────────────────────────────────────
    scen_label = 'Adversarial' if scenario == 'adv' else 'Clean'
    ax.set_xlabel('ADE (m)  ← lower is better', fontsize=12, labelpad=8)
    ax.set_ylabel('Collision Rate (%)  ↓ lower is safer', fontsize=12, labelpad=8)
    ax.set_title(
        f'Safety-Accuracy Trade-off — {scen_label} Scenarios\n'
        f'Pareto frontier = optimal balance of accuracy and collision avoidance',
        fontsize=12, pad=12,
    )

    legend = ax.legend(
        facecolor='#2a2a4a',
        labelcolor=TEXT_CLR,
        fontsize=9,
        loc='upper right',
        framealpha=0.8,
        edgecolor=GRID_CLR,
    )

    # Dataset markers legend note
    ax.annotate(
        'Solid outline = Challenger | Thick dashed outline = nuScenes',
        xy=(0.01, -0.09), xycoords='axes fraction',
        fontsize=8, color=TEXT_CLR, alpha=0.7,
    )

    plt.tight_layout()

    suffix = f'_{scenario}{save_suffix}'
    out_path = os.path.join(OUT_DIR, f'pareto_plot{suffix}.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor=DARK_BG)
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path


def make_combined_pareto_plot():
    """
    Single figure showing both clean and adversarial on separate subplots.
    This is the primary thesis figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.patch.set_facecolor(DARK_BG)

    all_model_handles = {}

    for ax_idx, (ax, scenario, scen_label) in enumerate(
        zip(axes, ['clean', 'adv'], ['Clean Scenarios', 'Adversarial Scenarios'])
    ):
        ax.set_facecolor(DARK_BG)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_CLR)
        ax.tick_params(colors=TEXT_CLR, which='both')
        ax.xaxis.label.set_color(TEXT_CLR)
        ax.yaxis.label.set_color(TEXT_CLR)
        ax.title.set_color(TEXT_CLR)
        ax.grid(True, color=GRID_CLR, linewidth=0.7, alpha=0.6)

        all_pareto_pts = []

        datasets = [
            ('final_challenger_comparison.json', 'Challenger'),
            ('final_nuscenes_comparison.json',   'nuScenes'),
        ]

        for fname, dset_label in datasets:
            data = load_comparison_results(fname)
            if data is None:
                continue

            for model_name, r in data.items():
                style = MODEL_STYLES.get(model_name,
                                         {'color': '#aaa', 'marker': 'o', 'ms': 8})
                metrics = r.get(scenario, r.get('adv', {}))
                ade = metrics.get('ade', None)
                col = metrics.get('collision_rate', None)
                if ade is None or col is None:
                    continue

                sc = ax.scatter(ade, col,
                                color=style['color'],
                                marker=style['marker'],
                                s=style['ms'] ** 2,
                                zorder=5,
                                edgecolors='white'
                                if model_name == 'SafeDAG-LSTM (ours)'
                                else style['color'],
                                linewidths=1.5
                                if model_name == 'SafeDAG-LSTM (ours)' else 0.5)

                if model_name not in all_model_handles:
                    all_model_handles[model_name] = (sc, style)

                # Compact annotation
                offset_x = 0.08 if ade < 7 else -1.5
                offset_y = 2.0 if col > 10 else -3.5
                if model_name == 'SafeDAG-LSTM (ours)':
                    offset_y = -4.0

                short_name = model_name.replace(' (ours)', '★').replace(
                    'Baseline LSTM', 'Baseline').replace('Trajectron++', 'T++')
                ax.annotate(
                    f"{short_name}\n({dset_label})",
                    xy=(ade, col),
                    xytext=(ade + offset_x, col + offset_y),
                    fontsize=7,
                    color=style['color'],
                    ha='left',
                    path_effects=[pe.withStroke(linewidth=2,
                                                foreground=DARK_BG)],
                )
                all_pareto_pts.append((ade, col))

        # Lambda sweep on adversarial plot only
        if scenario == 'adv':
            lambda_pts = load_lambda_sweep()
            for i, pt in enumerate(lambda_pts):
                ax.scatter(pt['ade'], pt['col'],
                           color=LAMBDA_STYLE['color'],
                           marker=LAMBDA_STYLE['marker'],
                           s=LAMBDA_STYLE['ms'] ** 2,
                           zorder=5,
                           alpha=0.8)
                ax.annotate(
                    pt['label'],
                    xy=(pt['ade'], pt['col']),
                    xytext=(pt['ade'] + 0.05, pt['col'] - 2.5),
                    fontsize=7,
                    color=LAMBDA_STYLE['color'],
                    path_effects=[pe.withStroke(linewidth=2,
                                                foreground=DARK_BG)],
                )
                all_pareto_pts.append((pt['ade'], pt['col']))

        # Pareto frontier
        if len(all_pareto_pts) >= 2:
            frontier = pareto_frontier(all_pareto_pts)
            if len(frontier) >= 2:
                fx = [p[0] for p in frontier]
                fy = [p[1] for p in frontier]
                ax.plot(fx, fy, color='#FFD700', linewidth=1.5,
                        linestyle='--', alpha=0.7, zorder=3)

        ax.set_xlabel('ADE (m)  ← lower is better', fontsize=11)
        ax.set_ylabel('Collision Rate (%)  ↓ lower is safer', fontsize=11)
        ax.set_title(scen_label, fontsize=13, pad=10)

    # Shared legend
    legend_elements = []
    for model_name in ['Baseline LSTM', 'CA-LSTM', 'Trajectron++',
                       'QCNet', 'SafeDAG-LSTM (ours)']:
        style = MODEL_STYLES.get(model_name, {'color': '#aaa',
                                               'marker': 'o', 'ms': 8})
        legend_elements.append(
            plt.scatter([], [], color=style['color'], marker=style['marker'],
                        s=style['ms'] ** 2,
                        edgecolors='white'
                        if model_name == 'SafeDAG-LSTM (ours)' else style['color'],
                        linewidths=1.5
                        if model_name == 'SafeDAG-LSTM (ours)' else 0.5,
                        label=model_name))
    legend_elements.append(
        plt.scatter([], [], color=LAMBDA_STYLE['color'],
                    marker=LAMBDA_STYLE['marker'],
                    s=LAMBDA_STYLE['ms'] ** 2,
                    label='SafeDAG λ sweep'))
    legend_elements.append(
        plt.plot([], [], color='#FFD700', linewidth=1.5,
                 linestyle='--', label='Pareto frontier')[0])

    fig.legend(handles=legend_elements,
               facecolor='#2a2a4a',
               labelcolor=TEXT_CLR,
               fontsize=9,
               loc='lower center',
               ncol=len(legend_elements),
               framealpha=0.8,
               edgecolor=GRID_CLR,
               bbox_to_anchor=(0.5, -0.05))

    fig.suptitle(
        'Safety–Accuracy Pareto Frontier\n'
        'SafeDAG-LSTM achieves the best safety with minimal accuracy trade-off',
        fontsize=14,
        color=TEXT_CLR,
        y=1.02,
    )

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, 'pareto_plot_combined.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor=DARK_BG)
    plt.close()
    print(f"  Saved: {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Generating Pareto plots...")
    print()

    # Check which result files exist
    found = []
    for fname in ['final_challenger_comparison.json',
                  'final_nuscenes_comparison.json',
                  'collision_avoidance_results.json']:
        path = os.path.join(RESULTS_DIR, fname)
        exists = os.path.exists(path)
        print(f"  {'✅' if exists else '⚠️ '} {fname}")
        if exists:
            found.append(fname)

    if not found:
        print("\n  No result files found. Run train_comparison.py or "
              "train_comparison_v2.py first.")
        exit(1)

    print()

    # Individual clean/adv plots
    make_pareto_plot(scenario='clean')
    make_pareto_plot(scenario='adv')

    # Combined side-by-side (primary thesis figure)
    make_combined_pareto_plot()

    print()
    print(f"  All plots saved to: {OUT_DIR}")
    print("  Done.")
