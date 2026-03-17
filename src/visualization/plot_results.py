"""
plot_results.py  —  Generate all thesis plots from GPU training results.
Run from project root: python3 src/visualization/plot_results.py
"""

import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PLOTS_DIR    = os.path.join(PROJECT_ROOT, 'experiments', 'thesis_plots')
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Load training histories ───────────────────────────────────────────────
def load_history(name):
    path = os.path.join(PROJECT_ROOT, 'experiments', name, 'training_history.json')
    with open(path) as f:
        return json.load(f)

baseline = load_history('gpu_baseline_lstm')
ca_lstm  = load_history('gpu_collision_aware')
gat      = load_history('gpu_gat')

with open(os.path.join(PROJECT_ROOT, 'experiments', 'gpu_results.json')) as f:
    results = json.load(f)

COLORS = {
    'Baseline LSTM':        '#2196F3',
    'Collision-Aware LSTM': '#F44336',
    'GAT Predictor':        '#4CAF50',
}

epochs = range(1, 101)

# ══════════════════════════════════════════════════════════════════════════
# Plot 1 — Training Loss Curves (all 3 models)
# ══════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=False)
fig.suptitle('Training Loss Curves', fontsize=14, fontweight='bold', y=1.02)

for ax, hist, name in zip(axes,
                           [baseline, ca_lstm, gat],
                           ['Baseline LSTM', 'Collision-Aware LSTM', 'GAT Predictor']):
    color = COLORS[name]
    ax.plot(epochs, hist['train_loss'], color=color, linewidth=2, label='Train Loss')
    ax.plot(epochs, hist['val_loss'],   color=color, linewidth=2,
            linestyle='--', alpha=0.7, label='Val Loss')
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'training_loss_curves.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: training_loss_curves.png")

# ══════════════════════════════════════════════════════════════════════════
# Plot 2 — Validation ADE Curves (all 3 models on same axes)
# ══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(9, 5))

for hist, name in zip([baseline, ca_lstm, gat],
                       ['Baseline LSTM', 'Collision-Aware LSTM', 'GAT Predictor']):
    ax.plot(epochs, hist['val_ade'], color=COLORS[name], linewidth=2, label=name)

ax.set_title('Validation ADE During Training', fontsize=13, fontweight='bold')
ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('ADE (metres)', fontsize=11)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'validation_ade_curves.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: validation_ade_curves.png")

# ══════════════════════════════════════════════════════════════════════════
# Plot 3 — Final ADE Bar Chart
# ══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 5))

names  = list(results.keys())
ades   = [results[n]['ade'] for n in names]
colors = [COLORS[n] for n in names]

bars = ax.bar(names, ades, color=colors, width=0.5, edgecolor='white', linewidth=1.5)

for bar, val in zip(bars, ades):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.4f}m', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_title('Final Model Comparison — Best Validation ADE', fontsize=13, fontweight='bold')
ax.set_ylabel('ADE (metres)', fontsize=11)
ax.set_ylim(0, max(ades) * 1.2)
ax.grid(True, axis='y', alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'ade_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: ade_comparison.png")

# ══════════════════════════════════════════════════════════════════════════
# Plot 4 — Collision Rate Bar Chart
# ══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 5))

col_rates = [results[n]['col_rate'] * 100 for n in names]
bars = ax.bar(names, col_rates, color=colors, width=0.5, edgecolor='white', linewidth=1.5)

for bar, val in zip(bars, col_rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{val:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax.set_title('Final Model Comparison — Predicted Collision Rate', fontsize=13, fontweight='bold')
ax.set_ylabel('Collision Rate (%)', fontsize=11)
ax.set_ylim(0, max(col_rates) * 1.2)
ax.grid(True, axis='y', alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'collision_rate_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: collision_rate_comparison.png")

# ══════════════════════════════════════════════════════════════════════════
# Plot 5 — ADE vs Collision Rate scatter (safety-accuracy tradeoff)
# ══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 6))

for name in names:
    ax.scatter(results[name]['ade'], results[name]['col_rate'] * 100,
               color=COLORS[name], s=200, zorder=5, edgecolors='white', linewidth=2)
    ax.annotate(name,
                xy=(results[name]['ade'], results[name]['col_rate'] * 100),
                xytext=(10, 8), textcoords='offset points',
                fontsize=9, color=COLORS[name], fontweight='bold')

ax.set_title('Safety–Accuracy Trade-off', fontsize=13, fontweight='bold')
ax.set_xlabel('Best Validation ADE (metres) — lower is better', fontsize=10)
ax.set_ylabel('Collision Rate (%) — lower is better', fontsize=10)
ax.grid(True, alpha=0.3)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.annotate('', xy=(ax.get_xlim()[0]+0.01, ax.get_ylim()[0]+0.5),
            xytext=(ax.get_xlim()[0]+0.05, ax.get_ylim()[0]+0.5),
            arrowprops=dict(arrowstyle='<-', color='gray'))
ax.text(ax.get_xlim()[0]+0.06, ax.get_ylim()[0]+0.5,
        'Better accuracy →', fontsize=8, color='gray')

plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, 'safety_accuracy_tradeoff.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Saved: safety_accuracy_tradeoff.png")

print(f"\nAll plots saved to: experiments/thesis_plots/")
print("Files:")
for f in sorted(os.listdir(PLOTS_DIR)):
    print(f"  {f}")
