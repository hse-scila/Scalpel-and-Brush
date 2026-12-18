"""Figure 2: MLP neurons edited by the brush and removed by the scalpel.

The x-axis is the within-layer Wanda-importance percentile, from least to
most important.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from safetensors.torch import load_file

ROOT = '.'
S = np.load(f'{ROOT}/ours/importance/scores.npz')
W = S['wanda_all']
L, N = W.shape
pct = W.argsort(1).argsort(1) / (N - 1)                      # in-layer percentile

def mask(path):
    m = json.load(open(path)); M = np.zeros((L, N), bool)
    for l, ids in m.items(): M[int(l), ids] = True
    return M

def edited_cols(path):
    d = load_file(path); M = np.zeros((L, N), bool)
    for k, v in d.items():
        if 'mlp.down_proj' in k:
            M[int(k.split('.')[2]), (v != 0).any(0).cpu().numpy()] = True
    return M

runs = [('Scalpel r1: 22%', mask(f'{ROOT}/archive/scalpel_r1/prunes/final_tilt22.json')),
        ('Scalpel r2: 15%', mask(f'{ROOT}/archive/scalpel_r2/prunes/k15.json')),
        ('Scalpel r3: 12.5%', mask(f'{ROOT}/archive/scalpel_r3/prunes/final_wanda_global_125.json'))]
b1 = edited_cols(f'{ROOT}/archive/brush_r1/edits/v6_joint.safetensors')
b3 = edited_cols(f'{ROOT}/archive/brush_r3/edits/printer_x4.safetensors')
print('brush r1', b1.sum(), np.unique(np.where(b1)[0]), 'brush r3', b3.sum(), np.unique(np.where(b3)[0]))

BINS = 56
edges = np.linspace(0, 1, BINS + 1)
def binned(M):
    out = np.zeros((L, BINS))
    for l in range(L):
        idx = np.clip(np.digitize(pct[l], edges) - 1, 0, BINS - 1)
        out[l] = np.bincount(idx, weights=M[l], minlength=BINS) / np.maximum(np.bincount(idx, minlength=BINS), 1)
    return out

plt.rcParams['font.family'] = 'Times New Roman'
reds = LinearSegmentedColormap.from_list('pruned', ['#f6f6f6', '#f4b6a6', '#e06a4e', '#a3231a'])
BLUE, NAVY = '#1f5fbf', '#0b2a66'
fig, axes = plt.subplots(3, 2, figsize=(10.5, 10.6), dpi=200, gridspec_kw=dict(width_ratios=[4.2, 1], wspace=0.06, hspace=0.32))
rng = np.random.default_rng(0)
for r, (title, M) in enumerate(runs):
    ax, axb = axes[r]
    im = ax.imshow(binned(M), aspect='auto', cmap=reds, vmin=0, vmax=1, origin='upper',
                   extent=(0, 1, L - 0.5, -0.5), interpolation='nearest')
    for B, mk, col, lab in [(b1, 'o', BLUE, 'brush r1: 64 neurons (layers 15, 19)'),
                            (b3, '^', NAVY, 'brush r3: 85 neurons (layer 27)')]:
        ls, is_ = np.where(B)
        ax.scatter(pct[ls, is_], ls + rng.uniform(-0.28, 0.28, len(ls)), s=16, marker=mk, facecolor=col,
                   edgecolor='white', linewidth=0.5, label=lab, zorder=3)
    ax.set_title(title, fontsize=12, loc='left', fontweight='bold')
    ax.set_ylabel('layer')
    ax.set_yticks(range(0, L, 3))
    ax.set_xlim(0, 1)
    if r == 2: ax.set_xlabel('within-layer Wanda importance percentile  (0 = least important, 1 = most important)')
    else: ax.set_xticklabels([])
    for s in ax.spines.values(): s.set_color('#999999')
    # per-layer fraction pruned
    fr = M.mean(1)
    axb.barh(range(L), fr, height=0.72, color='#e06a4e', edgecolor='none')
    axb.set_ylim(L - 0.5, -0.5); axb.set_xlim(0, 1)
    axb.set_yticks([]); axb.set_xticks([0, 0.5, 1]); axb.set_xticklabels(['0', '50%', '100%'])
    axb.grid(axis='x', color='#dddddd', lw=0.6); axb.set_axisbelow(True)
    for s in ['top', 'right']: axb.spines[s].set_visible(False)
    axb.set_title(f'pruned per layer\n(total {M.mean():.1%})', fontsize=10)
axes[0, 0].legend(loc='upper center', bbox_to_anchor=(0.5, 1.30), ncol=2, fontsize=9.5, frameon=False,
                  handletextpad=0.3, columnspacing=1.5)
cax = fig.add_axes([0.13, 0.055, 0.45, 0.012])
cb = fig.colorbar(im, cax=cax, orientation='horizontal')
cb.set_label('fraction of pruned neurons in a cell (layer × percentile bin)', fontsize=9.5)
cb.outline.set_visible(False)
fig.subplots_adjust(left=0.07, right=0.98, top=0.93, bottom=0.135)
plt.savefig('article/fig/neuron_map_en.png', dpi=600); plt.savefig('article/fig/neuron_map_en.pdf')
print('saved')
