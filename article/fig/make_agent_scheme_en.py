"""Figure 1: the agent workflow, with compute jobs offloaded to a second machine."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.family'] = 'Times New Roman'
fig, ax = plt.subplots(figsize=(11, 7.2), dpi=200)
ax.set_xlim(0, 110); ax.set_ylim(0, 72); ax.axis('off')

INK, GREY = '#222222', '#666666'
C_LAP, C_HOME, C_HID, C_AG = '#eef3fb', '#eef7ee', '#fbefee', '#fff6e0'

def box(x, y, w, h, title, lines=(), fc='white', ec=INK, lw=1.2, tsize=11.5, bold=True, ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2',
                                fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h - 2.0, title, ha='center', va='top', fontsize=tsize,
            fontweight='bold' if bold else 'normal', color=INK)
    for k, s in enumerate(lines):
        ax.text(x + w / 2, y + h - 5.4 - 3.1 * k, s, ha='center', va='top', fontsize=9.6, color=INK)

def arrow(p, q, text='', off=(0, 0), color=INK, ls='-', rad=0.0, size=9.2, ha='center'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=13, lw=1.3, color=color,
                                 ls=ls, connectionstyle=f'arc3,rad={rad}', shrinkA=2, shrinkB=2))
    if text:
        ax.text((p[0] + q[0]) / 2 + off[0], (p[1] + q[1]) / 2 + off[1], text, fontsize=size,
                ha=ha, va='center', color=color,
                bbox=dict(fc='white', ec='none', pad=0.6, alpha=0.9))

# --- frames: two machines
ax.add_patch(FancyBboxPatch((1, 15), 62, 55, boxstyle='round,pad=0.5,rounding_size=2',
                            fc=C_LAP, ec=GREY, lw=1.0))
ax.text(32, 68.6, 'Laptop: RTX 3060 Laptop, 6 GB', ha='center', va='top', fontsize=12.5, fontweight='bold')
ax.add_patch(FancyBboxPatch((71, 15), 38, 55, boxstyle='round,pad=0.5,rounding_size=2',
                            fc=C_HOME, ec=GREY, lw=1.0))
ax.text(90, 68.6, 'Second computer: RTX 3060, 12 GB', ha='center', va='top', fontsize=12.5, fontweight='bold')

# --- laptop contents
box(4, 52, 26, 13, 'Agent "Sergei"', ['DeepSeek Harness environment,', 'engine model:', 'deepseek-v4.1-flash'], fc=C_AG)
box(35, 52, 25, 13, 'Project directory', ['model, pool (495),', 'agent/: code, journal,', 'edits and masks'])
box(4, 22, 26, 13, 'eval_edit / eval_prune /', ['eval_layers.py', 'generation on dev (150),', 'BLEU and ΔBLEU by type'], tsize=10.5)
box(35, 22, 25, 13, 'Budget log', ['runs/eval_log.jsonl', '≤ 50 calls per run', 'generations runs/evals/'])

# --- home contents
box(74, 52, 32, 13, r'H:\wsp (read-only)', ['model, common/,', 'pool.csv, pool_base.jsonl', 'no dev here'])
box(74, 22, 32, 13, r'H:\work\<task>', ['calibrations, generations,', 'gradient fitting on pool;', r'after the run → H:\archive_wsp'])

# --- hidden / researcher (bottom)
box(4, 1.5, 56, 10.5, 'Hidden from the agent (researcher)', [
    'test, holdout · correctness by substitution · audit of DSH logs'], fc=C_HID, ec='#a33', tsize=11)
box(74, 1.5, 32, 10.5, r'H:\ours_wsp (closed to the agent)', ['our layer-wise baseline runs'],
    fc=C_HID, ec='#a33', tsize=10.5)

G = '#1a6b1a'
# --- arrows laptop
arrow((30.4, 59.5), (34.6, 59.5))
arrow((34.6, 57.0), (30.4, 57.0))
ax.text(32.5, 62.8, 'reads,\nwrites', ha='center', va='center', fontsize=8.8)
arrow((10, 51.6), (10, 35.4), 'call\nwith edit\nor mask', off=(-0.2, 0))
arrow((20, 35.4), (20, 51.6), 'ΔBLEU,\ncondition\n_met', off=(0.2, 0))
arrow((30.4, 28.5), (34.6, 28.5))
ax.text(32.5, 31.3, 'log', ha='center', fontsize=8.8)

# --- arrows to/from the second PC (tools/home.ps1)
arrow((60.4, 61.5), (73.6, 61.5), color=G)
ax.text(67, 64.6, 'once: model,\ncode, pool', ha='center', va='center', fontsize=8.8, color=G)
arrow((26, 51.6), (73.6, 31.0), color=G)
ax.text(44, 38.6, 'tools/home.ps1: push + run\n(only folders from agent/)', ha='center', va='center',
        fontsize=9.2, color=G, bbox=dict(fc=C_LAP, ec='none', pad=0.5))
arrow((74.0, 36.5), (50.0, 51.6), color=G)
ax.text(64.5, 47.5, 'pull → agent/home_results/', ha='center', va='center', fontsize=9.2, color=G,
        bbox=dict(fc='white', ec='none', pad=0.5, alpha=0.85))
arrow((90, 51.6), (90, 35.4), 'PYTHONPATH', off=(7.0, 0), color=G)

# --- hidden link (dashed)
arrow((15, 21.6), (15, 12.4), 'generations → hidden metrics', off=(12, 0), color='#a33', ls='--')

ax.text(55, 70.9, '', ha='center')
plt.tight_layout(pad=0.2)
plt.savefig('fig/agent_scheme_en.png', dpi=600); plt.savefig('fig/agent_scheme_en.pdf')
print('saved')
