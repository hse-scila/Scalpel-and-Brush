"""Final HOLDOUT summary (450 tasks, 150 per type). Runs were split between two machines; every variant is compared
with the base model generated on the SAME machine (greedy generation differs slightly between machines).
Laptop: ../WSP_heldout/holdout_runs, home PC: ../WSP_heldout/holdout_runs_home (copied from H:/WSP_heldout/holdout_runs)."""
import os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = os.path.join(ROOT, '..', 'WSP_heldout')
DIRS = {'laptop': 'holdout_runs', 'home': 'holdout_runs_home'}
ORDER = ['base', 'brush_r1', 'brush_r2', 'brush_r3', 'scalpel_r1', 'scalpel_r2', 'scalpel_r3', 'axe_nofix', 'axe_r2', 'axe_r3']
TYPES = ['ode2', 'poly', 'separable']
rng = np.random.default_rng(0)
rows = []
for mach, sub in DIRS.items():
    D = os.path.join(H, sub)
    b = pd.read_json(os.path.join(D, 'base', 'generations.jsonl'), lines=True)
    for tag in ORDER:
        if not os.path.exists(os.path.join(D, tag, 'summary.json')):
            continue
        d = pd.read_json(os.path.join(D, tag, 'generations.jsonl'), lines=True)
        assert (d.equation.values == b.equation.values).all()
        r = dict(machine=mach, tag=tag)
        for ty in TYPES:
            m = (b.type == ty).values
            diff = d.bleu.values[m] - b.bleu.values[m]
            boot = diff[rng.integers(0, m.sum(), (5000, m.sum()))].mean(1)
            r[f'{ty}_bleu'] = d.bleu.values[m].mean(); r[f'{ty}_d'] = diff.mean()
            r[f'{ty}_lo'], r[f'{ty}_hi'] = np.percentile(boot, [2.5, 97.5])
            r[f'{ty}_corr'] = d.correct.values[m].mean()
        r['ok'] = all(r[f'{ty}_d'] >= -0.01 for ty in TYPES)
        rows.append(r)
df = pd.DataFrame(rows)
for _, r in df.iterrows():
    print(f"{r.machine:6s} {r.tag:11s} " + '  '.join(f"{ty[:4]} {r[ty+'_bleu']:.3f} {r[ty+'_d']:+.4f} [{r[ty+'_lo']:+.3f},{r[ty+'_hi']:+.3f}] c{r[ty+'_corr']:.3f}" for ty in TYPES) + f"  ok={r.ok}")
df.to_csv(os.path.join(H, 'holdout_report.csv'), index=False)
