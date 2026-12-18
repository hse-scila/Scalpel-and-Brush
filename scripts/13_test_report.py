"""Summary table for the hidden TEST runs (../WSP_heldout/test_runs): BLEU, ΔBLEU vs base with paired bootstrap 95% CI,
share of correct solutions. Items are aligned by position (same test_all.xlsx order in every run)."""
import os, json, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, '..', 'WSP_heldout', sys.argv[1] if len(sys.argv) > 1 else 'test_runs')
TAGS = ['base', 'brush_r1', 'brush_r2', 'brush_r3', 'scalpel_r1', 'scalpel_r2', 'scalpel_r3', 'axe_nofix', 'axe_r2', 'axe_r3']
TYPES = ['ode2', 'poly', 'separable']
rng = np.random.default_rng(0)
g = {t: pd.read_json(os.path.join(T, t, 'generations.jsonl'), lines=True) for t in TAGS if os.path.exists(os.path.join(T, t, 'summary.json'))}
b = g['base']
rows = []
for tag, d in g.items():
    assert (d.equation.values == b.equation.values).all()
    r = dict(tag=tag)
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
    print(f"{r.tag:11s} " + '  '.join(f"{ty[:4]} {r[ty+'_bleu']:.3f} {r[ty+'_d']:+.4f} [{r[ty+'_lo']:+.3f},{r[ty+'_hi']:+.3f}] c{r[ty+'_corr']:.3f}" for ty in TYPES) + f"  ok={r.ok}")
df.to_csv(os.path.join(T, 'report.csv'), index=False)
