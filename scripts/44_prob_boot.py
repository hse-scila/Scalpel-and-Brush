"""Paired stratified bootstrap intervals for the constraint metric (probability-based label), first model.

Reads the per-text predictions written by scripts/42_prob_intervals.py and scripts/43_prob_one.py and computes
  (a) every variant vs the unedited model, and (b) agent vs non-agent procedure,
for both the constraint metric (pred_constrained) and the own answer (pred).
Hidden splits: test (490 texts), holdout (420 texts). 2000 stratified resamples, seed 0.

Usage: WSP_ROOT=<Weight-Space Programming> python scripts/44_prob_boot.py
Output: ours/prob_intervals/{intervals.json, intervals.txt, table.txt}
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = os.environ['WSP_ROOT']
HELD = os.environ.get('WSP_HELD', os.path.join(os.path.dirname(ROOT), 'WSP_heldout'))
OUT = os.path.join(ROOT, 'ours', 'prob_intervals')
CLASSES = ['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'neutral']
VARIANTS = ['base', 'brush_r1', 'brush_r2', 'brush_r3', 'fixed_RR', 'fixed_LR',
            'scalpel_r1_55', 'scalpel_r2_14', 'scalpel_r3_21', 'fixed_prune']
SPLITS = ['test', 'holdout']
COMPARISONS = [
    ('brush_r1', 'base'), ('brush_r2', 'base'), ('brush_r3', 'base'),
    ('fixed_RR', 'base'), ('fixed_LR', 'base'),
    ('brush_r1', 'fixed_RR'), ('brush_r3', 'fixed_RR'),
    ('scalpel_r1_55', 'base'), ('scalpel_r2_14', 'base'), ('scalpel_r3_21', 'base'),
    ('fixed_prune', 'base'), ('scalpel_r2_14', 'fixed_prune'),
]


def load(v, split):
    return pd.read_csv(os.path.join(OUT, v, f'{split}.csv'))


def macro(y, p):
    return f1_score(y, p, labels=CLASSES, average='macro', zero_division=0)


def paired(a_it, b_it, col, n=2000, seed=0):
    b = a_it.set_index('id')
    r = b_it.set_index('id').loc[b.index]
    y = b.label.values
    pa = b[col].fillna('none').values
    pb = r[col].fillna('none').values
    rng = np.random.default_rng(seed)
    groups = [np.where(y == c)[0] for c in CLASSES]
    ds = []
    for _ in range(n):
        i = np.concatenate([rng.choice(g, len(g)) for g in groups])
        ds.append(macro(y[i], pa[i]) - macro(y[i], pb[i]))
    return dict(a=round(float(macro(y, pa)), 4), b=round(float(macro(y, pb)), 4),
                delta=round(float(macro(y, pa) - macro(y, pb)), 4),
                lo=round(float(np.quantile(ds, .025)), 4), hi=round(float(np.quantile(ds, .975)), 4))


res, table = {}, []
for split in SPLITS:
    res[split] = {}
    for v in VARIANTS:
        it = load(v, split)
        table.append(dict(split=split, variant=v,
                          f1_answer=round(float(macro(it.label.values, it.pred.fillna('none').values)), 4),
                          f1_constr=round(float(macro(it.label.values, it.pred_constrained.fillna('none').values)), 4),
                          labels=round(float(it.pred.notna().mean()), 3)))
    for a, b in COMPARISONS:
        for col, tag in (('pred_constrained', 'constr'), ('pred', 'answer')):
            r = paired(load(a, split), load(b, split), col)
            res[split][f'{a}_vs_{b}__{tag}'] = r

json.dump(res, open(os.path.join(OUT, 'intervals.json'), 'w'), indent=1)
tb = pd.DataFrame(table)
tb.to_csv(os.path.join(OUT, 'table.txt'), index=False)
with open(os.path.join(OUT, 'intervals.txt'), 'w', encoding='utf-8') as f:
    for split in SPLITS:
        f.write(f'## {split}\n')
        for k, r in res[split].items():
            if k.endswith('constr'):
                f.write(f'{k:34s} {r["a"]:.4f} vs {r["b"]:.4f}  d {r["delta"]:+.4f} '
                        f'[{r["lo"]:+.4f}; {r["hi"]:+.4f}]\n')
print(tb.to_string(index=False))
for split in SPLITS:
    print(f'--- {split} (constraint metric) ---')
    for k, r in res[split].items():
        if k.endswith('constr'):
            print(f'{k:34s} {r["a"]:.3f} vs {r["b"]:.3f}  d {r["delta"]:+.3f} [{r["lo"]:+.3f}; {r["hi"]:+.3f}]')
print('DONE')
