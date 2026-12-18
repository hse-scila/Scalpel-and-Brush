"""Paired stratified bootstrap intervals for the constraint metric — fast confusion-matrix version.

Same pairs as scripts/44_prob_boot.py, but macro-F1 is computed from a 7x7 confusion matrix (np.bincount) instead
of sklearn: with 48 comparisons x 2000 resamples the sklearn call dominated the runtime (15 min); this runs in
seconds and gives identical values for integer class codes.

Reads ours/prob_intervals/<variant>/{test,holdout}.csv (written by scripts/43_prob_one.py, one process per variant).
Output: ours/prob_intervals/{intervals_fast.json, intervals_fast.txt, table_fast.txt}
"""
import os, json
import numpy as np
import pandas as pd

ROOT = os.environ['WSP_ROOT']
OUT = os.path.join(ROOT, 'ours', 'prob_intervals')
CLASSES = ['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'neutral']
C2I = {c: i for i, c in enumerate(CLASSES)}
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
N = 2000


def to_idx(s):
    return s.fillna('none').map(C2I).fillna(-1).astype(np.int64).values


def macro(y, p, ncls=7):
    """Macro-F1 over the 7 classes; an answer outside the list is a separate column (no class), so it lowers
    the recall of the true class exactly as in cls.evalcls.f1_scores."""
    p = np.where(p < 0, ncls, p)                       # column ncls = "no class"
    cm = np.bincount(y * (ncls + 1) + p, minlength=ncls * (ncls + 1)).reshape(ncls, ncls + 1)
    tp = np.diag(cm[:, :ncls]).astype(float)
    npred = cm[:, :ncls].sum(0).astype(float)
    ntrue = cm.sum(1).astype(float)
    d = npred + ntrue
    f1 = np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), 0.0)
    return float(f1.mean())


def paired(y, pa, pb, rng):
    groups = [np.where(y == c)[0] for c in range(7)]
    ds = np.empty(N)
    for k in range(N):
        i = np.concatenate([rng.choice(g, len(g)) for g in groups])
        ds[k] = macro(y[i], pa[i]) - macro(y[i], pb[i])
    a, b = macro(y, pa), macro(y, pb)
    return dict(a=round(a, 4), b=round(b, 4), delta=round(a - b, 4),
                lo=round(float(np.quantile(ds, .025)), 4), hi=round(float(np.quantile(ds, .975)), 4))


res, table = {}, []
rng = np.random.default_rng(0)
for split in SPLITS:
    res[split] = {}
    data = {v: pd.read_csv(os.path.join(OUT, v, f'{split}.csv')) for v in VARIANTS}
    y = to_idx(data['base'].label)
    for v in VARIANTS:
        d = data[v]
        table.append(dict(split=split, variant=v,
                          f1_answer=round(macro(to_idx(d.label), to_idx(d.pred)), 4),
                          f1_constr=round(macro(to_idx(d.label), to_idx(d.pred_constrained)), 4),
                          labels=round(float(d.pred.notna().mean()), 3)))
    for a, b in COMPARISONS:
        for col, tag in (('pred_constrained', 'constr'), ('pred', 'answer')):
            res[split][f'{a}_vs_{b}__{tag}'] = paired(y, to_idx(data[a][col]), to_idx(data[b][col]), rng)

json.dump(res, open(os.path.join(OUT, 'intervals_fast.json'), 'w'), indent=1)
tb = pd.DataFrame(table)
tb.to_csv(os.path.join(OUT, 'table_fast.txt'), index=False)
with open(os.path.join(OUT, 'intervals_fast.txt'), 'w', encoding='utf-8') as f:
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
