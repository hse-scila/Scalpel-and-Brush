"""Paired bootstrap intervals for Delta BLEU per equation type (first model, ODE domain).

The stored generations already carry per-problem BLEU, so nothing is recomputed on the model: this is a pairing
of the same problems across variants, stratified by equation type, with 5000 resamples (the article's setting).

Covers what the article reports without intervals: poly and separable on test, and all types on holdout.
Variants are read from whatever folders exist under the held-out run trees.

Usage: WSP_ROOT=<Weight-Space Programming> python scripts/45_bleu_intervals.py
Output: ours/bleu_intervals/{intervals.json, intervals.txt}
"""
import os, json
import numpy as np
import pandas as pd

ROOT = os.environ['WSP_ROOT']
HELD = os.environ.get('WSP_HELD', os.path.join(os.path.dirname(ROOT), 'WSP_heldout'))
OUT = os.path.join(ROOT, 'ours', 'bleu_intervals')
os.makedirs(OUT, exist_ok=True)
TYPES = ['ode2', 'poly', 'separable']
TREES = {'test': os.path.join(HELD, 'test_runs'),
         'holdout': os.path.join(HELD, 'holdout_runs'),
         'holdout_home': os.path.join(HELD, 'holdout_runs_home')}
N = 5000


def load(tree, tag):
    f = os.path.join(tree, tag, 'generations.jsonl')
    if not os.path.exists(f):
        return None
    d = pd.read_json(f, lines=True)
    if 'type' not in d.columns or 'bleu' not in d.columns:
        return None
    return d


def paired(a, b, t, rng):
    """a, b: dataframes of the same split, aligned by row order (both generated from the same file)."""
    m = pd.DataFrame(dict(t=a.type.values, ba=a.bleu.values, bb=b.bleu.values))
    m = m[m.t == t]
    if len(m) < 5:
        return None
    idx = np.arange(len(m))
    ds = []
    for _ in range(N):
        i = rng.choice(idx, len(idx))
        ds.append(m.ba.values[i].mean() - m.bb.values[i].mean())
    return dict(n=int(len(m)), a=round(float(m.ba.mean()), 4), b=round(float(m.bb.mean()), 4),
                delta=round(float(m.ba.mean() - m.bb.mean()), 4),
                lo=round(float(np.quantile(ds, .025)), 4), hi=round(float(np.quantile(ds, .975)), 4))


res = {}
rng = np.random.default_rng(0)
for split, tree in TREES.items():
    if not os.path.isdir(tree):
        continue
    tags = sorted(d for d in os.listdir(tree) if os.path.isdir(os.path.join(tree, d)))
    base = load(tree, 'base')
    if base is None:
        print(f'{split}: no base, skipped', flush=True)
        continue
    res[split] = {}
    for tag in tags:
        if tag == 'base':
            continue
        d = load(tree, tag)
        if d is None or len(d) != len(base):
            continue
        res[split][tag] = {}
        for t in TYPES:
            r = paired(d, base, t, rng)
            if r:
                res[split][tag][t] = r
        print(f'{split:13s} {tag:14s} ' + '  '.join(f'{t} {r["delta"]:+.3f} [{r["lo"]:+.3f};{r["hi"]:+.3f}]'
                                                   for t, r in res[split][tag].items()), flush=True)

json.dump(res, open(os.path.join(OUT, 'intervals.json'), 'w'), indent=1)
with open(os.path.join(OUT, 'intervals.txt'), 'w', encoding='utf-8') as f:
    for split, d in res.items():
        f.write(f'## {split} (Delta BLEU vs base, paired by problem, 95% bootstrap, {N} resamples)\n')
        for tag, ts in d.items():
            for t, r in ts.items():
                f.write(f'{tag:16s} {t:10s} n={r["n"]:3d}  {r["a"]:.4f} vs {r["b"]:.4f}  '
                        f'd {r["delta"]:+.4f} [{r["lo"]:+.4f}; {r["hi"]:+.4f}]\n')
print('DONE')
