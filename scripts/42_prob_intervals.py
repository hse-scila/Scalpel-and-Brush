"""Paired bootstrap intervals for the CONSTRAINT metric (probability-based label) on the first model.

Why: the article reports "comparable" between the agent and the non-agent procedures on the own answer, but the
constraint of the scalpel task is evaluated on the probability-based label (pred_constrained). The project's eval
script drops that column, so the per-text predictions do not exist. This script recomputes them once for every
final variant on the hidden splits and builds paired stratified bootstrap intervals for
  (a) every variant vs the unedited model, and
  (b) agent vs non-agent procedure (brush r1/r3 vs ridge; scalpel r2 vs the automatic settings search).

Model: Qwen2.5-Math-1.5B-Instruct (the model of the paper). Splits: test (490 texts), holdout (420 texts).
Usage: WSP_ROOT=<Weight-Space Programming> python scripts/42_prob_intervals.py
Output: ours/prob_intervals/{<variant>/<split>.csv, intervals.json, intervals.txt}
"""
import os, sys, json, numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score

ROOT = os.environ['WSP_ROOT']
HELD = os.environ.get('WSP_HELD', os.path.join(os.path.dirname(ROOT), 'WSP_heldout'))
sys.path.insert(0, ROOT)
from cls.evalcls import load_model, classify, score, CLASSES

OUT = os.path.join(ROOT, 'ours', 'prob_intervals')
os.makedirs(OUT, exist_ok=True)
P = ROOT
EDIT = lambda rel: os.path.join(P, 'archive', rel.replace('/', os.sep))
CK = os.path.join(HELD, 'cls', 'checks')

VARIANTS = {
    'base':          (None, None),
    'brush_r1':      ('edit', EDIT('brush_cls_r1/edits/clsprobe_v6.safetensors')),
    'brush_r2':      ('edit', EDIT('brush_cls_r2/edits/dp_cw.safetensors')),
    'brush_r3':      ('edit', EDIT('brush_cls_r3/edits/e8_centered.safetensors')),
    'fixed_RR':      ('edit', os.path.join(CK, 'fixed_brush', 'edit_RR.safetensors')),
    'fixed_LR':      ('edit', os.path.join(CK, 'fixed_brush', 'edit_LR.safetensors')),
    'scalpel_r1_55': ('mask', os.path.join(P, 'archive', 'scalpel_cls_r1', 'prunes', 'scalpel_55pct.json')),
    'scalpel_r2_14': ('mask', os.path.join(P, 'archive', 'scalpel_cls_r2', 'prunes', 'scalpel_final.json')),
    'scalpel_r3_21': ('mask', os.path.join(P, 'archive', 'scalpel_cls_r3', 'prunes', 'sc_lay6c.json')),
    'fixed_prune':   ('mask', os.path.join(CK, 'fixed_prune', 'global_0.1593.json')),
}
SPLITS = {'test': os.path.join(HELD, 'cls', 'test.csv'),
          'holdout': os.path.join(HELD, 'cls', 'holdout.csv')}

model, tok = load_model()
params = dict(model.named_parameters())
# full snapshot: edits touch different tensors (embed rows for the brush, layer-27 down_proj for r2, three MLP
# matrices per pruned layer for the masks), so a partial rollback silently contaminates the next variant
SNAP = {k: v.detach().clone() for k, v in model.state_dict().items()}


def apply_edit(path):
    from safetensors.torch import load_file
    deltas = load_file(path)
    with torch.no_grad():
        for n, d in deltas.items():
            p = params[n]
            p.copy_((p.float() + d.to(p.device).float()).to(p.dtype))


def apply_mask(path):
    spec = json.load(open(path, encoding='utf-8'))
    with torch.no_grad():
        for l, ids in spec.items():
            mlp = model.model.layers[int(l)].mlp
            idx = torch.tensor(sorted(set(map(int, ids))), device=mlp.down_proj.weight.device)
            mlp.down_proj.weight[:, idx] = 0
            mlp.gate_proj.weight[idx, :] = 0
            mlp.up_proj.weight[idx, :] = 0


def restore():
    with torch.no_grad():
        for k, v in model.state_dict().items():
            v.copy_(SNAP[k])


rows = {}
for name, (kind, path) in VARIANTS.items():
    rows[name] = {}
    for split, csv in SPLITS.items():
        restore()
        if kind == 'edit':
            apply_edit(path)
        elif kind == 'mask':
            apply_mask(path)
        df = pd.read_csv(csv)
        answers, con, mass = classify(model, tok, df.text.tolist())
        it, summ = score(df, answers, con, mass)
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        it.to_csv(os.path.join(d, f'{split}.csv'), index=False, encoding='utf-8')
        rows[name][split] = it
        print(f'{name:15s} {split:8s} f1_answer={summ["f1"]:.3f} f1_constr={summ["f1_constrained"]:.3f} '
              f'labels={summ["answer_is_label"]:.3f}', flush=True)
restore()


def macro(y, p):
    return f1_score(y, p, labels=CLASSES, average='macro', zero_division=0)


def paired(a_it, b_it, col='pred_constrained', n=2000, seed=0):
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
    return dict(a=round(macro(y, pa), 4), b=round(macro(y, pb), 4),
                delta=round(float(macro(y, pa) - macro(y, pb)), 4),
                lo=round(float(np.quantile(ds, .025)), 4), hi=round(float(np.quantile(ds, .975)), 4))


COMPARISONS = [
    ('brush_r1', 'base'), ('brush_r2', 'base'), ('brush_r3', 'base'),
    ('fixed_RR', 'base'), ('fixed_LR', 'base'),
    ('brush_r1', 'fixed_RR'), ('brush_r3', 'fixed_RR'),
    ('scalpel_r1_55', 'base'), ('scalpel_r2_14', 'base'), ('scalpel_r3_21', 'base'),
    ('fixed_prune', 'base'), ('scalpel_r2_14', 'fixed_prune'),
]
res = {}
for split in SPLITS:
    res[split] = {}
    for a, b in COMPARISONS:
        r = paired(rows[a][split], rows[b][split])
        res[split][f'{a}_vs_{b}'] = r
        print(f'{split:8s} {a:14s} vs {b:11s} f1c {r["a"]:.3f} vs {r["b"]:.3f}  '
              f'd {r["delta"]:+.3f} [{r["lo"]:+.3f}; {r["hi"]:+.3f}]', flush=True)

json.dump(res, open(os.path.join(OUT, 'intervals.json'), 'w'), indent=1)
with open(os.path.join(OUT, 'intervals.txt'), 'w', encoding='utf-8') as f:
    for split, d in res.items():
        f.write(f'## {split} (probability-based macro-F1)\n')
        for k, r in d.items():
            f.write(f'{k:32s} {r["a"]:.4f} vs {r["b"]:.4f}  d {r["delta"]:+.4f} '
                    f'[{r["lo"]:+.4f}; {r["hi"]:+.4f}]\n')
print('DONE')
