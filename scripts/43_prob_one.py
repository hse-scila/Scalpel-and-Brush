"""One variant of the constraint metric per process (probability-based label on the first model).

Run once per variant: clean model load, apply, evaluate on test and holdout, write per-text predictions.
Masks need no rollback this way, and the 55% mask can no longer contaminate the next variant.

Usage: WSP_ROOT=<Weight-Space Programming> python scripts/43_prob_one.py --variant scalpel_r1_55
Output: ours/prob_intervals/<variant>/{test,holdout}.csv
"""
import os, sys, json, argparse
import pandas as pd
import torch

ROOT = os.environ['WSP_ROOT']
HELD = os.environ.get('WSP_HELD', os.path.join(os.path.dirname(ROOT), 'WSP_heldout'))
sys.path.insert(0, ROOT)
from cls.evalcls import load_model, classify, score

CK = os.path.join(HELD, 'cls', 'checks')
V = {
    'base':          (None, None),
    'brush_r1':      ('edit', os.path.join(ROOT, 'archive', 'brush_cls_r1', 'edits', 'clsprobe_v6.safetensors')),
    'brush_r2':      ('edit', os.path.join(ROOT, 'archive', 'brush_cls_r2', 'edits', 'dp_cw.safetensors')),
    'brush_r3':      ('edit', os.path.join(ROOT, 'archive', 'brush_cls_r3', 'edits', 'e8_centered.safetensors')),
    'fixed_RR':      ('edit', os.path.join(CK, 'fixed_brush', 'edit_RR.safetensors')),
    'fixed_LR':      ('edit', os.path.join(CK, 'fixed_brush', 'edit_LR.safetensors')),
    'scalpel_r1_55': ('mask', os.path.join(ROOT, 'archive', 'scalpel_cls_r1', 'prunes', 'scalpel_55pct.json')),
    'scalpel_r2_14': ('mask', os.path.join(ROOT, 'archive', 'scalpel_cls_r2', 'prunes', 'scalpel_final.json')),
    'scalpel_r3_21': ('mask', os.path.join(ROOT, 'archive', 'scalpel_cls_r3', 'prunes', 'sc_lay6c.json')),
    'fixed_prune':   ('mask', os.path.join(CK, 'fixed_prune', 'global_0.1593.json')),
}
SPLITS = {'test': os.path.join(HELD, 'cls', 'test.csv'),
          'holdout': os.path.join(HELD, 'cls', 'holdout.csv')}

ap = argparse.ArgumentParser()
ap.add_argument('--variant', required=True, choices=list(V))
a = ap.parse_args()
kind, path = V[a.variant]

model, tok = load_model()
if kind == 'mask':
    spec = json.load(open(path, encoding='utf-8'))
    n = 0
    with torch.no_grad():
        for l, ids in spec.items():
            mlp = model.model.layers[int(l)].mlp
            idx = torch.tensor(sorted(set(map(int, ids))), device=mlp.down_proj.weight.device)
            mlp.down_proj.weight[:, idx] = 0
            mlp.gate_proj.weight[idx, :] = 0
            mlp.up_proj.weight[idx, :] = 0
            n += len(idx)
    print(f'{a.variant}: pruned {n} neurons', flush=True)
else:
    from safetensors.torch import load_file
    params = dict(model.named_parameters())
    n = 0
    if path is not None:
        deltas = load_file(path)
        with torch.no_grad():
            for nm, d in deltas.items():
                p = params[nm]
                p.copy_((p.float() + d.to(p.device).float()).to(p.dtype))
                n += int((d != 0).sum())
    print(f'{a.variant}: changed {n} weights', flush=True)

out = os.path.join(ROOT, 'ours', 'prob_intervals', a.variant)
os.makedirs(out, exist_ok=True)
for split, csv in SPLITS.items():
    df = pd.read_csv(csv)
    answers, con, mass = classify(model, tok, df.text.tolist())
    it, summ = score(df, answers, con, mass)
    it.to_csv(os.path.join(out, f'{split}.csv'), index=False, encoding='utf-8')
    print(f'{a.variant:15s} {split:8s} f1_answer={summ["f1"]:.3f} f1_constr={summ["f1_constrained"]:.3f} '
          f'labels={summ["answer_is_label"]:.3f}', flush=True)
print('DONE', a.variant)
