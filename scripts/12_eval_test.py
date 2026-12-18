"""Evaluate final variants on the hidden TEST set (../WSP_heldout/test_all.xlsx, 248 tasks). Our instrument only.

Usage: python scripts/12_eval_test.py --tag <name> [--edit E.safetensors] [--mask M.json] [--drop 5 ...]
BLEU as in eval_*.py, correctness as in scripts/05_correctness.py (substitution into the equation).
Output: ../WSP_heldout/test_runs/<tag>/{generations.jsonl, summary.json}
"""
import os, sys, json, argparse, importlib.util
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.evalcore import load_model, generate, MAX_NEW_TOKENS
from common.bleu import extract_answer, bleu
from eval_layers import drop_layers

sys.path.insert(0, os.path.join(ROOT, 'scripts'))
corr = importlib.import_module('05_correctness')  # importable by name -> picklable for worker processes

HELD = os.path.join(os.path.dirname(ROOT), 'WSP_heldout')
TYPE = {'inhomogenous 2nd order': 'ode2', 'polynomial': 'poly', 'separable variables': 'separable',
        'unhomogenous': 'ode2', 'separable': 'separable'}  # last two: holdout_test_450.xlsx labels
SPLIT = {'test': ('test_all.xlsx', 'test_runs'), 'holdout': ('holdout_test_450.xlsx', 'holdout_runs')}
TYPES = ['ode2', 'poly', 'separable']


def run_generation(a, out):
    f = os.path.join(HELD, SPLIT[a.split][0])
    d = pd.read_excel(f) if os.path.exists(f) else pd.read_csv(f[:-5] + '.csv')  # home PC has no openpyxl
    d = pd.DataFrame(dict(type=d.type_eq.map(TYPE), equation=d.equation, answer=d.true_answer.astype(str)))
    model, tok = load_model()
    with torch.no_grad():
        if a.edit:
            from safetensors.torch import load_file
            params = dict(model.named_parameters())
            for k, v in load_file(a.edit).items():
                p = params[k]; p.copy_((p.float() + v.to(p.device).float()).to(p.dtype))
        if a.mask:
            for l, ids in json.load(open(a.mask)).items():
                mlp = model.model.layers[int(l)].mlp
                idx = torch.tensor(sorted(set(ids)), device=mlp.down_proj.weight.device)
                mlp.down_proj.weight[:, idx] = 0; mlp.gate_proj.weight[idx, :] = 0; mlp.up_proj.weight[idx, :] = 0
    if a.drop:
        drop_layers(model, a.drop)
    gens = generate(model, tok, d.equation.tolist(), log=lambda s: print(s, flush=True))
    items = []
    for (_, r), g in zip(d.iterrows(), gens):
        pred = extract_answer(g['text'])
        items.append(dict(type=r.type, equation=r.equation, pred=pred, bleu=bleu(pred, r.answer),
                          n_tokens=g['n_tokens'], truncated=g['n_tokens'] >= MAX_NEW_TOKENS, text=g['text']))
    pd.DataFrame(items).to_json(os.path.join(out, 'generations.jsonl'), orient='records', lines=True, force_ascii=False)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--edit'); ap.add_argument('--mask'); ap.add_argument('--drop', type=int, nargs='*', default=[])
    ap.add_argument('--split', choices=list(SPLIT), default='test')
    ap.add_argument('--rejudge', action='store_true', help='reuse saved generations.jsonl, only recompute correctness')
    a = ap.parse_args()
    out = os.path.join(HELD, SPLIT[a.split][1], a.tag); os.makedirs(out, exist_ok=True)
    if a.rejudge:
        items = pd.read_json(os.path.join(out, 'generations.jsonl'), lines=True).to_dict('records')
    else:
        items = run_generation(a, out)
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(corr.judge, [(i['equation'], i['pred'] if isinstance(i['pred'], str) else '') for i in items]))
    for i, r in zip(items, res):
        i.update(correct=bool(r['correct']), parsed=bool(r['parsed']))
    it = pd.DataFrame(items)
    summ = {t: dict(n=int((it.type == t).sum()), bleu=round(float(it[it.type == t].bleu.mean()), 4),
                    correct=round(float(it[it.type == t].correct.mean()), 3),
                    truncated=round(float(it[it.type == t].truncated.mean()), 3)) for t in TYPES}
    it.to_json(os.path.join(out, 'generations.jsonl'), orient='records', lines=True, force_ascii=False)
    json.dump(dict(summary=summ, edit=a.edit, mask=a.mask, drop=a.drop), open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
