"""D1: base (unedited) Qwen2.5-1.5B-Instruct on both domains — the premise check for the second model.

Why: the ODE brush story rests on the model writing C_1 / x^2 where the references have C_{1} / x^{2}.
A reviewer can object that this is an artefact of the math-tuned checkpoint chosen for the study.
The cheap way to answer is the base model of the same family, no agent: if the ordinary Qwen2.5-1.5B-Instruct
also solves the equations and also loses BLEU on notation, the premise is a property of the family, not of
the math fine-tune. No agent runs are implied by this script.

Measured (same splits, same prompt, same greedy decoding as the main study):
  emotions : macro-F1 of the own answer, F1 of the probability-based label, share of answers that are labels,
             per-class F1, top non-label answers — dev / test / holdout
  ODE      : BLEU per type, sympy-parsed share, correctness by substitution, truncation, mean length,
             and the share of answers that use ^{ / _{ notation — dev / test / holdout

Usage: WSP_ROOT=<Weight-Space Programming> python scripts/41_base_second_model.py [--skip-ode]
Output: ours/second_model/{cls,ode}/{split}/... and a final summary.json
"""
import os, sys, json, time, argparse, importlib.util
import numpy as np
import pandas as pd
import torch
from concurrent.futures import ProcessPoolExecutor
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELD = os.environ.get('WSP_HELD', os.path.join(os.path.dirname(ROOT), 'WSP_heldout'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from common.evalcore import generate, MAX_NEW_TOKENS
from common.bleu import extract_answer, bleu
from cls.evalcls import classify, score, CLASSES

MODEL2 = os.environ.get('WSP_MODEL2', 'Qwen/Qwen2.5-1.5B-Instruct')
OUT = os.path.join(ROOT, 'ours', 'second_model')
os.makedirs(OUT, exist_ok=True)
TYPES = ['ode2', 'poly', 'separable']
TYPE = {'inhomogenous 2nd order': 'ode2', 'polynomial': 'poly', 'separable variables': 'separable',
        'unhomogenous': 'ode2', 'separable': 'separable'}
SPLITS_ODE = {'test': 'test_all.xlsx', 'holdout': 'holdout_test_450.xlsx'}


def load2():
    tok = AutoTokenizer.from_pretrained(MODEL2)
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(MODEL2, dtype=torch.bfloat16).to('cuda').eval()
    return model, tok


def braces_share(preds):
    """Share of answers that use LaTeX braces for sub/superscripts, i.e. the reference notation."""
    if not len(preds):
        return 0.0
    p = pd.Series(preds).fillna('')
    return float((p.str.contains(r'[\^_]\{', regex=True)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-ode', action='store_true')
    ap.add_argument('--only-cls', action='store_true')
    a = ap.parse_args()
    res = {}
    t_all = time.time()
    model, tok = load2()
    print(f'model: {MODEL2}', flush=True)

    # ---------------- emotions
    cls_out = os.path.join(OUT, 'cls')
    os.makedirs(cls_out, exist_ok=True)
    for split, path in (('dev', os.path.join(ROOT, 'data_cls', 'dev.csv')),
                        ('test', os.path.join(HELD, 'cls', 'test.csv')),
                        ('holdout', os.path.join(HELD, 'cls', 'holdout.csv'))):
        df = pd.read_csv(path)
        t0 = time.time()
        answers, con, mass = classify(model, tok, df.text.tolist())
        it, summ = score(df, answers, con, mass)
        d = os.path.join(cls_out, split)
        os.makedirs(d, exist_ok=True)
        it.to_csv(os.path.join(d, 'predictions.csv'), index=False, encoding='utf-8')
        json.dump(summ, open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        res[f'cls_{split}'] = {k: summ[k] for k in ('f1', 'acc', 'answer_is_label', 'f1_constrained', 'label_mass')}
        print('CLS', split, json.dumps(res[f'cls_{split}']), f'{time.time() - t0:.0f}s', flush=True)

    if a.only_cls:
        json.dump(res, open(os.path.join(OUT, 'summary.json'), 'w'), ensure_ascii=False, indent=1)
        print('DONE', json.dumps(res, ensure_ascii=False), flush=True)
        return

    # ---------------- ODE
    corr = importlib.import_module('05_correctness')
    ode_out = os.path.join(OUT, 'ode')
    os.makedirs(ode_out, exist_ok=True)

    def judge(items):
        with ProcessPoolExecutor(8) as ex:
            r = list(ex.map(corr.judge, [(i['equation'], i['pred'] if isinstance(i['pred'], str) else '')
                                         for i in items]))
        for i, rr in zip(items, r):
            i.update(correct=bool(rr['correct']), parsed=bool(rr['parsed']))
        return items

    def run_split(split, data):
        t0 = time.time()
        gens = generate(model, tok, data.equation.tolist(),
                        log=lambda s: print(f'  {split} {s}', flush=True))
        items = []
        for (_, r), g in zip(data.iterrows(), gens):
            pred = extract_answer(g['text'])
            items.append(dict(type=r.type, equation=r.equation, pred=pred, bleu=bleu(pred, r.answer),
                              n_tokens=g['n_tokens'], truncated=g['n_tokens'] >= MAX_NEW_TOKENS, text=g['text']))
        items = judge(items)
        it = pd.DataFrame(items)
        d = os.path.join(ode_out, split)
        os.makedirs(d, exist_ok=True)
        it.to_json(os.path.join(d, 'generations.jsonl'), orient='records', lines=True, force_ascii=False)
        summ = {}
        for t in TYPES:
            sub = it[it.type == t]
            summ[t] = dict(n=int(len(sub)), bleu=round(float(sub.bleu.mean()), 4),
                           correct=round(float(sub.correct.mean()), 3), parsed=round(float(sub.parsed.mean()), 3),
                           truncated=round(float(sub.truncated.mean()), 3),
                           mean_tokens=round(float(sub.n_tokens.mean()), 1),
                           braces=round(braces_share(sub.pred.tolist()), 3))
        res[f'ode_{split}'] = summ
        json.dump(summ, open(os.path.join(d, 'summary.json'), 'w'), indent=1)
        print('ODE', split, json.dumps(summ), f'{time.time() - t0:.0f}s', flush=True)

    dev = pd.read_csv(os.path.join(ROOT, 'data_norm', 'dev.csv'))
    run_split('dev', dev)
    for split, fn in SPLITS_ODE.items():
        f = os.path.join(HELD, fn)
        d = pd.read_excel(f) if os.path.exists(f) else pd.read_csv(f[:-5] + '.csv')
        d = pd.DataFrame(dict(type=d.type_eq.map(TYPE), equation=d.equation, answer=d.true_answer.astype(str)))
        run_split(split, d)

    json.dump(res, open(os.path.join(OUT, 'summary.json'), 'w'), ensure_ascii=False, indent=1)
    print('DONE', json.dumps(res, ensure_ascii=False), f'total {time.time() - t_all:.0f}s', flush=True)


if __name__ == '__main__':
    main()

