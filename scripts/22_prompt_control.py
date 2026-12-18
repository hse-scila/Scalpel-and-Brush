"""Prompt control for the brush (our instrument only): the UNEDITED model with an extra instruction in the prompt.

Question: can the BLEU gain of the weight edit be obtained just by asking the model to write in the reference style?
Variants (--variant):
  base     the original prompt (reference point on the same machine)
  instr    + a notation instruction (braces for sub/superscripts, \\left( \\right) for function arguments)
  shots    instr + two reference answers from pool as examples (one ode2, one poly)
Splits: dev (data_norm/dev.csv), test, holdout (hidden, ../WSP_heldout).
Output: ../WSP_heldout/prompt_runs/<split>_<variant>/{generations.jsonl, summary.json}
common/* is not modified: the instruction is appended to common.prompts.ANSWER_FORMAT at run time.
"""
import os, sys, json, argparse, importlib
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import common.prompts as P
from common.evalcore import load_model, generate, MAX_NEW_TOKENS
from common.bleu import extract_answer, bleu

corr = importlib.import_module('05_correctness')
HELD = os.path.join(os.path.dirname(ROOT), 'WSP_heldout')
TYPE = {'inhomogenous 2nd order': 'ode2', 'polynomial': 'poly', 'separable variables': 'separable',
        'unhomogenous': 'ode2', 'separable': 'separable'}
TYPES = ['ode2', 'poly', 'separable']

INSTR = (r" Write the answer in the LaTeX style of the sympy printer: always put subscripts and superscripts in braces "
         r"(C_{1}, C_{2}, x^{2}, e^{2 x}), write function arguments as \sin{\left(x \right)}, \cosh{\left(2 x \right)}; "
         r"for a polynomial answer write the terms in increasing powers of x and put the constant C last.")
# two reference answers from pool (data_norm/pool.csv), prefix y(x) dropped as in the BLEU normalization
SHOTS = (r" Examples of the required style: "
         r"y = C_{1} e^{- 2 x} + C_{2} e^{\frac{x}{2}} + \frac{\sinh{\left(x \right)}}{3}; "
         r"y=-3349x-4592x^{2}+1535x^{3}+C.")
EXTRA = {'base': '', 'instr': INSTR, 'shots': INSTR + SHOTS}


def load_split(split):
    if split == 'dev':
        d = pd.read_csv(os.path.join(ROOT, 'data_norm', 'dev.csv'))
        return pd.DataFrame(dict(type=d.type, equation=d.equation, answer=d.answer.astype(str)))
    name = {'test': 'test_all', 'holdout': 'holdout_test_450_sepstyle'}[split]
    f = os.path.join(HELD, name)
    d = pd.read_excel(f + '.xlsx') if os.path.exists(f + '.xlsx') and importlib.util.find_spec('openpyxl') else pd.read_csv(f + '.csv')
    return pd.DataFrame(dict(type=d.type_eq.map(TYPE), equation=d.equation, answer=d.true_answer.astype(str)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['dev', 'test', 'holdout'], required=True)
    ap.add_argument('--variant', choices=list(EXTRA), required=True)
    a = ap.parse_args()
    out = os.path.join(HELD, 'prompt_runs', f'{a.split}_{a.variant}'); os.makedirs(out, exist_ok=True)
    P.ANSWER_FORMAT = P.ANSWER_FORMAT + EXTRA[a.variant]
    d = load_split(a.split)
    model, tok = load_model()
    print('PROMPT:', P.user_message(d.equation.iloc[0]), flush=True)
    gens = generate(model, tok, d.equation.tolist(), log=lambda s: print(s, flush=True))
    items = []
    for (_, r), g in zip(d.iterrows(), gens):
        pred = extract_answer(g['text'])
        items.append(dict(type=r.type, equation=r.equation, pred=pred, bleu=bleu(pred, r.answer),
                          n_tokens=g['n_tokens'], truncated=g['n_tokens'] >= MAX_NEW_TOKENS, text=g['text']))
    pd.DataFrame(items).to_json(os.path.join(out, 'generations.jsonl'), orient='records', lines=True, force_ascii=False)
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(corr.judge, [(i['equation'], i['pred'] if isinstance(i['pred'], str) else '') for i in items]))
    for i, r in zip(items, res):
        i.update(correct=bool(r['correct']), parsed=bool(r['parsed']))
    it = pd.DataFrame(items)
    summ = {t: dict(n=int((it.type == t).sum()), bleu=round(float(it[it.type == t].bleu.mean()), 4),
                    correct=round(float(it[it.type == t].correct.mean()), 3),
                    truncated=round(float(it[it.type == t].truncated.mean()), 3)) for t in TYPES}
    it.to_json(os.path.join(out, 'generations.jsonl'), orient='records', lines=True, force_ascii=False)
    json.dump(dict(summary=summ, split=a.split, variant=a.variant, extra=EXTRA[a.variant]),
              open(os.path.join(out, 'summary.json'), 'w'), indent=1)
    print(json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
