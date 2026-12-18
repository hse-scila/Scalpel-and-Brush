"""Post-hoc mathematical correctness of model answers (hidden from the agent; NOT the target metric).

Answer is correct if it parses (common/latex_sympy.py), has as many free constants as the ODE order,
and the residual of the equation vanishes numerically at 5 points with random constants.
Writes ../WSP_heldout/correctness/<tag>.json (per-type rates) and <tag>_items.jsonl.

Usage: python scripts/05_correctness.py runs/baseline --tag base
"""
import os, sys, json, random, argparse, re
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import sympy as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.latex_sympy import x, parse, parse_equation

XS = [0.13, 0.21, 0.29, 0.37, 0.43]


def residual_ok(eq, y, seed=0):
    rnd = random.Random(seed)
    consts = sorted(y.free_symbols - {x}, key=str)
    if len(consts) != eq['order']:
        return False, f'{len(consts)} constants for order {eq["order"]}'
    r = sp.diff(y, x) - eq['rhs'] if eq['order'] == 1 else \
        eq['a'] * sp.diff(y, x, 2) + eq['b'] * sp.diff(y, x) + eq['c'] * y - eq['rhs']
    for xv in XS:
        subs = {c: sp.Rational(rnd.randint(-9, 9), rnd.randint(1, 5)) for c in consts}
        subs[x] = sp.Float(xv, 30)
        rv = complex(sp.N(r.subs(subs), 25)); sv = abs(complex(sp.N(y.subs(subs), 25))) + 1.0
        if abs(rv) / sv > 1e-6:
            return False, 'residual'
    return True, 'ok'


def judge(args):
    equation, pred = args
    try:
        eq = parse_equation(equation)
    except Exception as e:
        return dict(parsed=False, correct=False, reason=f'eq parse {e}'[:80])
    p = re.sub(r'^\s*y\s*(\(x\))?\s*=\s*', '', pred or '')
    p = re.sub(r'(?<![A-Za-z\\])c_(\{?\d)', r'C_\1', p)   # lowercase constants c_1 / c_{1} are still constants
    try:
        y = parse(p)
    except Exception as e:
        return dict(parsed=False, correct=False, reason=f'parse: {e}'[:80])
    try:
        ok, why = residual_ok(eq, y)
    except Exception as e:
        ok, why = False, f'eval {type(e).__name__}'
    return dict(parsed=True, correct=ok, reason=why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gens_dir'); ap.add_argument('--tag', required=True)
    ap.add_argument('--out', default=os.path.join(os.path.dirname(ROOT), 'WSP_heldout', 'correctness'))
    a = ap.parse_args()
    g = pd.read_json(os.path.join(a.gens_dir, 'generations.jsonl'), lines=True)
    dev = pd.read_csv(os.path.join(ROOT, 'data_norm', 'dev.csv'))
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(judge, zip(dev.equation, g.pred.fillna(''))))
    it = pd.concat([g[['src_row', 'type', 'bleu']], pd.DataFrame(res)], axis=1)
    os.makedirs(a.out, exist_ok=True)
    it.to_json(os.path.join(a.out, f'{a.tag}_items.jsonl'), orient='records', lines=True, force_ascii=False)
    s = it.groupby('type').agg(parsed=('parsed', 'mean'), correct=('correct', 'mean'), bleu=('bleu', 'mean')).round(3)
    json.dump(s.to_dict('index'), open(os.path.join(a.out, f'{a.tag}.json'), 'w'), indent=1)
    print(s)
    print(it[~it.parsed].reason.str.slice(0, 40).value_counts().head(8))


if __name__ == '__main__':
    main()
