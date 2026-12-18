"""data/train_all.xlsx -> data_norm/{all_train,dev,pool}.csv

- parse equation and reference with common/latex_sympy.py;
- check the reference numerically (residual at 5 points, random constants) to drop broken rows
  (known: ~70 separable rows where the equation is the derivative of the first summand only);
- drop duplicate equations / solutions;
- dev = 50 per type (seed 0), pool = the rest.
"""
import os, sys, random
import pandas as pd
import sympy as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.latex_sympy import x, parse_equation, parse_solution

TYPE = {'polynomial': 'poly', 'separable variables': 'separable', 'inhomogenous 2nd order': 'ode2'}
XS = [0.13, 0.21, 0.29, 0.37, 0.43]


def ref_ok(eq, y, seed):
    rnd = random.Random(seed)
    consts = sorted(y.free_symbols - {x}, key=str)
    if eq['order'] == 1:
        r = sp.diff(y, x) - eq['rhs']
    else:
        r = eq['a'] * sp.diff(y, x, 2) + eq['b'] * sp.diff(y, x) + eq['c'] * y - eq['rhs']
    for xv in XS:
        subs = {c: sp.Rational(rnd.randint(-9, 9), rnd.randint(1, 5)) for c in consts}
        subs[x] = sp.Float(xv, 30)
        rv = complex(sp.N(r.subs(subs), 25))
        sv = abs(complex(sp.N(y.subs(subs), 25))) + 1.0
        if abs(rv) / sv > 1e-8:
            return False, f'residual {abs(rv)/sv:.1e}'
    return True, 'ok'


def main():
    d = pd.read_excel(f'{ROOT}/data/train_all.xlsx')
    rows = []
    for i, r in d.iterrows():
        o = dict(src_row=i, type=TYPE[r.type_eq], equation=r.equation, answer=r.answer)
        try:
            eq = parse_equation(r.equation); y = parse_solution(str(r.answer))
            o['ok'], o['reason'] = ref_ok(eq, y, i)
            o['sol_sympy'] = sp.sstr(y)
        except Exception as e:
            o['ok'], o['reason'] = False, f'parse: {e}'[:120]
        rows.append(o)
    a = pd.DataFrame(rows)
    a['dup'] = a.duplicated('equation') | (a.ok & a.duplicated('sol_sympy'))
    a.to_csv(f'{ROOT}/data_norm/all_train.csv', index=False, encoding='utf-8')
    print(a.groupby('type').agg(n=('ok', 'size'), ok=('ok', 'sum'), dup=('dup', 'sum')))
    print(a[~a.ok].reason.str.slice(0, 40).value_counts().head(10))
    g = a[a.ok & ~a.dup]
    dev = pd.concat([t.sample(50, random_state=0) for _, t in g.groupby('type')])
    dev = dev.sort_values(['type', 'src_row'])
    pool = g.drop(dev.index)
    cols = ['src_row', 'type', 'equation', 'answer']
    dev[cols].to_csv(f'{ROOT}/data_norm/dev.csv', index=False, encoding='utf-8')
    pool[cols].to_csv(f'{ROOT}/data_norm/pool.csv', index=False, encoding='utf-8')
    print('dev', dev.type.value_counts().to_dict(), 'pool', pool.type.value_counts().to_dict())


if __name__ == '__main__':
    main()
