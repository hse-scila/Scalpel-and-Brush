r"""Rewrite the holdout SEPARABLE references into the dev/test style and re-score BLEU separable on holdout.

Why: in dev/test (and pool) separable references are written by the data generator in its own style
(`\arctg(2 \cdot x) \cdot \frac{1}{\arccos(x)}-...+C`), while holdout_test_450.xlsx has the same kind of solutions
printed by sympy (`\frac{\operatorname{atan}{\left(2 x \right)}}{\operatorname{acos}{\left(x \right)}}`, log(2x) expanded
into log(x)+log(2)). Decided by the user on 2026-11-09: bring holdout separable to the dev/test style.
The original file is NOT modified; new references go to ../WSP_heldout/holdout_test_450_sepstyle.{xlsx,csv}.
No new generations: BLEU is recomputed from saved holdout generations (holdout_runs, holdout_runs_home).

Checks: (1) every converted reference equals the original mathematically (sympy, up to the constant C);
(2) fidelity of the printer on dev/pool: parse a dev-style reference, print it back, compare with the original text.
"""
import os, sys, json, glob
import numpy as np, pandas as pd, sympy as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.latex_sympy import parse, x
from common.bleu import bleu, strip_ref

H = os.path.join(ROOT, '..', 'WSP_heldout')
FN = {sp.sin: r'\sin', sp.cos: r'\cos', sp.tan: r'\tg', sp.cot: r'\ctg', sp.asin: r'\arcsin', sp.acos: r'\arccos',
      sp.atan: r'\arctg', sp.acot: r'\arcctg', sp.log: r'\ln'}
C = sp.Symbol('C')


def arg(a):
    """x -> 'x', 2*x -> '2 \\cdot x'"""
    c, rest = a.as_coeff_Mul()
    if rest == x and c == 1:
        return 'x'
    if rest == x:
        return f'{sp.latex(c)} \\cdot x'
    return sp.latex(a)


def atom(f):
    if f == x:
        return 'x'
    if f.is_Pow and f.base == x:
        return f'x^{{{f.exp}}}'
    if isinstance(f, sp.exp):
        return f'e^{{{arg(f.args[0])}}}'
    if f.func in FN:
        return f'{FN[f.func]}({arg(f.args[0])})'
    if f.is_Pow and f.exp.is_Integer and f.exp > 0:
        return f'{atom(f.base)}^{{{f.exp}}}'
    if f.is_Add:  # log(x) + log(2) inside a denominator
        g = sp.logcombine(f, force=True)
        if isinstance(g, sp.log):
            return atom(g)
    raise ValueError(f'unknown atom {f}')


def term(t):
    c, rest = t.as_coeff_Mul()
    num, den = [], []
    for f in sp.Mul.make_args(rest):
        if f.is_Pow and f.exp.is_negative:
            den.append(f.base ** (-f.exp))
        elif isinstance(f, sp.exp) and f.args[0].could_extract_minus_sign():  # e^{-x} is written 1/e^{x} in dev
            den.append(sp.exp(-f.args[0], evaluate=False))
        else:
            num.append(f)
    parts = [atom(f) for f in num] + [f'\\frac{{1}}{{{atom(d)}}}' for d in den]
    if abs(c) != 1:
        parts.insert(0, sp.latex(abs(c)))
    return (c < 0), ' \\cdot '.join(parts)


def regroup_logs(e):
    """log(x)*A + log(2)*A -> log(2x)*A (sympy expands log(2x) when printing the holdout references)."""
    e = sp.expand(e)
    acc, other = {}, []
    for t in sp.Add.make_args(e):
        logs = [f for f in sp.Mul.make_args(t) if isinstance(f, sp.log)]
        if len(logs) == 1 and logs[0].args[0] in (x, sp.Integer(2)):
            cof = sp.simplify(t / logs[0])
            acc[cof] = acc.get(cof, 0) + logs[0]
        else:
            other.append(t)
    for cof, lg in acc.items():
        other.append(cof * sp.logcombine(lg, force=True))
    return other


def to_dev_style(expr):
    terms = regroup_logs(expr)
    terms.sort(key=lambda t: bool(t.as_coeff_Mul()[0] < 0))  # dev references start with a positive term
    out = ''
    for k, t in enumerate(terms):
        neg, s = term(t)
        out += ('-' if neg else ('' if k == 0 else '+')) + s
    return 'y=' + out + '+C'


def sol(ref):
    """parse 'y=...+C' (any style) to a sympy expression without C"""
    e = parse(strip_ref(ref))
    return sp.expand(e.subs({s: 0 for s in e.free_symbols if s != x}))


def same(a, b):
    d = sp.simplify(sp.expand_log(a - b, force=True))
    if d == 0:
        return True
    pts = [0.13, 0.27, 0.41]
    return all(abs(complex(d.subs(x, p).evalf())) < 1e-9 for p in pts)


def main():
    # (2) fidelity on dev+pool separable: dev-style text -> sympy -> our printer -> compare
    dp = pd.concat([pd.read_csv(os.path.join(ROOT, 'data_norm', f)) for f in ('dev.csv', 'pool.csv')])
    dp = dp[dp.type == 'separable']
    fid = []
    for r in dp.answer:
        try:
            fid.append(bleu(strip_ref(to_dev_style(sol(r))), r))
        except Exception as ex:
            fid.append(np.nan)
    fid = np.array(fid)
    print(f'printer fidelity on dev+pool separable (n={len(fid)}): BLEU(ours, original) mean {np.nanmean(fid):.3f}, '
          f'exact {np.mean(fid > 0.999):.0%}, failed {np.isnan(fid).sum()}')

    # (1) convert holdout separable
    h = pd.read_excel(os.path.join(H, 'holdout_test_450.xlsx'))
    new, bad = [], 0
    for _, r in h.iterrows():
        if r.type_eq != 'separable':
            new.append(r.true_answer); continue
        e = sol(r.true_answer); s = to_dev_style(e)
        if not same(sol(s), e):
            bad += 1; print('MISMATCH', r.true_answer, '->', s)
        new.append(s)
    h2 = h.copy(); h2['true_answer'] = new; h2['true_answer_sympy_style'] = h.true_answer
    h2.to_excel(os.path.join(H, 'holdout_test_450_sepstyle.xlsx'), index=False)
    h2.to_csv(os.path.join(H, 'holdout_test_450_sepstyle.csv'), index=False)
    print(f'holdout separable converted: {(h.type_eq == "separable").sum()}, math mismatches: {bad}')
    for a, b in list(zip(h.true_answer[h.type_eq == 'separable'], h2.true_answer[h.type_eq == 'separable']))[:5]:
        print('  ', a, '\n->', b)

    # (3) re-score BLEU separable on saved holdout generations (rows are in holdout file order)
    ref = dict(zip(h.equation, h2.true_answer))
    out = {}
    for sub in ('holdout_runs', 'holdout_runs_home'):
        for f in sorted(glob.glob(os.path.join(H, sub, '*', 'generations.jsonl'))):
            g = pd.read_json(f, lines=True); g = g[g.type == 'separable']
            nb = np.array([bleu(p if isinstance(p, str) else '', ref[e]) for p, e in zip(g.pred, g.equation)])
            out[(sub, os.path.basename(os.path.dirname(f)))] = (g.bleu.values, nb)
    rng = np.random.default_rng(0); rows = []
    for sub in ('holdout_runs', 'holdout_runs_home'):
        b_old, b_new = out[(sub, 'base')]
        for (s2, tag), (o, n) in out.items():
            if s2 != sub:
                continue
            d = n - b_new; boot = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            rows.append(dict(machine='laptop' if sub == 'holdout_runs' else 'home', tag=tag, sep_bleu_old=o.mean(),
                             sep_d_old=(o - b_old).mean(), sep_bleu_new=n.mean(), sep_d_new=d.mean(), lo=lo, hi=hi))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(H, 'holdout_sepstyle_report.csv'), index=False)
    for _, r in df.iterrows():
        print(f"{r.machine:6s} {r.tag:11s} sep BLEU old {r.sep_bleu_old:.3f} ({r.sep_d_old:+.4f})  ->  new {r.sep_bleu_new:.3f} "
              f"({r.sep_d_new:+.4f} [{r.lo:+.3f},{r.hi:+.3f}])")


if __name__ == '__main__':
    main()
