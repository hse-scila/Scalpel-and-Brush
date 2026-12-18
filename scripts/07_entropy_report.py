"""Report: Rényi entropy shifts of edits vs base, and their relation to ΔBLEU / correctness (hidden data).

Reads ../WSP_heldout/entropy/<tag>/*_items.jsonl, ../WSP_heldout/correctness/<tag>_items.jsonl.
Usage: python scripts/07_entropy_report.py e001 e002 e003 rcol_s0 ...
"""
import os, sys, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HO = os.path.join(os.path.dirname(ROOT), 'WSP_heldout')
QS = ['0.5', '1.0', '2.0', 'inf']
QALL = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, float('inf')]
QI = [QALL.index(float(q)) for q in QS]
CORR_TAG = {'e001': 'e001', 'e002': 'e002', 'e003': 'e003'}


def items(tag, s):
    p = os.path.join(HO, 'entropy', tag, f'{s}_items.jsonl')
    return pd.read_json(p, lines=True) if os.path.exists(p) else None


def corr(tag):
    p = os.path.join(HO, 'correctness', f'{CORR_TAG.get(tag, tag)}_items.jsonl')
    return pd.read_json(p, lines=True) if os.path.exists(p) else None


def part_mean(df, part, ty):
    v = [x for x in df[df.type == ty][part] if isinstance(x, list)]
    return np.mean(v, 0)[QI] if v else np.full(len(QI), np.nan)


def main():
    tags = sys.argv[1:]
    base = {s: items('base', s) for s in ('own', 'base', 'ref')}
    cb = corr('base')
    rows = []
    for tag in tags:
        for s in ('own', 'base', 'ref'):
            it = items(tag, s)
            if it is None:
                continue
            for ty in ('ode2', 'poly', 'separable'):
                for part in ('all', 'answer'):
                    h, h0 = part_mean(it, part, ty), part_mean(base[s], part, ty)
                    rows.append(dict(tag=tag, set=s, type=ty, part=part,
                                     **{f'H{q}': round(float(a), 4) for q, a in zip(QS, h)},
                                     **{f'dH{q}': round(float(a - b), 4) for q, a, b in zip(QS, h, h0)}))
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    print(df[df.part == 'all'].drop(columns='part').to_string(index=False))
    print('\nanswer span:')
    print(df[df.part == 'answer'].drop(columns='part').to_string(index=False))
    # per-item: ΔH on own generations (Shannon, all) vs ΔBLEU and correctness change, ode2
    print('\nper-item (ode2): corr of ΔH1(own,all) with ΔBLEU; ΔH by correctness flip')
    i1 = QALL.index(1.0)
    for tag in tags:
        it, c = items(tag, 'own'), corr(tag)
        if it is None or c is None:
            continue
        m = pd.DataFrame(dict(type=it.type, dH=[a[i1] - b[i1] for a, b in zip(it['all'], base['own']['all'])],
                              dB=c.bleu - cb.bleu, c0=cb.correct, c1=c.correct))
        m = m[m.type == 'ode2']
        flip = m.groupby([m.c0, m.c1]).dH.agg(['mean', 'count']).round(4)
        print(tag, 'spearman ΔH~ΔBLEU =', round(m.dH.corr(m.dB, method='spearman'), 3))
        print(flip.to_string())
    out = os.path.join(HO, 'entropy', 'report.csv')
    df.to_csv(out, index=False)
    print('->', out)


if __name__ == '__main__':
    main()
