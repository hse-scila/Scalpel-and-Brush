"""Baseline accuracy of the unedited model on GoEmotions (our instrument).

Usage: python scripts/23_cls_baseline.py --split dev|test|holdout [--variant base|defs|shots] [--model DIR]
Variants (prompt control for the brush on classification):
  base   the standard instruction (cls/evalcls.py)
  defs   + one-line definitions of the 7 classes
  shots  defs + one short example per class taken from pool
Output: dev -> runs/cls/<model>_<split>_<variant>/ ; test/holdout -> ../WSP_heldout/cls/runs/<model>_<split>_<variant>/
"""
import os, sys, json, argparse, time
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cls.evalcls import load_model, classify, score, INSTRUCTION, MODEL_DIR, CLASSES

HELD = os.path.join(os.path.dirname(ROOT), 'WSP_heldout', 'cls')
DEFS = (' Definitions: anger = annoyance, disapproval, rage; disgust = revulsion, contempt; fear = worry, nervousness, '
        'fright; joy = happiness, amusement, gratitude, love, admiration, optimism, approval; sadness = grief, '
        'disappointment, remorse; surprise = amazement, confusion, curiosity, realization; neutral = no clear emotion.')


def shots():
    p = pd.read_csv(os.path.join(ROOT, 'data_cls', 'pool.csv'))
    ex = []
    for c in CLASSES:
        s = p[p.label == c]
        s = s[s.text.str.split().str.len().between(5, 14)].iloc[0]
        ex.append(f'"{s.text}" -> {c}')
    return ' Examples: ' + '; '.join(ex) + '.'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['dev', 'test', 'holdout'], required=True)
    ap.add_argument('--variant', choices=['base', 'defs', 'shots'], default='base')
    ap.add_argument('--model', default=MODEL_DIR)
    a = ap.parse_args()
    instr = {'base': INSTRUCTION, 'defs': INSTRUCTION + DEFS, 'shots': INSTRUCTION + DEFS + shots()}[a.variant]
    src = os.path.join(ROOT, 'data_cls', 'dev.csv') if a.split == 'dev' else os.path.join(HELD, a.split + '.csv')
    df = pd.read_csv(src)
    name = os.path.basename(os.path.normpath(a.model))
    tag = f'{name}_{a.split}_{a.variant}'
    out = os.path.join(ROOT, 'runs', 'cls', tag) if a.split == 'dev' else os.path.join(HELD, 'runs', tag)
    os.makedirs(out, exist_ok=True)
    model, tok = load_model(a.model)
    t0 = time.time()
    answers, constrained, mass = classify(model, tok, df.text.tolist(), instruction=instr)
    it, summ = score(df, answers, constrained, mass)
    summ.update(split=a.split, variant=a.variant, model=a.model, n=len(df), seconds=round(time.time() - t0), instruction=instr)
    it.to_csv(os.path.join(out, 'predictions.csv'), index=False, encoding='utf-8')
    json.dump(summ, open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps({k: summ[k] for k in ['acc', 'answer_is_label', 'acc_constrained', 'label_mass', 'per_class', 'pred_counts', 'top_other', 'seconds']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
