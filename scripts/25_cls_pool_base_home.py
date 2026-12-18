"""Base answers of the unedited model on pool, computed on the HOME computer (the scalpel's evaluation machine).
Usage (from the project root): python scripts/25_cls_pool_base_home.py <out.csv>"""
import os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cls.evalcls import load_model, classify, score
df = pd.read_csv(os.path.join(ROOT, 'data_cls', 'pool.csv'))
m, t = load_model(os.path.join(ROOT, 'models', 'Qwen2.5-Math-1.5B-Instruct'))
a, c, ms = classify(m, t, df.text.tolist())
it, s = score(df, a, c, ms)
it.to_csv(sys.argv[1], index=False, encoding='utf-8')
print('pool f1', s['f1'], 'f1_constrained', s['f1_constrained'], 'acc_constrained', s['acc_constrained'])

