"""Remote half of eval_cls_prune.py (scalpel on emotions). Runs from the project root on the machine that has the required local model and data.

Usage: python scripts/24_cls_prune_remote.py <mask.json> <out_dir>
Loads Qwen2.5-Math-1.5B-Instruct, zeroes the masked MLP neurons (gate_proj row, up_proj row, down_proj column),
classifies the local development split, writes predictions.csv and summary.json to out_dir, and prints the summary.
"""
import os, sys, json, time
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cls.evalcls import load_model, classify, score

mask_path, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
mask = {int(k): sorted(set(int(i) for i in v)) for k, v in json.load(open(mask_path)).items() if v}
model, tok = load_model(os.path.join(ROOT, 'models', 'Qwen2.5-Math-1.5B-Instruct'))
with torch.no_grad():
    for li, ids in mask.items():
        mlp = model.model.layers[li].mlp
        idx = torch.tensor(ids, device=mlp.down_proj.weight.device)
        mlp.down_proj.weight[:, idx] = 0; mlp.gate_proj.weight[idx, :] = 0; mlp.up_proj.weight[idx, :] = 0
t0 = time.time()
df = pd.read_csv(os.path.join(ROOT, 'data_cls', 'dev.csv'))
answers, constrained, mass = classify(model, tok, df.text.tolist())
it, summ = score(df, answers, constrained, mass)
summ['seconds'] = round(time.time() - t0)
it.to_csv(os.path.join(out, 'predictions.csv'), index=False, encoding='utf-8')
json.dump(summ, open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('RESULT ' + json.dumps(summ, ensure_ascii=False))

