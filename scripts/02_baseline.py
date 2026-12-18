"""Baseline (unedited model) on dev -> runs/baseline/{generations.jsonl,summary.json}."""
import os, sys, time, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.evalcore import load_model, score_dev, save

out = os.path.join(ROOT, 'runs', sys.argv[1] if len(sys.argv) > 1 else 'baseline')
t0 = time.time()
model, tok = load_model()
items, summary = score_dev(model, tok)
save(out, items, summary, dict(seconds=round(time.time() - t0)))
print(json.dumps(summary, indent=1), f'{time.time() - t0:.0f}s')
