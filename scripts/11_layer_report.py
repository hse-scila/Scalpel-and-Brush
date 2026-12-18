"""Report of layer-removal baselines computed on the home PC (ours/layers_home).
ΔBLEU is relative to the home zero run (generation on that machine differs from the laptop baseline)."""
import os, json, ntpath

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = os.path.join(ROOT, 'ours', 'layers_home')
CORR = os.path.join(ROOT, '..', 'WSP_heldout', 'correctness')

sc = json.load(open(os.path.join(H, 'layers', 'scan.json')))
print('layer  BI     dNLL')
for i, (b, d) in enumerate(zip(sc['bi'], sc['dnll'])):
    print(f'{i:5d}  {b:.3f}  {d:+.3f}')
logs = {}
for l in open(os.path.join(H, 'eval_log_home.jsonl'), encoding='utf-8'):
    r = json.loads(l)
    logs[os.path.splitext(ntpath.basename(r['edit']))[0]] = r
z = logs['zero']['bleu']
cz = json.load(open(os.path.join(CORR, 'l_zero.json')))
print('home zero', z, {t: cz[t]['correct'] for t in ('ode2', 'poly')})
rows = []
for k, r in logs.items():
    if k == 'zero':
        continue
    c = json.load(open(os.path.join(CORR, f'l_{k}.json')))
    d = {t: r['bleu'][t] - z[t] for t in z}
    rows.append((len(r['dropped_layers']), k, r['dropped_layers'], d, c, r.get('params_removed_fraction'), r['bleu']))
for n, k, L, d, c, pr, b in sorted(rows):
    ok = all(v >= -0.01 for v in d.values())
    print(f"{k:16s} {str(L):18s} bleu {b['ode2']:.3f}/{b['poly']:.3f}/{b['separable']:.3f}  "
          f"d {d['ode2']:+.3f}/{d['poly']:+.3f}/{d['separable']:+.3f}  ok={ok}  "
          f"corr {c['ode2']['correct']:.2f}/{c['poly']['correct']:.2f}  removed {pr}")
