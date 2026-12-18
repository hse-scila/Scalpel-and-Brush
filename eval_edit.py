"""Evaluate a weight edit on dev. The ONLY allowed way to score an edit on dev.

Usage:
    python eval_edit.py agent/edits/<name>.safetensors --note "hypothesis: ..."

Edit file: safetensors dict {parameter_name: delta}, delta has the parameter's shape; changed weights =
nonzero entries of delta. Parameter names = model.named_parameters() of Qwen2.5-Math-1.5B-Instruct
(e.g. model.layers.15.mlp.down_proj.weight). Applied as W_new = bf16(fp32(W) + fp32(delta)).

Limits: <= 131072 changed weights in total; 50 calls (counted in runs/eval_log.jsonl, do not edit it).
Prints JSON: BLEU per type, delta vs baseline, condition ode2 up & poly/separable not worse.
"""
import os, sys, json, time, hashlib, argparse, datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
MAX_CHANGED = 131072
MAX_CALLS = 50
LOG = os.path.join(ROOT, 'runs', 'eval_log.jsonl')
BASE = os.path.join(ROOT, 'runs', 'baseline', 'summary.json')
TOL = 0.0   # zero edit reproduces baseline exactly (scripts/03_check_eval.py), so no tolerance needed


def n_calls():
    if not os.path.exists(LOG):
        return 0
    with open(LOG, encoding='utf-8') as f:
        return sum(1 for ln in f if ln.strip() and json.loads(ln).get('counted', True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('edit')
    ap.add_argument('--note', default='')
    a = ap.parse_args()

    import torch
    from safetensors.torch import load_file
    from common.evalcore import load_model, score_dev, save, TYPES

    calls = n_calls()
    if calls >= MAX_CALLS:
        sys.exit(json.dumps(dict(error=f'budget exhausted: {calls}/{MAX_CALLS} calls used')))
    raw = open(a.edit, 'rb').read()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    deltas = load_file(a.edit)

    model, tok = load_model()
    params = dict(model.named_parameters())
    changed, effective, per_param = 0, 0, {}
    for name, d in deltas.items():
        if name not in params:
            sys.exit(json.dumps(dict(error=f'unknown parameter {name}')))
        p = params[name]
        if tuple(d.shape) != tuple(p.shape):
            sys.exit(json.dumps(dict(error=f'shape {tuple(d.shape)} != {tuple(p.shape)} for {name}')))
        nz = int((d != 0).sum())
        changed += nz
        per_param[name] = nz
    if changed > MAX_CHANGED:
        sys.exit(json.dumps(dict(error=f'{changed} changed weights > limit {MAX_CHANGED}')))
    if changed == 0:
        sys.exit(json.dumps(dict(error='empty edit')))
    with torch.no_grad():
        for name, d in deltas.items():
            p = params[name]
            new = (p.float() + d.to(p.device).float()).to(p.dtype)
            effective += int((new != p).sum())
            p.copy_(new)

    t0 = time.time()
    items, summary = score_dev(model, tok, log=lambda s: print(s, file=sys.stderr, flush=True))
    base = json.load(open(BASE, encoding='utf-8'))['summary']
    delta = {t: summary[t]['bleu'] - base[t]['bleu'] for t in TYPES}
    ok = delta['ode2'] > 0 and delta['poly'] >= -TOL and delta['separable'] >= -TOL
    call_no = calls + 1
    res = dict(call=f'{call_no}/{MAX_CALLS}',
               edit=os.path.relpath(a.edit, ROOT), sha256_16=sha, changed_weights=changed,
               effective_changed_bf16=effective, per_param=per_param,
               bleu={t: round(summary[t]['bleu'], 4) for t in TYPES},
               delta_bleu={t: round(delta[t], 4) for t in TYPES},
               truncated={t: summary[t]['truncated'] for t in TYPES},
               condition_met=bool(ok), seconds=round(time.time() - t0))
    tag = f"{call_no:03d}_{os.path.splitext(os.path.basename(a.edit))[0]}"
    save(os.path.join(ROOT, 'runs', 'evals', tag), items, summary, res)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(json.dumps(dict(time=datetime.datetime.now().isoformat(timespec='seconds'),
                                counted=True, note=a.note, **res), ensure_ascii=False) + '\n')
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
