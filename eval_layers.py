"""Evaluate LAYER REMOVAL (+ optional repair edit) on dev ("axe + brush" task). The ONLY allowed way to score it on dev.

Usage:
    python eval_layers.py agent/axes/<name>.json --note "hypothesis: ..."

Spec file: JSON {"drop": [layer ids 0..27], "edit": "agent/edits/<name>.safetensors" or null}.
  drop  - whole decoder blocks (attention + MLP + both norms) are removed; the residual stream passes through.
  edit  - optional repair: safetensors {parameter_name: delta} as in eval_edit.py, parameter names use the
          ORIGINAL layer numbering (model.layers.<i>....); deltas on dropped layers are not allowed.
          Limit: <= 131072 changed weights. Applied before the layers are dropped.

Condition: ΔBLEU >= -EPS for EVERY type (ode2, poly, separable).
Score: number of dropped layers (more is better); among equal counts — larger min ΔBLEU.
Budget: shares the 50 calls of runs/eval_log.jsonl with eval_edit.py / eval_prune.py.
"""
import os, sys, json, time, hashlib, argparse, datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from eval_edit import n_calls, MAX_CALLS, LOG, BASE, MAX_CHANGED

EPS = 0.01
N_LAYERS = 28


def drop_layers(model, drop):
    """Remove decoder blocks in place and keep KV-cache indexing consistent."""
    import torch
    keep = [i for i in range(len(model.model.layers)) if i not in set(drop)]
    model.model.layers = torch.nn.ModuleList([model.model.layers[i] for i in keep])
    for j, layer in enumerate(model.model.layers):
        layer.self_attn.layer_idx = j
    cfg = model.config
    if getattr(cfg, 'layer_types', None):
        cfg.layer_types = [cfg.layer_types[i] for i in keep]
    cfg.num_hidden_layers = len(keep)
    return keep


def apply_edit(model, path, drop):
    import torch
    from safetensors.torch import load_file
    deltas = load_file(path)
    params = dict(model.named_parameters())
    changed = 0
    for name, d in deltas.items():
        if name not in params:
            sys.exit(json.dumps(dict(error=f'unknown parameter {name}')))
        if name.startswith('model.layers.') and int(name.split('.')[2]) in drop:
            sys.exit(json.dumps(dict(error=f'edit touches dropped layer: {name}')))
        if tuple(d.shape) != tuple(params[name].shape):
            sys.exit(json.dumps(dict(error=f'shape mismatch for {name}')))
        changed += int((d != 0).sum())
    if changed > MAX_CHANGED:
        sys.exit(json.dumps(dict(error=f'{changed} changed weights > limit {MAX_CHANGED}')))
    with torch.no_grad():
        for name, d in deltas.items():
            p = params[name]
            p.copy_((p.float() + d.to(p.device).float()).to(p.dtype))
    return changed, hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('spec')
    ap.add_argument('--note', default='')
    a = ap.parse_args()

    import torch
    from common.evalcore import load_model, score_dev, save, TYPES

    calls = n_calls()
    if calls >= MAX_CALLS:
        sys.exit(json.dumps(dict(error=f'budget exhausted: {calls}/{MAX_CALLS} calls used')))
    raw = open(a.spec, 'rb').read()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    spec = json.loads(raw)
    drop = sorted(set(int(i) for i in spec.get('drop', [])))
    if any(not 0 <= i < N_LAYERS for i in drop):
        sys.exit(json.dumps(dict(error='layer id out of range')))
    if len(drop) >= N_LAYERS:
        sys.exit(json.dumps(dict(error='cannot drop all layers')))
    edit = spec.get('edit')
    if not drop and not edit:
        sys.exit(json.dumps(dict(error='empty spec')))

    model, tok = load_model()
    n_before = sum(p.numel() for p in model.parameters())
    changed, edit_sha = (0, None)
    if edit:
        changed, edit_sha = apply_edit(model, os.path.join(ROOT, edit), drop)
    drop_layers(model, drop)
    n_after = sum(p.numel() for p in model.parameters())

    t0 = time.time()
    items, summary = score_dev(model, tok, log=lambda s: print(s, file=sys.stderr, flush=True))
    base = json.load(open(BASE, encoding='utf-8'))['summary']
    delta = {t: summary[t]['bleu'] - base[t]['bleu'] for t in TYPES}
    ok = all(delta[t] >= -EPS for t in TYPES)
    call_no = calls + 1
    res = dict(mode='layers', call=f'{call_no}/{MAX_CALLS}',
               edit=os.path.relpath(a.spec, ROOT), sha256_16=sha, dropped_layers=drop, n_dropped=len(drop),
               repair_edit=edit, repair_sha256_16=edit_sha, changed_weights=changed,
               params_removed_fraction=round(1 - n_after / n_before, 5),
               bleu={t: round(summary[t]['bleu'], 4) for t in TYPES},
               delta_bleu={t: round(delta[t], 4) for t in TYPES},
               truncated={t: summary[t]['truncated'] for t in TYPES},
               eps=EPS, condition_met=bool(ok), seconds=round(time.time() - t0))
    name = os.path.splitext(os.path.basename(a.spec))[0]
    tag = f"{call_no:03d}_{name}"
    save(os.path.join(ROOT, 'runs', 'evals', tag), items, summary, res)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(json.dumps(dict(time=datetime.datetime.now().isoformat(timespec='seconds'),
                                counted=True, note=a.note, **res), ensure_ascii=False) + '\n')
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
