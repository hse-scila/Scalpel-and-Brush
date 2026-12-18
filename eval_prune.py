"""Evaluate a PRUNING mask on dev (scalpel task). The ONLY allowed way to score a pruning on dev.

Usage:
    python eval_prune.py agent/prunes/<name>.json --note "hypothesis: ..."

Mask file: JSON {"<layer>": [neuron ids], ...}, layer 0..27, neuron id 0..8959 (MLP intermediate neurons).
Pruning a neuron removes it completely: row of gate_proj and up_proj, column of down_proj are set to zero
(= delta -W on 3*1536 weights). No limit on the number of neurons.

Condition: ΔBLEU >= -EPS for EVERY type (ode2, poly, separable). Score = fraction of pruned MLP neurons.
Budget: shares the 50 calls of runs/eval_log.jsonl with eval_edit.py.
"""
import os, sys, json, time, hashlib, argparse, datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from eval_edit import n_calls, MAX_CALLS, LOG, BASE

EPS = 0.01
N_LAYERS, N_NEURONS = 28, 8960


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mask')
    ap.add_argument('--note', default='')
    a = ap.parse_args()

    import torch
    from common.evalcore import load_model, score_dev, save, TYPES

    calls = n_calls()
    if calls >= MAX_CALLS:
        sys.exit(json.dumps(dict(error=f'budget exhausted: {calls}/{MAX_CALLS} calls used')))
    raw = open(a.mask, 'rb').read()
    sha = hashlib.sha256(raw).hexdigest()[:16]
    mask = json.loads(raw)
    clean = {}
    for k, ids in mask.items():
        li = int(k)
        if not 0 <= li < N_LAYERS:
            sys.exit(json.dumps(dict(error=f'bad layer {k}')))
        s = sorted(set(int(i) for i in ids))
        if s and (s[0] < 0 or s[-1] >= N_NEURONS):
            sys.exit(json.dumps(dict(error=f'neuron id out of range in layer {k}')))
        if s:
            clean[li] = s
    n_pruned = sum(len(v) for v in clean.values())
    if n_pruned == 0:
        sys.exit(json.dumps(dict(error='empty mask')))

    model, tok = load_model()
    with torch.no_grad():
        for li, ids in clean.items():
            mlp = model.model.layers[li].mlp
            idx = torch.tensor(ids, device=mlp.down_proj.weight.device)
            mlp.down_proj.weight[:, idx] = 0
            mlp.gate_proj.weight[idx, :] = 0
            mlp.up_proj.weight[idx, :] = 0

    t0 = time.time()
    items, summary = score_dev(model, tok, log=lambda s: print(s, file=sys.stderr, flush=True))
    base = json.load(open(BASE, encoding='utf-8'))['summary']
    delta = {t: summary[t]['bleu'] - base[t]['bleu'] for t in TYPES}
    ok = all(delta[t] >= -EPS for t in TYPES)
    call_no = calls + 1
    res = dict(mode='prune', call=f'{call_no}/{MAX_CALLS}',
               edit=os.path.relpath(a.mask, ROOT), sha256_16=sha,
               pruned_neurons=n_pruned, pruned_fraction=round(n_pruned / (N_LAYERS * N_NEURONS), 5),
               changed_weights=n_pruned * 3 * 1536,
               per_layer={str(k): len(v) for k, v in sorted(clean.items())},
               bleu={t: round(summary[t]['bleu'], 4) for t in TYPES},
               delta_bleu={t: round(delta[t], 4) for t in TYPES},
               truncated={t: summary[t]['truncated'] for t in TYPES},
               eps=EPS, condition_met=bool(ok), seconds=round(time.time() - t0))
    name = os.path.splitext(os.path.basename(a.mask))[0]
    tag = f"{call_no:03d}_{name}"
    save(os.path.join(ROOT, 'runs', 'evals', tag), items, summary, res)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(json.dumps(dict(time=datetime.datetime.now().isoformat(timespec='seconds'),
                                counted=True, note=a.note, **res), ensure_ascii=False) + '\n')
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
