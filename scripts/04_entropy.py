"""Post-hoc Rényi entropy of the next-token distribution, by teacher forcing (forward passes only).

H_q(p) = log(sum_i p_i^q) / (1 - q);  q=1 -> Shannon;  q=inf -> -log max p.

For a model (base or base + alpha*edit) and dev, on three text sets:
  own   - the model's own greedy generations (= entropy during generation), from --gens
  base  - fixed baseline generations (runs/baseline), separates model change from trajectory change
  ref   - reference answer 'y = <ref>' right after the prompt
Per item: per-token H_q (npz) + means over reasoning / final answer (\\boxed{...} span) / all.

Output goes OUTSIDE the project (default ../WSP_heldout/entropy/<tag>) so the agent never sees it.

Usage:
  python scripts/04_entropy.py --tag base
  python scripts/04_entropy.py --tag e012 --edit agent/edits/x.safetensors --gens runs/evals/012_x --alpha 1.0
"""
import os, sys, json, argparse, re
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.evalcore import load_model, DEV
from common.prompts import chat_prompt
from common.bleu import strip_ref, preprocess_math_text

QS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, float('inf')]
CHUNK = 256


def renyi(logits):
    """logits [T, V] -> H [T, len(QS)] (nats)."""
    lp = torch.log_softmax(logits.float(), -1)
    out = []
    for q in QS:
        if q == 1.0:
            out.append(-(lp.exp() * lp).sum(-1))
        elif q == float('inf'):
            out.append(-lp.max(-1).values)
        else:
            out.append(torch.logsumexp(q * lp, -1) / (1 - q))
    return torch.stack(out, -1)


@torch.no_grad()
def token_entropy(model, tok, prompt, cont):
    """Entropy of the distributions that predict each token of `cont`; returns H [n_cont, Q], offsets."""
    p_ids = tok(prompt, add_special_tokens=False)['input_ids']
    c = tok(cont, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor([p_ids + c['input_ids']], device=model.device)
    h = model.model(input_ids=ids).last_hidden_state[0]          # [L, d]
    start = len(p_ids) - 1                                        # position predicting first cont token
    hs = h[start:start + len(c['input_ids'])]
    H = torch.cat([renyi(model.lm_head(hs[i:i + CHUNK])) for i in range(0, len(hs), CHUNK)])
    return H.cpu().numpy(), c['offset_mapping']


def boxed_span(text):
    k = text.rfind('\\boxed{')
    return (k, len(text)) if k >= 0 else None


def aggregate(H, offs, text):
    span = boxed_span(text)
    if span:
        ans = np.array([o[0] >= span[0] for o in offs])
    else:
        ans = np.zeros(len(offs), bool)
    agg = {'all': H.mean(0).tolist() if len(H) else None,
           'reasoning': H[~ans].mean(0).tolist() if (~ans).any() else None,
           'answer': H[ans].mean(0).tolist() if ans.any() else None}
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--edit')
    ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--gens', help='dir with generations.jsonl of this model (own set)')
    ap.add_argument('--sets', default='own,base,ref')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(ROOT), 'WSP_heldout', 'entropy'))
    a = ap.parse_args()

    model, tok = load_model()
    if a.edit:
        from safetensors.torch import load_file
        params = dict(model.named_parameters())
        with torch.no_grad():
            for n, d in load_file(a.edit).items():
                p = params[n]; p.copy_((p.float() + a.alpha * d.to(p.device).float()).to(p.dtype))
    dev = pd.read_csv(DEV)
    load = lambda d: [json.loads(l)['text'] for l in open(os.path.join(d, 'generations.jsonl'), encoding='utf-8')]
    texts = {'base': load(os.path.join(ROOT, 'runs', 'baseline')),
             'own': load(a.gens) if a.gens else (load(os.path.join(ROOT, 'runs', 'baseline')) if not a.edit else None),
             'ref': ['y = ' + strip_ref(preprocess_math_text(r)) for r in dev.answer]}
    out = os.path.join(a.out, a.tag); os.makedirs(out, exist_ok=True)
    summary = dict(tag=a.tag, edit=a.edit, alpha=a.alpha, qs=[str(q) for q in QS], sets={})
    for s in a.sets.split(','):
        if texts.get(s) is None:
            print('skip set', s); continue
        per, arrays = [], {}
        for i, (r, t) in enumerate(zip(dev.itertuples(), texts[s])):
            H, offs = token_entropy(model, tok, chat_prompt(tok, r.equation), t)
            arrays[f'i{i}'] = H.astype(np.float32)
            per.append(dict(src_row=int(r.src_row), type=r.type, n=len(H), **aggregate(H, offs, t)))
        np.savez_compressed(os.path.join(out, f'{s}.npz'), **arrays)
        pd.DataFrame(per).to_json(os.path.join(out, f'{s}_items.jsonl'), orient='records', lines=True)
        df = pd.DataFrame(per)
        summary['sets'][s] = {ty: {part: np.mean([v for v in df[df.type == ty][part] if v is not None], 0).tolist()
                                   for part in ('all', 'reasoning', 'answer')
                                   if any(v is not None for v in df[df.type == ty][part])}
                              for ty in ('ode2', 'poly', 'separable')}
        print(s, 'done', flush=True)
    json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
