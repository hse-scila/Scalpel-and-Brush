"""Layer-removal baselines on pool (our instrument, hidden from the agent).

On the base model's own greedy pool generations (runs/pool_base.jsonl), teacher forcing on prompt + last CTX tokens:
  bi[l]     Block Influence (ShortGPT): 1 - mean_t cos(h_in, h_out) of decoder block l
  dnll[l]   increase of own-generation NLL per token when block l alone is skipped
Then writes layer-drop specs for eval_layers.py to ours/axes/:
  single_L<l>.json   six single layers with the smallest dnll
  bi_<n>.json        n = 2,3,4 blocks with the smallest bi (ShortGPT rule)
  dnll_<n>.json      n = 2,3,4 blocks with the smallest single-layer dnll
Output: ours/layers/scan.json
"""
import os, sys, json
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.evalcore import load_model
from common.prompts import chat_prompt

CTX = 700
OUT = os.path.join(ROOT, 'ours', 'layers')
AXES = os.path.join(ROOT, 'ours', 'axes')


@torch.no_grad()
def main():
    model, tok = load_model()
    layers = model.model.layers
    L = len(layers)
    items = [json.loads(x) for x in open(os.path.join(ROOT, 'runs', 'pool_base.jsonl'), encoding='utf-8')]
    seqs = []
    for it in items:
        p = tok(chat_prompt(tok, it['equation']), add_special_tokens=False)['input_ids']
        c = tok(it['text'], add_special_tokens=False)['input_ids'][-CTX:]
        seqs.append((p, c))

    io = {}
    def hook(i):
        def f(mod, args, kwargs, out):
            h_in = args[0] if args else kwargs['hidden_states']
            h_out = out[0] if isinstance(out, tuple) else out
            io[i] = torch.nn.functional.cosine_similarity(h_in[0].float(), h_out[0].float(), dim=-1)
        return f

    def nll(p, c):
        ids = torch.tensor([p + c], device='cuda')
        lp = torch.log_softmax(model(input_ids=ids).logits[0, :-1].float(), -1)
        lp = lp.gather(-1, ids[0, 1:, None])[:, 0]
        return float(-lp[len(p) - 1:].mean())

    hs = [l.register_forward_hook(hook(i), with_kwargs=True) for i, l in enumerate(layers)]
    bi = np.zeros(L); base = []
    for p, c in seqs:
        base.append(nll(p, c))
        s = len(p)
        for i in range(L):
            bi[i] += float(1 - io[i][s:].mean())
        io.clear()
    for h in hs:
        h.remove()
    bi /= len(seqs)
    base = np.array(base)
    print('base nll', base.mean(), flush=True)

    dnll = np.zeros(L)
    for i in range(L):
        orig = layers[i].forward
        layers[i].forward = lambda hidden_states, *a, **k: hidden_states
        dnll[i] = float(np.mean([nll(p, c) for p, c in seqs]) - base.mean())
        layers[i].forward = orig
        print(f'layer {i}: bi={bi[i]:.4f} dnll={dnll[i]:+.4f}', flush=True)

    os.makedirs(OUT, exist_ok=True); os.makedirs(AXES, exist_ok=True)
    json.dump(dict(bi=bi.tolist(), dnll=dnll.tolist(), base_nll=float(base.mean())),
              open(os.path.join(OUT, 'scan.json'), 'w'), indent=1)
    by_dnll = [int(i) for i in np.argsort(dnll)]
    by_bi = [int(i) for i in np.argsort(bi)]
    specs = {f'single_L{l}': [l] for l in by_dnll[:6]}
    for n in (2, 3, 4):
        specs[f'bi_{n}'] = sorted(by_bi[:n])
        specs[f'dnll_{n}'] = sorted(by_dnll[:n])
    for k, v in specs.items():
        json.dump(dict(drop=v, edit=None), open(os.path.join(AXES, f'{k}.json'), 'w'))
    print('specs', specs)


if __name__ == '__main__':
    main()
