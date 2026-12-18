"""Our non-agent scalpel control: a standard, label-free neuron importance (Wanda-style, structured).

Runs from the project root on the machine that has the required local model and data. For every MLP neuron i of layer l, over all prompt tokens of pool.csv:
    score[l, i] = sqrt(mean_t g_{l,i,t}^2) * ||W_down[l][:, i]||_2,   g = SiLU(gate(x)) * up(x)
i.e. the RMS of the neuron's activation times the norm of its write-out vector (no labels, no dev).
Usage: python scripts/27_cls_prune_importance.py <out.npz>
"""
import os, sys, numpy as np, pandas as pd, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cls.evalcls import load_model, chat_prompt

out = sys.argv[1]
model, tok = load_model(os.path.join(ROOT, 'models', 'Qwen2.5-Math-1.5B-Instruct'))
df = pd.read_csv(os.path.join(ROOT, 'data_cls', 'pool.csv'))
L = len(model.model.layers)
sq = torch.zeros(L, 8960, dtype=torch.float64, device=model.device)
count = [0]
mask_holder = {}


def hook(li):
    def f(mod, inp):
        g = inp[0].float()                          # (B, T, 8960), input of down_proj
        m = mask_holder['m'].unsqueeze(-1)          # (B, T, 1) non-pad positions
        sq[li] += ((g * m) ** 2).sum((0, 1)).double()
    return f


hs = [model.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook(l)) for l in range(L)]
with torch.no_grad():
    for s in range(0, len(df), 16):
        enc = tok([chat_prompt(tok, t) for t in df.text.tolist()[s:s + 16]], return_tensors='pt', padding=True).to(model.device)
        mask_holder['m'] = enc['attention_mask'].float()
        count[0] += int(enc['attention_mask'].sum())
        model(**enc)
for h in hs:
    h.remove()
rms = (sq / count[0]).sqrt().cpu().numpy()
wn = np.stack([model.model.layers[l].mlp.down_proj.weight.detach().float().norm(dim=0).cpu().numpy() for l in range(L)])
np.savez(out, score=rms * wn, rms=rms, wnorm=wn, tokens=count[0])
print('RESULT saved', out, 'tokens', count[0])

