"""Shared neuron-importance scale for all MLP neurons (28 x 8960) on pool (our baseline instrument).

On the base model's own greedy pool generations (runs/pool_base.jsonl, 150 tasks), teacher forcing on
prompt + last CTX tokens of the generation:
  act        mean |a_i| over generated positions (a = input of down_proj)
  wanda      act * ||W_down[:, i]||
  taylor_own |sum_t a_i g_i| / T, g = dNLL(own generation)/da   -> what pruning must keep
  taylor_ref sum_t a_i g_i / T,  g = dNLL(reference answer in \\boxed{})/da (signed;
             > 0 means zeroing the neuron lowers the reference loss, first order)  -> what repair can use
Scores are averaged over tasks, separately per type and overall.
Output: ours/importance/scores.npz (keys <score>_<type|all>, shape [28, 8960]).
"""
import os, sys, json
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common.evalcore import load_model
from common.prompts import chat_prompt
from common.bleu import strip_ref, preprocess_math_text

CTX = 700
OUT = os.path.join(ROOT, 'ours', 'importance')


def main():
    model, tok = load_model()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.layers
    L, N = len(layers), layers[0].mlp.down_proj.weight.shape[1]
    colnorm = torch.stack([l.mlp.down_proj.weight.float().norm(dim=0) for l in layers]).cpu().numpy()
    acts = {}

    def hook(i):
        def f(mod, inp):
            a = inp[0]
            a.retain_grad()
            acts[i] = a
        return f
    hs = [l.mlp.down_proj.register_forward_pre_hook(hook(i)) for i, l in enumerate(layers)]

    items = [json.loads(x) for x in open(os.path.join(ROOT, 'runs', 'pool_base.jsonl'), encoding='utf-8')]
    keys = ['act', 'taylor_own', 'taylor_ref']
    acc = {(k, t): np.zeros((L, N)) for k in keys for t in ('ode2', 'poly', 'separable', 'all')}
    cnt = {t: 0 for t in ('ode2', 'poly', 'separable', 'all')}

    def run(prompt_ids, cont_ids, loss_from):
        ids = torch.tensor([prompt_ids + cont_ids], device='cuda')
        emb = model.model.embed_tokens(ids).detach().requires_grad_(True)
        logits = model(inputs_embeds=emb).logits[0].float()
        tgt = ids[0, 1:]
        lp = torch.log_softmax(logits[:-1], -1).gather(-1, tgt[:, None])[:, 0]
        start = len(prompt_ids) - 1 + loss_from
        loss = -lp[start:].mean()
        loss.backward()
        s = len(prompt_ids)  # generated positions only
        A = torch.stack([acts[i][0, s:].detach().float() for i in range(L)])          # [L, T, N]
        G = torch.stack([acts[i].grad[0, s:].float() for i in range(L)])
        out = (A.abs().mean(1).cpu().numpy(), (A * G).sum(1).cpu().numpy() / A.shape[1])
        acts.clear(); model.zero_grad(set_to_none=True)
        return out

    for k, it in enumerate(items):
        p_ids = tok(chat_prompt(tok, it['equation']), add_special_tokens=False)['input_ids']
        text = it['text']
        # own: tail of own generation (includes its boxed answer)
        own = tok(text, add_special_tokens=False)['input_ids'][-CTX:]
        act, tay_own = run(p_ids, own, 0)
        # ref: own CoT up to the last \boxed{, then the reference answer
        b = text.rfind('\\boxed{')
        cot = text[:b] if b >= 0 else text
        cot_ids = tok(cot + '\\boxed{', add_special_tokens=False)['input_ids'][-CTX:]
        ref_ids = tok(strip_ref(preprocess_math_text(it['answer'])) + '}', add_special_tokens=False)['input_ids']
        _, tay_ref = run(p_ids, cot_ids + ref_ids, len(cot_ids))
        for t in (it['type'], 'all'):
            acc[('act', t)] += act; acc[('taylor_own', t)] += np.abs(tay_own); acc[('taylor_ref', t)] += tay_ref
            cnt[t] += 1
        if k % 10 == 0:
            print(f'{k}/{len(items)}', flush=True)
    for h in hs:
        h.remove()
    os.makedirs(OUT, exist_ok=True)
    res = {f'{kk}_{t}': (v / cnt[t]).astype(np.float32) for (kk, t), v in acc.items()}
    for t in cnt:
        res[f'wanda_{t}'] = (res[f'act_{t}'] * colnorm).astype(np.float32)
    res['colnorm'] = colnorm.astype(np.float32)
    np.savez_compressed(os.path.join(OUT, 'scores.npz'), **res)
    print('saved', sorted(res))


if __name__ == '__main__':
    main()
