"""Shared generation + BLEU scoring on dev. Used by scripts/02_baseline.py and eval_edit.py.

Determinism: greedy, fixed batch composition (dev order, BATCH), bf16 on one GPU.
A zero edit must reproduce the baseline exactly (checked in scripts/03_check_eval.py).
"""
import os, json, time
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import chat_prompt
from .bleu import extract_answer, bleu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, 'models', 'Qwen2.5-Math-1.5B-Instruct')
DEV = os.path.join(ROOT, 'data_norm', 'dev.csv')
MAX_NEW_TOKENS = 1500   # as MathSteering TrainingConfig
BATCH = 12
TYPES = ['ode2', 'poly', 'separable']


def load_model(dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=dtype).to('cuda').eval()
    return model, tok


@torch.no_grad()
def generate(model, tok, equations, batch=BATCH, max_new_tokens=MAX_NEW_TOKENS, log=None):
    outs = []
    for s in range(0, len(equations), batch):
        prompts = [chat_prompt(tok, e) for e in equations[s:s + batch]]
        enc = tok(prompts, return_tensors='pt', padding=True).to(model.device)
        t0 = time.time()
        g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                           temperature=None, top_p=None, top_k=None,
                           pad_token_id=tok.pad_token_id or tok.eos_token_id)
        g = g[:, enc['input_ids'].shape[1]:]
        for row in g:
            n = int((row != tok.pad_token_id).sum())
            outs.append(dict(text=tok.decode(row, skip_special_tokens=True), n_tokens=n))
        if log:
            log(f'  batch {s // batch + 1}/{(len(equations) + batch - 1) // batch}: {time.time() - t0:.0f}s')
    return outs


def score_dev(model, tok, log=print):
    dev = pd.read_csv(DEV)
    gens = generate(model, tok, dev.equation.tolist(), log=log)
    items = []
    for (_, r), g in zip(dev.iterrows(), gens):
        pred = extract_answer(g['text'])
        items.append(dict(src_row=int(r.src_row), type=r.type, pred=pred, bleu=bleu(pred, r.answer),
                          n_tokens=g['n_tokens'], truncated=g['n_tokens'] >= MAX_NEW_TOKENS, text=g['text']))
    it = pd.DataFrame(items)
    summary = {t: dict(bleu=float(it[it.type == t].bleu.mean()),
                       truncated=float(it[it.type == t].truncated.mean()),
                       mean_tokens=float(it[it.type == t].n_tokens.mean())) for t in TYPES}
    return items, summary


def save(outdir, items, summary, extra=None):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, 'generations.jsonl'), 'w', encoding='utf-8') as f:
        for i in items:
            f.write(json.dumps(i, ensure_ascii=False) + '\n')
    with open(os.path.join(outdir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(summary=summary, **(extra or {})), f, ensure_ascii=False, indent=1)
