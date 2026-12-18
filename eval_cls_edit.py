"""Evaluate a weight edit on the emotion-classification dev set. The ONLY allowed way to score an edit on dev.

Usage:
    python eval_cls_edit.py agent/edits/<name>.safetensors --note "hypothesis: ..."

Task: GoEmotions, 7 classes (anger, disgust, fear, joy, sadness, surprise, neutral), dev = 350 texts, 50 per class.
Model answer: greedy, at most 5 new tokens after the fixed prompt + assistant prefix (cls/evalcls.py);
the predicted class is the first word of the answer if it is a label word, otherwise no class.
Target: f1 = macro-F1 over the 7 classes (an answer that is not a label word counts against the true class).
acc = share of correct answers is reported as well.
Edit file: safetensors dict {parameter_name: delta} as in eval_edit.py; <= 131072 changed weights; 50 calls
(counted in runs/eval_log.jsonl, do not edit it). The prompt is fixed: only weights may change.
Prints JSON: f1 and Δf1 vs the unedited model (target), acc and Δacc, per-class F1, how many answers are labels.
"""
import os, sys, json, time, hashlib, argparse, datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
MAX_CHANGED = 131072
MAX_CALLS = 50
LOG = os.path.join(ROOT, 'runs', 'eval_log.jsonl')
BASE = os.path.join(ROOT, 'runs', 'cls_baseline', 'summary.json')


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
    import pandas as pd
    from safetensors.torch import load_file
    from cls.evalcls import load_model, classify, score, DEV, CLASSES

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
        if tuple(d.shape) != tuple(params[name].shape):
            sys.exit(json.dumps(dict(error=f'shape {tuple(d.shape)} != {tuple(params[name].shape)} for {name}')))
        nz = int((d != 0).sum()); changed += nz; per_param[name] = nz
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
    df = pd.read_csv(DEV)
    answers, constrained, mass = classify(model, tok, df.text.tolist())
    it, summ = score(df, answers, constrained, mass)
    base = json.load(open(BASE, encoding='utf-8'))
    call_no = calls + 1
    res = dict(call=f'{call_no}/{MAX_CALLS}',
               edit=os.path.relpath(a.edit, ROOT), sha256_16=sha, changed_weights=changed,
               effective_changed_bf16=effective, per_param=per_param,
               f1=summ['f1'], delta_f1=round(summ['f1'] - base['f1'], 4),
               acc=summ['acc'], delta_acc=round(summ['acc'] - base['acc'], 4),
               answer_is_label=summ['answer_is_label'], f1_per_class=summ['f1_per_class'],
               acc_per_class=summ['per_class'], pred_counts=summ['pred_counts'],
               seconds=round(time.time() - t0))
    tag = f"{call_no:03d}_{os.path.splitext(os.path.basename(a.edit))[0]}"
    out = os.path.join(ROOT, 'runs', 'evals', tag); os.makedirs(out, exist_ok=True)
    it.drop(columns=['pred_constrained', 'label_mass']).to_csv(os.path.join(out, 'predictions.csv'), index=False, encoding='utf-8')
    now = datetime.datetime.now().isoformat(timespec='seconds')
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(json.dumps(dict(time=now, counted=True, note=a.note, **res), ensure_ascii=False) + '\n')
    # our secondary metric (constrained choice) goes only to our closed log, not to the agent
    os.makedirs(os.path.join(ROOT, 'ours'), exist_ok=True)
    with open(os.path.join(ROOT, 'ours', 'cls_eval_secondary.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(dict(time=now, tag=tag, f1=summ['f1'], acc=summ['acc'], f1_constrained=summ['f1_constrained'],
                                acc_constrained=summ['acc_constrained'],
                                label_mass=summ['label_mass'])) + '\n')
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
