"""Our instrument: evaluate a final variant on a HIDDEN split of the emotion task (test 490 / holdout 420 texts).

Usage: python scripts/26_cls_eval_split.py --split test|holdout --tag <name> [--edit E.safetensors] [--mask M.json]
Reports both metrics: f1 / acc of the model's own short answer (5 tokens) and f1_constrained / acc_constrained.
Output: ../WSP_heldout/cls/runs/<split>_<tag>/{predictions.csv, summary.json}
"""
import os, sys, json, time, argparse
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from cls.evalcls import load_model, classify, score

HELD = os.path.join(os.path.dirname(ROOT), 'WSP_heldout', 'cls')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['test', 'holdout'], required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--edit'); ap.add_argument('--mask')
    a = ap.parse_args()
    out = os.path.join(HELD, 'runs', f'{a.split}_{a.tag}'); os.makedirs(out, exist_ok=True)
    df = pd.read_csv(os.path.join(HELD, a.split + '.csv'))
    model, tok = load_model(os.path.join(ROOT, 'models', 'Qwen2.5-Math-1.5B-Instruct'))
    with torch.no_grad():
        if a.edit:
            from safetensors.torch import load_file
            params = dict(model.named_parameters())
            for k, v in load_file(a.edit).items():
                p = params[k]; p.copy_((p.float() + v.to(p.device).float()).to(p.dtype))
        if a.mask:
            for l, ids in json.load(open(a.mask)).items():
                if not ids: continue
                mlp = model.model.layers[int(l)].mlp
                idx = torch.tensor(sorted(set(ids)), device=mlp.down_proj.weight.device)
                mlp.down_proj.weight[:, idx] = 0; mlp.gate_proj.weight[idx, :] = 0; mlp.up_proj.weight[idx, :] = 0
    t0 = time.time()
    answers, constrained, mass = classify(model, tok, df.text.tolist())
    it, summ = score(df, answers, constrained, mass)
    summ.update(split=a.split, tag=a.tag, edit=a.edit, mask=a.mask, n=len(df), seconds=round(time.time() - t0))
    it.to_csv(os.path.join(out, 'predictions.csv'), index=False, encoding='utf-8')
    json.dump(summ, open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('RESULT ' + json.dumps({k: summ[k] for k in ['f1', 'acc', 'answer_is_label', 'f1_constrained', 'acc_constrained', 'f1_per_class']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
