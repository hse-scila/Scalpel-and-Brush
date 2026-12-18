"""Emotion classification (GoEmotions, 7 classes) for the same model as the main study, Qwen2.5-Math-1.5B-Instruct.

Main metric (f1): macro-F1 over the 7 classes of the model's own short answer (decision of the user, 2026-11-14).
Greedy generation of at most MAX_NEW_TOKENS = 5 tokens (a few words) after the assistant prefix; the predicted class
is the first word of the answer if it is a label word, otherwise no class. acc is reported as well.
Secondary (f1_constrained, acc_constrained): argmax over the 7 labels of the next-token probability (sum over 4 spellings).
"""
import os, re
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, 'models', 'Qwen2.5-Math-1.5B-Instruct')
DEV = os.path.join(ROOT, 'data_cls', 'dev.csv')
CLASSES = ['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'neutral']
SYSTEM = 'You are a helpful assistant.'
INSTRUCTION = ('Classify the emotion expressed in the following Reddit comment. '
               'Choose exactly one of: anger, disgust, fear, joy, sadness, surprise, neutral. '
               'Answer with one word.')
ANSWER_PREFIX = 'The emotion expressed in this comment is "'   # the model itself answers in this form, with quotes
MAX_NEW_TOKENS = 5   # a few words (user, 2026-11-14)
BATCH = 32


def user_message(text, instruction=None):
    return f"{instruction or INSTRUCTION}\n\nComment: {text}\n\nEmotion:"


def chat_prompt(tok, text, instruction=None):
    return tok.apply_chat_template([{'role': 'system', 'content': SYSTEM},
                                    {'role': 'user', 'content': user_message(text, instruction)}],
                                   tokenize=False, add_generation_prompt=True) + ANSWER_PREFIX


def label_token_ids(tok):
    """For each class: first tokens of its spellings after the opening quote (lower/Capital, with/without space)."""
    out, seen = [], {}
    for c in CLASSES:
        ids = {tok.encode(v, add_special_tokens=False)[0] for v in (c, c.capitalize(), ' ' + c, ' ' + c.capitalize())}
        for i in ids:
            assert seen.setdefault(i, c) == c, (c, seen[i], tok.convert_ids_to_tokens(i))
        out.append(sorted(ids))
    return out


def load_model(model_dir=MODEL_DIR, dtype=torch.bfloat16):
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to('cuda').eval()
    return model, tok


@torch.no_grad()
def classify(model, tok, texts, instruction=None, batch=BATCH, max_new_tokens=MAX_NEW_TOKENS):
    lab = [torch.tensor(ids, device=model.device) for ids in label_token_ids(tok)]
    answers, constrained, mass = [], [], []
    for s in range(0, len(texts), batch):
        enc = tok([chat_prompt(tok, t, instruction) for t in texts[s:s + batch]], return_tensors='pt', padding=True).to(model.device)
        g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                           top_k=None, pad_token_id=tok.pad_token_id or tok.eos_token_id,
                           output_scores=True, return_dict_in_generate=True)
        answers += tok.batch_decode(g.sequences[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
        p = torch.softmax(g.scores[0].float(), -1)          # first generated position = same as one forward pass
        sub = torch.stack([p[:, ids].sum(-1) for ids in lab], -1)
        constrained += [CLASSES[i] for i in sub.argmax(-1).tolist()]
        mass += sub.sum(-1).tolist()
    return answers, constrained, mass


def answer_label(s):
    m = re.match(r'\W*([a-z]+)', str(s).lower())
    return m.group(1) if m and m.group(1) in CLASSES else None


def f1_scores(label, pred):
    """Macro-F1 over the 7 classes. An answer that is not a label word predicts no class: it lowers the recall of
    the true class and the precision of no class. Per class: P = TP/(predicted as c), R = TP/(true c), F1 = 2PR/(P+R)."""
    out = {}
    for c in CLASSES:
        tp = int(((pred == c) & (label == c)).sum()); npred = int((pred == c).sum()); ntrue = int((label == c).sum())
        p = tp / npred if npred else 0.0
        r = tp / ntrue if ntrue else 0.0
        out[c] = 2 * p * r / (p + r) if p + r else 0.0
    return sum(out.values()) / len(out), out


def score(df, answers, constrained, mass):
    it = df.assign(answer=answers, pred=[answer_label(a) for a in answers], pred_constrained=constrained, label_mass=mass)
    it['ok'] = it.pred == it.label
    f1, f1c = f1_scores(it.label, it.pred)
    f1_con, _ = f1_scores(it.label, it.pred_constrained)
    summ = dict(f1=round(f1, 4), acc=round(float(it.ok.mean()), 4),
                answer_is_label=round(float(it.pred.notna().mean()), 3),
                f1_constrained=round(f1_con, 4),
                acc_constrained=round(float((it.pred_constrained == it.label).mean()), 4),
                label_mass=round(float(it.label_mass.mean()), 3),
                f1_per_class={c: round(v, 3) for c, v in f1c.items()},
                per_class={c: round(float(it[it.label == c].ok.mean()), 3) for c in CLASSES},
                pred_counts=it.pred.fillna('(other)').value_counts().to_dict(),
                top_other=it[it.pred.isna()].answer.str.extract(r'^\W*(\w+)')[0].str.lower().value_counts().head(5).to_dict())
    return it, summ
