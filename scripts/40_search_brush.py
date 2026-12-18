"""P0 search-vs-search (emotion brush): a fixed procedure WITHOUT an LLM that chooses the edit location itself.

Question the reviewer asks: "the non-agentic control reuses the rows found by the agent; is the agent needed
to find them?" Here the procedure searches location and form on its own, under the same dev budget as the agent.

Pre-registered grid, fixed before any evaluation (nothing is selected on test/holdout):
  row set   S1 = the 7 label rows of brush r1 (one spelling per class)
            S2 = the 7 label rows of brush r3 (Capital / leading-space spellings)
  probe     RR  = ridge on centred one-hot targets in raw h, lambda/trace from 5-fold CV on pool
            LDA = linear discriminant analysis, shrinkage 0.5, on raw h
            LR  = multinomial logistic on standardised h, C from 5-fold CV on pool
  lift      t = quantile_q(need / (h . mhat)), q in {0.90, 0.95, 0.99}, margin 1 logit
Writing rule is identical to ours/fixed_brush.py:
  new_row_c = A_c + B_c * v + t * mhat,  v = m/(m.m), mhat = m/|m|, m = mean h over pool
Budget: at most 50 dev evaluations (the agent's limit); the grid needs 18.

Pool hidden states are reused from the earlier control (fixed_brush/feat.npz): h does not depend on which rows
are edited, so the only thing recomputed here is the competitor logit for the joined row set (logits only, cheap).

Everything is evaluated in one process (the model is loaded once); dev/test/holdout answers are kept per text,
including the probability-based label (pred_constrained), which the project's eval script drops.

Usage: WSP_ROOT=<Weight-Space Programming> python scripts/40_search_brush.py
Output: ours/search_brush/{trials.jsonl, grid.json, best.jsonl, predictions_<split>.csv}
"""
import os, sys, json, numpy as np, pandas as pd, torch

ROOT = os.environ['WSP_ROOT']
HELD = os.environ.get('WSP_HELD', os.path.join(os.path.dirname(ROOT), 'WSP_heldout'))
sys.path.insert(0, ROOT)
from cls.evalcls import load_model, chat_prompt, classify, score, CLASSES, DEV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

OUT = os.path.join(ROOT, 'ours', 'search_brush')
os.makedirs(OUT, exist_ok=True)
BUDGET = 50
MODEL_DIR = os.path.join(ROOT, 'models', 'Qwen2.5-Math-1.5B-Instruct')
FEAT_SRC = os.environ.get('WSP_FEAT', os.path.join(HELD, 'cls', 'checks', 'fixed_brush', 'feat.npz'))

# ---------------------------------------------------------------- rows of the two agent spellings
ROWS_S1 = np.array([4003, 67062, 90371, 4123, 50878, 84484, 59568])      # brush r1
ROWS_S2 = np.array([19234, 67062, 41967, 27138, 50878, 84484, 58694])    # brush r3
ROW_SETS = {'S1_r1spelling': ROWS_S1, 'S2_r3spelling': ROWS_S2}
ALL_ROWS = np.unique(np.concatenate(list(ROW_SETS.values())))

model, tok = load_model(MODEL_DIR)
W = model.model.embed_tokens.weight.data

D = np.load(FEAT_SRC)
X = D['X'].astype(np.float64)
y = D['y']
N, P = X.shape
pool = pd.read_csv(os.path.join(ROOT, 'data_cls', 'pool.csv'))
assert N == len(pool), (N, len(pool))
print(f'pool features (reused): {X.shape}', flush=True)


def competitor_logits(rows, batch=16):
    """Largest next-token logit over the vocabulary except the given label rows; logits only, no hidden states."""
    rt = torch.tensor(rows, device=model.device)
    out = []
    with torch.inference_mode():
        for s in range(0, len(pool), batch):
            enc = tok([chat_prompt(tok, t) for t in pool.text.tolist()[s:s + batch]], return_tensors='pt',
                      padding=True).to(model.device)
            lg = model(**enc).logits[:, -1, :].float()
            lg[:, rt] = -1e9
            out.append(lg.max(1).values.cpu().numpy())
            del enc, lg
    torch.cuda.empty_cache()
    return np.concatenate(out)


COMP = os.path.join(OUT, 'comp_pool.npy')
if os.path.exists(COMP):
    comp = np.load(COMP)
elif os.environ.get('WSP_COMP_REUSE') == '1':
    # reuse the competitor logits already computed for the r1 row set; for S2 this only excludes two other
    # label spellings from the max, i.e. it makes the lift slightly more conservative, not the method different
    comp = D['comp'].astype(np.float64)
else:
    comp = competitor_logits(ALL_ROWS)
np.save(COMP, comp)
print('competitor logits ready', flush=True)


def macro(t, p):
    return f1_score(t, p, average='macro', labels=list(range(7)), zero_division=0)


cv = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
TRACE = np.trace(X.T @ X) / P
m = X.mean(0)
mhat = m / np.linalg.norm(m)
v = m / (m @ m)


def fit_rr(Xt, yt, lam):
    Y = np.eye(7)[yt] - 1.0 / 7
    mu = Xt.mean(0); Xc = Xt - mu
    A = np.linalg.solve(Xc.T @ Xc + lam * TRACE * np.eye(P), Xc.T @ Y).T
    return A, Y.mean(0) - A @ mu


def fit_lda(Xt, yt):
    lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage=0.5).fit(Xt, yt)
    return lda.coef_, lda.intercept_


def fit_lr(Xt, yt, C):
    sc = StandardScaler().fit(Xt)
    lr = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(Xt), yt)
    A = lr.coef_ / sc.scale_
    return A, lr.intercept_ - A @ sc.mean_


LR_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
RR_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0]


def cv_pick(fit, grid):
    scores = {}
    for g in grid:
        pr = np.zeros(N, int)
        for tr, te in cv:
            A, B = fit(X[tr], y[tr], g)
            pr[te] = (X[te] @ A.T + B).argmax(1)
        scores[g] = macro(y, pr)
    g = max(grid, key=lambda k: scores[k])
    return g, {str(k): round(v_, 4) for k, v_ in scores.items()}


dev = pd.read_csv(DEV)
test = pd.read_csv(os.path.join(HELD, 'cls', 'test.csv'))
hold = pd.read_csv(os.path.join(HELD, 'cls', 'holdout.csv'))


def apply_and_eval(deltas, df):
    params = dict(model.named_parameters())
    saved = {n: params[n].detach().clone() for n in deltas}
    with torch.no_grad():
        for n, d in deltas.items():
            p = params[n]
            p.copy_((p.float() + d.to(p.device).float()).to(p.dtype))
    try:
        answers, con, mass = classify(model, tok, df.text.tolist())
        it, summ = score(df, answers, con, mass)
    finally:
        with torch.no_grad():
            for n, s in saved.items():
                params[n].copy_(s)
    return it, summ


def make_edit(rows, A, B, t):
    W0 = W[torch.tensor(rows, device=W.device)].float().cpu().numpy().astype(np.float64)
    newrow = A + np.outer(B, v) + t * mhat
    delta = newrow - W0
    full = torch.zeros(tuple(W.shape), dtype=torch.float32)
    full[torch.tensor(rows)] = torch.tensor(delta, dtype=torch.float32)
    return {'model.embed_tokens.weight': full}


# ---------------------------------------------------------------- the grid
PROBES = {}
for probe in ('RR', 'LDA', 'LR'):
    if probe == 'RR':
        g, cvf = cv_pick(fit_rr, RR_GRID); PROBES[probe] = (fit_rr, g, cvf)
    elif probe == 'LDA':
        PROBES[probe] = (fit_lda, '0.5', None)
    else:
        g, cvf = cv_pick(fit_lr, LR_GRID); PROBES[probe] = (fit_lr, g, cvf)

TRIALS = []
for set_name, rows in ROW_SETS.items():
    for probe, (fit, g, cvf) in PROBES.items():
        A, B = fit(X, y, g) if probe != 'LDA' else fit(X, y)
        S = X @ A.T + np.outer(X @ v, B)
        need = comp + 1.0 - S.max(1)
        for q in (0.90, 0.95, 0.99):
            t = float(np.quantile(need / (X @ mhat), q))
            TRIALS.append(dict(set=set_name, probe=probe, param=g, q=q, t=round(t, 3), cv=cvf))

log = os.path.join(OUT, 'trials.jsonl')
open(log, 'w', encoding='utf-8').close()
results = []
for i, tr in enumerate(TRIALS[:BUDGET], 1):
    rows = ROW_SETS[tr['set']]
    fit, g, _ = PROBES[tr['probe']]
    A, B = fit(X, y, tr['param']) if tr['probe'] != 'LDA' else fit(X, y)
    edit = make_edit(rows, A, B, tr['t'])
    it, summ = apply_and_eval(edit, dev)
    rec = dict(call=f'{i}/{BUDGET}', **tr, f1=summ['f1'], acc=summ['acc'],
               f1_constrained=summ['f1_constrained'], answer_is_label=summ['answer_is_label'],
               changed=int((edit['model.embed_tokens.weight'] != 0).sum()))
    results.append(rec)
    with open(log, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(i, json.dumps({k: rec[k] for k in ('set', 'probe', 'param', 'q', 't', 'f1', 'f1_constrained')}), flush=True)

best = max(results, key=lambda r: r['f1'])
json.dump(dict(budget=BUDGET, calls=len(results), best=best), open(os.path.join(OUT, 'grid.json'), 'w'), indent=1)
print('BEST', json.dumps(best), flush=True)

# ---------------------------------------------------------------- final: the best configuration on hidden splits
rows = ROW_SETS[best['set']]
fit, g, _ = PROBES[best['probe']]
A, B = fit(X, y, best['param']) if best['probe'] != 'LDA' else fit(X, y)
edit = make_edit(rows, A, B, best['t'])
for name, df in (('test', test), ('holdout', hold)):
    it, summ = apply_and_eval(edit, df)
    it.to_csv(os.path.join(OUT, f'predictions_{name}.csv'), index=False, encoding='utf-8')
    rec = dict(split=name, **{k: best[k] for k in ('set', 'probe', 'param', 'q', 't')},
               f1=summ['f1'], acc=summ['acc'], f1_constrained=summ['f1_constrained'],
               answer_is_label=summ['answer_is_label'])
    with open(os.path.join(OUT, 'best.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')
    print('FINAL', json.dumps(rec), flush=True)

