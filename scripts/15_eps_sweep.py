"""Post-hoc sweep of the tolerance eps (ΔBLEU >= -eps on every equation type) over results that ALREADY exist.
No new runs. dev: every agent call (archive/*/eval_log.jsonl) + our baselines (ours/evals, ours/layers_home).
test/holdout: the final variants chosen earlier at eps=0.01 (../WSP_heldout/test_report.csv, holdout_report.csv).
Selection at a looser eps is done on dev only; variants that would then be chosen but have no test/holdout run are marked."""
import os, json, glob, ntpath
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = os.path.join(ROOT, '..', 'WSP_heldout'); C = os.path.join(H, 'correctness')
TYPES = ['ode2', 'poly', 'separable']; EPS = [0.01, 0.02, 0.03, 0.05]
N_MLP, PER_NEURON, TOTAL = 28 * 8960, 3 * 1536, 1543714304


def corr(name):
    f = os.path.join(C, name + '.json')
    if not os.path.exists(f):
        return None
    c = json.load(open(f)); return c['ode2']['correct'], c['poly']['correct']


rows = []
# --- neurons: agent scalpel calls
for r in (1, 2, 3):
    for l in open(f'{ROOT}/archive/scalpel_r{r}/eval_log.jsonl', encoding='utf-8'):
        e = json.loads(l)
        if e.get('mode') != 'prune' or not e.get('counted'):
            continue
        k = int(e['call'].split('/')[0]); nm = os.path.splitext(ntpath.basename(e['edit']))[0]
        rows.append(dict(task='neurons', src=f'scalpel r{r}', name=nm, size=e['pruned_fraction'],
                         params=e['pruned_neurons'] * PER_NEURON / TOTAL, d=e['delta_bleu'], corr=corr(f's{r}_{k:03d}_{nm}')))
# --- neurons: our baselines (delta vs our own zero run on the same laptop)
z = json.load(open(f'{ROOT}/ours/evals/unc_zero/summary.json'))['summary']
for f in sorted(glob.glob(f'{ROOT}/ours/evals/unc_*_[0-9][0-9]/summary.json')):
    s = json.load(open(f)); nm = os.path.basename(os.path.dirname(f))[4:]
    if s.get('mode') != 'prune':
        continue
    rows.append(dict(task='neurons', src=nm.split('_')[0], name=nm, size=s['pruned_fraction'],
                     params=s['pruned_neurons'] * PER_NEURON / TOTAL,
                     d={t: s['summary'][t]['bleu'] - z[t]['bleu'] for t in TYPES}, corr=corr('p_' + nm)))
# --- layers: agent axe calls
for r in (1, 2, 3):
    for l in open(f'{ROOT}/archive/axe_r{r}/eval_log.jsonl', encoding='utf-8'):
        e = json.loads(l)
        if e.get('mode') != 'layers' or not e.get('counted'):
            continue
        k = int(e['call'].split('/')[0]); nm = os.path.splitext(ntpath.basename(e['edit']))[0]
        rows.append(dict(task='layers', src=f'agent r{r}', name=nm + ('' if not e['repair_edit'] else ' +repair'),
                         size=e['n_dropped'], layers=e['dropped_layers'], params=e['params_removed_fraction'],
                         d=e['delta_bleu'], corr=corr(f'a{r}_{k:03d}_{nm}')))
# --- layers: our baselines on the home PC (delta vs home zero)
logs = {}
for l in open(f'{ROOT}/ours/layers_home/eval_log_home.jsonl', encoding='utf-8'):
    e = json.loads(l); logs[os.path.splitext(ntpath.basename(e['edit']))[0]] = e
zh = logs.pop('zero')['bleu']
for nm, e in logs.items():
    rows.append(dict(task='layers', src='baselines (machine 2)', name=nm, size=e['n_dropped'], layers=e['dropped_layers'],
                     params=e['params_removed_fraction'], d={t: e['bleu'][t] - zh[t] for t in TYPES}, corr=corr('l_' + nm)))

df = pd.DataFrame(rows); df['mind'] = df.d.map(lambda d: min(d[t] for t in TYPES))
df['worst'] = df.d.map(lambda d: min(TYPES, key=lambda t: d[t]))
df.to_pickle(os.path.join(H, 'eps_sweep_dev.pkl'))

print('=== dev: largest variant passing ΔBLEU >= -eps on every type ===')
for task in ('neurons', 'layers'):
    for src, g in df[df.task == task].groupby('src', sort=False):
        line = []
        for eps in EPS:
            ok = g[g.mind >= -eps - 1e-9]
            if ok.empty:
                line.append(f'eps {eps}: —'); continue
            b = ok.sort_values(['size', 'mind'], ascending=[False, False]).iloc[0]
            cr = b['corr']; c = cr[0] if cr else float('nan')
            line.append(f"eps {eps}: {b['size']:.3g} ({b['name']}; {b.params*100:.1f}% params; minΔ {b.mind:+.3f} {b.worst}; correct ode2 {c:.0%})")
        print(f'[{task}] {src}:\n   ' + '\n   '.join(line))

for split, f in (('test', 'test_runs/report.csv'), ('holdout', 'holdout_report_sepstyle.csv')):
    r = pd.read_csv(os.path.join(H, f))
    r['mind'] = r[[f'{t}_d' for t in TYPES]].min(axis=1)
    print(f'\n=== {split}: final variants (chosen at eps=0.01 on dev), min ΔBLEU and the smallest eps they pass ===')
    for _, x in r[r.tag != 'base'].iterrows():
        need = next((e for e in EPS if x.mind >= -e - 1e-9), None)
        print(f"{x.get('machine', ''):6s} {x.tag:11s} minΔ {x.mind:+.4f}  correct ode2 {x.ode2_corr:.0%}  passes at eps >= {need}")
