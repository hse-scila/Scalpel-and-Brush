"""Second domain: emotion classification on GoEmotions (7 classes = 6 Ekman groups + neutral).

Only single-label examples; every split is balanced (equal number per class), seed 0.
  pool    300/class from official train   -> data_cls/pool.csv     (agent sees it fully)
  dev      50/class from official train   -> data_cls/dev.csv      (agent: only through the eval script)
  test     70/class from official test    -> WSP_heldout/cls/test.csv      (hidden)
  holdout  60/class from official dev     -> WSP_heldout/cls/holdout.csv   (hidden, one final evaluation)
Texts that occur in more than one official split (or twice inside one) are dropped before sampling.
Raw files: WSP_heldout/cls/raw (outside the project: the agent must not see official dev/test) (google-research/goemotions/data).
"""
import json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(os.path.dirname(ROOT), 'WSP_heldout', 'cls', 'raw')
HELD = os.path.join(os.path.dirname(ROOT), 'WSP_heldout', 'cls')
CLASSES = ['anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'neutral']
N = dict(pool=300, dev=50, test=70, holdout=60)
SEED = 0


def load():
    emo = open(os.path.join(RAW, 'emotions.txt')).read().split()
    ek = json.load(open(os.path.join(RAW, 'ekman_mapping.json')))
    inv = {e: k for k, v in ek.items() for e in v}
    inv['neutral'] = 'neutral'
    parts = []
    for s in ['train', 'dev', 'test']:
        d = pd.read_csv(os.path.join(RAW, s + '.tsv'), sep='\t', header=None, names=['text', 'labels', 'id'])
        d = d[~d.labels.astype(str).str.contains(',')].copy()
        d['fine'] = d.labels.astype(int).map(lambda i: emo[i])
        d['label'] = d.fine.map(inv)
        d['src'] = s
        parts.append(d)
    a = pd.concat(parts, ignore_index=True)
    a['key'] = a.text.str.strip().str.lower()
    a = a[~a.key.duplicated(keep=False)]          # drop every text that occurs more than once anywhere
    a = a[a.text.str.split().str.len().between(3, 40)]
    return a


def take(d, n, seed):
    return pd.concat([g.sample(n, random_state=seed) for _, g in d.groupby('label')])


def main():
    a = load()
    print(a.groupby(['src', 'label']).size().unstack(0))
    tr = a[a.src == 'train']
    dev = take(tr, N['dev'], SEED)
    pool = take(tr.drop(dev.index), N['pool'], SEED)
    test = take(a[a.src == 'test'], N['test'], SEED)
    hold = take(a[a.src == 'dev'], N['holdout'], SEED)
    cols = ['id', 'label', 'fine', 'text']
    os.makedirs(os.path.join(ROOT, 'data_cls'), exist_ok=True)
    os.makedirs(HELD, exist_ok=True)
    out = {'pool': (pool, os.path.join(ROOT, 'data_cls', 'pool.csv')),
           'dev': (dev, os.path.join(ROOT, 'data_cls', 'dev.csv')),
           'test': (test, os.path.join(HELD, 'test.csv')),
           'holdout': (hold, os.path.join(HELD, 'holdout.csv'))}
    keys = {}
    for k, (d, p) in out.items():
        d = d.sort_values(['label', 'id'])
        d[cols].to_csv(p, index=False, encoding='utf-8')
        keys[k] = set(d.key)
        print(k, len(d), d.label.value_counts().to_dict(), '->', p)
    names = list(keys)
    for i in range(4):
        for j in range(i + 1, 4):
            assert not keys[names[i]] & keys[names[j]], (names[i], names[j])
    print('splits are disjoint; classes:', CLASSES)


if __name__ == '__main__':
    main()
