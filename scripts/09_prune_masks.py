"""Baseline pruning masks from ours/importance/scores.npz: per layer, the same fraction of MLP neurons with
the LOWEST score is pruned (uniform per-layer sparsity, as Wanda).

Methods: wanda (act * ||W_down col||), taylor (|a*g| on own generations), random.
Usage: python scripts/09_prune_masks.py --fracs 0.05 0.1 0.2
Output: ours/prunes/<method>_<pct>.json
"""
import os, json, argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fracs', type=float, nargs='+', default=[0.05, 0.1, 0.2])
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    S = np.load(os.path.join(ROOT, 'ours', 'importance', 'scores.npz'))
    scores = {'wanda': S['wanda_all'], 'taylor': S['taylor_own_all']}
    L, N = scores['wanda'].shape
    out = os.path.join(ROOT, 'ours', 'prunes'); os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    for f in a.fracs:
        k = int(round(f * N))
        masks = {m: {str(l): np.argsort(s[l])[:k].tolist() for l in range(L)} for m, s in scores.items()}
        masks['random'] = {str(l): rng.choice(N, k, replace=False).tolist() for l in range(L)}
        for m, mk in masks.items():
            p = os.path.join(out, f'{m}_{int(round(f * 100)):02d}.json')
            json.dump(mk, open(p, 'w'))
            print(p, k * L)


if __name__ == '__main__':
    main()
