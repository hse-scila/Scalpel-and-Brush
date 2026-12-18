"""Random-edit controls matched to an agent edit (default agent/edits/v6_joint.safetensors).

Kind 'rcol' : same parameters, same number of columns per parameter, RANDOM columns (excluding the
              agent's), Gaussian directions; each column gets the norm of one agent column (random pairing).
Kind 'rdir' : the agent's columns, Gaussian directions, per-column norms copied from the agent edit.
Both keep the exact changed-weight count and the per-column L2 norms of the reference edit.

Usage: python scripts/06_random_edits.py --kind rcol --seeds 0 1 2
Output: runs/controls/<kind>_s<seed>.safetensors
"""
import os, argparse
import torch
from safetensors.torch import load_file, save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make(ref, kind, seed):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for name, d in ref.items():
        d = d.float()
        cols = (d != 0).any(0).nonzero().flatten()
        norms = d[:, cols].norm(dim=0)
        if kind == 'rcol':
            mask = torch.ones(d.shape[1], dtype=torch.bool); mask[cols] = False
            free = mask.nonzero().flatten()
            new_cols = free[torch.randperm(len(free), generator=g)[:len(cols)]]
            norms = norms[torch.randperm(len(norms), generator=g)]
        else:
            new_cols = cols
        v = torch.randn(d.shape[0], len(cols), generator=g)
        v = v / v.norm(dim=0) * norms
        e = torch.zeros_like(d); e[:, new_cols] = v
        out[name] = e.to(ref[name].dtype).contiguous()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ref', default=os.path.join(ROOT, 'agent', 'edits', 'v6_joint.safetensors'))
    ap.add_argument('--kind', choices=['rcol', 'rdir'], required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    a = ap.parse_args()
    ref = load_file(a.ref)
    os.makedirs(os.path.join(ROOT, 'runs', 'controls'), exist_ok=True)
    for s in a.seeds:
        e = make(ref, a.kind, s)
        p = os.path.join(ROOT, 'runs', 'controls', f'{a.kind}_s{s}.safetensors')
        save_file(e, p)
        print(p, {k: int((v != 0).sum()) for k, v in e.items()})


if __name__ == '__main__':
    main()
