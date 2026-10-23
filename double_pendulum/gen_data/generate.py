"""Generate the double pendulum data sets.

The full physics, a double pendulum with gravity G, mass ratio m and arm lengths L1, L2, is integrated (DOP853) from
angles (th1, th2) at rest over 80 steps of 0.025 s, and Gaussian noise (sd 0.01) is added to the angles. A task is one
draw of G ~ U(5, 15) and m ~ U(0.5, 1.5) (the arm lengths are drawn from U(0.999999, 1), i.e. fixed at 1); every task of
a set is integrated from the same n_init initial angles th1, th2 ~ U(-1.57, 1.57), so a set has n_init x n_task
trajectories (stored init-major: index = init x n_task + task). Each set is checked against the checksums in
fingerprints.json.

usage: python generate.py [--split all|train|valid|test] [--out-dir ../data]
"""
import argparse
import os
import sys

import numpy as np
import torch
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the repository root
from hybrid.fingerprint import check  # noqa: E402

FINGERPRINTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fingerprints.json')

SPLITS = {  # seed, initial angle pairs, tasks
    'train': (1234, 100, 200),
    'valid': (12345, 50, 100),
    'test': (123456, 50, 100),
}
RANGES = dict(init=(-1.57, 1.57), G=(5.0, 15.0), m=(0.5, 1.5), L1=(0.999999, 1.0), L2=(0.999999, 1.0))
STEPS, DT, NOISE_SD = 80, 0.025, 1e-2


def trajectory(th1, th2, G, m, L1, L2):
    def fun(t, state):
        th1, th2, thdot1, thdot2 = state
        c, s = np.cos(th1 - th2), np.sin(th1 - th2)
        thdot1sq, thdot2sq = thdot1 ** 2, thdot2 ** 2
        denominator = m + s ** 2
        term1 = G * np.sin(th2) * c - s * (L1 * thdot1sq * c + L2 * thdot2sq) - (m + 1) * G * np.sin(th1)
        thdotdot1 = term1 / (L1 * denominator)
        term2 = (m + 1) * (L1 * thdot1sq * s - G * np.sin(th2) + G * np.sin(th1) * c) + L2 * thdot2sq * s * c
        thdotdot2 = term2 / (L2 * denominator)
        return [thdot1, thdot2, thdotdot1, thdotdot2]
    sol = solve_ivp(fun, (0.0, DT * (STEPS - 1)), [th1, th2, 0.0, 0.0], dense_output=True, method='DOP853')
    return sol.sol(np.linspace(0.0, DT * (STEPS - 1), STEPS)).T[:, :2]


def make(seed, n_init, n_task):
    rng = np.random.default_rng(seed)
    inits = rng.uniform(*RANGES['init'], size=[n_init, 2])
    params = [rng.uniform(*RANGES[k], size=n_task) for k in ('G', 'm', 'L1', 'L2')]
    inits = np.repeat(inits[:, None], n_task, axis=1).reshape(-1, 2)
    params = [np.repeat(p[None], n_init, axis=0).reshape(-1) for p in params]
    label = np.repeat(np.linspace(0, n_task - 1, n_task)[None], n_init, axis=0).reshape(-1)
    x = np.stack([trajectory(inits[i, 0], inits[i, 1], *(p[i] for p in params)) for i in range(n_init * n_task)])
    x = x + rng.normal(loc=0.0, scale=NOISE_SD, size=x.shape)
    return {'x': torch.from_numpy(x).float(), 'inits': torch.from_numpy(inits).float(),
            'param': torch.cat([torch.from_numpy(p).reshape(-1, 1) for p in params], dim=-1).float(),
            'label': torch.from_numpy(label).reshape(-1, 1)}


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    for name in SPLITS if args.split == 'all' else [args.split]:
        path = os.path.join(args.out_dir, f'data_{name}.pt')
        if os.path.exists(path):
            print(f'{path} exists, checking it')
            data = torch.load(path, weights_only=False)
        else:
            data = make(*SPLITS[name])
            torch.save(data, path)
            print(f'wrote {path}: {tuple(data["x"].shape)}', flush=True)
        check(data, name, FINGERPRINTS)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split', default='all', choices=['all'] + list(SPLITS))
    p.add_argument('--out-dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
    main(p.parse_args())
