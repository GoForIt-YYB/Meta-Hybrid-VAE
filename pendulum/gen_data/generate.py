"""Generate the forced damped pendulum data sets.

The full physics phi'' + omega^2 sin(phi) + xi phi' - A cos(2 pi f t) = 0 is integrated (DOP853) from phi(0) = phi0,
phi'(0) = 0 over 50 steps of 0.05 s, and Gaussian noise (sd 0.01) is added to the angle. A task is one draw of the
parameters omega ~ U(0.785, 3.14), xi ~ U(0, 0.8), A ~ U(0, 40), f ~ U(3.14, 6.28); every task of a set is integrated
from the same n_init initial angles phi0 ~ U(-1.57, 1.57), so a set has n_init x n_task trajectories (stored init-major:
index = init x n_task + task). Each set is checked against the checksums in fingerprints.json.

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

SPLITS = {  # seed, initial angles, tasks
    'train': (1234, 100, 400),
    'valid': (1235, 50, 100),
    'test': (1236, 50, 100),
}
RANGES = dict(init=(-1.57, 1.57), omega=(0.785, 3.14), xi=(0.0, 0.8), A=(0.0, 40.0), f=(3.14, 6.28))
STEPS, DT, NOISE_SD = 50, 0.05, 1e-2


def trajectory(phi0, omega, xi, A, f):
    def fun(t, s):
        th, thdot = s
        return [thdot, A * np.cos(2.0 * np.pi * f * t) - xi * thdot - omega * omega * np.sin(th)]
    sol = solve_ivp(fun, (0.0, DT * (STEPS - 1)), [phi0, 0.0], dense_output=True, method='DOP853')
    return sol.sol(np.linspace(0.0, DT * (STEPS - 1), STEPS)).T[:, 0]


def make(seed, n_init, n_task):
    rng = np.random.default_rng(seed)
    inits = rng.uniform(*RANGES['init'], size=n_init)
    params = [rng.uniform(*RANGES[k], size=n_task) for k in ('omega', 'xi', 'A', 'f')]
    inits = np.repeat(inits[:, None], n_task, axis=1).reshape(-1)
    params = [np.repeat(p[None], n_init, axis=0).reshape(-1) for p in params]
    label = np.repeat(np.linspace(0, n_task - 1, n_task)[None], n_init, axis=0).reshape(-1)
    x = np.stack([trajectory(inits[i], *(p[i] for p in params)) for i in range(n_init * n_task)])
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
