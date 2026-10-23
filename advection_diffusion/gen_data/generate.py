"""Generate the advection-diffusion data sets.

The full physics, y_t = a y_ss + b y_s on 20 grid points s = 0, 0.1, ..., 1.9 (central differences, zero values beyond
the ends), is integrated (DOP853) from y(s, 0) = m sin(pi s / 1.9) over 50 steps of 0.02, and Gaussian noise (sd 0.001)
is added. A task is one draw of a ~ U(0.01, 0.1) and b ~ U(0.01, 0.1); every task of a set is integrated from the same
n_init magnitudes m ~ U(0.5, 1.5), so a set has n_init x n_task fields (stored init-major: index = init x n_task +
task). Each set is checked against the checksums in fingerprints.json.

usage: python generate.py [--split all|train|valid|test] [--out-dir ../data]
"""
import argparse
import os
import sys

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.ndimage import convolve1d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the repository root
from hybrid.fingerprint import check  # noqa: E402

FINGERPRINTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fingerprints.json')

SPLITS = {  # seed, initial magnitudes, tasks
    'train': (1234, 100, 200),
    'valid': (12345, 50, 100),
    'test': (123456, 50, 100),
}
RANGES = dict(init=(0.5, 1.5), a=(1e-2, 1e-1), b=(1e-2, 1e-1))
N_GRID, DX, STEPS, DT, NOISE_SD = 20, 0.1, 50, 0.02, 1e-3


def field(init_y, dcoeff, ccoeff):
    def fun(t, y):
        y_x = convolve1d(y, weights=[-1.0, 0.0, 1.0], mode='constant', cval=0.0)  # -(y[i+1] - y[i-1])
        y_xx = convolve1d(y, weights=[1.0, -2.0, 1.0], mode='constant', cval=0.0)
        return dcoeff * y_xx / DX / DX - ccoeff * y_x / 2.0 / DX
    sol = solve_ivp(fun, (0.0, DT * (STEPS - 1)), init_y, dense_output=True, method='DOP853')
    return sol.sol(np.linspace(0.0, DT * (STEPS - 1), STEPS))


def make(seed, n_init, n_task):
    rng = np.random.default_rng(seed)
    mags = rng.uniform(*RANGES['init'], size=n_init)
    params = [rng.uniform(*RANGES[k], size=n_task) for k in ('a', 'b')]
    mags = np.repeat(mags[:, None], n_task, axis=1).reshape(-1)
    params = [np.repeat(p[None], n_init, axis=0).reshape(-1) for p in params]
    label = np.repeat(np.linspace(0, n_task - 1, n_task)[None], n_init, axis=0).reshape(-1)
    grid = np.linspace(0.0, DX * (N_GRID - 1), N_GRID)
    base = np.sin(grid / grid[-1] * np.pi)
    x = np.stack([field(base * mags[i], *(p[i] for p in params)) for i in range(n_init * n_task)])
    x = x + rng.normal(loc=0.0, scale=NOISE_SD, size=x.shape)
    return {'x': torch.from_numpy(x).float(), 'inits': torch.from_numpy(mags).float(),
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
