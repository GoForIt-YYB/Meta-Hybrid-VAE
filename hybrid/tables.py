"""A system's RESULTS.md from its evaluation outputs in outputs/refined/ (written by scripts/run_refined.sh); its
scripts/make_tables.py runs it.

Table 1's metrics and, where the true parameters are known, Table 5's strong MCC, as mean(sample sd) over the training
seeds; the strong MCC between runs compares the latents of every pair of seeds on the same test trajectories. Runs
without results are left out.
"""
import itertools
import json
import math
import statistics

import numpy as np

from .metrics import mean_corr_coef

SEEDS = (42, 1000, 1111)
MODELS = [('APHYNITY', 'aphynity'), ('Hybrid-VAE', 'hybrid_vae'), ('Meta-Hybrid-VAE', 'meta_hybrid_vae')]


def cell(vals):
    """mean(sample sd), with a shared power of ten below 0.1 as in the paper (1.59(0.07)e-2)."""
    if not vals:
        return '–'
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    e = math.floor(math.log10(abs(m))) if m else 0
    if e >= -1:
        return f'{m:.3g}({s:.2g})' if len(vals) > 1 else f'{m:.3g}'
    return f'{m / 10 ** e:.2f}({s / 10 ** e:.2f})e{e}' if len(vals) > 1 else f'{m / 10 ** e:.2f}e{e}'


def write(folder, title, intro, ground_truth=True):
    """Write folder/RESULTS.md; ground_truth: the true parameters are known (MSE of z_P, MCC, Table 5)."""
    out = folder / 'outputs' / 'refined'
    keys = ('zp_mse', 'weak_mcc', 'rec_mse', 'pred_mse') if ground_truth else ('rec_mse', 'pred_mse')
    if ground_truth:
        t1 = ['| Model | Seeds | MSE of z_P | MCC | MSE of x (Rec) | MSE of x (Pre) |', '|---|---|---|---|---|---|']
    else:
        t1 = ['| Model | Seeds | MSE of x (Rec) | MSE of x (Pre) |', '|---|---|---|---|']
    t5 = ['| Model | Strong MCC, ground truth | Strong MCC, different runs |', '|---|---|---|']
    for label, prefix in MODELS:
        rs = [(s, json.loads((out / f'{prefix}_s{s}.json').read_text()), out / f'{prefix}_s{s}.npz') for s in SEEDS
              if (out / f'{prefix}_s{s}.json').exists()]
        seeds = ', '.join(str(s) for s, _, _ in rs) or '–'
        t1.append(f'| {label} | {seeds} | ' + ' | '.join(cell([m[k] for _, m, _ in rs]) for k in keys) + ' |')
        if ground_truth:
            latents = [np.load(p)['latent'] for _, _, p in rs]
            pairs = [mean_corr_coef(a, b) for a, b in itertools.combinations(latents, 2)]
            t5.append(f'| {label} | {cell([m["strong_mcc"] for _, m, _ in rs])} | {cell(pairs)} |')
    text = [f'# {title}', '', intro, '', '## Table 1', ''] + t1
    if ground_truth:
        text += ['', '## Table 5: strong MCC', '',
                 'Against the true parameters, and between the latents of two runs (every pair of seeds).', ''] + t5
    (folder / 'RESULTS.md').write_text('\n'.join(text) + '\n', encoding='utf-8', newline='\n')
    print(f"wrote {folder / 'RESULTS.md'}")
