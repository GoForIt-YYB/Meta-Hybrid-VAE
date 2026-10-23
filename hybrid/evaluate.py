"""Evaluation of a checkpoint of a system's model on a data set (its evaluate.py runs it).

Every trajectory is encoded (meta_hybrid_vae with k context trajectories of its task) and decoded from its posterior
means; a further trajectory of the same task is predicted by decoding the same latents from its own initial state.
Reported: n; where z_P is inferred, zp_mse (its MSE); where the true parameters are known, weak_mcc and strong_mcc
between them and the latents (z_P, z_N), the weak one over the first two canonical variates; rec_mse and pred_mse,
squared errors summed over each trajectory and averaged over trajectories. The context sets are drawn with a fixed
seed. Metrics go to OUT.json, latents and trajectories to OUT.npz.
"""
import argparse
import json
import os

import numpy as np
import torch

from .data import TaskData, loader
from .metrics import mean_corr_coef, weak_mcc
from .systems import load


def main(args, system, folder):
    cfg = system.MODELS[args.model]
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model = system.HybridVAE(cfg, meta=cfg['meta'], aphynity=cfg['aphynity']).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    model.eval()
    # every trajectory with k context trajectories and one more to predict
    data = TaskData(args.data, cfg['k_shot'] + 1, seed=args.context_seed, extra=system.EXTRA)
    params = system.PARAM_COLUMNS is not None
    keep = {k: [] for k in ('latent',) + (('param',) if params else ()) + ('x', 'x_rec', 'x_target', 'x_pred')}
    with torch.no_grad():
        for x, context, extra, context_extra in loader(data, 1000, shuffle=False):
            x, context, extra, context_extra = (v.to(device) for v in (x, context, extra, context_extra))
            stats = model.encode(x, context[:, :-1])
            phys, z_aux1, z_aux2 = model.draw(*stats[:3], hard_z=True)
            target = context[:, -1]
            latent = (phys, z_aux1, z_aux2) if model.INFER_PHYS else (z_aux1, z_aux2)
            keep['latent'].append(torch.cat(latent, dim=1).cpu())
            if params:
                keep['param'].append(extra.cpu())
            keep['x'].append(x.cpu())
            keep['x_rec'].append(model.decode(phys, z_aux1, z_aux2, system.initial_state(x, extra))['x'].cpu())
            keep['x_target'].append(target.cpu())
            init_target = system.initial_state(target, context_extra[:, -1])
            keep['x_pred'].append(model.decode(phys, z_aux1, z_aux2, init_target)['x'].cpu())
    a = {k: torch.cat(v).numpy().astype(np.float64) for k, v in keep.items()}
    sse = lambda u, v: float(((system.eval_obs(u) - system.eval_obs(v)) ** 2).sum(system.SUM_DIMS).mean())
    m = {'model': args.model, 'seed': args.seed, 'ckpt': os.path.relpath(args.ckpt, folder),
         'data': os.path.relpath(args.data, folder), 'n': len(a['x'])}
    if model.INFER_PHYS:
        m['zp_mse'] = float(((a['latent'][:, 0] - a['param'][:, 0]) ** 2).mean())
    if params:
        param = a['param'][:, system.PARAM_COLUMNS]
        m['weak_mcc'], m['strong_mcc'] = weak_mcc(param, a['latent']), mean_corr_coef(param, a['latent'])
    m['rec_mse'], m['pred_mse'] = sse(a['x_rec'], a['x']), sse(a['x_pred'], a['x_target'])
    print(json.dumps(m))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + '.json', 'w') as f:
        json.dump(m, f, indent=1)
        f.write('\n')
    np.savez_compressed(args.out + '.npz', **{k: v.astype(np.float32) for k, v in a.items()})


def cli(folder, doc):
    """The command line of a system's evaluate.py (folder: the system's folder, doc: its usage)."""
    system = load(folder)
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, choices=sorted(system.MODELS))
    p.add_argument('--ckpt', required=True)
    p.add_argument('--data', default=os.path.join(folder, 'data', 'data_test.pt'))
    p.add_argument('--out', required=True, help='output prefix for .json and .npz')
    p.add_argument('--seed', type=int, default=None, help='the training seed of the run (recorded only)')
    p.add_argument('--context-seed', type=int, default=0)
    p.add_argument('--device', default=None)
    main(p.parse_args(), system, folder)
