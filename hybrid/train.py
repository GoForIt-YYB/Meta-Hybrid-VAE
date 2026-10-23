"""Training of a system's three models (its train.py runs it), keeping the epoch with the lowest validation
reconstruction error (model.pt).

hybrid_vae and meta_hybrid_vae maximise the ELBO with phys-vae's regularisers: R_unmix (the unmixed trajectory should
follow the physics part), R_dataug (z_P is recovered from trajectories of the physics alone) and R_lact (the parts of
the decoder stay close). meta_hybrid_vae conditions the prior and the posterior of z_N on k context trajectories of the
same task. Every epoch draws new context sets.

aphynity decodes the posterior means (z_P clamped to its feasible range, as in evaluation) and minimises APHYNITY's
objective (Yin et al., 2021): lambda x the mean squared trajectory error + the squared norm of the neural ODE term at
the states of the decoded trajectory, relative to the norm of the state with min_op 'l2_normalized'. It takes niter
steps on each batch, after which lambda (from lambda0) grows by tau2 x the trajectory error.

The validation error decodes the posterior means.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .data import TaskData, loader
from .systems import load
from .utils import kldiv_normal_normal


def losses(model, cfg, x, extra, context, system):
    """Loss terms of a training batch (hybrid_vae, meta_hybrid_vae): reconstruction error, KL and the three
    regularisers."""
    n, device = x.shape[0], x.device
    sse = lambda d: torch.sum(d.pow(2), dim=system.SUM_DIMS)
    phys_stat, z_aux1_stat, z_aux2_stat, unmixed = model.encode(x, context)
    phys, z_aux1, z_aux2 = model.draw(phys_stat, z_aux1_stat, z_aux2_stat)
    init = system.initial_state(x, extra)
    out = model.decode(phys, z_aux1, z_aux2, init, full=True)
    t = {'recerr_sq': sse(system.obs(out['x']) - system.obs(x)).mean()}
    prior_phys, prior_z_aux1, prior_z_aux2 = model.priors(n, device, context)
    kl = [kldiv_normal_normal(stat['mean'], stat['lnvar'], prior['mean'], prior['lnvar']) if dim > 0
          else torch.zeros(1, device=device)
          for dim, stat, prior in [(cfg['dim_z_aux1'], z_aux1_stat, prior_z_aux1),
                                   (cfg['dim_z_aux2'], z_aux2_stat, prior_z_aux2)]]
    kldiv = kl[0] + kl[1]
    if model.INFER_PHYS:
        kldiv = kldiv + kldiv_normal_normal(phys_stat['mean'], phys_stat['lnvar'], prior_phys['mean'],
                                            prior_phys['lnvar'])
    t['kldiv'] = kldiv.mean()
    t['unmix'] = sse(unmixed - system.obs(out['x_P']).detach()).mean()
    model.eval()
    with torch.no_grad():  # trajectories of the physics alone with a random z_P
        lo, hi = cfg[f'range_{model.PHYS}']
        aug_phys = torch.rand((n, 1), device=device) * (hi - lo) + lo
        aug_x_p = model.generate_physonly(aug_phys, init.detach())
    model.train()
    t['dataug'] = (model.phys_mean(model.enc.func_feat_phy(system.obs(aug_x_p.detach()))) - aug_phys).pow(2).mean()
    dif = lambda a, b: sse(a - b).mean()
    t['lact_dec'] = (0.25 * dif(out['x_PA'], out['x_P']) + 0.25 * dif(out['x_PB'], out['x_P'])
                     + 0.25 * dif(out['x'], out['x_PA']) + 0.25 * dif(out['x'], out['x_PB']))
    return t, torch.exp(out['lnvar'])


def total_loss(cfg, t, x_var, system):
    """The objective of a batch (hybrid_vae, meta_hybrid_vae) from its loss terms."""
    return (t['recerr_sq'] + system.kld_term(cfg, t['kldiv'], x_var) + cfg['balance_unmix'] * t['unmix']
            + cfg['balance_dataug'] * t['dataug'] + cfg['balance_lact_dec'] * t['lact_dec'])


def aphynity_losses(model, cfg, x, extra, system):
    """APHYNITY's loss terms of a training batch: the mean squared trajectory error and the squared norm of the neural
    ODE term at the states of the decoded trajectory (relative to the norm of the state with 'l2_normalized')."""
    stats = model.encode(x)[:3]
    out = model.decode(*model.draw(*stats, hard_z=True), system.initial_state(x, extra))
    states = out['states'].detach()
    norm = system.state_norm(model.aug_derivatives(stats[1]['mean'], states))
    if cfg['min_op'] == 'l2_normalized':
        norm = norm / (system.state_norm(states) + 1e-5)
    return {'traj': F.mse_loss(system.obs(out['x']), system.obs(x)), 'op': norm.pow(2).mean()}


def validate(model, data_loader, device, system):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, context, extra, _ in data_loader:
            x, context, extra = x.to(device), context.to(device), extra.to(device)
            stats = model.encode(x, context)
            out = model.decode(*model.draw(*stats[:3], hard_z=True), system.initial_state(x, extra))
            err = torch.sum((system.obs(out['x']) - system.obs(x)).pow(2), dim=system.SUM_DIMS)
            # the error of each trajectory, averaged over its components where it has several
            total += err.sum().item() if err.dim() == 1 else err.mean().item() * len(x)
            n += len(x)
    model.train()
    return total / n


def main(args, system):
    cfg = system.MODELS[args.model]
    epochs = args.epochs or cfg['epochs']
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out, exist_ok=True)
    train_set = TaskData(os.path.join(args.data_dir, 'data_train.pt'), cfg['k_shot'], seed=args.seed,
                         extra=system.EXTRA)
    valid_set = TaskData(os.path.join(args.data_dir, 'data_valid.pt'), cfg['k_shot'], seed=0, extra=system.EXTRA)
    train_loader = loader(train_set, cfg['batch_size'], shuffle=True)
    valid_loader = loader(valid_set, cfg['batch_size'], shuffle=False)
    model = system.HybridVAE(cfg, meta=cfg['meta'], aphynity=cfg['aphynity']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'],
                                 eps=cfg['adam_eps'])

    def step(loss):
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(model.parameters(), cfg['grad_clip'])
        optimizer.step()

    with open(os.path.join(args.out, 'args.json'), 'w') as f:
        json.dump(dict(cfg, model=args.model, seed=args.seed, epochs=epochs), f, indent=1)
    best, lamda = float('inf'), cfg.get('lambda0')
    log = open(os.path.join(args.out, 'log.txt'), 'w')
    terms = 'traj op lambda' if cfg['aphynity'] else 'recerr_sq kldiv unmix dataug lact_dec'
    print(f'# epoch train_{terms} valid_recerr_sq seconds', file=log, flush=True)
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_set.resample()
        sums = {}
        for x, context, extra, _ in train_loader:
            x, context, extra = x.to(device), context.to(device), extra.to(device)
            if cfg['aphynity']:
                for _ in range(cfg['niter']):
                    t = aphynity_losses(model, cfg, x, extra, system)
                    step(lamda * t['traj'] + t['op'])
                lamda += cfg['tau2'] * t['traj'].item()
            else:
                t, x_var = losses(model, cfg, x, extra, context, system)
                step(total_loss(cfg, t, x_var, system))
            for k, v in t.items():
                sums[k] = sums.get(k, 0.0) + v.item() * len(x)
        m = [v / len(train_set) for v in sums.values()] + ([lamda] if cfg['aphynity'] else [])
        valid = validate(model, valid_loader, device, system)
        saved = valid < best
        if saved:
            best = valid
            torch.save(model.state_dict(), os.path.join(args.out, 'model.pt'))
        print(f"{epoch} {' '.join(f'{v:.6e}' for v in m)} {valid:.6e} {time.time() - t0:.1f}"
              + (' saved' if saved else ''), file=log, flush=True)
    log.close()


def cli(folder, doc):
    """The command line of a system's train.py (folder: the system's folder, doc: its usage)."""
    system = load(folder)
    epochs = ', '.join(str(e) for e in sorted({c['epochs'] for c in system.MODELS.values()}))
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, choices=sorted(system.MODELS))
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--data-dir', default=os.path.join(folder, 'data'))
    p.add_argument('--out', required=True, help='run directory (model.pt, args.json, log.txt)')
    p.add_argument('--epochs', type=int, default=0, help=f'default: the model setting ({epochs})')
    p.add_argument('--device', default=None, help='default: cuda if available, else cpu')
    main(p.parse_args(), system)
