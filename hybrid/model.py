"""Hybrid VAEs, after Takeishi & Kalousis's physics-integrated VAE: what the four systems share.

A system's model has a physics latent z_P (PHYS, e.g. omega), which parameterises the known physics; the neural latent
z_N (z_aux1), which drives a neural term inside the ODE; and z_aux2 (unused if its dimension is negative) for an
output network that adds a residual to the trajectory. The three models of the paper differ only as follows:

  hybrid_vae       z_N has the prior N(0, I), and the encoder sees the query trajectory alone
  meta_hybrid_vae  z_N has a prior conditioned on context trajectories of the same task (their features averaged), and
                   the encoder averages the features of the query and its context
  aphynity         the hybrid_vae model without the output network, trained with APHYNITY's objective (train.py), which
                   penalises the norm of the neural ODE term (aug_derivatives); its weights can start orthogonal
                   (aug_init_gain) and the encoder of z_P starts near the middle of the range of z_P

A system's subclass of BaseHybridVAE (in its system.py) adds the networks (Encoders, Decoders), the physics
(generate_physonly, decode, aug_derivatives) and how x enters the encoders (flatten, unmix).
"""
import math

import torch
from torch import nn

from .mlp import MLP
from .utils import draw_normal


class FeatureExtractor(nn.Module):
    """Trajectories with dim_in values each -> features [n, num_units_feat]."""

    def __init__(self, cfg, dim_in):
        super().__init__()
        self.dim_in = dim_in
        self.func = MLP([dim_in] + cfg['hidlayers_feat'] + [cfg['num_units_feat']], cfg['activation'],
                        actfun_output=True)

    def forward(self, x):
        return self.func(x.reshape(-1, self.dim_in))


def aux_encoders(module, cfg, dim_in):
    """Adds to an encoder module, for z_aux1 and z_aux2 if used, a feature extractor of trajectories with dim_in values
    and the heads of the mean and log-variance (func_feat_{aux}, func_z_{aux}_mean, func_z_{aux}_lnvar)."""
    units, act = cfg['num_units_feat'], cfg['activation']
    for aux in ('aux1', 'aux2'):
        dim = cfg[f'dim_z_{aux}']
        if dim > 0:
            setattr(module, f'func_feat_{aux}', FeatureExtractor(cfg, dim_in))
            setattr(module, f'func_z_{aux}_mean', MLP([units] + cfg[f'hidlayers_{aux}_enc'] + [dim], act))
            setattr(module, f'func_z_{aux}_lnvar', MLP([units] + cfg[f'hidlayers_{aux}_enc'] + [dim], act))


def phys_heads(cfg, name):
    """The heads of the mean (positive, through a softplus) and the log-variance of the physics latent `name`."""
    units, act, hidden = cfg['num_units_feat'], cfg['activation'], cfg[f'hidlayers_{name}']
    return nn.Sequential(MLP([units] + hidden + [1], act), nn.Softplus()), MLP([units] + hidden + [1], act)


class BaseHybridVAE(nn.Module):
    PHYS = 'omega'  # the physics latent: its range cfg['range_' + PHYS], its heads enc.func_{PHYS}_mean / _lnvar
    FEASIBLE = None  # a drawn physics latent is clamped to this range
    INFER_PHYS = True  # False if the physics parameter is known (no KL term, not a latent)
    Encoders = Decoders = None  # the system's networks

    def __init__(self, cfg, meta=False, aphynity=False):
        super().__init__()
        self.meta, self.aphynity = meta, aphynity
        self.dim_t, self.dim_z_aux1, self.dim_z_aux2 = cfg['dim_t'], cfg['dim_z_aux1'], cfg['dim_z_aux2']
        self.range_phys = cfg[f'range_{self.PHYS}']
        self.dec, self.enc = self.Decoders(cfg), self.Encoders(cfg)
        self.intg_lev = cfg['intg_lev']
        dt_intg = cfg['dt'] / float(self.intg_lev)
        self.len_intg = (self.dim_t - 1) * self.intg_lev + 1
        self.register_buffer('t_intg', torch.linspace(0.0, dt_intg * (self.len_intg - 1), self.len_intg))
        if aphynity and cfg.get('aug_init_gain'):  # APHYNITY's initialisation of its augmentation network
            for m in self.dec.func_aux1.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=cfg['aug_init_gain'])
                    nn.init.zeros_(m.bias)
        if aphynity and self.INFER_PHYS:  # z_P's encoder starts near the middle of its range, as APHYNITY starts
            mid = 0.5 * (self.range_phys[0] + self.range_phys[1])  # its physical parameters
            nn.init.constant_(self.phys_mean[0].net[-1].bias, math.log(math.expm1(mid)))

    @property
    def phys_mean(self):
        return getattr(self.enc, f'func_{self.PHYS}_mean')

    def flatten(self, x):
        """x as the encoders take it."""
        raise NotImplementedError

    def unmix(self, x_, z_aux1_stat, z_aux2_stat):
        """The part of x_ explained by the physics: as its encoder takes it, and as encode returns it."""
        raise NotImplementedError

    def feature_input(self, x):
        """A trajectory as the feature extractors of z_aux1 and z_aux2 take it."""
        return x

    def context_list(self, context):
        """The k context trajectories of context [n, k, ...] as a list."""
        return [context[:, i] for i in range(context.shape[1])]

    def _stat(self, aux, feature):
        if getattr(self, f'dim_z_{aux}') > 0:
            return {'mean': getattr(self.enc, f'func_z_{aux}_mean')(feature[aux]),
                    'lnvar': getattr(self.enc, f'func_z_{aux}_lnvar')(feature[aux])}
        return None

    def _features(self, trajectories):
        """Features of z_aux1 / z_aux2 averaged over a list of trajectory batches."""
        feature = {}
        for aux in ('aux1', 'aux2'):
            if getattr(self, f'dim_z_{aux}') > 0:
                feats = [getattr(self.enc, f'func_feat_{aux}')(self.feature_input(x)) for x in trajectories]
                feature[aux] = sum(feats) / len(feats)
        return feature

    def priors(self, n, device, context=None):
        """p(z_P), and p(z_aux1), p(z_aux2): N(0, I), or for meta_hybrid_vae conditioned on the context."""
        lo, hi = self.range_phys
        prior_phys = {'mean': torch.ones(n, 1, device=device) * 0.5 * (lo + hi),
                      'lnvar': 2.0 * torch.log(torch.ones(n, 1, device=device) * max(1e-3, 0.866 * (hi - lo)))}
        feature = self._features(self.context_list(context)) if self.meta else {}
        priors = []
        for aux in ('aux1', 'aux2'):
            dim = max(0, getattr(self, f'dim_z_{aux}'))
            if self.meta and dim > 0:
                priors.append(self._stat(aux, feature))
            else:
                priors.append({'mean': torch.zeros(n, dim, device=device), 'lnvar': torch.zeros(n, dim, device=device)})
        return prior_phys, priors[0], priors[1]

    def encode(self, x, context=None):
        """q(z_P | x), q(z_aux1 | x [and context]), q(z_aux2 | ...), and the unmixed x."""
        x_ = self.flatten(x)
        n, device = x_.shape[0], x_.device
        feature = self._features([x_] + (self.context_list(context) if self.meta else []))
        stats = []
        for aux in ('aux1', 'aux2'):
            stat = self._stat(aux, feature)
            stats.append(stat if stat is not None else {'mean': torch.empty(n, 0, device=device),
                                                        'lnvar': torch.empty(n, 0, device=device)})
        z_aux1_stat, z_aux2_stat = stats
        unmixed, unmixed_out = self.unmix(x_, z_aux1_stat, z_aux2_stat)
        feature_phy = self.enc.func_feat_phy(unmixed)
        phys_stat = {'mean': self.phys_mean(feature_phy),
                     'lnvar': getattr(self.enc, f'func_{self.PHYS}_lnvar')(feature_phy)}
        return phys_stat, z_aux1_stat, z_aux2_stat, unmixed_out

    def draw(self, phys_stat, z_aux1_stat, z_aux2_stat, hard_z=False):
        """Posterior samples (or the means if hard_z), z_P clamped to FEASIBLE."""
        if hard_z:
            phys, z_aux1, z_aux2 = (s['mean'].clone() for s in (phys_stat, z_aux1_stat, z_aux2_stat))
        else:
            phys, z_aux1, z_aux2 = (draw_normal(s['mean'], s['lnvar']) for s in (phys_stat, z_aux1_stat, z_aux2_stat))
        phys = torch.min(torch.ones_like(phys) * self.FEASIBLE[1], torch.max(torch.ones_like(phys) * self.FEASIBLE[0],
                                                                             phys))
        return phys, z_aux1, z_aux2
