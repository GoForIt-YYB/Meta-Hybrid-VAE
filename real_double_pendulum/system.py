"""The real double pendulum: the settings of the three models, the physics and the networks.

The physics part is the double pendulum with the arm lengths of the recorded pendulum, unit mass ratio and the known
gravity 9.81, integrated from the observed initial state (angles and velocities); it misses the friction and whatever
else moves the real pendulum. The neural latent z_N (z_aux1) drives a neural term inside the ODE (the two angular
accelerations), and an output network (aux2) adds a residual to the trajectory of the two angles. Angles enter the
encoders and the errors as their cosines and sines. The models, their training and evaluation are in ../hybrid/.
"""
import numpy as np
import torch
from torch import nn
from torchdiffeq import odeint

from hybrid.mlp import MLP
from hybrid.model import BaseHybridVAE, FeatureExtractor, aux_encoders, phys_heads
from hybrid.utils import draw_normal

# The settings of the paper's runs; for aphynity, APHYNITY's settings for the pendulum, with tau2 chosen from 1e-3,
# 1e-2, ..., 100 by the validation reconstruction error.
COMMON = dict(
    dim_t=20, dt=0.01, intg_lev=1, activation='elu', x_lnvar=-9.0, range_omega=[9.5, 10.5],
    hidlayers_feat=[128, 128], num_units_feat=256, hidlayers_aux1_dec=[64, 64], hidlayers_aux2_dec=[128, 128],
    hidlayers_aux1_enc=[64, 32], hidlayers_aux2_enc=[64, 32], hidlayers_unmixer=[128, 128], hidlayers_omega=[64, 32],
    # optimisation
    learning_rate=5e-4, weight_decay=1e-6, adam_eps=1e-3, grad_clip=5.0, batch_size=500, epochs=1000, k_shot=7,
    # loss weights (phys-vae's regularisers)
    balance_kld=1.0, balance_unmix=1e-3, balance_dataug=1e-1, balance_lact_dec=1e-2, balance_lact_enc=1e-2,
)
MODELS = {
    'meta_hybrid_vae': dict(COMMON, dim_z_aux1=4, dim_z_aux2=1, meta=True, aphynity=False),
    'hybrid_vae': dict(COMMON, dim_z_aux1=4, dim_z_aux2=1, meta=False, aphynity=False),
    # lambda0, tau2: the weight of the trajectory error and its growth; niter: steps per batch; min_op: the norm of the
    # neural ODE term; aug_init_gain: orthogonal initialisation of its network
    'aphynity': dict(COMMON, dim_z_aux1=4, dim_z_aux2=-1, meta=False, aphynity=True, lambda0=1.0, tau2=100.0, niter=5,
                     min_op='l2_normalized', aug_init_gain=0.2),
}
EXTRA = 'init'  # the loader returns the observed initial states with the trajectories
PARAM_COLUMNS = None  # the true generative factors are unknown

GRAVITY, L1, L2 = 9.81, 0.091, 0.070  # m/s^2, and the arm lengths of the recorded pendulum in m


def initial_state(x, extra):
    """The decoder starts from the observed initial states [n, 4]."""
    return extra


def cos_sin(x):
    """Angles [..., 2] -> their cosines and sines [..., 4]."""
    return torch.cat((x.cos(), x.sin()), dim=-1)


obs = cos_sin


def eval_obs(x):
    return np.concatenate((np.cos(x), np.sin(x)), axis=-1)


def double_pendulum(yy):
    """The recorded double pendulum (known gravity and arm lengths, unit mass ratio): d/dt (th1, th2, th1', th2')."""
    th1, th2, thdot1, thdot2 = yy[:, [0]], yy[:, [1]], yy[:, [2]], yy[:, [3]]
    c, s = torch.cos(th1 - th2), torch.sin(th1 - th2)
    thdot1sq, thdot2sq = thdot1 ** 2, thdot2 ** 2
    denominator = 1 + s ** 2
    term1 = GRAVITY * torch.sin(th2) * c - s * (L1 * thdot1sq * c + L2 * thdot2sq) - (1 + 1) * GRAVITY * torch.sin(th1)
    thdotdot1 = term1 / (L1 * denominator)
    term2 = ((1 + 1) * (L1 * thdot1sq * s - GRAVITY * torch.sin(th2) + GRAVITY * torch.sin(th1) * c)
             + L2 * thdot2sq * s * c)
    thdotdot2 = term2 / (L2 * denominator)
    return torch.cat((thdot1, thdot2, thdotdot1, thdotdot2), dim=-1)


class Decoders(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.register_buffer('param_x_lnvar', torch.ones(1) * cfg['x_lnvar'])
        if cfg['dim_z_aux1'] >= 0:  # z_aux1, (angles, angular velocities) -> neural part of the angular accelerations
            self.func_aux1 = MLP([cfg['dim_z_aux1'] + 4] + cfg['hidlayers_aux1_dec'] + [2], cfg['activation'])
        if cfg['dim_z_aux2'] >= 0:  # G, z_aux1, z_aux2 -> residual added to the trajectory
            self.func_aux2_res = MLP([1 + max(0, cfg['dim_z_aux1']) + cfg['dim_z_aux2']] + cfg['hidlayers_aux2_dec']
                                     + [cfg['dim_t'] * 2], cfg['activation'])


class Encoders(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim_f = cfg['dim_t'] * 4
        aux_encoders(self, cfg, dim_f)
        # x, z_aux1, z_aux2 -> correction that "unmixes" x into its physics part; that part -> G
        self.func_unmixer_res = MLP([dim_f + max(cfg['dim_z_aux1'], 0) + max(cfg['dim_z_aux2'], 0)]
                                    + cfg['hidlayers_unmixer'] + [dim_f], cfg['activation'])
        self.func_feat_phy = FeatureExtractor(cfg, dim_f)
        self.func_omega_mean, self.func_omega_lnvar = phys_heads(cfg, 'omega')


class HybridVAE(BaseHybridVAE):
    INFER_PHYS = False  # G is the known gravity
    Encoders, Decoders = Encoders, Decoders

    def flatten(self, x):
        return x.view(-1, self.dim_t, 2)

    def feature_input(self, x):
        return cos_sin(x)

    def unmix(self, x_, z_aux1_stat, z_aux2_stat):
        n = x_.shape[0]
        f = cos_sin(x_).reshape(n, -1)
        unmixed = torch.tanh(f + self.enc.func_unmixer_res(torch.cat((f, z_aux1_stat['mean'], z_aux2_stat['mean']), 1)))
        return unmixed, unmixed.reshape(n, self.dim_t, 4)

    def draw(self, omega_stat, z_aux1_stat, z_aux2_stat, hard_z=False):
        """Posterior samples (or the means if hard_z) of z_aux1, z_aux2; G is the known gravity."""
        if hard_z:
            z_aux1, z_aux2 = (s['mean'].clone() for s in (z_aux1_stat, z_aux2_stat))
        else:
            z_aux1, z_aux2 = (draw_normal(s['mean'], s['lnvar']) for s in (z_aux1_stat, z_aux2_stat))
        return torch.ones_like(omega_stat['mean']) * GRAVITY, z_aux1, z_aux2

    def aug_derivatives(self, z_aux1, states):
        """The neural ODE term (APHYNITY's F_a) at states [n, dim_t, 4]: [n, dim_t, 4]."""
        n, steps = states.shape[:2]
        f = self.dec.func_aux1(torch.cat([z_aux1.unsqueeze(1).expand(n, steps, -1), states], dim=2)).view(n, steps, 2)
        return torch.cat([torch.zeros_like(f), f], dim=2)

    def generate_physonly(self, omega, init):
        """Trajectories [n, dim_t, 2] of the physics part alone from the states init [n, 4]."""
        yy_seq = odeint(lambda t, yy: double_pendulum(yy), init, self.t_intg, method='euler')
        return yy_seq[range(0, self.len_intg, self.intg_lev), :, :2].transpose(1, 0)

    def decode(self, omega, z_aux1, z_aux2, init, full=False):
        """Trajectories [n, dim_t, 2] from the states init [n, 4]: x (physics + neural ODE + output residual), its
        log-variance and the states [n, dim_t, 4] of the physics + neural ODE; with full also x_PA, x_PB and x_P as for
        the pendulum."""
        n, device = omega.shape[0], omega.device

        def ode(t, yy):
            yy_pa = yy[:, [0, 1, 2, 3]]
            dyy_pa = double_pendulum(yy_pa)
            if self.dim_z_aux1 >= 0:
                dyy_aux = torch.cat([torch.zeros(n, 2, device=device),
                                     self.dec.func_aux1(torch.cat([z_aux1, yy_pa], dim=1))], dim=1)
            else:
                dyy_aux = torch.zeros(n, 4, device=device)
            return torch.cat([dyy_pa + dyy_aux] + ([double_pendulum(yy[:, [4, 5, 6, 7]])] if full else []), dim=1)

        initcond = torch.cat([init, init.clone()], dim=1) if full else init
        yy_seq = odeint(ode, initcond, self.t_intg, method='euler')[range(0, self.len_intg, self.intg_lev)]
        out = {'x_PA': yy_seq[:, :, :2].transpose(1, 0), 'states': yy_seq[:, :, 0:4].transpose(0, 1),
               'lnvar': self.dec.param_x_lnvar}
        out['x'] = out['x_PA'].clone()
        if full:
            out['x_P'] = yy_seq[:, :, 4:6].transpose(1, 0)
            out['x_PB'] = out['x_P'].clone()
        if self.dim_z_aux2 >= 0:
            res = self.dec.func_aux2_res(torch.cat((omega, z_aux1, z_aux2), dim=1)).reshape(n, self.dim_t, 2)
            out['x'] = out['x'] + res
            if full:
                out['x_PB'] = out['x_PB'] + res
        return out
