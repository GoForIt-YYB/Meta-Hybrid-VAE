"""The double pendulum: the settings of the three models, the physics and the networks.

The physics part is the double pendulum with unit arm lengths and unit mass ratio in the gravity G, the physics latent
z_P (named omega in the code); the neural latent z_N (z_aux1) drives a neural term inside the ODE (the two angular
accelerations), and an output network (aux2) adds a residual to the trajectory of the two angles. Training compares
the angles; the evaluation errors compare their cosines and sines. The models, their training and evaluation are in
../hybrid/.
"""
import numpy as np
import torch
from torch import nn
from torchdiffeq import odeint

from hybrid.mlp import MLP
from hybrid.model import BaseHybridVAE, FeatureExtractor, aux_encoders, phys_heads

# For aphynity, APHYNITY's settings for the pendulum, with tau2 chosen from 1e-3, 1e-2, ..., 100 by the validation
# reconstruction error.
COMMON = dict(
    dim_t=80, dt=0.025, intg_lev=1, activation='elu', x_lnvar=-9.0, range_omega=[4.5, 15.5],
    hidlayers_feat=[128, 128], num_units_feat=256, hidlayers_aux1_dec=[64, 64], hidlayers_aux2_dec=[128, 128],
    hidlayers_aux1_enc=[64, 32], hidlayers_aux2_enc=[64, 32], hidlayers_unmixer=[128, 128], hidlayers_omega=[64, 32],
    # optimisation
    learning_rate=5e-4, weight_decay=1e-6, adam_eps=1e-3, grad_clip=5.0, batch_size=500, epochs=500, k_shot=7,
    # loss weights (phys-vae's regularisers)
    balance_kld=1.0, balance_unmix=1e-3, balance_dataug=1e-1, balance_lact_dec=1e-2, balance_lact_enc=1e-2,
)
MODELS = {
    'meta_hybrid_vae': dict(COMMON, dim_z_aux1=1, dim_z_aux2=0, meta=True, aphynity=False),
    'hybrid_vae': dict(COMMON, dim_z_aux1=1, dim_z_aux2=0, meta=False, aphynity=False),
    # lambda0, tau2: the weight of the trajectory error and its growth; niter: steps per batch; min_op: the norm of the
    # neural ODE term; aug_init_gain: orthogonal initialisation of its network
    'aphynity': dict(COMMON, dim_z_aux1=1, dim_z_aux2=-1, meta=False, aphynity=True, lambda0=1.0, tau2=10.0, niter=5,
                     min_op='l2_normalized', aug_init_gain=0.2),
}
PARAM_COLUMNS = slice(0, 2)  # G and the mass ratio (the arm lengths are fixed)


def initial_state(x, extra):
    """The decoder starts at rest from the first angles [n, 2] of trajectories x [n, dim_t, 2]."""
    return x[:, 0].clone().view(-1, 2)


def eval_obs(x):
    """Angles [..., 2] -> their cosines and sines [..., 4]."""
    return np.concatenate((np.cos(x), np.sin(x)), axis=-1)


def double_pendulum(G, yy):
    """The double pendulum with unit arm lengths and mass ratio: d/dt (th1, th2, th1', th2')."""
    th1, th2, thdot1, thdot2 = yy[:, [0]], yy[:, [1]], yy[:, [2]], yy[:, [3]]
    c, s = torch.cos(th1 - th2), torch.sin(th1 - th2)
    thdot1sq, thdot2sq = thdot1 ** 2, thdot2 ** 2
    denominator = 1 + s ** 2
    term1 = G * torch.sin(th2) * c - s * (1 * thdot1sq * c + 1 * thdot2sq) - (1 + 1) * G * torch.sin(th1)
    thdotdot1 = term1 / (1 * denominator)
    term2 = (1 + 1) * (1 * thdot1sq * s - G * torch.sin(th2) + G * torch.sin(th1) * c) + 1 * thdot2sq * s * c
    thdotdot2 = term2 / (1 * denominator)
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
        aux_encoders(self, cfg, cfg['dim_t'] * 2)
        # x, z_aux1, z_aux2 -> correction that "unmixes" x into its physics part; that part -> G
        self.func_unmixer_res = MLP([cfg['dim_t'] * 2 + max(cfg['dim_z_aux1'], 0) + max(cfg['dim_z_aux2'], 0)]
                                    + cfg['hidlayers_unmixer'] + [cfg['dim_t'] * 2], cfg['activation'])
        self.func_feat_phy = FeatureExtractor(cfg, cfg['dim_t'] * 2)
        self.func_omega_mean, self.func_omega_lnvar = phys_heads(cfg, 'omega')


class HybridVAE(BaseHybridVAE):
    FEASIBLE = (4.5, 15.5)  # a drawn G is clamped to this range
    Encoders, Decoders = Encoders, Decoders

    def flatten(self, x):
        return x.view(-1, self.dim_t * 2)

    def context_list(self, context):
        k = context.shape[1]
        context = context.reshape(-1, k, self.dim_t * 2)
        return [context[:, i] for i in range(k)]

    def unmix(self, x_, z_aux1_stat, z_aux2_stat):
        unmixed = x_ + self.enc.func_unmixer_res(torch.cat((x_, z_aux1_stat['mean'], z_aux2_stat['mean']), dim=1))
        return unmixed, unmixed.reshape(x_.shape[0], self.dim_t, 2)

    def aug_derivatives(self, z_aux1, states):
        """The neural ODE term (APHYNITY's F_a) at states [n, dim_t, 4]: [n, dim_t, 4]."""
        n, steps = states.shape[:2]
        f = self.dec.func_aux1(torch.cat([z_aux1.unsqueeze(1).expand(n, steps, -1), states], dim=2)).view(n, steps, 2)
        return torch.cat([torch.zeros_like(f), f], dim=2)

    def generate_physonly(self, omega, init_y):
        """Trajectories [n, dim_t, 2] of the physics part alone, from angles init_y [n, 2] at rest."""
        n = omega.shape[0]
        initcond = torch.cat([init_y, torch.zeros(n, 2, device=omega.device)], dim=1)
        yy_seq = odeint(lambda t, yy: double_pendulum(omega, yy), initcond, self.t_intg, method='euler')
        return yy_seq[range(0, self.len_intg, self.intg_lev), :, :2].transpose(1, 0)

    def decode(self, omega, z_aux1, z_aux2, init_y, full=False):
        """Trajectories [n, dim_t, 2] from angles init_y at rest: x (physics + neural ODE + output residual), its
        log-variance and the states (angles, angular velocities) [n, dim_t, 4] of the physics + neural ODE; with full
        also x_PA, x_PB and x_P as for the pendulum."""
        n, device = omega.shape[0], omega.device

        def ode(t, yy):
            yy_pa = yy[:, [0, 1, 2, 3]]
            dyy_pa = double_pendulum(omega, yy_pa)
            if self.dim_z_aux1 >= 0:
                dyy_aux = torch.cat([torch.zeros(n, 2, device=device),
                                     self.dec.func_aux1(torch.cat([z_aux1, yy_pa], dim=1))], dim=1)
            else:
                dyy_aux = torch.zeros(n, 4, device=device)
            return torch.cat([dyy_pa + dyy_aux] + ([double_pendulum(omega, yy[:, [4, 5, 6, 7]])] if full else []),
                             dim=1)

        tmp = torch.zeros(n, 2, device=device)
        initcond = torch.cat([init_y, tmp, init_y, tmp.clone()] if full else [init_y, tmp], dim=1)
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
                out['x_PB'] = out['x_PB'] + self.dec.func_aux2_res(
                    torch.cat((omega, z_aux1, z_aux2), dim=1)).reshape(n, self.dim_t, 2)
        return out
