"""The forced damped pendulum: the settings of the three models, the physics and the networks.

The physics part is the ideal pendulum phi'' = -omega^2 sin(phi), with omega the physics latent z_P. The neural latent
z_N (z_aux1) drives a neural term inside the ODE, and an output network (aux2) adds a residual to the trajectory. The
models, their training and evaluation are in ../hybrid/.
"""
import torch
from torch import nn
from torchdiffeq import odeint

from hybrid.mlp import MLP
from hybrid.model import BaseHybridVAE, FeatureExtractor, aux_encoders, phys_heads

# The settings of the paper's runs; for aphynity, APHYNITY's settings for the pendulum, with tau2 chosen from 1e-3,
# 1e-2, ..., 100 by the validation reconstruction error.
COMMON = dict(
    dim_t=50, dt=0.05, intg_lev=1, activation='elu', x_lnvar=-9.0, range_omega=[0.392, 3.53],
    hidlayers_feat=[128, 128], num_units_feat=256, hidlayers_aux1_dec=[64, 64], hidlayers_aux2_dec=[128, 128],
    hidlayers_aux1_enc=[64, 32], hidlayers_aux2_enc=[64, 32], hidlayers_unmixer=[128, 128], hidlayers_omega=[64, 32],
    # optimisation
    learning_rate=1e-3, weight_decay=1e-6, adam_eps=1e-3, grad_clip=5.0, batch_size=1000, epochs=250, k_shot=7,
    # loss weights (phys-vae's regularisers)
    balance_kld=1.0, balance_unmix=1e-3, balance_dataug=1e-1, balance_lact_dec=1e-2, balance_lact_enc=1e-2,
)
MODELS = {
    'meta_hybrid_vae': dict(COMMON, dim_z_aux1=3, dim_z_aux2=0, meta=True, aphynity=False),
    'hybrid_vae': dict(COMMON, dim_z_aux1=3, dim_z_aux2=0, meta=False, aphynity=False),
    # lambda0, tau2: the weight of the trajectory error and its growth; niter: steps per batch; min_op: the norm of the
    # neural ODE term; aug_init_gain: orthogonal initialisation of its network
    'aphynity': dict(COMMON, dim_z_aux1=3, dim_z_aux2=-1, meta=False, aphynity=True, lambda0=1.0, tau2=100.0, niter=5,
                     min_op='l2_normalized', aug_init_gain=0.2),
}


def initial_state(x, extra):
    """The decoder starts at rest from the first angle [n, 1] of trajectories x [n, dim_t]."""
    return x[:, 0].clone().view(-1, 1)


def pendulum(omega_sq, yy):
    """The ideal pendulum: d/dt (y, y') = (y', -omega^2 sin y)."""
    return torch.cat([yy[:, 1].reshape(-1, 1), -omega_sq * torch.sin(yy[:, 0].view(-1, 1))], dim=1)


class Decoders(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.register_buffer('param_x_lnvar', torch.ones(1) * cfg['x_lnvar'])
        if cfg['dim_z_aux1'] >= 0:  # z_aux1, (y, y'), t -> neural part of y''
            self.func_aux1 = MLP([cfg['dim_z_aux1'] + 3] + cfg['hidlayers_aux1_dec'] + [1], cfg['activation'])
        if cfg['dim_z_aux2'] >= 0:  # omega, z_aux1, z_aux2 -> residual added to the trajectory
            self.func_aux2_res = MLP([1 + max(0, cfg['dim_z_aux1']) + cfg['dim_z_aux2']] + cfg['hidlayers_aux2_dec']
                                     + [cfg['dim_t']], cfg['activation'])


class Encoders(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        aux_encoders(self, cfg, cfg['dim_t'])
        # x, z_aux1, z_aux2 -> correction that "unmixes" x into its physics part; that part -> omega
        self.func_unmixer_res = MLP([cfg['dim_t'] + max(cfg['dim_z_aux1'], 0) + max(cfg['dim_z_aux2'], 0)]
                                    + cfg['hidlayers_unmixer'] + [cfg['dim_t']], cfg['activation'])
        self.func_feat_phy = FeatureExtractor(cfg, cfg['dim_t'])
        self.func_omega_mean, self.func_omega_lnvar = phys_heads(cfg, 'omega')


class HybridVAE(BaseHybridVAE):
    FEASIBLE = (0.0, 20.0)  # a drawn omega is clamped to this range
    Encoders, Decoders = Encoders, Decoders

    def flatten(self, x):
        return x.view(-1, self.dim_t)

    def unmix(self, x_, z_aux1_stat, z_aux2_stat):
        unmixed = x_ + self.enc.func_unmixer_res(torch.cat((x_, z_aux1_stat['mean'], z_aux2_stat['mean']), dim=1))
        return unmixed, unmixed

    def aug_derivatives(self, z_aux1, states):
        """The neural ODE term (APHYNITY's F_a) at states [n, dim_t, 2] at the observation times: [n, dim_t, 2]."""
        n, steps = states.shape[:2]
        t = self.t_intg[range(0, self.len_intg, self.intg_lev)].view(1, steps, 1).expand(n, steps, 1)
        inp = torch.cat([z_aux1.unsqueeze(1).expand(n, steps, -1), states, t], dim=2)
        f = self.dec.func_aux1(inp).view(n, steps, 1)
        return torch.cat([torch.zeros_like(f), f], dim=2)

    def generate_physonly(self, omega, init_y):
        """Trajectories of the physics part alone, from angle init_y at rest."""
        n = omega.shape[0]
        initcond = torch.cat([init_y, torch.zeros(n, 1, device=omega.device)], dim=1)
        yy_seq = odeint(lambda t, yy: pendulum(omega.pow(2), yy), initcond, self.t_intg, method='euler')
        return yy_seq[range(0, self.len_intg, self.intg_lev), :, 0].T

    def decode(self, omega, z_aux1, z_aux2, init_y, full=False):
        """Trajectories from angle init_y at rest: x (physics + neural ODE + output residual), its log-variance and the
        states (angle, angular velocity) [n, dim_t, 2] of the physics + neural ODE; with full also x_PA (physics +
        neural ODE), x_PB (physics + residual) and x_P (physics alone)."""
        n, device = omega.shape[0], omega.device
        omega_sq = omega.pow(2)

        def ode(t, yy):
            yy_pa = yy[:, [0, 1]]
            dyy_pa = pendulum(omega_sq, yy_pa)
            if self.dim_z_aux1 >= 0:
                dyy_aux = torch.cat([torch.zeros(n, 1, device=device),
                                     self.dec.func_aux1(torch.cat([z_aux1, yy_pa, t.expand(n, 1)], dim=1))], dim=1)
            else:
                dyy_aux = torch.zeros(n, 2, device=device)
            return torch.cat([dyy_pa + dyy_aux] + ([pendulum(omega_sq, yy[:, [2, 3]])] if full else []), dim=1)

        tmp = torch.zeros(n, 1, device=device)
        initcond = torch.cat([init_y, tmp, init_y, tmp.clone()] if full else [init_y, tmp], dim=1)
        yy_seq = odeint(ode, initcond, self.t_intg, method='euler')[range(0, self.len_intg, self.intg_lev)]
        out = {'x_PA': yy_seq[:, :, 0].T, 'states': yy_seq[:, :, 0:2].transpose(0, 1), 'lnvar': self.dec.param_x_lnvar}
        out['x'] = out['x_PA'].clone()
        if full:
            out['x_P'] = yy_seq[:, :, 2].T
            out['x_PB'] = out['x_P'].clone()
        if self.dim_z_aux2 >= 0:
            res = self.dec.func_aux2_res(torch.cat((omega, z_aux1, z_aux2), dim=1))
            out['x'] = out['x'] + res
            if full:
                out['x_PB'] = out['x_PB'] + self.dec.func_aux2_res(torch.cat((omega, z_aux1, z_aux2), dim=1))
        return out
