"""The advection-diffusion system: the settings of the three models, the physics and the networks.

The state is a field y on 20 grid points. The physics part is diffusion alone, dy/dt = a y_ss (a the physics latent
z_P, named dcoeff in the code); the neural latent z_N (z_aux1) drives a neural term inside the ODE (with sin t, cos t),
a linear map gives the observed field, and an output network (aux2, unused here) could add a residual. Errors are
summed over the grid points and the time steps. The models, their training and evaluation are in ../hybrid/.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchdiffeq import odeint

from hybrid.mlp import MLP
from hybrid.model import BaseHybridVAE, FeatureExtractor, aux_encoders, phys_heads

# The settings of the paper's runs; for aphynity, APHYNITY's settings for reaction-diffusion, with tau2 chosen from
# 1e-3, 1e-2, ..., 100 by the validation reconstruction error.
COMMON = dict(
    dim_x=20, dim_t=50, dx=0.1, dt=0.02, intg_lev=2, activation='elu', x_lnvar=-13.8, range_dcoeff=[5e-3, 2e-1],
    hidlayers_feat=[256, 256], num_units_feat=256, hidlayers_aux1_dec=[64, 64], hidlayers_aux2_dec=[128],
    hidlayers_aux1_enc=[64, 32], hidlayers_aux2_enc=[64, 32], hidlayers_unmixer=[256, 256], hidlayers_dcoeff=[64, 32],
    # optimisation
    learning_rate=1e-3, weight_decay=1e-6, adam_eps=1e-3, grad_clip=5.0, batch_size=500, epochs=1000, k_shot=7,
    # loss weights (phys-vae's regularisers)
    balance_kld=1.0, balance_unmix=1e-2, balance_dataug=1e6, balance_lact_dec=1e-1, balance_lact_enc=1e-1,
)
MODELS = {
    'meta_hybrid_vae': dict(COMMON, dim_z_aux1=1, dim_z_aux2=-1, meta=True, aphynity=False),
    'hybrid_vae': dict(COMMON, dim_z_aux1=1, dim_z_aux2=-1, meta=False, aphynity=False),
    # lambda0, tau2: the weight of the trajectory error and its growth; niter: steps per batch; min_op: the norm of the
    # neural ODE term; aug_init_gain: orthogonal initialisation of its network (none)
    'aphynity': dict(COMMON, dim_z_aux1=1, dim_z_aux2=-1, meta=False, aphynity=True, lambda0=1.0, tau2=100.0, niter=1,
                     min_op='l2', aug_init_gain=None),
}
SUM_DIMS = (1, 2)  # errors are summed over the grid points and the time steps


def initial_state(x, extra):
    """The initial field [n, dim_x] of fields x [n, dim_x, dim_t]."""
    return x[:, :, 0].clone()


def state_norm(s):
    """The field has one channel, so the norm of the state at a grid point is its absolute value."""
    return s.abs()


def kld_term(cfg, kldiv, x_var):
    """The KL term, multiplied in the order of the code used for the paper."""
    return (cfg['balance_kld'] + cfg['balance_lact_enc']) * kldiv * x_var.detach()


class Decoders(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim_x, dim_t, act = cfg['dim_x'], cfg['dim_t'], cfg['activation']
        self.register_buffer('param_x_lnvar', torch.ones(1) * cfg['x_lnvar'])
        if cfg['dim_z_aux1'] >= 0:  # z_aux1, y, sin t, cos t -> neural part of dy/dt
            self.func_aux1 = MLP([cfg['dim_z_aux1'] + dim_x + 2] + cfg['hidlayers_aux1_dec'] + [dim_x], act)
        self.func_aux2_map = nn.Linear(dim_x, dim_x)  # state -> observed field
        if cfg['dim_z_aux2'] >= 0:  # a, z_aux1, z_aux2 -> residual added to the field
            self.func_aux2_res = MLP([1 + max(0, cfg['dim_z_aux1']) + cfg['dim_z_aux2']] + cfg['hidlayers_aux2_dec']
                                     + [dim_x * dim_t], act)


class Encoders(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dim_x, dim_t, act = cfg['dim_x'], cfg['dim_t'], cfg['activation']
        aux_encoders(self, cfg, dim_x * dim_t)
        # x (linear map) + correction from z_aux -> the "unmixed" physics part of x; that part -> a
        self.func_unmixer_map = nn.Linear(dim_x, dim_x)
        if cfg['dim_z_aux1'] > 0 or cfg['dim_z_aux2'] > 0:
            self.func_unmixer_res = MLP([max(cfg['dim_z_aux1'], 0) + max(cfg['dim_z_aux2'], 0)]
                                        + cfg['hidlayers_unmixer'] + [dim_x * dim_t], act)
        self.func_feat_phy = FeatureExtractor(cfg, dim_x * dim_t)
        self.func_dcoeff_mean, self.func_dcoeff_lnvar = phys_heads(cfg, 'dcoeff')


class Physics(nn.Module):
    """Diffusion: dy/dt = a y_ss, the second derivative by finite differences with zero boundary values."""

    def __init__(self, dx):
        super().__init__()
        self.dx = dx
        self.register_buffer('discLap2', torch.Tensor([1.0, -2.0, 1.0]).unsqueeze(0).unsqueeze(0))

    def forward(self, dcoeff, y):
        y_xx = F.conv1d(y.unsqueeze(1), self.discLap2, bias=None, stride=1, padding=1).squeeze(1)
        return dcoeff * y_xx / self.dx / self.dx


class HybridVAE(BaseHybridVAE):
    PHYS = 'dcoeff'
    FEASIBLE = (5e-3, 2e-1)  # a drawn diffusion coefficient is clamped to this range
    Encoders, Decoders = Encoders, Decoders

    def __init__(self, cfg, meta=False, aphynity=False):
        super().__init__(cfg, meta, aphynity)
        self.dim_x = cfg['dim_x']
        self.physics_model = Physics(cfg['dx'])

    def flatten(self, x):
        return x.view(-1, self.dim_x, self.dim_t)

    def unmix(self, x_, z_aux1_stat, z_aux2_stat):
        unmixed = self.enc.func_unmixer_map(x_.permute(0, 2, 1)).permute(0, 2, 1).contiguous()
        if self.dim_z_aux1 > 0 or self.dim_z_aux2 > 0:
            unmixed += self.enc.func_unmixer_res(torch.cat([z_aux1_stat['mean'], z_aux2_stat['mean']], dim=1)).view(
                -1, self.dim_x, self.dim_t)
        return unmixed, unmixed

    def aug_derivatives(self, z_aux1, states):
        """The neural ODE term (APHYNITY's F_a) at states [n, dim_t, dim_x] at the observation times: [n, dim_t,
        dim_x]."""
        n, steps = states.shape[:2]
        t = self.t_intg[range(0, self.len_intg, self.intg_lev)].view(1, steps, 1).expand(n, steps, 1)
        inp = torch.cat([z_aux1.unsqueeze(1).expand(n, steps, -1), states, torch.sin(t), torch.cos(t)], dim=2)
        return self.dec.func_aux1(inp).view(n, steps, self.dim_x)

    def generate_physonly(self, dcoeff, init_y):
        """Fields [n, dim_x, dim_t] of the physics part alone from the initial field init_y [n, dim_x]."""
        y_seq = odeint(lambda t, y: self.physics_model(dcoeff, y), init_y, self.t_intg, method='euler')
        return y_seq[range(0, self.len_intg, self.intg_lev)].permute(1, 2, 0).contiguous()

    def decode(self, dcoeff, z_aux1, z_aux2, init_y, full=False):
        """Fields [n, dim_x, dim_t] from the initial field init_y: x (physics + neural ODE, mapped, + output residual),
        its log-variance and the states [n, dim_t, dim_x] of the physics + neural ODE; with full also x_PA, x_PB and x_P
        as for the pendulum."""
        n, device, d = dcoeff.shape[0], dcoeff.device, self.dim_x

        def ode(t, y):
            y_pa = y[:, 0:d]
            dy_pa = self.physics_model(dcoeff, y_pa)
            if self.dim_z_aux1 >= 0:
                dy_aux = self.dec.func_aux1(torch.cat([z_aux1, y_pa, torch.sin(t).expand(n, 1),
                                                       torch.cos(t).expand(n, 1)], dim=1))
            else:
                dy_aux = torch.zeros(n, d, device=device)
            return torch.cat([dy_pa + dy_aux] + ([self.physics_model(dcoeff, y[:, d:2 * d])] if full else []), dim=1)

        initcond = torch.cat([init_y, init_y], dim=1) if full else init_y.clone()
        y_seq = odeint(ode, initcond, self.t_intg, method='euler')[range(0, self.len_intg, self.intg_lev)]
        block = lambda i: y_seq[:, :, i * d:(i + 1) * d].permute(1, 2, 0).contiguous()  # <n x dim_x x dim_t>
        out = {'lnvar': self.dec.param_x_lnvar, 'states': y_seq[:, :, 0:d].transpose(0, 1)}
        out['x_PA'] = self.dec.func_aux2_map(block(0).permute(0, 2, 1)).permute(0, 2, 1)
        out['x'] = out['x_PA'].clone()
        if full:
            out['x_P'] = self.dec.func_aux2_map(block(1).permute(0, 2, 1)).permute(0, 2, 1)
            out['x_PB'] = out['x_P'].clone()
        if self.dim_z_aux2 >= 0:
            res = self.dec.func_aux2_res(torch.cat([dcoeff, z_aux1, z_aux2], dim=1)).reshape(-1, d, self.dim_t)
            out['x'] = out['x'] + res
            if full:
                out['x_PB'] = out['x_PB'] + self.dec.func_aux2_res(torch.cat([dcoeff, z_aux1, z_aux2], dim=1)).reshape(
                    -1, d, self.dim_t)
        return out
