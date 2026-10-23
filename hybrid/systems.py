"""A system's settings, physics and networks: the system.py of its folder, and the hooks it may define.

A system.py defines MODELS (the settings of the three models), HybridVAE (a subclass of model.BaseHybridVAE) and
initial_state(x, extra) (the state the decoder starts from, given trajectories x and the loader's extra entry), and may
override the defaults below.
"""
import importlib.util
import os

DEFAULTS = {
    # the data entry the loader returns with each trajectory: the true parameters, or the initial states
    'EXTRA': 'param',
    # the columns of the true parameters the latents are compared with (MCC); None: no ground truth
    'PARAM_COLUMNS': slice(None),
    # the axes over which a squared error of a trajectory is summed: time, or grid points and time
    'SUM_DIMS': 1,
    # trajectories as training compares them and as the physics encoder takes them
    'obs': lambda x: x,
    # trajectories (numpy) as the evaluation errors compare them
    'eval_obs': lambda x: x,
    # the norm of a state at each time step, for APHYNITY's penalty on the neural ODE term
    'state_norm': lambda s: s.norm(p=2, dim=2),
    # the KL term of the objective: its weight times the KL divergence, scaled by the noise variance x_var
    'kld_term': lambda cfg, kldiv, x_var: (cfg['balance_kld'] + cfg['balance_lact_enc']) * x_var.detach() * kldiv,
}


def load(folder):
    """The system.py of a system's folder as a module, with the defaults of the hooks it does not define."""
    spec = importlib.util.spec_from_file_location('system', os.path.join(folder, 'system.py'))
    system = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(system)
    for name, value in DEFAULTS.items():
        if not hasattr(system, name):
            setattr(system, name, value)
    return system
