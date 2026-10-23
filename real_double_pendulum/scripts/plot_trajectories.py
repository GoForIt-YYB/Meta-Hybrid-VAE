"""Plot two test trajectories of the real double pendulum against the three models, as in Figure 4 of the paper (the
cosine of the first angle): their reconstructions, and the predictions of another trajectory of their tasks from the
same latents. Reads the arrays scripts/run_refined.sh writes (outputs/refined/{model}_s{SEED}.npz) and saves the
figure to outputs/figures/ (../../hybrid/plots.py).

usage: python scripts/plot_trajectories.py [--index 199 2162] [--seed 42] [--out FILE]
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent))  # the repository root, for the shared package hybrid/
from hybrid.plots import cli  # noqa: E402

INDEX_HELP = ('test trajectories (default: two of different videos whose prediction errors are near the median of '
              'every model with seed 42)')

if __name__ == '__main__':
    cli(HERE, __doc__, index=[199, 2162], index_help=INDEX_HELP, dt=0.01, curve=lambda x: np.cos(x[:, 0]),
        ylabel=r'$\cos\varphi_1$', panel_size=(3.6, 3.4), sharey=False, top=0.88)
