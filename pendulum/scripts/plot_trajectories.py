"""Plot one test trajectory against the three models, as in Figure 1 of the paper: its reconstruction, and the
prediction of another trajectory of its task from the same latents. Reads the arrays scripts/run_refined.sh writes
(outputs/refined/{model}_s{SEED}.npz) and saves the figure to outputs/figures/ (../../hybrid/plots.py).

usage: python scripts/plot_trajectories.py [--index 424] [--seed 42] [--out FILE]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent))  # the repository root, for the shared package hybrid/
from hybrid.plots import cli  # noqa: E402

INDEX_HELP = ('the test trajectory (default: one whose prediction errors are near the median of every model with '
              'seed 42)')

if __name__ == '__main__':
    cli(HERE, __doc__, index=[424], index_help=INDEX_HELP, dt=0.05, curve=lambda x: x, ylabel=r'$\varphi$',
        panel_size=(5.0, 3.6), sharey=True, top=0.9)
