"""Figures of test trajectories against the three models (Figures 1 and 4 of the paper): reconstructions, and
predictions of another trajectory of the same task from the same latents. A system's scripts/plot_trajectories.py
runs it on the arrays scripts/run_refined.sh writes (outputs/refined/{model}_s{SEED}.npz) and saves the figure to
outputs/figures/.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MODELS = [('APHYNITY', 'aphynity', 'tab:orange'), ('Hybrid-VAE', 'hybrid_vae', 'tab:green'),
          ('Meta-Hybrid-VAE', 'meta_hybrid_vae', 'tab:red')]


def plot(folder, outputs, seed, index, dt, curve, ylabel, panel_size, sharey, top, out):
    """One reconstruction and one prediction panel per test trajectory in index; curve maps a trajectory to the plotted
    values, panel_size is (width, height) in inches, top the top of the panels under the legend."""
    arrays = {name: np.load(outputs / f'{prefix}_s{seed}.npz') for name, prefix, _ in MODELS}
    first = next(iter(arrays.values()))
    t = np.arange(first['x'].shape[1]) * dt
    panels = ([('Reconstruction', 'x', 'x_rec', i) for i in index]
              + [('Prediction', 'x_target', 'x_pred', i) for i in index])
    fig, axes = plt.subplots(1, len(panels), figsize=(panel_size[0] * len(panels), panel_size[1]), sharey=sharey)
    for ax, (title, truth, key, i) in zip(axes, panels):
        ax.plot(t, curve(first[truth][i]), color='tab:blue', linewidth=2, label='Ground Truth')
        for name, _, color in MODELS:
            ax.plot(t, curve(arrays[name][key][i]), color=color, linewidth=1.6, label=name)
        ax.set_title(title)
        ax.set_xlabel('Time (s)')
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, top))
    out = out or folder / 'outputs' / 'figures' / f"trajectories_{'_'.join(str(i) for i in index)}_s{seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches='tight')
    print(f'wrote {out}')


def cli(folder, doc, index, index_help, **style):
    """The command line of a system's scripts/plot_trajectories.py: the default trajectories and the figure's style
    (dt, curve, ylabel, panel_size, sharey, top)."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--index', type=int, nargs='+', default=index, help=index_help)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--outputs', type=Path, default=folder / 'outputs' / 'refined')
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()
    plot(folder, args.outputs, args.seed, args.index, out=args.out, **style)
