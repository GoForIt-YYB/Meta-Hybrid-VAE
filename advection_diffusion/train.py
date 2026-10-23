"""Train one of the three advection-diffusion models (system.py) on the training set, keeping the epoch with the lowest
validation reconstruction error (model.pt); ../hybrid/train.py describes the training. Errors are squared errors
summed over the 20 grid points and the 50 time steps and averaged over trajectories.

usage: python train.py --model meta_hybrid_vae --seed 42 --out runs/meta_hybrid_vae_s42
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # the repository root, for the shared package hybrid/
from hybrid.train import cli  # noqa: E402

if __name__ == '__main__':
    cli(HERE, __doc__)
