"""Evaluate a real double pendulum checkpoint (../hybrid/evaluate.py) on a data set (default the test set). The
trajectories are decoded from their observed initial states; the true generative factors are unknown, so the metrics
are rec_mse and pred_mse, squared errors of (cos, sin) of the two angles summed over the 20 time steps and averaged
over the four components and the trajectories, and the latents are z_N (G is known). The context sets are drawn with
a fixed seed. Metrics go to OUT.json, latents and trajectories to OUT.npz.

usage: python evaluate.py --model meta_hybrid_vae --ckpt runs/meta_hybrid_vae_s42/model.pt --out outputs/... --seed 42
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # the repository root, for the shared package hybrid/
from hybrid.evaluate import cli  # noqa: E402

if __name__ == '__main__':
    cli(HERE, __doc__)
