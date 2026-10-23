"""Evaluate an advection-diffusion checkpoint (../hybrid/evaluate.py) on a data set (default the test set): zp_mse, the
MSE of the inferred diffusion coefficient a; weak_mcc and strong_mcc between the true parameters (a and the advection
coefficient b) and the latents (a, z_N); rec_mse and pred_mse, squared errors summed over the 20 grid points and the
50 time steps and averaged over fields. The context sets are drawn with a fixed seed. Metrics go to OUT.json, latents
and trajectories to OUT.npz.

usage: python evaluate.py --model meta_hybrid_vae --ckpt runs/meta_hybrid_vae_s42/model.pt --out outputs/... --seed 42
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # the repository root, for the shared package hybrid/
from hybrid.evaluate import cli  # noqa: E402

if __name__ == '__main__':
    cli(HERE, __doc__)
