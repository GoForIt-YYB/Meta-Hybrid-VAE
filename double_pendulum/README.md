# Double pendulum (Table 1, Table 5, Figure 1)

The paper's experiment on the double pendulum with the three models: Meta-Hybrid-VAE, Hybrid-VAE (Takeishi and
Kalousis, 2021) and APHYNITY (Yin et al., 2021) with an inference network, in the refined version of the code used for
the paper ([../CHANGES.md](../CHANGES.md)). As in the paper, Meta-Hybrid-VAE identifies the neural latent z_N far
better than the baselines (MCC) and predicts the other trajectories of a task far better; [RESULTS.md](RESULTS.md)
also has Table 5.

## Results

Test set (5000 trajectories of 100 tasks), mean(sample sd) over three training seeds:

| Model | MSE of z_P | MCC | MSE of x (Rec) | MSE of x (Pre) |
|---|---|---|---|---|
| APHYNITY | 0.757(0.21) | 0.551(0.087) | 5.24(1.38)e-2 | 4.66(2) |
| Hybrid-VAE | 1.25(0.14) | 0.494(0.012) | 9.99(1.76)e-2 | 3.48(0.1) |
| Meta-Hybrid-VAE | 1.12(0.073) | 0.945(0.004) | 8.79(0.35)e-2 | 0.754(0.057) |

## Quick start

All commands run from this folder, with Python 3.11 and the packages in [../requirements.txt](../requirements.txt)
(torch 2.4.1, torchdiffeq 0.2.5, scipy, scikit-learn, matplotlib); `PY` names that Python and defaults to `python`.
A CPU is enough.

1. Generate the data into `data/` (a few minutes), each set checked against the checksums of the files used for the
   results (`gen_data/fingerprints.json`):

   ```bash
   PY=/path/to/env/bin/python bash gen_data/make_data.sh
   ```

2. Evaluate the checkpoints (`outputs/refined/`, then `RESULTS.md`):

   ```bash
   PY=/path/to/env/bin/python bash scripts/run_refined.sh
   ```

3. Retrain from scratch (`MODELS` and `SEEDS` select the runs):

   ```bash
   PY=/path/to/env/bin/python RETRAIN=1 bash scripts/run_refined.sh
   ```

   These small models train about as fast on a CPU as on a GPU (`CUDA_VISIBLE_DEVICES=` hides it). With
   `OMP_NUM_THREADS=1`, a Meta-Hybrid-VAE or Hybrid-VAE run takes about 3.5 h and an APHYNITY run about 6 h, and runs
   can go in parallel.

4. Plot a test trajectory against the three models, as in Figure 1 (after step 2; `--index` and `--seed` choose the
   trajectory and the run), into `outputs/figures/`:

   ```bash
   /path/to/env/bin/python scripts/plot_trajectories.py
   ```

## Layout

| Path | What it is |
|---|---|
| `system.py` | the three models' settings, physics and networks (the code the systems share is in `../hybrid/`) |
| `train.py`, `evaluate.py` | training and evaluation of one model |
| `checkpoints/` | the runs evaluated here: `{meta_hybrid_vae,hybrid_vae,aphynity}_s{42,1000,1111}.pt` |
| `gen_data/` | data generation: `make_data.sh`, `generate.py`, `fingerprints.json` (checksums) |
| `data/` | the generated data (not in git) |
| `scripts/` | `run_refined.sh`, `make_tables.py` (RESULTS.md), `plot_trajectories.py` |
| `outputs/refined/` | the metrics behind RESULTS.md (`.json`); `run_refined.sh` also writes the arrays behind them (`.npz`, not in git) |

## Data

The full physics, a double pendulum with gravity G, mass ratio m and unit arm lengths, is integrated (DOP853) from the
angles (φ1, φ2) at rest over 80 steps of 0.025 s, and Gaussian noise (sd 0.01) is added to the angles. A task is one
draw of G ~ U(5, 15) and m ~ U(0.5, 1.5); every task of a set is integrated from the same initial angles
φ1, φ2 ~ U(-1.57, 1.57).

| File | Seed | Trajectories | Tasks |
|---|---|---|---|
| `data_train.pt` | 1234 | 20000 | 200 (100 initial angle pairs each) |
| `data_valid.pt` | 12345 | 5000 | 100 (50 initial angle pairs each) |
| `data_test.pt` | 123456 | 5000 | 100 (50 initial angle pairs each) |

The models' physics is the double pendulum with unit mass ratio and the gravity G as the physical latent z_P; the
neural latent z_N (1 dimension) drives a neural term in the angular accelerations, and Hybrid-VAE and Meta-Hybrid-VAE
add an output network.

## Evaluation

Every test trajectory is encoded (Meta-Hybrid-VAE with 7 other trajectories of its task as context) and reconstructed
from its posterior means (Rec); a further trajectory of the task, not shown to the encoder, is predicted from the same
latents and its own initial angles (Pre). Both are squared errors of (cos, sin) of the two angles, summed over the 80
time steps and averaged over the four components and the trajectories. MSE of z_P is the error of the inferred G; MCC
is the weak MCC (over the first two canonical variates) between the true parameters (G, m) and the latents (G, z_N),
and Table 5's strong MCC compares them, and the latents of every pair of seeds, without the linear map. The context
sets are drawn with a fixed seed.
