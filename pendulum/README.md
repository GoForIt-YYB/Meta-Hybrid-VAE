# Forced damped pendulum (Table 1, Table 5, Figure 1)

The paper's experiment on the forced damped pendulum with the three models: Meta-Hybrid-VAE, Hybrid-VAE (Takeishi and
Kalousis, 2021) and APHYNITY (Yin et al., 2021) with an inference network, in the refined version of the code used for
the paper ([../CHANGES.md](../CHANGES.md)). As in the paper, Meta-Hybrid-VAE identifies the neural latent z_N far
better than the baselines (MCC) and predicts the other trajectories of a task far better, with a reconstruction error
close to Hybrid-VAE's; [RESULTS.md](RESULTS.md) also has Table 5.

## Results

Test set (5000 trajectories of 100 tasks), mean(sample sd) over three training seeds:

| Model | MSE of z_P | MCC | MSE of x (Rec) | MSE of x (Pre) |
|---|---|---|---|---|
| APHYNITY | 1.09(0.08)e-2 | 0.824(0.064) | 4.22(0.11)e-2 | 0.675(0.28) |
| Hybrid-VAE | 4.29(0.18)e-2 | 0.571(0.0061) | 3.22(0.04)e-2 | 1.98(0.065) |
| Meta-Hybrid-VAE | 1.34(0.14)e-2 | 0.978(0.01) | 3.37(0.28)e-2 | 0.105(0.012) |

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
   `OMP_NUM_THREADS=1`, a Meta-Hybrid-VAE or Hybrid-VAE run takes about 1 h and an APHYNITY run about 3 h, and runs can
   go in parallel.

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

The full physics, φ'' = A cos(2πft) − ξφ' − ω² sin φ, is integrated (DOP853) from φ(0) = φ0 at rest over 50 steps of
0.05 s, and Gaussian noise (sd 0.01) is added to the angle. A task is one draw of ω ~ U(0.785, 3.14), the damping
ξ ~ U(0, 0.8), the forcing amplitude A ~ U(0, 40) and frequency f ~ U(3.14, 6.28); every task of a set is integrated
from the same initial angles φ0 ~ U(-1.57, 1.57).

| File | Seed | Trajectories | Tasks |
|---|---|---|---|
| `data_train.pt` | 1234 | 40000 | 400 (100 initial angles each) |
| `data_valid.pt` | 1235 | 5000 | 100 (50 initial angles each) |
| `data_test.pt` | 1236 | 5000 | 100 (50 initial angles each) |

The models' physics is the ideal pendulum φ'' = −ω² sin φ with ω the physical latent z_P; the neural latent z_N (3
dimensions) drives a neural term in the ODE, and Hybrid-VAE and Meta-Hybrid-VAE add an output network.

## Evaluation

Every test trajectory is encoded (Meta-Hybrid-VAE with 7 other trajectories of its task as context) and reconstructed
from its posterior means (Rec); a further trajectory of the task, not shown to the encoder, is predicted from the same
latents and its own initial angle (Pre). Both are squared errors summed over the 50 time steps and averaged over
trajectories. MSE of z_P is the error of the inferred ω; MCC is the weak MCC (over the first two canonical variates)
between the true parameters (ω, ξ, A, f) and the latents (ω, z_N), and Table 5's strong MCC compares them, and the
latents of every pair of seeds, without the linear map. The context sets are drawn with a fixed seed.
