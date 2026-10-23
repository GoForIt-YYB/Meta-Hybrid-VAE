# Advection-diffusion (Table 1, Table 5)

The paper's experiment on the advection-diffusion system with the three models: Meta-Hybrid-VAE, Hybrid-VAE (Takeishi
and Kalousis, 2021) and APHYNITY (Yin et al., 2021) with an inference network, in the refined version of the code used
for the paper ([../CHANGES.md](../CHANGES.md)). As in the paper, Meta-Hybrid-VAE identifies the neural latent z_N
better than the baselines (MCC) and predicts the other fields of a task better, with a reconstruction error close to
Hybrid-VAE's; [RESULTS.md](RESULTS.md) also has Table 5.

## Results

Test set (5000 fields of 100 tasks), mean(sample sd) over three training seeds:

| Model | MSE of z_P | MCC | MSE of x (Rec) | MSE of x (Pre) |
|---|---|---|---|---|
| APHYNITY | 2.18(0.00)e-2 | 0.44(0.0034) | 5.88(0.24)e-2 | 0.265(0.13) |
| Hybrid-VAE | 1.14(1.39)e-3 | 0.92(0.043) | 5.60(1.78)e-3 | 0.111(0.062) |
| Meta-Hybrid-VAE | 1.05(0.38)e-3 | 0.975(0.01) | 5.42(0.98)e-3 | 3.81(1.21)e-2 |

## Quick start

All commands run from this folder, with Python 3.11 and the packages in [../requirements.txt](../requirements.txt)
(torch 2.4.1, torchdiffeq 0.2.5, scipy, scikit-learn); `PY` names that Python and defaults to `python`. A CPU is
enough.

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
   `OMP_NUM_THREADS=1`, a Meta-Hybrid-VAE or Hybrid-VAE run takes about 7 h and an APHYNITY run about 5 h, and runs can
   go in parallel.

## Layout

| Path | What it is |
|---|---|
| `system.py` | the three models' settings, physics and networks (the code the systems share is in `../hybrid/`) |
| `train.py`, `evaluate.py` | training and evaluation of one model |
| `checkpoints/` | the runs evaluated here: `{meta_hybrid_vae,hybrid_vae,aphynity}_s{42,1000,1111}.pt` |
| `gen_data/` | data generation: `make_data.sh`, `generate.py`, `fingerprints.json` (checksums) |
| `data/` | the generated data (not in git) |
| `scripts/` | `run_refined.sh`, `make_tables.py` (RESULTS.md) |
| `outputs/refined/` | the metrics behind RESULTS.md (`.json`); `run_refined.sh` also writes the arrays behind them (`.npz`, not in git) |

## Data

The full physics, y_t = a y_ss + b y_s on 20 grid points s = 0, 0.1, ..., 1.9 (central differences, zero values
beyond the ends), is integrated (DOP853) from y(s, 0) = m sin(πs / 1.9) over 50 steps of 0.02, and Gaussian noise
(sd 0.001) is added. A task is one draw of the diffusion coefficient a ~ U(0.01, 0.1) and the advection coefficient
b ~ U(0.01, 0.1); every task of a set is integrated from the same magnitudes m ~ U(0.5, 1.5).

| File | Seed | Fields | Tasks |
|---|---|---|---|
| `data_train.pt` | 1234 | 20000 | 200 (100 magnitudes each) |
| `data_valid.pt` | 12345 | 5000 | 100 (50 magnitudes each) |
| `data_test.pt` | 123456 | 5000 | 100 (50 magnitudes each) |

The models' physics is diffusion alone, y_t = a y_ss, with a as the physical latent z_P; the neural latent z_N
(1 dimension) drives a neural term in the ODE, and a linear map gives the observed field.

## Evaluation

Every test field is encoded (Meta-Hybrid-VAE with 7 other fields of its task as context) and reconstructed from its
posterior means (Rec); a further field of the task, not shown to the encoder, is predicted from the same latents and
its own initial profile (Pre). Both are squared errors summed over the 20 grid points and the 50 time steps and
averaged over fields. MSE of z_P is the error of the inferred a; MCC is the weak MCC (over the first two canonical
variates) between the true parameters (a, b) and the latents (a, z_N), and Table 5's strong MCC compares them, and the
latents of every pair of seeds, without the linear map. The context sets are drawn with a fixed seed.
