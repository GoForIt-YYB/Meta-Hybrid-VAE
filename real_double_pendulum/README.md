# Real double pendulum (Table 1, Figure 4)

The paper's experiment on videos of a real double pendulum with the three models: Meta-Hybrid-VAE, Hybrid-VAE
(Takeishi and Kalousis, 2021) and APHYNITY (Yin et al., 2021) with an inference network, in the refined version of the
code used for the paper ([../CHANGES.md](../CHANGES.md)). The true generative factors are unknown, so the models are
compared by their errors on x. As in the paper, Meta-Hybrid-VAE predicts the other trajectories of a task far better
than both baselines, while Hybrid-VAE reconstructs the observed trajectories best; [RESULTS.md](RESULTS.md) has the
numbers.

## Results

Test set (3280 trajectories of 80 one-second tasks from the 4 test videos), mean(sample sd) over three training seeds:

| Model | MSE of x (Rec) | MSE of x (Pre) |
|---|---|---|
| APHYNITY | 8.92(1.11)e-2 | 2.06(0.21) |
| Hybrid-VAE | 2.15(0.19)e-2 | 2.02(0.14) |
| Meta-Hybrid-VAE | 0.196(0.017) | 0.314(0.055) |

## Quick start

All commands run from this folder, with Python 3.11 and the packages in [../requirements.txt](../requirements.txt)
(torch 2.4.1, torchdiffeq 0.2.5, matplotlib); `PY` names that Python and defaults to `python`. A CPU is enough.

1. Get the marker positions of the 21 videos (`0.csv` ... `20.csv`, about 11 MB) into `data/dpc_dataset_csv/`, for
   instance from the copy in the tiny-differentiable-simulator repository:

   ```bash
   git clone --depth 1 --filter=blob:none --sparse https://github.com/erwincoumans/tiny-differentiable-simulator tds
   ```

   ```bash
   git -C tds sparse-checkout set data/ibm-double-pendulum/original/dpc_dataset_csv
   ```

   ```bash
   mkdir -p data && cp -r tds/data/ibm-double-pendulum/original/dpc_dataset_csv data/
   ```

2. Build the data sets in `data/` (under a minute), each checked against the checksums of the files used for the
   results (`gen_data/fingerprints.json`):

   ```bash
   PY=/path/to/env/bin/python bash gen_data/make_data.sh
   ```

3. Evaluate the checkpoints (`outputs/refined/`, then `RESULTS.md`):

   ```bash
   PY=/path/to/env/bin/python bash scripts/run_refined.sh
   ```

4. Retrain from scratch (`MODELS` and `SEEDS` select the runs):

   ```bash
   PY=/path/to/env/bin/python RETRAIN=1 bash scripts/run_refined.sh
   ```

   With `OMP_NUM_THREADS=1` on a CPU, a Meta-Hybrid-VAE or Hybrid-VAE run takes about 1 h and an APHYNITY run about
   3 h, and runs can go in parallel.

5. Plot two test trajectories against the three models, as in Figure 4 (after step 3; `--index` and `--seed` choose
   the trajectories and the run), into `outputs/figures/`:

   ```bash
   /path/to/env/bin/python scripts/plot_trajectories.py
   ```

## Layout

| Path | What it is |
|---|---|
| `system.py` | the three models' settings, physics and networks (the code the systems share is in `../hybrid/`) |
| `train.py`, `evaluate.py` | training and evaluation of one model |
| `checkpoints/` | the runs evaluated here: `{meta_hybrid_vae,hybrid_vae,aphynity}_s{42,1000,1111}.pt` |
| `gen_data/` | data preparation: `make_data.sh`, `generate.py`, `fingerprints.json` (checksums) |
| `data/` | the marker positions and the built data (not in git) |
| `scripts/` | `run_refined.sh`, `make_tables.py` (RESULTS.md), `plot_trajectories.py` |
| `outputs/refined/` | the metrics behind RESULTS.md (`.json`); `run_refined.sh` also writes the arrays behind them (`.npz`, not in git) |

## Data

The double pendulum dataset of Asseman et al. (2018), as used by Wehenkel et al. (2023): 21 videos of a real double
pendulum, about 40 s each at 400 Hz, with the pixel positions of three markers in every frame (its license comes with
the copy above). The angles of the two arms are taken at 100 Hz over 15-35 s of every video; these 20 s are split into
20 one-second chunks, one task each, and every chunk gives 41 trajectories of 20 frames (0.2 s) with their initial
states (angles and their velocities by central differences). The videos are split by a seeded permutation:

| File | Videos | Trajectories | Tasks |
|---|---|---|---|
| `data_train.pt` | 0, 2, 3, 4, 6, 8, 10, 11, 12, 16, 17, 18, 19 | 10660 | 260 |
| `data_valid.pt` | 5, 7, 13, 20 | 3280 | 80 |
| `data_test.pt` | 1, 9, 14, 15 | 3280 | 80 |

The models' physics is the double pendulum with the known gravity, the arm lengths of the recorded pendulum (91 and
70 mm) and unit mass ratio, integrated from the observed initial state; the neural latent z_N (4 dimensions) drives a
neural term in the angular accelerations, and Hybrid-VAE and Meta-Hybrid-VAE add an output network.

## Evaluation

Every test trajectory is encoded (Meta-Hybrid-VAE with 7 other trajectories of its task as context) and reconstructed
from its posterior means and its initial state (Rec); a further trajectory of the task, not shown to the encoder, is
predicted from the same latents and its own initial state (Pre). Both are squared errors of (cos, sin) of the two
angles, summed over the 20 time steps and averaged over the four components and the trajectories. The context sets
are drawn with a fixed seed.
