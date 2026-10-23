# How this version is set up

The four folders, with the code they share in `hybrid/`, hold a refined version of the code used for the paper:
polished, documented and re-run with the help of AI coding tools. Compared with that code:

**Meta-Hybrid-VAE and Hybrid-VAE** are the models of the paper's runs. On the pendulum, the double pendulum and the
advection-diffusion system their training computes the same as the code used for the paper (on its checkpoints: the
same encoder and decoder outputs, loss terms and gradients).

**APHYNITY** keeps the paper's inference network (the encoders of Hybrid-VAE; no output network) and is trained as in
its [official code](https://github.com/yuan-yin/APHYNITY): it minimises λ × the mean squared trajectory error + the
squared norm of the neural term at the decoded states, takes `niter` steps on each batch, after which λ grows by
τ2 × the trajectory error, and initialises the neural term as there. It decodes the posterior means, the physical
parameter clamped to its feasible range as in evaluation, and the encoder of the physical parameter starts at the
middle of its range. The settings are those of the official code for the pendulum (pendulum, double pendulum, real
double pendulum) and for reaction-diffusion (advection-diffusion), except τ2, which is chosen for each system from
1e-3, 1e-2, 0.1, 1, 10 and 100 by the mean validation reconstruction error over the three seeds, among the values
whose runs stay finite (10 for the double pendulum, 100 for the other systems).

**Data.** The synthetic sets are generated from seeds and checked against checksums (`gen_data/`). The real double
pendulum uses all 21 videos of the dataset, split by video into 13 training, 4 validation and 4 test videos.

**Training and evaluation.** Every model is trained with the seeds 42, 1000 and 1111 for a fixed number of epochs
(pendulum 250, double pendulum 500, advection-diffusion and real double pendulum 1000) and keeps the epoch with the
lowest validation reconstruction error. On the test set, every trajectory is reconstructed from its posterior means, and
another trajectory of its task, drawn with a fixed seed and not shown to the encoder, is predicted from the same
latents; the tables report mean (sample sd) over the three seeds.
