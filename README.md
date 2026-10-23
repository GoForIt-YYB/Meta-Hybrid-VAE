# On the Identifiability of Hybrid Deep Generative Models: Meta-Learning as a Solution

**NeurIPS 2024**

[Yubo Ye](https://github.com/GoForIt-YYB)¹\*, Maryam Toloubidokhti², Sumeet Vadhavkar², Xiajun Jiang², Huafeng Liu¹,
Linwei Wang²

¹ Zhejiang University &nbsp;&nbsp; ² Rochester Institute of Technology &nbsp;&nbsp; \* work done as a visiting student at
Rochester Institute of Technology

[**📄 Paper**](https://proceedings.neurips.cc/paper_files/paper/2024/hash/0e8909cae8248c98279f6cd82074aa6d-Abstract-Conference.html)
&nbsp;|&nbsp; [**🖼️ Slides**](https://neurips.cc/media/neurips-2024/Slides/95096.pdf)

> **Code:** the experiments of Table 1 on the forced damped pendulum, the advection-diffusion system, the double
> pendulum and the real double pendulum are in [`pendulum/`](pendulum/), [`advection_diffusion/`](advection_diffusion/),
> [`double_pendulum/`](double_pendulum/) and [`real_double_pendulum/`](real_double_pendulum/), with Table 5 and
> Figures 1 and 4.

## Abstract

The interest in leveraging physics-based inductive bias in deep learning has resulted in recent development of hybrid
deep generative models (hybrid-DGMs) that integrate known physics-based mathematical expressions in neural generative
models. To identify these hybrid-DGMs requires inferring parameters of the physics-based component along with their
neural component. The identifiability of these hybrid-DGMs, however, has not yet been theoretically probed or
established. How does the existing theory of the un-identifiability of general DGMs apply to hybrid-DGMs? What may be an
effective approach to construct a hybrid-DGM with theoretically-proven identifiability? This paper provides the first
theoretical probe into the identifiability of hybrid-DGMs, and presents meta-learning as a novel solution to construct
identifiable hybrid-DGMs. On synthetic and real-data benchmarks, we provide strong empirical evidence for the
un-identifiability of existing hybrid-DGMs using unconditional priors, and strong identifiability results of the
presented meta-formulations of hybrid-DGMs.

## Code

Each folder holds one system of Table 1 with the three models: Meta-Hybrid-VAE, Hybrid-VAE (the physics-integrated VAE
of Takeishi and Kalousis, 2021) and APHYNITY (Yin et al., 2021) with an inference network. The code is a refined
version of the code used for the paper, polished and re-run with the help of AI coding tools
([CHANGES.md](CHANGES.md)). The paper's central conclusions hold in it: Meta-Hybrid-VAE identifies the neural latent
variable z_N better than both baselines, and predicts trajectories it has not observed far better. Each folder's
README.md has its setup, commands and results; the code the four systems share (the models, their training and
evaluation, the data loader and the metrics) is in [`hybrid/`](hybrid/), and each folder's `system.py` holds its
settings, physics and networks.

The code is released under the [MIT License](LICENSE); code adapted from the authors of the baselines is used under
their MIT licenses ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

```bash
cd pendulum                      # or advection_diffusion, double_pendulum, real_double_pendulum
bash gen_data/make_data.sh       # the data, checked against checksums (real_double_pendulum: see its README)
bash scripts/run_refined.sh      # evaluate the checkpoints (outputs/refined/, then RESULTS.md)
```

## Citation

```bibtex
@inproceedings{ye2024identifiability,
  title     = {On the Identifiability of Hybrid Deep Generative Models: Meta-Learning as a Solution},
  author    = {Ye, Yubo and Toloubidokhti, Maryam and Vadhavkar, Sumeet and Jiang, Xiajun and Liu, Huafeng and
               Wang, Linwei},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {37},
  pages     = {7714--7735},
  year      = {2024},
  doi       = {10.52202/079017-0247}
}
```
