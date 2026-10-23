import torch
import torch.nn as nn

ACTIVATIONS = {'softplus': nn.Softplus, 'relu': nn.ReLU, 'leakyrelu': nn.LeakyReLU, 'prelu': nn.PReLU, 'elu': nn.ELU,
               'tanh': nn.Tanh}


def actmodule(activation):
    return ACTIVATIONS[activation]()


def draw_normal(mean, lnvar):
    """A sample of N(mean, exp(lnvar)) by reparameterisation."""
    return mean + torch.randn_like(mean) * torch.exp(0.5 * lnvar)


def kldiv_normal_normal(mean1, lnvar1, mean2, lnvar2):
    """KL[N(mean1, exp(lnvar1)) || N(mean2, exp(lnvar2))] of diagonal Gaussians, summed over dimensions: [n]."""
    return 0.5 * torch.sum((lnvar1 - lnvar2).exp() - 1.0 + lnvar2 - lnvar1 + (mean2 - mean1).pow(2) / lnvar2.exp(),
                           dim=1)
