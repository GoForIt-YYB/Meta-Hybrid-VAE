import torch.nn as nn

from .utils import actmodule


class MLP(nn.Module):
    """Fully connected network over dims_all = [input, hidden..., output], with the activation after every hidden layer
    (and after the output if actfun_output)."""

    def __init__(self, dims_all, activation, actfun_output=False):
        super().__init__()
        modules = []
        for i in range(len(dims_all) - 2):
            modules += [nn.Linear(dims_all[i], dims_all[i + 1]), actmodule(activation)]
        modules.append(nn.Linear(dims_all[-2], dims_all[-1]))
        if actfun_output:
            modules.append(actmodule(activation))
        self.net = nn.Sequential(*modules)
        self.dim_in = dims_all[0]

    def forward(self, x):
        return self.net(x.view(-1, self.dim_in))
