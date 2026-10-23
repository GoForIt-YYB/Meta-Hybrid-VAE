import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TaskData(Dataset):
    """Trajectories of one data file with, for each, k context trajectories of the same task (the same physical
    parameters, other initial conditions). Each task draws a support set of k + 1 of its trajectories; a trajectory in
    it gets the other k as context, any other trajectory the first k. resample() draws new support sets (training
    calls it every epoch); the draws come from a generator seeded with `seed`. An item is (x, its context, and the
    entry `extra` of both: the true parameters, or for the real double pendulum the initial states)."""

    def __init__(self, path, k_shot, seed, extra='param'):
        data = torch.load(path, weights_only=False)
        self.x, self.extra = data['x'], data[extra]
        self.labels = data['label'].reshape(-1).int().numpy()
        self.k_shot = k_shot
        self.rng = np.random.RandomState(seed)
        self.tasks = {label: np.where(self.labels == label)[0] for label in np.unique(self.labels)}
        self.resample()

    def resample(self):
        self.support = {}
        for label, members in self.tasks.items():
            order = np.arange(len(members))
            self.rng.shuffle(order)
            self.support[label] = members[np.sort(order[:self.k_shot + 1])]

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        support = self.support[self.labels[idx]]
        context = np.delete(support, np.where(support == idx)) if idx in support else support[:self.k_shot]
        return self.x[idx], self.x[context], self.extra[idx], self.extra[context]


def loader(dataset, batch_size, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
