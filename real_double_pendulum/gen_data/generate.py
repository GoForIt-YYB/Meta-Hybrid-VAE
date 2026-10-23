"""Generate the real double pendulum data sets from the marker positions of the 21 videos of the double pendulum
dataset (one CSV per video, data/dpc_dataset_csv/0.csv ... 20.csv; see the README for where to get them).

The angles of the two arms are computed from the pixel positions of the three markers in every frame, taken at 100 Hz
(every 4th frame of 400 Hz) and cut to 15-35 s (frames 1500-3500). These 20 s are split into 20 one-second chunks, one
task each, and every chunk gives 41 windows of 21 frames starting 20, 21, ..., 60 frames into it. A sample is the last
20 frames of a window (x, [20, 2]) with the state at the first of them (init: the two angles and their velocities by
central differences of the neighbouring frames, angle differences taken modulo 2 pi). The videos are split into 13
training, 4 validation and 4 test videos by a seeded permutation, so the test tasks come from videos not seen in
training. Each set is checked against the checksums in fingerprints.json.

usage: python generate.py [--split all|train|valid|test] [--csv-dir ../data/dpc_dataset_csv] [--out-dir ../data]
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # the repository root
from hybrid.fingerprint import check  # noqa: E402

FINGERPRINTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fingerprints.json')

N_VIDEO, SUBSAMPLE, FRAMES = 21, 4, (1500, 3500)
CHUNK, WINDOW, N_WINDOW, OFFSET = 100, 21, 41, 20
DT = 0.01
SPLIT_SEED, N_TRAIN, N_VALID = 0, 13, 4


def split_videos():
    perm = [int(v) for v in np.random.default_rng(SPLIT_SEED).permutation(N_VIDEO)]
    return {'train': sorted(perm[:N_TRAIN]), 'valid': sorted(perm[N_TRAIN:N_TRAIN + N_VALID]),
            'test': sorted(perm[N_TRAIN + N_VALID:])}


def arm_angles(markers):
    """Angles of the two arms [frames, 2] from the pixel positions of the pivot, joint and tip markers [frames, 6]."""
    th1 = np.arctan2(markers[:, 0] - markers[:, 2], markers[:, 3] - markers[:, 1]) + math.pi / 2
    th2 = np.arctan2(markers[:, 2] - markers[:, 4], markers[:, 5] - markers[:, 3]) + math.pi / 2
    return np.stack([th1, th2], axis=1)


def video_windows(path):
    """The windows of one video: [20 chunks, 41 windows, 21 frames, 2 angles]."""
    angles = torch.from_numpy(arm_angles(np.loadtxt(path, delimiter=',', dtype=np.int64)))
    chunks = angles[::SUBSAMPLE][FRAMES[0]:FRAMES[1]].reshape(-1, CHUNK, 2)
    index = torch.arange(WINDOW).unsqueeze(0) + torch.arange(N_WINDOW).unsqueeze(1) + OFFSET
    return chunks[:, index]


def make(videos, csv_dir):
    windows = torch.stack([video_windows(os.path.join(csv_dir, f'{v}.csv')) for v in videos])
    n_chunk = windows.shape[1]
    label = torch.tensor(videos).view(-1, 1, 1) * n_chunk + torch.arange(n_chunk).view(1, -1, 1)  # video x 20 + chunk
    label = label.expand(-1, -1, N_WINDOW).reshape(-1, 1)
    windows = windows.reshape(-1, WINDOW, 2)
    diff = (windows[:, 0] - windows[:, 2]).unsqueeze(2)
    choices = torch.cat((diff - 2 * math.pi, diff, diff + 2 * math.pi), 2)
    velocity = -torch.gather(choices, 2, torch.min(choices ** 2, 2)[1].unsqueeze(2)).squeeze(2) / (2 * DT)
    return {'x': windows[:, 1:].float(), 'init': torch.cat((windows[:, 1], velocity), dim=1).float(),
            'label': label.double(), 'video': (label // n_chunk).reshape(-1)}


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    videos = split_videos()
    for name in videos if args.split == 'all' else [args.split]:
        path = os.path.join(args.out_dir, f'data_{name}.pt')
        if os.path.exists(path):
            print(f'{path} exists, checking it')
            data = torch.load(path, weights_only=False)
        else:
            data = make(videos[name], args.csv_dir)
            torch.save(data, path)
            print(f'wrote {path}: {tuple(data["x"].shape)} from videos {videos[name]}', flush=True)
        check(data, name, FINGERPRINTS)


if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split', default='all', choices=['all', 'train', 'valid', 'test'])
    p.add_argument('--csv-dir', default=os.path.join(here, '..', 'data', 'dpc_dataset_csv'))
    p.add_argument('--out-dir', default=os.path.join(here, '..', 'data'))
    main(p.parse_args())
