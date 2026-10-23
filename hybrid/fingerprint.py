"""Checksums of a system's data sets used for the results (its gen_data/fingerprints.json): sha256 of every stored
tensor. A system's gen_data/generate.py checks every set it writes against them.

usage: python -m hybrid.fingerprint --write DATA_DIR FINGERPRINTS_JSON
       (records the checksums of DATA_DIR/data_{train,valid,test}.pt, from the repository root)
"""
import argparse
import hashlib
import json
import os

import numpy as np
import torch


def fingerprint(t):
    a = np.ascontiguousarray(t.numpy())
    return {'shape': list(a.shape), 'dtype': str(a.dtype), 'sha256': hashlib.sha256(a.tobytes()).hexdigest()}


def check(data, name, ref):
    """Compare every tensor of a data set with the checksums recorded in ref; True if all are identical."""
    if not os.path.exists(ref):
        print(f'no {os.path.basename(ref)} to check against')
        return False
    recorded = json.load(open(ref))[name]
    ok = True
    for key, fp in recorded.items():
        same = fingerprint(data[key]) == fp
        ok &= same
        print(f'{name}/{key}: ' + ('identical to the file used for the results' if same else 'DIFFERS from it'))
    return ok


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--write', required=True, nargs=2, metavar=('DATA_DIR', 'FINGERPRINTS_JSON'))
    args = p.parse_args()
    data_dir, ref = args.write
    out = {}
    for name in ('train', 'valid', 'test'):
        data = torch.load(os.path.join(data_dir, f'data_{name}.pt'), weights_only=False)
        out[name] = {k: fingerprint(v) for k, v in data.items()}
    with open(ref, 'w') as f:
        json.dump(out, f, indent=1)
    print(f'wrote {ref}')
