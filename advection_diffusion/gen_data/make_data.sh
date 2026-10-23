#!/bin/bash
# Generate the advection-diffusion data sets into data/ (or $DATA), each checked against the checksums of the files used
# for the results (fingerprints.json). CPU only, a few minutes; PY is the Python to use (default python).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
DATA=${DATA:-$(cd .. && pwd)/data}
$PY -B generate.py --out-dir "$DATA"
