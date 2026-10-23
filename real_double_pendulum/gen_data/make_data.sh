#!/bin/bash
# Generate the real double pendulum data sets into data/ (or $DATA) from the 21 marker CSVs in data/dpc_dataset_csv/
# (or $CSV), each checked against the checksums of the files used for the results (fingerprints.json). CPU only, under a
# minute; PY is the Python to use (default python).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
DATA=${DATA:-$(cd .. && pwd)/data}
CSV=${CSV:-$DATA/dpc_dataset_csv}
$PY -B generate.py --csv-dir "$CSV" --out-dir "$DATA"
