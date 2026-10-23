#!/bin/bash
# Evaluate the three real double pendulum models into outputs/refined/ and write RESULTS.md; RETRAIN=1 trains them
# first. The settings (PY, DATA, MODELS, SEEDS, RETRAIN) are in ../../scripts/run_refined.sh.
exec bash "$(dirname "$0")/../../scripts/run_refined.sh" "$(dirname "$0")/.."
