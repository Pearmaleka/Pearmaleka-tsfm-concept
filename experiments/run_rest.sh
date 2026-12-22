#!/bin/sh
# Runs after E1, one job at a time (8 GB of memory does not fit two).
set -x
cd "$(dirname "$0")/.."
export PYTHONPATH=src THREADS=2
while pgrep -f e1_probing >/dev/null; do sleep 20; done
python3 -u experiments/e2_steering.py tiny
for c in none aperiodic periodic; do python3 -u experiments/e3_finetune.py tiny $c 600; done
python3 -u experiments/e2_steering.py small
for c in none aperiodic periodic; do python3 -u experiments/e3_finetune.py small $c 600; done
python3 -u experiments/e2_steering.py base 0.25 0.5 --cond PAPER,RAND,PH90,P64
