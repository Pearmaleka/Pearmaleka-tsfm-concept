#!/bin/sh
set -x
cd "$(dirname "$0")/.."
export PYTHONPATH=src THREADS=2
while pgrep -f "e2_steering.py small" >/dev/null; do sleep 20; done
python3 -u experiments/e3b_localize.py
for c in none aperiodic periodic; do python3 -u experiments/e3_finetune.py small $c 300; done
python3 -u experiments/e2_steering.py base 0.25 0.5 1.0 --cond PAPER,RAND,PH90,P64
