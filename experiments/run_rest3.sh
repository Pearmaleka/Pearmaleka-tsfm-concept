#!/bin/sh
# Remaining runs, one at a time. Small is fine-tuned for 300 steps (tiny 600): on two CPU
# cores a small step takes about 9 s. Within a model both corpora get the same steps.
set -x
cd "$(dirname "$0")/.."
export PYTHONPATH=src THREADS=2
while pgrep -f e3_finetune >/dev/null; do sleep 20; done
python3 -u experiments/e3_finetune.py tiny periodic 600
python3 -u experiments/e3_finetune.py tiny none 600
python3 -u experiments/e2_steering.py small
for c in none aperiodic periodic; do python3 -u experiments/e3_finetune.py small $c 300; done
python3 -u experiments/e2_steering.py base 0.25 0.5 1.0 --cond PAPER,RAND,PH90,P64
