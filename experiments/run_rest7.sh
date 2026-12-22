#!/bin/sh
# Extra training seeds for the tiny fine-tunes (exploratory: the pre-registered runs use seed 0).
set -x
cd "$(dirname "$0")/.."
export PYTHONPATH=src THREADS=2
while kill -0 "$1" 2>/dev/null; do sleep 30; done
for s in 1 2; do
  for c in aperiodic periodic; do python3 -u experiments/e3_finetune.py tiny $c 600 $s; done
done
