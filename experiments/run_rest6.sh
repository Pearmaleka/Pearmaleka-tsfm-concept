#!/bin/sh
set -x
cd "$(dirname "$0")/.."
export PYTHONPATH=src THREADS=2
for c in aperiodic periodic; do python3 -u experiments/e3_finetune.py small $c 300; done
