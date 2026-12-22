#!/bin/sh
# The first tiny baseline was evaluated with the earlier, unchunked forecast; redo it so
# before and after use the same procedure.
cd "$(dirname "$0")/.."
export PYTHONPATH=src THREADS=2
while pgrep -f run_rest.sh >/dev/null; do sleep 20; done
python3 -u experiments/e3_finetune.py tiny none 600
