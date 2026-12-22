"""Probe a Chronos model with the controls this study argues for, in about a minute on CPU.

    python examples/quickstart.py            # pretrained Chronos-T5-tiny (downloads 33 MB)
    python examples/quickstart.py small      # any of tiny, mini, small, base

Prints held-out probe accuracy per layer for the pretrained model, the same architecture with
random weights, and a probe on the input itself. A concept is only evidence of learning where
the first row clearly beats the other two.
"""

import sys

import numpy as np

from tsfmc import data, models, probes


def main(size="tiny", task="paper: constant vs sine", n=100):
    x, y = data.task_data(task, n, seed=0)
    scaled = x / np.abs(x).mean(1, keepdims=True)  # what Chronos sees before quantisation
    rows = {
        "pretrained": probes.layer_accuracies(models.encoder_states(models.load(size), x), y),
        "random weights": probes.layer_accuracies(
            models.encoder_states(models.load(size, weights="random", seed=0), x), y
        ),
    }
    print(f"{task}, Chronos-T5-{size}, held-out accuracy by layer (0 = embedding)")
    for name, acc in rows.items():
        print(f"  {name:15s}", " ".join(f"{a:.2f}" for a in acc))
    print(f"  {'input probe':15s}", f"{probes.cv_accuracy(scaled, y):.2f}")


if __name__ == "__main__":
    size = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    for task in ("paper: constant vs sine", "hard: noise vs sine"):
        main(size, task)
