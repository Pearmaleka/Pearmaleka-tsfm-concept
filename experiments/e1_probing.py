"""E1: probing with controls. Writes results/e1_probing.json.

python experiments/e1_probing.py [sizes ...]
"""

import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsfmc import data, models, probes  # noqa: E402

torch.set_num_threads(int(__import__("os").environ.get("THREADS", "2")))
N, SEEDS = 200, range(5)
OUT = ROOT / "results" / "e1_probing.json"


def main(sizes):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for task in data.TASKS:
        x, y = data.task_data(task, N, seed=zlib.crc32(task.encode()) % 1000)
        key = f"inputs|{task}"
        if key not in res:
            scale = np.abs(x).mean(1, keepdims=True)
            res[key] = {
                "raw_scaled": probes.cv_accuracy(x / scale, y),
                "summary_stats": probes.cv_accuracy(probes.summary_stats(x / scale), y),
            }
        for size in sizes:
            for weights, seed in [("pretrained", 0), *[("random", s) for s in SEEDS]]:
                key = f"{size}|{weights}|{seed}|{task}"
                if key in res:
                    continue
                t = time.time()
                pipe = models.load(size, weights, seed)
                h = models.encoder_states(pipe, x)
                acc = probes.layer_accuracies(h, y)
                fish = [
                    probes.fisher_in_sample(h[l][np.r_[0:20, N : N + 20]], y[np.r_[0:20, N : N + 20]])
                    for l in range(h.shape[0])
                ]
                entry = {"acc": acc.tolist(), "fisher_in_sample_n20": fish}
                if weights == "pretrained":
                    entry["perm_null_last"] = probes.permutation_null(h[-1], y).tolist()
                res[key] = entry
                OUT.write_text(json.dumps(res, indent=1))
                print(key, np.round(acc, 3), f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["tiny", "mini", "small", "base"])
