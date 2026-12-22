"""E3: fine-tune on an aperiodic or a periodic corpus; measure forecast error, probes and
steering before and after. Writes results/e3.json.

    python experiments/e3_finetune.py size corpus [steps]     (corpus: none|aperiodic|periodic)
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
sys.path.insert(0, str(ROOT / "experiments"))
from e2_steering import inputs  # noqa: E402

from tsfmc import data, finetune, models, probes, steering  # noqa: E402

torch.set_num_threads(int(__import__("os").environ.get("THREADS", "2")))
OUT = ROOT / "results" / "e3.json"


def heldout():
    rng = np.random.default_rng(12345)
    return {"sines": data.hard_sine(64, rng, length=576), "aperiodic": finetune.aperiodic(64, rng)}


def evaluate(pipe):
    out = {}
    for name, s in heldout().items():
        ctx, fut = s[:, :512], s[:, 512:]
        scale = np.abs(ctx).mean(1, keepdims=True)
        f = models.forecast(pipe, ctx, seed=0)
        out[f"mae_{name}"] = (np.abs(f - fut) / scale).mean(1).tolist()
    for task in ("hard: noise vs sine", "hard: noise vs trend"):
        x, y = data.task_data(task, 200, seed=zlib.crc32(task.encode()) % 1000)
        out[f"probe|{task}"] = probes.layer_accuracies(models.encoder_states(pipe, x), y).tolist()
    x, _ = inputs()
    sc = models.scale_of(pipe, x)[:, None]
    vec = steering.vectors(pipe)
    base = models.forecast(pipe, x, seed=0) / sc
    for cond, a in [("PAPER", 0.25), ("PAPER", 0.5), ("PAPER", 1.0), ("RAND", 0.5)]:
        d = models.forecast(pipe, x, seed=0, payload=a * vec[cond]) / sc - base
        out[f"steer|{cond}|{a}"] = [steering.phase_at(v, 128.0)[2] for v in d]
    return out


def main(size, corpus, steps=600, seed=0):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    key = f"{size}|{corpus}|{steps}|{seed}"
    if key in res:
        return
    pipe = models.load(size)
    t = time.time()
    entry = {}
    if corpus != "none":
        entry["loss"] = finetune.train(
            pipe,
            corpus,
            steps=steps,
            seed=seed,
            micro=4 if size != "tiny" else None,
            log=lambda m: print(size, m, flush=True),
        )
    entry.update(evaluate(pipe))
    entry["seconds"] = time.time() - t
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[key] = entry
    OUT.write_text(json.dumps(res))
    print(key, {k: round(float(np.mean(v)), 4) for k, v in entry.items() if k != "loss"}, flush=True)


if __name__ == "__main__":
    main(
        sys.argv[1],
        sys.argv[2],
        int(sys.argv[3]) if len(sys.argv) > 3 else 600,
        int(sys.argv[4]) if len(sys.argv) > 4 else 0,
    )
