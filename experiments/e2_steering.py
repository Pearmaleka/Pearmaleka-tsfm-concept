"""E2: steering with controls. Writes results/e2_<size>.json (one record per input,
condition and strength).

    python experiments/e2_steering.py size [alphas...]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tsfmc import data, models, steering  # noqa: E402

torch.set_num_threads(int(__import__("os").environ.get("THREADS", "2")))
ALPHAS = [0.1, 0.25, 0.5, 1.0]
CONDITIONS = ["PAPER", "RAND", "SHUF", "AVG", "RPH", "PH90", "P64"]


def inputs(seed=1):
    rng = np.random.default_rng(seed)
    x = data.steering_inputs(60, rng)
    const = np.vstack([np.full(512, 25.0), np.full(512, -25.0)])
    kinds = ["ar1"] * 20 + ["random_walk"] * 20 + ["white_noise"] * 20 + ["constant"] * 2
    return np.vstack([x, const]), kinds


def main(size, alphas, conditions, path=None, tag=None):
    tag = tag or size
    out = ROOT / "results" / f"e2_{tag}.json"
    rec = json.loads(out.read_text()) if out.exists() else {"records": [], "done": []}
    pipe = models.load(size, path=path)
    x, kinds = inputs()
    scale = models.scale_of(pipe, x)[:, None]
    t = time.time()
    vec = steering.vectors(pipe)
    base = models.forecast(pipe, x, seed=0) / scale
    print(f"{tag}: vectors and baseline {time.time() - t:.0f}s", flush=True)
    for cond in conditions:
        for a in alphas:
            key = f"{cond}|{a}"
            if key in rec["done"]:
                continue
            t = time.time()
            f = models.forecast(pipe, x, seed=0, payload=a * vec[cond]) / scale
            for i, d in enumerate(f - base):
                r2, per = steering.periodicity(d)
                P, phi = steering.SOURCE[cond]
                psi, amp, r2fix = steering.phase_at(d, P)
                rec["records"].append(
                    {
                        "input": i,
                        "kind": kinds[i],
                        "condition": cond,
                        "alpha": a,
                        "r2_free": r2,
                        "period": per,
                        "r2_source_period": r2fix,
                        "amp": amp,
                        "r2_at_64": steering.phase_at(d, 64.0)[2],
                        "r2_at_128": steering.phase_at(d, 128.0)[2],
                        "phase_err": None if phi is None else float(steering.wrap(psi - phi)),
                        "broken": bool(not np.isfinite(d).all() or np.abs(d).max() > 50),
                    }
                )
            rec["done"].append(key)
            out.write_text(json.dumps(rec))
            r = [q["r2_free"] for q in rec["records"] if q["condition"] == cond and q["alpha"] == a]
            print(f"{tag} {key}: median R2 {np.median(r):.3f}  {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    conds = CONDITIONS
    if "--cond" in args:
        i = args.index("--cond")
        conds = args[i + 1].split(",")
        args = args[:i] + args[i + 2 :]
    main(args[0], [float(a) for a in args[1:]] or ALPHAS, conds)
