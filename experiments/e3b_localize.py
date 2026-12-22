"""E3b (exploratory, not pre-registered): where does fine-tuning on aperiodic data remove the
ability to forecast sines, given that the encoder's periodicity probe does not move?

1. Re-run the tiny aperiodic fine-tune (same seed) and keep the weights.
2. Hybrids: pretrained model with the fine-tuned encoder, or with the fine-tuned decoder.
3. How much the encoder's states moved (linear CKA, relative change) on held-out sines.
4. Probes that are not at ceiling: low-SNR noise vs sine; ridge regression of a sine's
   phase (sin, cos) and log-period from the encoder states.
Writes results/e3b.json.
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from e3_finetune import heldout  # noqa: E402

from tsfmc import data, finetune, models, probes  # noqa: E402

torch.set_num_threads(int(__import__("os").environ.get("THREADS", "2")))
OUT = ROOT / "results" / "e3b.json"


def sine_mae(pipe, s):
    ctx, fut = s[:, :512], s[:, 512:]
    f = models.forecast(pipe, ctx, seed=0)
    return (np.abs(f - fut) / np.abs(ctx).mean(1, keepdims=True)).mean(1)


def hybrid(base, donor, part):
    """Copy of ``base`` with one part taken from ``donor``: 'encoder' or 'decoder' (the
    transformer stacks) or 'shared' (Chronos-T5 ties the input embedding and the output head:
    the checkpoint stores only shared.weight)."""
    h = copy.deepcopy(base)
    src = donor.model.model.state_dict()
    if part == "shared":
        keep = {"shared.weight": src["shared.weight"]}
    else:
        keep = {k: v for k, v in src.items() if k.startswith(f"{part}.") and "embed_tokens" not in k}
    state = {k: v for k, v in h.model.model.state_dict().items() if not k.startswith("lm_head")}
    state.update(keep)
    h.model.model.load_state_dict(state, strict=False)
    return h, sorted({k.split(".")[0] for k in keep})


def linear_cka(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return float(np.linalg.norm(a.T @ b) ** 2 / (np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)))


def phase_period_stimuli(n, rng):
    per = rng.uniform(48, 200, n)
    ph = rng.uniform(0, 2 * np.pi, n)
    t = np.arange(512)
    x = rng.uniform(-30, 30, (n, 1)) + rng.uniform(20, 60, (n, 1)) * np.sin(2 * np.pi * t / per[:, None] + ph[:, None])
    x += rng.normal(0, 5, (n, 512))
    return x, np.c_[np.sin(ph), np.cos(ph)], np.log(per)


def ridge_r2(X, Y):
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 4, 13)), X, Y, cv=5)
    Y = Y.reshape(len(Y), -1)
    pred = pred.reshape(len(Y), -1)
    return float(1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean(0)) ** 2).sum())


def probes_for(pipe, stim):
    out = {}
    x, y = stim["lowsnr"]
    h = models.encoder_states(pipe, x)
    out["lowsnr_noise_vs_sine"] = probes.layer_accuracies(h, y).tolist()
    xs, phase, logp = stim["phase"]
    hs = models.encoder_states(pipe, xs)
    out["phase_r2"] = [ridge_r2(hs[l], phase) for l in range(hs.shape[0])]
    out["log_period_r2"] = [ridge_r2(hs[l], logp) for l in range(hs.shape[0])]
    return out


def main():
    rng = np.random.default_rng(777)
    a = data.hard_noise(200, rng, sd=10)
    b = data.hard_sine(200, rng, sd=10, amplitude=(2, 6))
    stim = {"lowsnr": (np.vstack([a, b]), np.r_[np.zeros(200), np.ones(200)]), "phase": phase_period_stimuli(300, rng)}
    sines = heldout()["sines"]
    res = {}
    pre = models.load("tiny")
    ft = models.load("tiny")
    res["loss"] = finetune.train(ft, "aperiodic", steps=600, seed=0, log=lambda m: print(m, flush=True))
    models.save_model(ft, ROOT / "results" / "models" / "tiny_aperiodic_600")
    res["mae"] = {"pretrained": sine_mae(pre, sines).tolist(), "finetuned": sine_mae(ft, sines).tolist()}
    for part in ("encoder", "decoder", "shared"):
        h, parts = hybrid(pre, ft, part)
        res["mae"][f"pretrained + finetuned {part}"] = sine_mae(h, sines).tolist()
        print(part, parts, np.mean(res["mae"][f"pretrained + finetuned {part}"]), flush=True)
    sp, sf = models.encoder_states(pre, sines[:, :512]), models.encoder_states(ft, sines[:, :512])
    res["cka"] = [linear_cka(sp[l], sf[l]) for l in range(sp.shape[0])]
    res["rel_change"] = [float(np.linalg.norm(sf[l] - sp[l]) / np.linalg.norm(sp[l])) for l in range(sp.shape[0])]
    pw, fw = pre.model.model.state_dict(), ft.model.model.state_dict()
    res["weight_rel_change"] = {
        part: float(
            np.sqrt(sum(((fw[k] - pw[k]) ** 2).sum().item() for k in pw if k.startswith(part)))
            / np.sqrt(sum((pw[k] ** 2).sum().item() for k in pw if k.startswith(part)))
        )
        for part in ("shared", "encoder", "decoder")
    }
    res["probes"] = {"pretrained": probes_for(pre, stim), "finetuned": probes_for(ft, stim)}
    rand = models.load("tiny", "random", 0)
    res["probes"]["random_init"] = probes_for(rand, stim)
    OUT.write_text(json.dumps(res))
    print(json.dumps({k: v for k, v in res.items() if k not in ("loss", "mae")}, indent=0)[:3000])
    print({k: round(float(np.mean(v)), 4) for k, v in res["mae"].items()})


if __name__ == "__main__":
    main()
