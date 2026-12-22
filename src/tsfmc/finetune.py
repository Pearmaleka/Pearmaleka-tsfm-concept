"""Fine-tuning corpora and a minimal Chronos training loop (the model's own objective:
cross-entropy over quantised future tokens)."""

from __future__ import annotations

import time

import numpy as np
import torch

L, H = 512, 64


def aperiodic(n, rng, length=L + H):
    """AR(1), random walks, linear trends and level shifts, all with noise; no periodicity."""
    t = np.arange(length)
    kind = rng.integers(0, 4, n)
    out = np.empty((n, length))
    for i, k in enumerate(kind):
        e = rng.normal(0, 1, length)
        if k == 0:
            phi, x = rng.uniform(0, 0.95), np.zeros(length)
            for j in range(1, length):
                x[j] = phi * x[j - 1] + e[j]
        elif k == 1:
            x = np.cumsum(e * rng.uniform(0.1, 1))
        elif k == 2:
            x = rng.uniform(-0.2, 0.2) * t + e * rng.uniform(0.5, 5)
        else:
            x = np.where(t > rng.integers(50, length - 50), rng.uniform(-20, 20), 0.0) + e
        out[i] = x * rng.uniform(1, 20) + rng.uniform(-50, 50)
    return out


def periodic(n, rng, length=L + H):
    """Sums of one to three sines with random periods (8-200), phases and amplitudes,
    plus a small trend and noise."""
    t = np.arange(length)
    out = np.empty((n, length))
    for i in range(n):
        x = rng.normal(0, rng.uniform(0.1, 2), length) + rng.uniform(-0.05, 0.05) * t
        for _ in range(rng.integers(1, 4)):
            x += rng.uniform(1, 10) * np.sin(2 * np.pi * t / rng.uniform(8, 200) + rng.uniform(0, 2 * np.pi))
        out[i] = x * rng.uniform(1, 10) + rng.uniform(-50, 50)
    return out


CORPORA = {"aperiodic": aperiodic, "periodic": periodic}


def train(
    pipe,
    corpus: str,
    steps: int = 600,
    batch: int = 16,
    lr: float = 1e-4,
    seed: int = 0,
    log=print,
    micro: int | None = None,
):
    """Full fine-tuning of the T5 inside ``pipe`` in place; returns the loss curve.

    ``micro`` splits each batch into micro-batches whose gradients are accumulated (same
    update, less memory); the data drawn per step are identical either way."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, tok = pipe.model.model, pipe.tokenizer
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    losses, t0 = [], time.time()
    for step in range(steps):
        x = torch.as_tensor(CORPORA[corpus](batch, rng), dtype=torch.float32)
        opt.zero_grad()
        total = 0.0
        size = micro or batch
        for j in range(0, batch, size):
            xb = x[j : j + size]
            ids, mask, scale = tok.context_input_transform(xb[:, :L])
            labels, lmask = tok.label_input_transform(xb[:, L:], scale)
            labels[lmask == 0] = -100
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss * len(xb) / batch
            loss.backward()
            total += loss.item()
        loss = torch.tensor(total)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss))
        if step % 50 == 0 or step == steps - 1:
            log(f"{corpus} step {step} loss {np.mean(losses[-50:]):.3f} {time.time() - t0:.0f}s")
    model.eval()
    return losses
