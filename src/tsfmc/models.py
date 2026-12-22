"""Load Chronos-T5 models (pretrained or random-init), read encoder states, steer, forecast."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

import numpy as np
import torch
from chronos import ChronosPipeline
from chronos.chronos import ChronosConfig, ChronosModel
from transformers import AutoConfig, AutoModelForSeq2SeqLM

SIZES = ("tiny", "mini", "small", "base", "large")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def load(size: str = "tiny", weights: str = "pretrained", seed: int = 0, path: str | None = None):
    """Return a ChronosPipeline.

    weights="pretrained" loads amazon/chronos-t5-<size> (or a local fine-tuned ``path``);
    weights="random" builds the same architecture from its config with seeded random
    initialisation (the transformers T5 initialiser), the standard untrained-model control.
    """
    name = path or f"amazon/chronos-t5-{size}"
    config = AutoConfig.from_pretrained(name)
    chronos_config = ChronosConfig(**config.chronos_config)
    if weights == "pretrained":
        inner = AutoModelForSeq2SeqLM.from_pretrained(name, dtype=torch.float32)
    elif weights == "random":
        torch.manual_seed(seed)
        inner = AutoModelForSeq2SeqLM.from_config(config)
    else:
        raise ValueError(weights)
    inner.eval()
    return ChronosPipeline(tokenizer=chronos_config.create_tokenizer(), model=ChronosModel(chronos_config, inner))


def encoder(pipe):
    return pipe.model.model.encoder


def n_layers(pipe) -> int:
    return len(encoder(pipe).block)


def tokenize(pipe, x: np.ndarray):
    ctx = torch.as_tensor(np.asarray(x, dtype=np.float32))
    ids, mask, scale = pipe.tokenizer.context_input_transform(ctx)
    return ids, mask, scale


@torch.no_grad()
def encoder_states(pipe, x: np.ndarray, batch: int = 32, pool: str | None = "tokens") -> np.ndarray:
    """Hidden states of the encoder: index 0 is the token embedding (input to block 0),
    index l the output of encoder block l (the activations the paper probes).

    pool="tokens": mean over tokens, shape (L + 1, N, D) (what the probes use);
    pool="series": mean over series, shape (L + 1, T, D) (what steering vectors use);
    pool=None: everything, shape (L + 1, N, T, D) (large: keep N small).
    """
    enc = encoder(pipe)
    outs, total, count = [], None, 0
    for i in range(0, len(x), batch):
        ids, mask, _ = tokenize(pipe, x[i : i + batch])
        got = []
        hooks = [b.register_forward_hook(lambda m, a, o, got=got: got.append(o[0].detach())) for b in enc.block]
        try:
            emb = enc.embed_tokens(ids)
            enc(input_ids=ids, attention_mask=mask)
        finally:
            for h in hooks:
                h.remove()
        h = torch.stack([emb, *got])  # (L+1, B, T, D)
        if pool == "tokens":
            outs.append(h.mean(2).numpy())
        elif pool == "series":
            s = h.sum(1)
            total = s if total is None else total + s
            count += h.shape[1]
        else:
            outs.append(h.numpy())
    if pool == "series":
        return (total / count).numpy()
    return np.concatenate(outs, axis=1)


@contextlib.contextmanager
def steer(pipe, payload: np.ndarray | None, layers=None):
    """Add payload[l, t, :] to the output of encoder block l at token t while active.

    payload has shape (L, T, D) or (L, 1, D) (broadcast over tokens); this matches the
    paper's ``add`` perturbation of ``block.layer[-1].output`` at every layer and token.
    """
    if payload is None:
        yield
        return
    enc = encoder(pipe)
    layers = range(len(enc.block)) if layers is None else layers
    pay = torch.as_tensor(np.asarray(payload, dtype=np.float32))
    hooks = []
    for li in layers:

        def hook(m, a, o, li=li):
            h = o[0]
            add = pay[li]
            if add.shape[0] != 1 and add.shape[0] != h.shape[1]:
                raise ValueError(f"payload has {add.shape[0]} tokens, input has {h.shape[1]}")
            return (h + add.unsqueeze(0),) + tuple(o[1:])

        hooks.append(enc.block[li].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def forecast(
    pipe, x: np.ndarray, horizon: int = 64, num_samples: int = 20, seed: int = 0, payload=None, batch: int = 8
):
    """Median of ``num_samples`` sampled paths, in the input's units; shape (N, horizon).
    Series are forecast ``batch`` at a time (sampling expands each series num_samples-fold)."""
    torch.manual_seed(seed)
    x = np.asarray(x, dtype=np.float32)
    out = []
    with steer(pipe, payload):
        for i in range(0, len(x), batch):
            s = pipe.predict(
                torch.as_tensor(x[i : i + batch]),
                prediction_length=horizon,
                num_samples=num_samples,
                limit_prediction_length=False,
            )
            out.append(s.median(dim=1).values.numpy())
    return np.concatenate(out)


def scale_of(pipe, x: np.ndarray) -> np.ndarray:
    """Chronos's per-series scale (mean absolute value of the context)."""
    return tokenize(pipe, x)[2].numpy()


def save_model(pipe, path: str | Path) -> None:
    pipe.model.model.save_pretrained(path)
