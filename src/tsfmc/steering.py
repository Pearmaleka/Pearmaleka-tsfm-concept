"""Steering vectors, control conditions, and measures of the forecast change."""

from __future__ import annotations

import numpy as np

from . import data, models

H = 64


def class_means(pipe, x: np.ndarray) -> np.ndarray:
    """Mean block outputs over series, shape (L, T, D) (embedding layer dropped)."""
    return models.encoder_states(pipe, x, pool="series")[1:]


def vectors(pipe, n: int = 64, seed: int = 0) -> dict[str, np.ndarray]:
    """Payloads (L, T, D) or (L, 1, D) for every condition, at unit strength."""
    rng = np.random.default_rng(seed)
    src = class_means(pipe, data.paper_constant(n, rng))

    def to(**kw):
        return class_means(pipe, data.paper_sine(n, rng, **kw)) - src

    paper = to()
    rand_phase = np.concatenate([data.paper_sine(1, rng, phase=p) for p in rng.uniform(0, 2 * np.pi, n)])
    out = {
        "PAPER": paper,
        "PH90": to(phase=np.pi / 2),
        "P64": to(period=64.0),
        "RPH": class_means(pipe, rand_phase) - src,
        "AVG": paper.mean(axis=1, keepdims=True),
        "SHUF": paper[:, rng.permutation(paper.shape[1]), :],
    }
    g = rng.normal(size=paper.shape)
    g *= np.linalg.norm(paper, axis=-1, keepdims=True) / np.linalg.norm(g, axis=-1, keepdims=True)
    out["RAND"] = g
    return out


# what each condition's source sines were (period, phase); None = no single waveform
SOURCE = {
    "PAPER": (128.0, 0.0),
    "PH90": (128.0, np.pi / 2),
    "P64": (64.0, 0.0),
    "SHUF": (128.0, 0.0),
    "AVG": (128.0, 0.0),
    "RPH": (128.0, None),
    "RAND": (128.0, None),
}


def _design(period, h=H, start=512):
    t = start + np.arange(h)
    return np.c_[np.sin(2 * np.pi * t / period), np.cos(2 * np.pi * t / period), np.ones(h)]


PERIODS = np.geomspace(16, 256, 81)
_PINV = [np.linalg.pinv(_design(p)) for p in PERIODS]


def periodicity(delta: np.ndarray) -> tuple[float, float]:
    """Best sinusoid (free period in 16-256, free phase) fitted to one change vector:
    returns (R², period)."""
    ss = ((delta - delta.mean()) ** 2).sum()
    if ss <= 1e-12:
        return 0.0, float("nan")
    best = (-1.0, float("nan"))
    for p, pinv in zip(PERIODS, _PINV, strict=True):
        beta = pinv @ delta
        r2 = 1 - ((delta - _design(p) @ beta) ** 2).sum() / ss
        if r2 > best[0]:
            best = (float(r2), float(p))
    return best


def phase_at(delta: np.ndarray, period: float) -> tuple[float, float, float]:
    """Fit a*sin(2*pi*t/period + psi) + c over t = 512..575: returns (psi, amplitude, R²)."""
    X = _design(period)
    b = np.linalg.lstsq(X, delta, rcond=None)[0]
    ss = ((delta - delta.mean()) ** 2).sum()
    r2 = 1 - ((delta - X @ b) ** 2).sum() / ss if ss > 1e-12 else 0.0
    # a sin(w t + psi) = a cos(psi) sin(w t) + a sin(psi) cos(w t)
    return float(np.arctan2(b[1], b[0])), float(np.hypot(b[0], b[1])), float(r2)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi
