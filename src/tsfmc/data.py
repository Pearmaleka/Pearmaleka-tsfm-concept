"""Stimuli.

``paper_*`` reproduce the configs of Wilinski et al. (representations-in-tsfms,
steering/configs/*.yaml): 512 points, no noise, offset U(-30, 30); sine amplitude 50,
period 128, phase 0; increasing trend slope U(0.5, 1).

``hard_*`` remove the shortcuts: noise, random phase, random period and amplitude.
"""

from __future__ import annotations

import numpy as np

L = 512


def _t(n=L):
    return np.arange(n, dtype=float)


def paper_constant(n, rng, length=L):
    return rng.uniform(-30, 30, (n, 1)) * np.ones(length)


def paper_sine(n, rng, length=L, period=128.0, phase=0.0, amplitude=50.0):
    return rng.uniform(-30, 30, (n, 1)) + amplitude * np.sin(2 * np.pi * _t(length) / period + phase)


def paper_trend(n, rng, length=L):
    return rng.uniform(-30, 30, (n, 1)) + rng.uniform(0.5, 1.0, (n, 1)) * _t(length)


def hard_noise(n, rng, length=L, sd=10.0):
    return rng.uniform(-30, 30, (n, 1)) + rng.normal(0, sd, (n, length))


def hard_sine(n, rng, length=L, sd=10.0, period=(48, 200), amplitude=(10, 60)):
    per = rng.uniform(*period, (n, 1))
    amp = rng.uniform(*amplitude, (n, 1))
    ph = rng.uniform(0, 2 * np.pi, (n, 1))
    return hard_noise(n, rng, length, sd) + amp * np.sin(2 * np.pi * _t(length) / per + ph)


def hard_trend(n, rng, length=L, sd=10.0, slope=(0.05, 0.2)):
    sign = rng.choice([-1.0, 1.0], (n, 1))
    return hard_noise(n, rng, length, sd) + sign * rng.uniform(*slope, (n, 1)) * _t(length)


def steering_inputs(n, rng, length=L):
    """Distinct, aperiodic inputs for steering. Constant series are not enough: Chronos
    divides by the mean absolute value, so every positive constant becomes the same
    token sequence (and every negative one another)."""
    k = n // 3
    level = rng.uniform(20, 60, (n, 1))
    ar = np.zeros((k, length))
    e = rng.normal(0, 1, (k, length))
    for t in range(1, length):
        ar[:, t] = 0.8 * ar[:, t - 1] + e[:, t]
    rw = np.cumsum(rng.normal(0, 0.5, (k, length)), axis=1)
    wn = rng.normal(0, 2, (n - 2 * k, length))
    return level + np.concatenate([ar * 2, rw, wn])


TASKS = {
    "paper: constant vs sine": (paper_constant, paper_sine),
    "paper: constant vs trend": (paper_constant, paper_trend),
    "hard: noise vs sine": (hard_noise, hard_sine),
    "hard: noise vs trend": (hard_noise, hard_trend),
}


def task_data(name, n_per_class, seed):
    rng = np.random.default_rng(seed)
    a, b = TASKS[name]
    x = np.concatenate([a(n_per_class, rng), b(n_per_class, rng)])
    y = np.r_[np.zeros(n_per_class), np.ones(n_per_class)]
    return x, y
