"""Held-out linear probes, the paper's in-sample Fisher ratio, and input baselines."""

from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def cv_accuracy(X: np.ndarray, y: np.ndarray, seed: int = 0, folds: int = 5) -> float:
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    return float(cross_val_score(clf, X, y, cv=cv).mean())


def fisher_in_sample(X: np.ndarray, y: np.ndarray) -> float:
    """The paper's separability score: fit LDA on all samples, project the same samples,
    return (m1 - m0)^2 / (v1 + v0). No held-out data."""
    p = LinearDiscriminantAnalysis().fit(X, y).transform(X).ravel()
    a, b = p[y == 1], p[y == 0]
    return float((a.mean() - b.mean()) ** 2 / (a.var() + b.var()))


def summary_stats(x: np.ndarray) -> np.ndarray:
    """Six features per series: mean, sd, lag-1 autocorrelation, OLS slope,
    peak periodogram share, and sd of first differences."""
    t = np.arange(x.shape[1])
    xc = x - x.mean(1, keepdims=True)
    sd = x.std(1) + 1e-12
    ac1 = (xc[:, 1:] * xc[:, :-1]).mean(1) / sd**2
    slope = (xc * (t - t.mean())).sum(1) / ((t - t.mean()) ** 2).sum()
    spec = np.abs(np.fft.rfft(xc, axis=1))[:, 1:] ** 2
    peak = spec.max(1) / (spec.sum(1) + 1e-12)
    dsd = np.diff(x, axis=1).std(1)
    return np.c_[x.mean(1), sd, ac1, slope, peak, dsd]


def layer_accuracies(states: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """states: (L+1, N, D) token-mean features; held-out accuracy per layer."""
    return np.array([cv_accuracy(states[l], y, seed) for l in range(states.shape[0])])


def permutation_null(X: np.ndarray, y: np.ndarray, n: int = 20, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.array([cv_accuracy(X, rng.permutation(y), seed) for _ in range(n)])
