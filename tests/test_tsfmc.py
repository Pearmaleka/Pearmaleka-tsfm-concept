from pathlib import Path

import numpy as np
import pytest
import torch

from tsfmc import data, finetune, models, probes, steering

TINY = str(Path(__file__).parent / "fixtures" / "chronos-t5-tiny")


@pytest.fixture(scope="module")
def pipe():
    torch.set_num_threads(1)
    return models.load(path=TINY, weights="random", seed=0)


def test_random_init_is_seeded():
    a = models.load(path=TINY, weights="random", seed=3)
    b = models.load(path=TINY, weights="random", seed=3)
    c = models.load(path=TINY, weights="random", seed=4)
    wa, wb, wc = (next(p.model.model.parameters()).detach() for p in (a, b, c))
    assert torch.equal(wa, wb) and not torch.equal(wa, wc)


def test_positive_constants_tokenise_identically(pipe):
    # the reason constant inputs make a weak steering test
    ids, _, _ = models.tokenize(pipe, np.vstack([np.full(512, 3.0), np.full(512, 25.0)]))
    assert torch.equal(ids[0], ids[1])
    neg, _, _ = models.tokenize(pipe, np.full((1, 512), -25.0))
    assert not torch.equal(ids[0], neg[0])


def test_pooling_agrees_with_full_states(pipe):
    x = data.hard_sine(5, np.random.default_rng(0))
    full = models.encoder_states(pipe, x, batch=2, pool=None)
    assert full.shape == (5, 5, 513, 256)
    np.testing.assert_allclose(models.encoder_states(pipe, x, batch=2), full.mean(2), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        models.encoder_states(pipe, x, batch=2, pool="series"), full.mean(1), rtol=1e-5, atol=1e-5
    )


def test_steer_adds_payload_to_one_block_and_nothing_else(pipe):
    x = data.hard_noise(2, np.random.default_rng(1))
    before = models.encoder_states(pipe, x, pool=None)
    pay = np.zeros((4, 513, 256), dtype=np.float32)
    pay[2] = np.random.default_rng(2).normal(size=(513, 256))
    with models.steer(pipe, pay, layers=[2]):
        after = models.encoder_states(pipe, x, pool=None)
    np.testing.assert_allclose(after[:3], before[:3], atol=1e-5)  # embedding, blocks 0-1
    np.testing.assert_allclose(after[3] - before[3], np.broadcast_to(pay[2], after[3].shape), atol=1e-4)
    assert not np.allclose(after[4], before[4])  # later block sees the change
    with models.steer(pipe, np.zeros_like(pay)):
        np.testing.assert_allclose(models.encoder_states(pipe, x, pool=None), before, atol=1e-5)
    # hooks are removed afterwards
    np.testing.assert_allclose(models.encoder_states(pipe, x, pool=None), before, atol=1e-6)


def test_vectors_and_controls(pipe):
    v = steering.vectors(pipe, n=8)
    assert set(v) == {"PAPER", "PH90", "P64", "RPH", "AVG", "SHUF", "RAND"}
    assert v["PAPER"].shape == (4, 513, 256) and v["AVG"].shape == (4, 1, 256)
    np.testing.assert_allclose(np.linalg.norm(v["RAND"], axis=-1), np.linalg.norm(v["PAPER"], axis=-1), rtol=1e-6)
    np.testing.assert_allclose(np.sort(v["SHUF"].ravel()), np.sort(v["PAPER"].ravel()))


def test_forecast_shape_and_steering_changes_it(pipe):
    x = data.hard_noise(2, np.random.default_rng(3))
    f0 = models.forecast(pipe, x, horizon=8, num_samples=2)
    assert f0.shape == (2, 8)
    np.testing.assert_allclose(models.forecast(pipe, x, horizon=8, num_samples=2), f0)  # seeded
    # the encoder output the decoder attends to changes under steering
    ids, mask, _ = models.tokenize(pipe, x)
    enc0 = pipe.model.encode(ids, mask)
    with models.steer(pipe, np.random.default_rng(0).normal(0, 5, (4, 1, 256))):
        enc1 = pipe.model.encode(ids, mask)
    assert not torch.allclose(enc0, enc1)


def test_phase_and_period_recovery():
    h = np.arange(64)
    for period, phase in [(128.0, 0.3), (64.0, -2.0), (128.0, np.pi / 2)]:
        d = 0.8 * np.sin(2 * np.pi * (512 + h) / period + phase) + 0.1
        psi, amp, r2 = steering.phase_at(d, period)
        assert abs(steering.wrap(psi - phase)) < 1e-6 and abs(amp - 0.8) < 1e-6 and r2 > 0.999999
    d64 = np.sin(2 * np.pi * (512 + h) / 64)
    assert steering.phase_at(d64, 64.0)[2] > steering.phase_at(d64, 128.0)[2]
    r2, per = steering.periodicity(np.zeros(64))
    assert r2 == 0.0 and np.isnan(per)


def test_paper_stimuli_match_configs():
    rng = np.random.default_rng(0)
    s = data.paper_sine(3, rng)
    c = data.paper_constant(3, rng)
    assert s.shape == (3, 512) and np.ptp(c, axis=1).max() == 0
    dev = s - s.mean(1, keepdims=True)
    np.testing.assert_allclose(dev[0], 50 * np.sin(2 * np.pi * np.arange(512) / 128), atol=1e-9)
    tr = data.paper_trend(50, rng)
    slopes = np.diff(tr, axis=1)[:, 0]
    assert slopes.min() >= 0.5 and slopes.max() <= 1.0


def test_probes_behave():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = (X[:, 0] > 0).astype(float)
    assert probes.cv_accuracy(X, y) > 0.9
    assert abs(probes.cv_accuracy(X, rng.permutation(y)) - 0.5) < 0.15
    assert probes.fisher_in_sample(X, y) > 1
    # the paper's in-sample metric: pure noise with 30 features and 40 samples scores far
    # above a genuinely separable 1-D feature, while held-out accuracy stays at chance
    Z, yz = rng.normal(size=(40, 30)), np.r_[np.zeros(20), np.ones(20)]
    assert probes.fisher_in_sample(Z, yz) > 5
    assert probes.cv_accuracy(Z, yz) < 0.7


def test_corpora():
    rng = np.random.default_rng(0)
    a, p = finetune.aperiodic(40, rng), finetune.periodic(40, rng)
    assert a.shape == p.shape == (40, 576)
    peak = probes.summary_stats(p)[:, 4].mean()
    assert peak > probes.summary_stats(a)[:, 4].mean()


def test_one_training_step_reduces_nothing_catastrophically():
    pipe = models.load(path=TINY, weights="random", seed=0)
    losses = finetune.train(pipe, "periodic", steps=2, batch=2, log=lambda m: None)
    assert len(losses) == 2 and all(np.isfinite(losses))


def test_micro_batches_match_full_batches():
    """Gradient accumulation (used for Chronos-T5-small) reproduces a full-batch step.

    Dropout is switched off so both runs see the same network. Adam's first step divides each
    gradient coordinate by its own magnitude, so coordinates with near-zero gradient can flip
    sign under float reordering; we therefore compare the update direction, not exact weights.
    """
    a = models.load(path=TINY, weights="random", seed=0)
    b = models.load(path=TINY, weights="random", seed=0)
    for m in [*a.model.model.modules(), *b.model.model.modules()]:
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    p0 = [p.detach().clone() for p in a.model.model.parameters()]
    la = finetune.train(a, "aperiodic", steps=1, batch=4, log=lambda m: None)
    lb = finetune.train(b, "aperiodic", steps=1, batch=4, micro=2, log=lambda m: None)
    assert abs(la[0] - lb[0]) < 1e-4 * la[0]
    da = torch.cat([(p - q).flatten() for p, q in zip(a.model.model.parameters(), p0, strict=True)])
    db = torch.cat([(p - q).flatten() for p, q in zip(b.model.model.parameters(), p0, strict=True)])
    assert torch.nn.functional.cosine_similarity(da, db, dim=0) > 0.95
