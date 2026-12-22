# What do concept probes and steering vectors in a time-series foundation model measure?

[![CI](https://github.com/Pearmaleka/Pearmaleka-tsfm-concept/actions/workflows/ci.yml/badge.svg)](https://github.com/Pearmaleka/Pearmaleka-tsfm-concept/actions/workflows/ci.yml)

A controlled re-examination of the Chronos experiments in Wilinski et al., *Exploring
Representations and Interventions in Time Series Foundation Models* (ICML 2025,
[arXiv 2409.12915](https://arxiv.org/abs/2409.12915)), on Chronos-T5 tiny, mini, small and
base. The paper reports that these models represent periodicity and trend in linearly
separable form, and that adding a "concept" vector to the encoder makes a flat series
forecast as a sine. We add the controls the paper does not have. We then ask a question it
does not raise: when fine-tuning removes a model's ability to forecast sines, does the probe
notice?

A 4-page write-up is in [`paper/paper.pdf`](paper/paper.pdf); every number in it and in this README
is generated from [`results/`](results) by [`experiments/make_numbers.py`](experiments/make_numbers.py)
and [`experiments/make_readme.py`](experiments/make_readme.py).

Hypotheses and analyses were written down before the main runs
([`notes/preregistration.md`](notes/preregistration.md), first commit). Everything else is
labelled exploratory.

## Findings

<!-- FINDINGS -->
1. **The paper's probing tasks do not need a trained model** (H1, supported). On constant vs
   sine and constant vs trend, Chronos-T5 with random weights (5 seeds per size) and a linear
   probe on the input reach held-out accuracy 1.00, like the pretrained models. The paper's
   in-sample Fisher ratio gives random-weight models 2.5×10⁴-1.2×10⁵ on constant vs trend;
   for base the best random seed (8.1×10⁴) scores above the pretrained model (4.2×10⁴).
2. **On harder stimuli pretraining does add decodable periodicity and trend** (H2, first part
   supported, second part not). Pretrained models reach 1.00 by layer 1-2; random weights stay
   at 0.66-0.74 (noise vs sine) and 0.51-0.61 (noise vs trend). The gap does not grow with
   size: every pretrained model is at ceiling. Six summary statistics of the input also
   reach 1.00.
3. **Steering works; position sets the phase** (H3 and H5 supported, H4 partly). The paper's
   vector beats random directions of equal norm by +0.49 (tiny) and +0.40 (small) in median
   R² at α = 0.5, and beats vectors built from random-phase sines at α ≥ 0.5. On small, a
   token-averaged vector induces oscillations as strong as the paper's at α = 0.25-0.5 (a
   position-shuffled one at α = 0.25), but with the wrong phase: within 45° of the source
   sines' phase for 8-40% of inputs at those strengths, against 85-98% for the paper's
   vector (on tiny the separation is weaker). So a position-free direction makes
   the model oscillate, and the per-token structure copies the phase of the particular sines
   the vector was built from. Building it from phase-π/2 sines moves the output phase
   consistently but by about 145°, not 90°; the induced oscillation is also faster than the
   source (fitted periods near 60 steps rather than 128).
4. **Fine-tuning moves capability, not probes** (H6 supported on tiny and just short of its
   pre-registered threshold on small; H7 supported on small, not on tiny). After 600 steps on
   aperiodic data, Chronos-T5-tiny's error on held-out sines rises ×1.42 (95% CI 1.29-1.58)
   while its error on aperiodic series falls ×0.89. Chronos-T5-small after 300 steps: ×1.23
   (1.13-1.36; the pre-registered bar was ×1.25) and ×0.92. Fine-tuning small on periodic data
   lowers its error on sines ×0.94 (0.90-0.98); on tiny it did not (×1.06, 0.97-1.16). In all
   four runs the periodicity probe stays put at every layer (largest change 0.003): it moves
   neither when the ability falls nor when it rises. Two more training seeds for tiny
   (exploratory) reproduce the aperiodic result (×1.34 and ×1.43) and show that the periodic
   one depends on the seed (×0.93 and ×0.98 against ×1.06 for seed 0); the probe changed by at
   most 0.003 in all eight fine-tunes.
5. **The ability is lost partly inside the encoder, where probes still see everything**
   (exploratory). The fine-tuned encoder stack alone raises sine error ×1.20, the decoder
   stack ×1.24, the tied embedding/head ×1.00. Encoder states change (CKA 0.84, relative
   change 0.46 at the last layer), yet three probes far from ceiling do not move: low-SNR
   noise vs sine 0.87 → 0.85, phase R² 0.39 → 0.40, log-period R² 0.984 → 0.984 (random
   weights: 0.52, 0.01, 0.00).
<!-- /FINDINGS -->

## Try it

```bash
pip install -e .
python examples/quickstart.py      # Chronos-T5-tiny, about a minute on CPU
```

```
paper: constant vs sine, Chronos-T5-tiny, held-out accuracy by layer (0 = embedding)
  pretrained      1.00 1.00 1.00 1.00 1.00
  random weights  1.00 1.00 1.00 1.00 1.00
  input probe     1.00
hard: noise vs sine, Chronos-T5-tiny, held-out accuracy by layer (0 = embedding)
  pretrained      0.83 0.98 0.98 0.99 1.00
  random weights  0.66 0.66 0.66 0.66 0.66
  input probe     0.53
```

The first task cannot tell a trained model from an untrained one; the second can. The same
three rows are a cheap check for any probing claim about a time-series model.

## E1. Probing with controls

Held-out accuracy (5-fold) of a logistic probe on each layer's token-mean state, 200 series
per class. Random init: the same architecture with seeded random weights, five seeds. Input
probe: the same classifier on the scaled input series; 6 statistics: mean, sd, lag-1
autocorrelation, slope, spectral peak share, sd of differences.

<!-- E1 -->
| Task | Model | Pretrained, embedding | Pretrained, last layer | Pretrained, best layer | Random init, last (range) | Random init, best | Gap at last layer | Input probe | 6 statistics |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hard: noise vs sine | tiny | 0.82 | 1.00 | 1.00 | 0.71 (0.69-0.73) | 0.71 | +0.29 | 0.54 | 1.00 |
| hard: noise vs sine | mini | 0.82 | 1.00 | 1.00 | 0.68 (0.66-0.72) | 0.68 | +0.32 | 0.54 | 1.00 |
| hard: noise vs sine | small | 0.81 | 1.00 | 1.00 | 0.71 (0.70-0.72) | 0.71 | +0.28 | 0.54 | 1.00 |
| hard: noise vs sine | base | 0.80 | 1.00 | 1.00 | 0.71 (0.67-0.74) | 0.71 | +0.29 | 0.54 | 1.00 |
| hard: noise vs trend | tiny | 0.65 | 1.00 | 1.00 | 0.54 (0.52-0.57) | 0.54 | +0.46 | 0.55 | 1.00 |
| hard: noise vs trend | mini | 0.66 | 1.00 | 1.00 | 0.55 (0.51-0.61) | 0.55 | +0.45 | 0.55 | 1.00 |
| hard: noise vs trend | small | 0.66 | 1.00 | 1.00 | 0.54 (0.52-0.57) | 0.54 | +0.46 | 0.55 | 1.00 |
| hard: noise vs trend | base | 0.65 | 1.00 | 1.00 | 0.54 (0.53-0.55) | 0.54 | +0.46 | 0.55 | 1.00 |
| paper: constant vs sine | tiny | 1.00 | 1.00 | 1.00 | 1.00 (1.00-1.00) | 1.00 | +0.00 | 1.00 | 1.00 |
| paper: constant vs sine | mini | 1.00 | 1.00 | 1.00 | 1.00 (1.00-1.00) | 1.00 | +0.00 | 1.00 | 1.00 |
| paper: constant vs sine | small | 1.00 | 1.00 | 1.00 | 1.00 (1.00-1.00) | 1.00 | +0.00 | 1.00 | 1.00 |
| paper: constant vs sine | base | 1.00 | 1.00 | 1.00 | 1.00 (1.00-1.00) | 1.00 | +0.00 | 1.00 | 1.00 |
| paper: constant vs trend | tiny | 1.00 | 1.00 | 1.00 | 1.00 (1.00-1.00) | 1.00 | +0.00 | 1.00 | 1.00 |
| paper: constant vs trend | mini | 1.00 | 1.00 | 1.00 | 1.00 (1.00-1.00) | 1.00 | +0.00 | 1.00 | 1.00 |
| paper: constant vs trend | small | 1.00 | 1.00 | 1.00 | 1.00 (1.00-1.00) | 1.00 | +0.00 | 1.00 | 1.00 |
| paper: constant vs trend | base | 1.00 | 1.00 | 1.00 | 1.00 (1.00-1.00) | 1.00 | +0.00 | 1.00 | 1.00 |
<!-- /E1 -->

![E1](figures/e1_probing.png)

## E2. Steering with controls

Median over 60 distinct aperiodic inputs of the R² of a period-128 sinusoid fitted to the
change in the 64-step forecast (steered minus unsteered, in Chronos's scaled units).
PAPER: the paper's per-layer, per-token mean difference between phase-0, period-128 sines and
constants. RAND: random directions with the same norm at every layer and token. SHUF: PAPER
with token positions permuted. AVG: PAPER averaged over tokens. RPH: built from sines with
random phase. PH90 and P64: built from sines with phase π/2 or period 64.

<!-- E2 -->
| Model | α | PAPER | RAND | SHUF | AVG | RPH | PAPER − RAND (95% CI) | PAPER − RPH (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny | 0.1 | 0.15 | 0.07 | 0.18 | 0.14 | 0.15 | +0.04 (+0.02, +0.09) | -0.00 (-0.04, +0.03) |
| tiny | 0.25 | 0.29 | 0.14 | 0.29 | 0.26 | 0.28 | +0.16 (+0.10, +0.21) | +0.01 (-0.07, +0.09) |
| tiny | 0.5 | 0.73 | 0.15 | 0.43 | 0.32 | 0.47 | +0.49 (+0.38, +0.57) | +0.19 (+0.08, +0.30) |
| tiny | 1 | 0.85 | 0.26 | 0.44 | 0.67 | 0.51 | +0.58 (+0.45, +0.62) | +0.31 (+0.17, +0.44) |
| small | 0.1 | 0.21 | 0.09 | 0.18 | 0.12 | 0.19 | +0.09 (+0.02, +0.17) | +0.01 (-0.02, +0.03) |
| small | 0.25 | 0.61 | 0.09 | 0.73 | 0.69 | 0.26 | +0.48 (+0.37, +0.59) | +0.33 (+0.19, +0.39) |
| small | 0.5 | 0.62 | 0.16 | 0.43 | 0.63 | 0.45 | +0.40 (+0.32, +0.45) | +0.11 (+0.01, +0.21) |
| small | 1 | 0.75 | 0.23 | 0.62 | 0.26 | 0.42 | +0.48 (+0.40, +0.58) | +0.32 (+0.26, +0.45) |

Share of inputs whose induced oscillation is within 45° of the source sines' phase, and the phase shift produced by building the vector from phase-π/2 sines:

| Model | α | PAPER | AVG | SHUF | PH90 − PAPER shift (expected +90°) |
|---|---:|---:|---:|---:|---:|
| tiny | 0.1 | 35% | 40% | 35% | +3° (R = 0.55) |
| tiny | 0.25 | 48% | 27% | 22% | +62° (R = 0.41) |
| tiny | 0.5 | 58% | 53% | 23% | +137° (R = 0.31) |
| tiny | 1 | 12% | 48% | 43% | +54° (R = 0.71) |
| small | 0.1 | 35% | 33% | 40% | -12° (R = 0.39) |
| small | 0.25 | 85% | 15% | 20% | -166° (R = 0.77) |
| small | 0.5 | 98% | 8% | 40% | +145° (R = 0.95) |
| small | 1 | 83% | 42% | 55% | +127° (R = 0.96) |

| Model | α | P64: period-64 fit beats period-128 | PAPER: period-64 fit beats period-128 |
|---|---:|---:|---:|
| tiny | 0.1 | 43% | 52% |
| tiny | 0.25 | 35% | 45% |
| tiny | 0.5 | 73% | 27% |
| tiny | 1 | 57% | 17% |
| small | 0.1 | 45% | 47% |
| small | 0.25 | 40% | 35% |
| small | 0.5 | 82% | 97% |
| small | 1 | 97% | 100% |
<!-- /E2 -->

![E2](figures/e2_steering.png)

How to read this: AVG and SHUF keep the vector's norm and its average direction but destroy its
per-token structure. If the paper's vector worked by adding a position-free "periodicity"
direction, they would match PAPER on both strength and phase. On small they match it on
strength at α ≤ 0.5 and fail on phase, so both stories are partly right. Two pre-registered
tests did not come out as expected: P64 does not fit period 64 better than PAPER does, because
PAPER's induced oscillations are already near period 60; and PH90 shifts the output phase by
about 145°, not 90°. E2 was run on tiny and small only.

## E3. Fine-tuning: do probes track capability?

The model's own objective, the same number of steps on each corpus (tiny 600, small 300),
batch 16, AdamW at 1e-4. Error: mean absolute error over 64 held-out series, divided by each
context's mean absolute value. Probe: E1's noise-vs-sine task.

<!-- E3 -->
| Model | Fine-tuned on | Error on sines (scaled MAE) | Error on aperiodic series | Periodicity probe, mean over layers | Periodicity probe, last layer | Steering R², PAPER α=0.5 |
|---|---|---|---|---|---|---|
| tiny | aperiodic | 0.489 → 0.697 (×1.42) | 0.336 → 0.299 (×0.89) | 0.963 → 0.963 | 1.000 → 1.000 | 0.731 → 0.652 |
| tiny | periodic | 0.489 → 0.519 (×1.06) | 0.336 → 0.359 (×1.07) | 0.963 → 0.963 | 1.000 → 1.000 | 0.731 → 0.697 |
| small | aperiodic | 0.415 → 0.512 (×1.23) | 0.328 → 0.302 (×0.92) | 0.971 → 0.971 | 0.997 → 0.997 | 0.620 → 0.665 |
| small | periodic | 0.415 → 0.392 (×0.94) | 0.328 → 0.340 (×1.04) | 0.971 → 0.971 | 0.997 → 1.000 | 0.620 → 0.719 |

Exploratory: other training seeds (data order and dropout), same evaluation.

| Model | Fine-tuned on | Seed | Error on sines | Error on aperiodic series | Largest probe change |
|---|---|---:|---:|---:|---:|
| tiny | aperiodic | 0 | ×1.42 | ×0.89 | 0.003 |
| tiny | aperiodic | 1 | ×1.34 | ×0.90 | 0.000 |
| tiny | aperiodic | 2 | ×1.43 | ×0.89 | 0.000 |
| tiny | periodic | 0 | ×1.06 | ×1.07 | 0.000 |
| tiny | periodic | 1 | ×0.93 | ×1.08 | 0.000 |
| tiny | periodic | 2 | ×0.98 | ×1.07 | 0.003 |
<!-- /E3 -->

Read down the columns: the error on sines moves between ×0.94 and ×1.42, in both directions,
while the mean probe accuracy is the same to three decimals in every row. On small the
pre-registered bar for H6 (×1.25) is narrowly missed.

<!-- E3B -->
Exploratory (not pre-registered), Chronos-T5 tiny, the aperiodic fine-tune re-run with the same seed (identical loss curve). Error on the 64 held-out sines:

| Model | Scaled MAE | Relative to pretrained (95% CI) |
|---|---:|---:|
| pretrained | 0.489 | ×1.00 (1.00-1.00) |
| fine-tuned on aperiodic data | 0.697 | ×1.42 (1.29-1.58) |
| pretrained, fine-tuned encoder stack swapped in | 0.585 | ×1.20 (1.11-1.29) |
| pretrained, fine-tuned decoder stack swapped in | 0.605 | ×1.24 (1.13-1.36) |
| pretrained, fine-tuned token embedding / output head swapped in | 0.490 | ×1.00 (0.98-1.02) |

Encoder states on the held-out sines, pretrained vs fine-tuned, by layer (0 = embedding):

| | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| linear CKA | 1.000 | 1.000 | 0.996 | 0.979 | 0.842 |
| relative change ‖ΔH‖/‖H‖ | 0.00 | 0.08 | 0.21 | 0.32 | 0.46 |

Probes that are not at ceiling (held-out; last layer, and best layer in brackets):

| Probe | Pretrained | Fine-tuned | Random init |
|---|---:|---:|---:|
| noise vs sine, amplitude 2-6 in noise sd 10 (accuracy) | 0.870 (0.883) | 0.850 (0.878) | 0.517 (0.517) |
| sine phase (sin, cos), ridge R² | 0.387 (0.470) | 0.401 (0.459) | 0.012 (0.012) |
| log period, ridge R² | 0.984 (0.985) | 0.984 (0.985) | -0.001 (-0.001) |

Relative weight change: encoder 0.0070, decoder 0.0074, shared embedding 0.0058.
<!-- /E3B -->

![E3b](figures/e3_capability_vs_probes.png)

## Limits

See [`notes/critique.md`](notes/critique.md) for the full list. The main ones:

- Models up to Chronos-T5-base (200M), on CPU. The paper's steering figures use Chronos-T5-large
  and MOMENT-large.
- The hard probing tasks still reach 1.00 for every pretrained model, so E1 cannot say whether
  concept structure grows with size.
- E2 covers tiny and small. Steering base with 20 forecast samples per input did not fit in
  8 GB of RAM alongside the other runs.
- E3 uses synthetic corpora and short fine-tunes (600 steps for tiny, 300 for small, where each
  step accumulates four micro-batches of four series to fit in memory). The training loss is
  nearly flat and weights move by under 1%, yet held-out errors change; these are light-touch
  fine-tunes. The pre-registered runs use one training seed; two extra seeds for tiny (exploratory) agree on
  the aperiodic result and show that the periodic one depends on the seed.
- The outcome measure in E2 (a half-cycle sinusoid fit) is permissive. Random directions reach
  median R² 0.07-0.35, so conditions are compared with each other, and the mechanistic claims
  rest on the period and phase tests.

## Reproduce

```bash
pip install -e ".[dev]"
python -m pytest -q                                   # 12 tests, random-init tiny model, no download
python experiments/e1_probing.py tiny mini small base # about 2 h on 2 CPU cores
python experiments/e2_steering.py tiny                 # 25 min; small 70 min
python experiments/e3_finetune.py tiny none 600        # and aperiodic, periodic; small with 300 steps
python experiments/e3b_localize.py                     # exploratory
python experiments/analyze_e1.py && python experiments/analyze_e2.py tiny small && python experiments/analyze_e3.py
python experiments/figures.py && python experiments/make_readme.py
```

Tested with Python 3.13, torch 2.16, transformers 5.27 and chronos-forecasting 3.0 on a
2-core CPU with 8 GB of RAM. Raw per-input results are in [`results/`](results). Pretrained weights come from the
`amazon/chronos-t5-*` repositories on Hugging Face.

## Layout

```
src/tsfmc/models.py     load (pretrained or random-init), encoder states, steering hooks, forecasts
src/tsfmc/data.py       the paper's stimuli and harder versions
src/tsfmc/probes.py     held-out probes, the paper's in-sample Fisher ratio, input baselines
src/tsfmc/steering.py   steering vectors, control conditions, period and phase fits
src/tsfmc/finetune.py   fine-tuning corpora and training loop
experiments/            one script per experiment, analysis, figures, README tables
examples/quickstart.py  the probing controls on one model in a minute
notes/                  pre-registration and critique log
```

## License

MIT.
