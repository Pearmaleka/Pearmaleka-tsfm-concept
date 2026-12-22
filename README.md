# What do concept probes and steering vectors in a time-series foundation model measure?

[![CI](https://github.com/Pearmaleka/tsfm-concepts/actions/workflows/ci.yml/badge.svg)](https://github.com/Pearmaleka/tsfm-concepts/actions/workflows/ci.yml)

A controlled re-examination of the Chronos experiments in Wilinski et al., *Exploring
Representations and Interventions in Time Series Foundation Models* (ICML 2025,
[arXiv 2409.12915](https://arxiv.org/abs/2409.12915)), on Chronos-T5 tiny, mini, small and
base. The paper reports that these models represent periodicity and trend in linearly
separable form, and that adding a "concept" vector to the encoder makes a flat series
forecast as a sine. We add the controls the paper does not have. We then ask a question it
does not raise: when fine-tuning removes a model's ability to forecast sines, does the probe
notice?

Hypotheses and analyses were written down before the main runs
([`notes/preregistration.md`](notes/preregistration.md), first commit). Everything else is
labelled exploratory.

## Findings

<!-- FINDINGS -->
<!-- /FINDINGS -->

## E1. Probing with controls

Held-out accuracy (5-fold) of a logistic probe on each layer's token-mean state, 200 series
per class. Random init: the same architecture with seeded random weights, five seeds. Input
probe: the same classifier on the scaled input series; 6 statistics: mean, sd, lag-1
autocorrelation, slope, spectral peak share, sd of differences.

<!-- E1 -->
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
<!-- /E2 -->

![E2](figures/e2_steering.png)

## E3. Fine-tuning: do probes track capability?

The model's own objective, the same number of steps on each corpus (tiny 600, small 300),
batch 16, AdamW at 1e-4. Error: mean absolute error over 64 held-out series, divided by each
context's mean absolute value. Probe: E1's noise-vs-sine task.

<!-- E3 -->
<!-- /E3 -->

<!-- E3B -->
<!-- /E3B -->

## Limits

See [`notes/critique.md`](notes/critique.md) for the full list. The main ones:

- Models up to Chronos-T5-base (200M), on CPU. The paper's steering figures use Chronos-T5-large
  and MOMENT-large.
- The hard probing tasks still reach 1.00 for every pretrained model, so E1 cannot say whether
  concept structure grows with size.
- E3 uses one seed, synthetic corpora and a short fine-tune.
- The outcome measure in E2 (a half-cycle sinusoid fit) is permissive. Random directions reach
  median R² 0.07-0.35, so conditions are compared with each other, and the mechanistic claims
  rest on the period and phase tests.

## Reproduce

```bash
pip install -e ".[dev]"
python -m pytest -q                                   # 11 tests, random-init tiny model, no download
python experiments/e1_probing.py tiny mini small base # about 2 h on 2 CPU cores
python experiments/e2_steering.py tiny                 # 25 min; small 70 min
python experiments/e3_finetune.py tiny none 600        # and: aperiodic, periodic
python experiments/e3b_localize.py                     # exploratory
python experiments/analyze_e1.py && python experiments/analyze_e2.py && python experiments/analyze_e3.py
python experiments/figures.py && python experiments/make_readme.py
```

Raw per-input results are in [`results/`](results). Pretrained weights come from the
`amazon/chronos-t5-*` repositories on Hugging Face.

## Layout

```
src/tsfmc/models.py     load (pretrained or random-init), encoder states, steering hooks, forecasts
src/tsfmc/data.py       the paper's stimuli and harder versions
src/tsfmc/probes.py     held-out probes, the paper's in-sample Fisher ratio, input baselines
src/tsfmc/steering.py   steering vectors, control conditions, period and phase fits
src/tsfmc/finetune.py   fine-tuning corpora and training loop
experiments/            one script per experiment, analysis, figures, README tables
notes/                  pre-registration and critique log
```

## License

MIT.
