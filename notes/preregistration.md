# Pre-registration

Written 2026-12-22, before any confirmatory run with pretrained weights. The only
pretrained-weight runs before this note: one sanity forecast of a single sine per model
(R² of the forecast against the true continuation: tiny 0.995, mini 0.39, small 1.00,
base 1.00), and the November pilot (notes in the URIS project, Chronos tiny/mini/small,
6 steering inputs).

Target paper: Wilinski et al., "Exploring Representations and Interventions in Time Series
Foundation Models", ICML 2025 (arXiv 2409.12915), code at
github.com/moment-timeseries-foundation-model/representations-in-tsfms. We study the
Chronos-T5 half of the paper. Models: Chronos-T5 tiny (8M), mini (20M), small (46M),
base (200M); large (710M) only if time allows.

Observation made while reading the code, before running anything: Chronos divides each
context by its mean absolute value, so every positive constant series becomes the same
token sequence and every negative constant another. The paper's steering demonstrations
start from constant series, so they rest on two distinct inputs.

## E1. Probing with controls

Tasks (200 series per class, length 512): the paper's constant vs sine and constant vs
trend (its configs: no noise, sine amplitude 50, period 128, phase 0); and harder versions
with noise sd 10, sine period U(48, 200), amplitude U(10, 60), random phase, trend slope
±U(0.05, 0.2).

Features: per layer (0 = token embedding, l = output of encoder block l), mean over the
513 tokens. Probe: standardised logistic regression, 5-fold stratified cross-validated
accuracy. Reported for every layer; summaries are the last layer, the mean over layers and
the maximum over layers (optimistic: it selects on the test folds).

Controls: (a) the same architecture with random weights, seeds 0-4; (b) layer 0 of the
pretrained model; (c) a probe on the scaled input itself (512 values) and on six summary
statistics; (d) 20 label permutations at the last layer. We also compute the paper's own
metric (in-sample Fisher ratio of the LDA projection) for comparison.

- **H1.** On both paper tasks, the input probe and every random-init model reach held-out
  accuracy ≥ 0.95 at some layer.
- **H2.** On hard noise vs sine, the pretrained small and base models exceed the mean of
  their random-init seeds by ≥ 0.15 at the last layer, and the gap is larger for base
  than for tiny.

## E2. Steering with controls

Vectors: per layer and token, mean activation difference between 64 sines and 64
constants of the paper's configs (the method its run script uses), added at every encoder
layer and token with strength α ∈ {0.1, 0.25, 0.5, 1}. Inputs: 60 distinct aperiodic
series (AR(1), random walks, white noise around a level), plus the two constant inputs
for replication. Forecast: median of 20 samples, horizon 64, divided by the input's
Chronos scale. Outcome per input: the change Δ = steered − unsteered forecast.

Conditions: PAPER; SHUF (token positions permuted, one permutation for all layers); AVG
(one vector per layer, mean over tokens); RAND (Gaussian directions, norm matched per
layer and token); RPH (vectors from period-128 sines with random phase); and two transplant
conditions, PH90 (sines with phase π/2) and P64 (period 64, phase 0).

Measures: periodicity R² of Δ (best sinusoid, free phase, period 16-256); fitted period;
phase of Δ against the template sin(2π(512 + h)/P + φ) for the source sines' P and φ.

- **H3.** PAPER gives a higher periodicity R² than RAND at some α (paired Wilcoxon over
  inputs, Holm across α, per model).
- **H4 (transplant).** The phase of Δ under PAPER is within π/4 of the phase continuing the
  source sines for most inputs; under PH90 it shifts by about π/2; under P64 the fitted
  period is near 64 rather than 128. If true, steering transplants one specific waveform
  rather than adding a general "periodic" direction.
- **H5.** RPH gives a lower periodicity R² than PAPER (the random phases average out).

## E3. Does fine-tuning move probes and capability together?

Models tiny and small, fine-tuned with the Chronos objective for the same number of steps
on (A) an aperiodic corpus (AR, random walks, trends, level shifts) or (B) a periodic
corpus (sums of one to three sines with random periods, phases and amplitudes, plus trend
and noise). Before and after: mean absolute error (scaled) on 64 held-out hard sines and
64 held-out aperiodic series; E1 probe accuracy on the hard tasks; E2 PAPER steering.

- **H6.** After A, error on sines rises by ≥ 25% while the mean-over-layers probe accuracy
  for noise vs sine changes by < 0.05: decodability does not track use.
- **H7.** After B, error on sines falls; the probe accuracy changes by < 0.05.

Anything not listed here is exploratory and will be labelled as such.
