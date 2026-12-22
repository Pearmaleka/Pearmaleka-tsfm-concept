# Critique log

Two lists: what is weak in the target paper's evidence, and what is weak in this study.
Written while the experiments ran; items are closed or kept open at the end.

## The target paper (Chronos part)

1. **Probing tasks an untrained model solves.** Constant vs sine and constant vs trend are
   separated perfectly by random-weight models and by a linear probe on the input itself
   (E1). They cannot show that pretraining produced the concepts.
2. **An in-sample metric.** The Fisher ratio of an LDA projection is computed on the samples
   the LDA was fitted on. It has no chance level, is not comparable across layers or models,
   and is large for noise when the feature count approaches the sample count (unit test:
   30 noise features, 40 samples, ratio > 5, held-out accuracy at chance). In E1 random-init
   models score 10^4-10^5 on constant vs trend, and for Chronos-base more than the pretrained
   model.
3. **Two distinct steering inputs.** Chronos divides each context by its mean absolute value,
   so every positive constant is the same token sequence. Steering demonstrations that start
   from constant series show the effect on two inputs (positive and negative), however many
   constants are drawn.
4. **Text and code disagree on the steering recipe.** The paper describes median differences
   and λ ≈ 0.1 for Chronos; the released run script uses the mean and α = 1 with
   Chronos-T5-large. We use the mean and report a grid of strengths.
5. **No controls for steering.** A random direction of the same norm, shuffled token
   positions, a token-averaged vector and vectors from random-phase sines are the obvious
   comparisons; none is reported. With them (E2), the paper's vector is clearly stronger than
   a random one, but much of its effect depends on token position and on the source sines
   sharing one phase, which points to copying a waveform rather than adding a concept.

## This study

1. **Scale.** Chronos-T5 up to base (200M) on two CPU cores; the paper's steering figures use
   Chronos-T5-large (710M) and MOMENT-large. Results may differ at that size.
2. **Ceiling on the hard tasks.** Every pretrained model reaches 1.00 by layer 1-2, so E1
   cannot show whether concept structure grows with size. A lower signal-to-noise version is
   needed for that (not run).
3. **Token-mean probes.** We probe the token average of each layer; the paper probes each
   token. The conclusion about the paper's tasks does not depend on this (the input itself
   separates them), but per-token numbers are not reproduced.
4. **A permissive outcome measure.** A three-parameter sinusoid of period 128 fitted to 64
   points (half a cycle) also fits smooth drifts: random directions reach median R² 0.07-0.26.
   Conditions are therefore compared with each other, never with zero, and the phase tests
   carry the mechanistic claim.
5. **Phase test only partly clean.** The π/2 shift moves the output phase in the right
   direction but with wide dispersion (E2 tiny); the period-64 test is the clearer one.
6. **Fine-tuning budget.** One seed, 600 steps for tiny and 300 for small (compute), learning
   rate 1e-4, synthetic corpora only. Effects could depend on all of these.
7. **Random-init control.** With the transformers T5 initialiser the residual stream of an
   untrained model barely changes across blocks, so random-init accuracy is flat over layers.
   This is the standard control, but not the only possible one (e.g. layer-shuffled weights).
