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
   a random one. The controls also split it into two parts: on Chronos-T5-small a
   token-averaged vector makes the model oscillate about as strongly at moderate strength
   (consistent with a "periodicity" direction), but only the per-token vector sets the phase
   to that of the sines it was built from. "Adding a concept" describes the first part; the
   second is closer to copying a waveform.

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
   points (half a cycle) also fits smooth drifts: random directions reach median R² 0.07-0.35.
   Conditions are therefore compared with each other, never with zero, and the phase tests
   carry the mechanistic claim.
5. **The pre-registered period and phase tests did not come out cleanly.** The induced
   oscillations are faster than the source sines (fitted periods near 60 steps for PAPER as
   well), so "P64 fits period 64 better than period 128" does not separate P64 from PAPER.
   The π/2 test moves the output phase consistently on small (resultant length 0.95) but by
   about 145°, and is dispersed on tiny. We report H4 as partly supported and lean on the
   phase-locking comparison (PAPER vs AVG and SHUF), which was not pre-registered.
6. **Light fine-tunes.** 600 steps for tiny and 300 for small, learning rate 1e-4, synthetic
   corpora. The per-batch training loss is nearly flat (tiny, aperiodic: 4.51 over the first
   50 steps, 4.50 over the last 50; the per-series noise in these corpora dominates the
   cross-entropy), and weights change by under 1%. The held-out errors do move (aperiodic
   ×0.89, sines ×1.42), so the fine-tunes are small but not inert. The pre-registered runs use
   one training seed; two more seeds for tiny were added afterwards (exploratory). They reproduce
   the aperiodic result (×1.34-1.43) but not the periodic one (×0.93-1.06), so H7 on tiny is
   seed-dependent rather than "not supported".
7. **Random-init control.** With the transformers T5 initialiser the residual stream of an
   untrained model barely changes across blocks, so random-init accuracy is flat over layers.
   This is the standard control, but not the only possible one (e.g. layer-shuffled weights).
8. **Memory workarounds.** Chronos-T5-small was fine-tuned with gradient accumulation (four
   micro-batches of four series per step) to fit in 8 GB; a unit test checks that this
   matches a full-batch step. Steering was not run on base for the same reason.
