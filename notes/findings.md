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
