| Model | Fine-tuned on | Error on sines (scaled MAE) | Error on aperiodic series | Periodicity probe, mean over layers | Periodicity probe, last layer | Steering R², PAPER α=0.5 |
|---|---|---|---|---|---|---|
| tiny | aperiodic | 0.489 → 0.697 (×1.42) | 0.336 → 0.299 (×0.89) | 0.963 → 0.963 | 1.000 → 1.000 | 0.731 → 0.652 |
| tiny | periodic | 0.489 → 0.519 (×1.06) | 0.336 → 0.359 (×1.07) | 0.963 → 0.963 | 1.000 → 1.000 | 0.731 → 0.697 |
| small | aperiodic | 0.415 → 0.512 (×1.23) | 0.328 → 0.302 (×0.92) | 0.971 → 0.971 | 0.997 → 0.997 | 0.620 → 0.665 |
| small | periodic | 0.415 → 0.392 (×0.94) | 0.328 → 0.340 (×1.04) | 0.971 → 0.971 | 0.997 → 1.000 | 0.620 → 0.719 |
