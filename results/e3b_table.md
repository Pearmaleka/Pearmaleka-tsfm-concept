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
