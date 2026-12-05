# Results (Dec 4, 2026)

## Final: validation-tuned thresholds, scored on held-out test (50 pieces)
Note F1 uses onset matching with 50 ms tolerance (`mir_eval`). Thresholds were tuned on 20 validation pieces only.

| Model | Frame thr | Onset thr | Val frame F1 | Val note F1 | Test frame F1 | Test note F1 |
|---|---|---|---|---|---|---|
| Logistic regression | 0.5 | - | 0.494 | 0.531 | 0.529 | 0.577 |
| CNN | 0.4 | - | 0.604 | 0.762 | 0.650 | 0.805 |
| CNN + GRU | 0.5 | - | 0.645 | 0.811 | 0.681 | 0.848 |
| CNN + GRU + onset head | 0.3 | 0.6 | 0.660 | 0.895 | 0.691 | 0.917 |

## Training-time validation (best epoch of 30, threshold 0.5)
Best epoch picked on validation, so slightly optimistic. Curves in `logs/*.csv`.

| Model | Best val note F1 |
|---|---|
| Logistic regression (best of 10 epochs) | 0.531 |
| CNN | 0.754 |
| CNN + GRU | 0.812 |
| CNN + GRU + onset head | 0.890 |

Caveat: MAESTRO splits are by piece, but recording setup and instrument type are shared across splits, so these scores do not show generalization to other pianos or microphones.
