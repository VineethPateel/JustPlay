# Results (Dec 5, 2026)

## Final: validation-tuned thresholds, scored on held-out test (50 pieces)
Note F1 uses onset matching with 50 ms tolerance (`mir_eval`). Thresholds were tuned on 20 validation pieces only.

| Model | Train data | Frame thr | Onset thr | Val frame F1 | Val note F1 | Test frame F1 | Test note F1 |
|---|---|---|---|---|---|---|---|
| Logistic regression | 40 h | 0.5 | - | 0.494 | 0.531 | 0.529 | 0.577 |
| CNN | 40 h | 0.4 | - | 0.604 | 0.762 | 0.650 | 0.805 |
| CNN + GRU | 40 h | 0.5 | - | 0.645 | 0.811 | 0.681 | 0.848 |
| CNN + GRU + onset head | 40 h | 0.3 | 0.6 | 0.660 | 0.895 | 0.691 | 0.917 |
| CNN + GRU + onset head (`_data`, `--aug`, 60 epochs) | ~120 h | 0.3 | 0.5 | 0.698 | 0.917 | 0.725 | 0.937 |
| Onsets & Frames style (`of_full`, width 32, `--aug`, 100 epochs) | 159 h (full train split) | 0.3 | 0.5 | 0.714 | 0.949 | 0.746 | **0.959** |

Onsets & Frames style model on test: note precision 0.979, recall 0.941. Most remaining errors are missed notes, not extra ones.

## Training-time validation (best epoch, threshold 0.5)
Best epoch picked on validation, so slightly optimistic. Curves in `logs/*.csv`.

| Model | Best val note F1 |
|---|---|
| Logistic regression (best of 10 epochs) | 0.531 |
| CNN (30 epochs) | 0.754 |
| CNN + GRU (30 epochs) | 0.812 |
| CNN + GRU + onset head (30 epochs, 40 h) | 0.890 |
| CNN + GRU + onset head (60 epochs, ~120 h, `--aug`) | 0.912 |
| Onsets & Frames style (100 epochs, 159 h, `--aug`) | 0.945 |

The Onsets & Frames style run changed several things at once versus the previous best (architecture, width 16 -> 32, 120 -> 159 h, 60 -> 100 epochs, gradient clipping), so the gain is not attributed to any single change.

Caveat: validation and test are 5 h subsets (35 and 50 pieces) of the official MAESTRO splits, not the full ~20 h test set used in papers.

Caveat: MAESTRO splits are by piece, but recording setup and instrument type are shared across splits, so these scores do not show generalization to other pianos or microphones.
