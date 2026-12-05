# Validation results (Dec 4, 2026)

Best validation note F1 (onset, 50 ms tolerance) over 30 epochs, 20 validation pieces.
Best epoch was picked on the same validation set, so these slightly overstate performance;
see `results.md` (from `scripts/evaluate_test.py`) for held-out test numbers.

| Model | Best val note F1 | Final-epoch val frame F1 |
|---|---|---|
| Logistic regression (10 epochs, last epoch) | 0.403 | 0.382 |
| CNN | 0.754 | 0.551 |
| CNN + GRU | 0.812 | 0.646 |
| CNN + GRU + onset head | 0.890 | 0.616 |

Per-epoch curves for the three neural models are in `logs/*.csv`.
