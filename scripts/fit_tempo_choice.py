"""Fit the weights that pick a readable tempo level (src/justplay/tempo_choice.py).

Usage: python scripts/fit_tempo_choice.py TRAIN.npz VAL.npz
Each .npz holds, per performance, the features of every candidate tempo level (X) and
how far each candidate's tempo is from the score's (Y, |log ratio|). A conditional
logit model is fit on the training file: it should put its probability on candidates
within 15% of the score's tempo. Prints how often the chosen level is right on both
files, against always taking the tracker's own level, and the weights to paste into
tempo_choice.WEIGHTS.
"""
import sys
import numpy as np
from scipy.optimize import minimize

OK = 0.15


def load(path):
    d = np.load(path)
    return d["X"], d["Y"]


def accuracy(w, X, Y):
    s = X @ w
    s[X[:, :, -1] < 0] = -np.inf
    pick = np.argmax(s, axis=1)
    return float(np.mean(Y[np.arange(len(Y)), pick] < OK))


def fit(X, Y, l2=1e-2):
    keep = (Y < OK).any(axis=1)
    X, good = X[keep], (Y[keep] < OK)
    valid = X[:, :, -1] >= 0
    mu = X[valid].mean(axis=0); sd = X[valid].std(axis=0) + 1e-6
    Z = np.where(valid[..., None], (X - mu) / sd, 0.0)

    def loss(v):
        s = np.where(valid, Z @ v, -1e9)
        s = s - s.max(axis=1, keepdims=True)
        lse = np.log(np.exp(s).sum(axis=1))
        lg = np.log((np.exp(s) * good).sum(axis=1) + 1e-12)
        return float(np.mean(lse - lg) + l2 * np.sum(v ** 2))

    v = minimize(loss, np.zeros(X.shape[2]), method="L-BFGS-B").x
    w = v / sd          # back to raw feature units (a constant shift cancels in the choice)
    return w


if __name__ == "__main__":
    Xt, Yt = load(sys.argv[1]); Xv, Yv = load(sys.argv[2])
    base = lambda Y: float(np.mean(Y[:, 3] < OK))      # MULTS[3] == 1: the tracker's own level
    for l2 in (1e-3, 1e-2, 1e-1):
        w = fit(Xt, Yt, l2)
        print(f"l2 {l2:g}: train {accuracy(w, Xt, Yt):.3f} (tracker alone {base(Yt):.3f})   "
              f"validation {accuracy(w, Xv, Yv):.3f} (tracker alone {base(Yv):.3f})")
        print("  WEIGHTS =", np.round(w, 4).tolist())
