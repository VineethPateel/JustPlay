"""Time signature from a performance: which of 2/4, 3/4, 4/4, 6/8, 9/8, 12/8 it reads as.

For each meter (beats per bar 2, 3 or 4; beats split in two or in three) the beats from the
tracker are grouped into bars at the best starting beat, and scored on: the tracker's downbeat
probability at bar starts vs other beats, heavy notes (bass, long) and bass notes on bar starts,
bar-to-bar repetition of the notes, triplet vs duplet positions within beats, the likelihood of
the beat-by-beat bar tracking (beat_model.bar_positions' model), and harmony changes at bar
starts. The weights are a conditional logit fit on ASAP training performances; on ASAP
validation the meter is right for 0.389 (0.639 counting 2/4 and 4/4 as one), against 0.306
(0.500) for the older rule (beats_per_bar + triplet count); but its mistakes (3/4 read as 4/4)
cost more notes in the right place (0.291 vs 0.351), so notation.estimate_time_sig keeps the rule.
"""
import numpy as np
from .beat_model import FPS
from .notation import onset_groups, place_on_beats

NAMES = ["2/4", "3/4", "4/4", "6/8", "9/8", "12/8"]
WEIGHTS = np.array([1.1052, 0.8069, 3.6379, 2.3957, 1.5041, 0.3594, 5.3704,
                    0.4599, 0.9129, 1.402, 0.1583, -2.1366, -0.7965])


CLASSES = [(2, False), (3, False), (4, False), (2, True), (3, True), (4, True)]


def features(notes, act, bt):
    v = np.array([act[min(int(round(t * FPS)), len(act) - 1), 1] for t in bt])      # downbeat prob at beats
    starts = np.array([n[0] for n in notes]); pit = np.array([n[2] for n in notes])
    dur = np.array([n[1] - n[0] for n in notes])
    edges = np.concatenate([[bt[0] - (bt[1] - bt[0]) / 2], (bt[:-1] + bt[1:]) / 2, [bt[-1] + (bt[-1] - bt[-2]) / 2]])
    k = np.searchsorted(edges, starts) - 1
    ok = (k >= 0) & (k < len(bt))
    B = len(bt)
    chroma = np.zeros((B, 13))
    np.add.at(chroma, (k[ok], pit[ok] % 12), 1.0)
    np.add.at(chroma, (k[ok], 12), 1.0)
    near = np.abs(starts - bt[np.clip(k, 0, B - 1)]) < 0.05
    w = (pit < 55) * 1.0 + np.minimum(dur, 2.0)
    heavy = np.zeros(B); np.add.at(heavy, k[ok & near], w[ok & near])
    unit = chroma / (np.linalg.norm(chroma, axis=1, keepdims=True) + 1e-9)
    placed = place_on_beats(onset_groups(notes), bt, np.arange(B, dtype=float), 24)
    pos = np.array([p % 24 for p, g, _, _ in placed if not g])
    t3 = np.mean((pos == 8) | (pos == 16)) if len(pos) else 0.0
    t2 = np.mean(pos == 12) if len(pos) else 0.0
    vv = np.clip(v, 1e-4, 1 - 1e-4)
    bass = np.zeros(B); okb = ok & near & (pit < 55); np.add.at(bass, k[okb], 1.0)
    change = np.r_[0, 1 - np.sum(unit[1:] * unit[:-1], axis=1)]          # harmony change into each beat

    def ll(n, slip=8.0):
        emit = np.stack([np.log(vv) if ph == 0 else np.log(1 - vv) for ph in range(n)], 1)
        trans = np.full((n, n), -slip)
        for ph in range(n):
            trans[ph, (ph + 1) % n] = 0.0
        S = emit[0].copy()
        for i in range(1, B):
            S = np.max(S[:, None] + trans, 0) + emit[i]
        return S.max() / B
    out = []
    for n, comp in CLASSES:
        best = (-9, 0, 0)
        for ph in range(n):
            on = np.arange(ph, B, n)
            off = np.setdiff1d(np.arange(B), on)
            c = v[on].mean() - v[off].mean()
            h = heavy[on].mean() - heavy[off].mean()
            if c > best[0]:
                best = (c, h, bass[on].mean() - bass[off].mean(), change[on].mean() - change[off].mean())
        sim = float(np.mean(np.sum(unit[:-n] * unit[n:], axis=1)))
        sim1 = float(np.mean(np.sum(unit[:-1] * unit[1:], axis=1)))
        onehot = [1.0 if (n, comp) == c else 0.0 for c in CLASSES]
        out.append([best[0], best[1] / (heavy.mean() + 1e-9), sim - sim1, (t3 - t2) * (1 if comp else -1),
                    ll(n), best[2] / (bass.mean() + 1e-9), best[3], *onehot])
    return np.array(out)



def estimate(notes, act, beat_times):
    """-> time signature string, from notes, tracker activations and decoded beat times."""
    if len(beat_times) < 8:
        return "4/4"
    return NAMES[int(np.argmax(features(notes, act, np.asarray(beat_times)) @ WEIGHTS))]
