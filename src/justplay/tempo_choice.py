"""Pick the tempo level (which pulse is the beat) that gives the most readable score.

A beat tracker left to itself can lock onto half, double or a third of the beat the
score is written in: the music is then written with every note value halved or doubled
(a page of 32nd notes, or of half notes). Here the tracker decodes the piece at several
tempo levels and each version is scored on what readable sheet music looks like: a
plausible tempo, most notes on eighth / sixteenth positions rather than finer, few
empty beats, and beats where the tracker hears them. The weights are fit on ASAP
training pieces (scripts/fit_tempo_choice.py).
"""
import numpy as np

MULTS = (1 / 3, 1 / 2, 2 / 3, 1.0, 3 / 2, 2.0, 3.0)   # tempo levels tried, relative to the tracker's own
N_FEATS = 12


def _features(notes, bt, bq, act, fps):
    from .notation import onset_groups, place_on_beats
    bt, bq = np.asarray(bt), np.asarray(bq)
    qbpm = 60.0 * float(np.median(np.diff(bq) / np.diff(bt)))
    placed = place_on_beats(onset_groups(notes), bt, bq, 24)
    pos = np.array([p for p, g, _, _ in placed if not g])
    m = pos % 24
    cls = [m == 0, m == 12, (m == 6) | (m == 18), (m == 8) | (m == 16), (m == 4) | (m == 20),
           (m % 3 == 0) & (m % 6 != 0)]
    frac = [float(np.mean(c)) if len(pos) else 0.0 for c in cls]
    other = 1.0 - sum(frac)
    span_q = max(bq[-1] - bq[0], 1.0)
    quarters = np.unique(np.floor(pos / 24))
    empty = 1.0 - min(len(quarters) / span_q, 1.0)
    dens = np.log(max(len(pos), 1) / span_q)
    idx = np.clip(np.round(bt * fps).astype(int), 0, len(act) - 1)
    strength = float(np.mean(act[idx, 0]))
    x = np.log2(qbpm / 100.0)
    return [x, x * x, *frac, other, empty, dens, strength, 1.0][:N_FEATS] , qbpm


def candidate_features(notes, time_sig, tracker):
    """Features and resulting quarter-note tempo of each tempo level in MULTS."""
    from .beats import beat_grid, beat_unit
    from .beat_model import activations, FPS
    act = activations(tracker, notes)
    beat_q = beat_unit(time_sig)[0]
    bt, bq, _ = beat_grid(notes, time_sig, None, tracker=tracker, choose=False)
    est = 60.0 * float(np.median(np.diff(bq) / np.diff(bt)))
    feats, qbpms = [], []
    for m in MULTS:
        try:
            bt2, bq2, _ = beat_grid(notes, time_sig, est * m / beat_q, tracker=tracker,
                                   choose=False, soft=False)
            f, q = _features(notes, bt2, bq2, act, FPS)
        except (ValueError, IndexError):
            f, q = [0.0] * N_FEATS, est * m
            f[-1] = -1.0                       # marks a failed decode
        feats.append(f); qbpms.append(q)
    return np.array(feats), qbpms


WEIGHTS = None   # set by fit_tempo_choice.py


def choose_tempo(notes, time_sig, tracker, weights=None):
    """Quarter-note tempo of the most readable tempo level."""
    w = np.asarray(weights if weights is not None else WEIGHTS)
    feats, qbpms = candidate_features(notes, time_sig, tracker)
    score = feats @ w
    score[feats[:, -1] < 0] = -np.inf
    return qbpms[int(np.argmax(score))]
