"""Turn a (frames, 88) probability matrix into notes and score with mir_eval."""
import numpy as np
import mir_eval
from . import features as F


def roll_to_notes(roll: np.ndarray):
    """Binary roll -> (intervals (N,2) in seconds, pitches (N,) as Hz)."""
    intervals, pitches = [], []
    for k in range(roll.shape[1]):
        col = np.concatenate([[0], roll[:, k], [0]])
        d = np.diff(col)
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            intervals.append((s * F.FRAME_SEC, e * F.FRAME_SEC))
            pitches.append(librosa_midi_to_hz(k + F.LOWEST_PITCH))
    return np.array(intervals).reshape(-1, 2), np.array(pitches)


def librosa_midi_to_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def frame_f1(pred: np.ndarray, true: np.ndarray) -> float:
    tp = (pred & true).sum()
    p = tp / max(pred.sum(), 1)
    r = tp / max(true.sum(), 1)
    return float(2 * p * r / max(p + r, 1e-9))


def note_f1(pred_roll: np.ndarray, notes: np.ndarray) -> float:
    """Note-level F1 with onset only (50 ms tolerance), the standard metric."""
    ref_i = notes[:, :2]
    ref_p = librosa_midi_to_hz(notes[:, 2])
    est_i, est_p = roll_to_notes(pred_roll)
    if len(est_i) == 0 or len(ref_i) == 0:
        return 0.0
    _, _, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_i, ref_p, est_i, est_p, offset_ratio=None)
    return float(f)
