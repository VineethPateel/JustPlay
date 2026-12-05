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
    if len(est_i) * len(ref_i) > 3e8:   # mir_eval builds a ref x est table; avoid memory blowup
        return 0.0
    _, _, f, _ = mir_eval.transcription.precision_recall_f1_overlap(
        ref_i, ref_p, est_i, est_p, offset_ratio=None)
    return float(f)


def decode(frame_p: np.ndarray, onset_p: np.ndarray = None, thr=0.5, onset_thr=0.5):
    """Probabilities -> binary roll.

    Frame-only models: threshold the frame probabilities.
    With an onset head: also split a held note wherever a new onset is detected
    (repeated notes), and drop sounding segments that never had an onset nearby.
    """
    roll = (frame_p > thr).astype(np.uint8)
    if onset_p is None:
        return roll
    onsets = onset_p > onset_thr
    out = np.zeros_like(roll)
    for k in range(roll.shape[1]):
        col = roll[:, k]
        starts = np.where(np.diff(np.concatenate([[0], col])) == 1)[0]
        ends = np.where(np.diff(np.concatenate([col, [0]])) == -1)[0] + 1
        on_t = np.where(onsets[:, k])[0]
        # a segment is kept only if there is an onset within 2 frames of its start
        # or inside it; split points are those onsets
        for s, e in zip(starts, ends):
            inside = on_t[(on_t >= s - 2) & (on_t < e)]
            if len(inside) == 0:
                continue
            cuts = [max(inside[0], s)] + [t for t in inside[1:] if t > s]
            cuts = sorted(set(cuts)) + [e]
            for a, b in zip(cuts[:-1], cuts[1:]):
                out[a:max(b - 1, a + 1), k] = 1   # leave a 1-frame gap so notes separate
    return out


def drop_short(roll: np.ndarray, min_frames: int = 3) -> np.ndarray:
    """Remove sounding runs shorter than min_frames (frame-level flicker, not real notes)."""
    out = roll.copy()
    for k in range(roll.shape[1]):
        col = np.concatenate([[0], roll[:, k], [0]])
        d = np.diff(col)
        for s_, e_ in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if e_ - s_ < min_frames:
                out[s_:e_, k] = 0
    return out
