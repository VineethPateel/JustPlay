"""Audio -> notes with the trained transcriber, as a function (scripts/transcribe.py is the
command-line version and writes MIDI)."""
import numpy as np
import torch
from . import features as F
from .models import load_checkpoint
from .evaluate import decode, drop_short, drop_octave_ghosts


def load(path="checkpoints/of_phone2.pt", device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(path, device)
    return model, ck, device


@torch.no_grad()
def probabilities(audio, model, ck, device, normalize=True):
    """Mono 16 kHz audio -> (frame probabilities, onset probabilities), each (frames, 88)."""
    audio = np.asarray(audio, np.float32)
    if normalize and np.abs(audio).max() > 0:
        audio = audio / np.abs(audio).max() * 0.9
    x = torch.tensor((F.log_mel(audio) - ck["mu"]) / ck["sd"], dtype=torch.float32, device=device)
    fr, on = [], []
    for i in range(0, len(x), 3000):
        out = model(x[i:i + 3000].unsqueeze(0))
        fr.append(torch.sigmoid(out["frame"][0]).cpu().numpy())
        on.append(torch.sigmoid(out["onset"][0]).cpu().numpy())
    return np.concatenate(fr), np.concatenate(on)


def to_notes(frame_p, onset_p, thr=0.3, onset_thr=0.5, rescue=0.9, min_frames=1, min_pitch=21,
             max_pitch=108, no_octaves=False, confidence=False, ghosts=None):
    """Probabilities -> sorted [(start s, end s, pitch)], with the same options as transcribe.py.
    confidence=True: also each note's peak onset probability (within 2 frames of its start) and
    mean frame probability: [(start, end, pitch, onset_conf, frame_conf)].
    ghosts=(k_up, k_low): drop_relative_ghosts with those ratios."""
    roll = decode(frame_p, onset_p, thr, onset_thr, rescue=None if rescue >= 1 else rescue)
    roll = drop_short(roll, min_frames)
    roll[:, :max(min_pitch - F.LOWEST_PITCH, 0)] = 0
    roll[:, max_pitch - F.LOWEST_PITCH + 1:] = 0
    if no_octaves:
        roll = drop_octave_ghosts(roll)
    notes = []
    for k in range(roll.shape[1]):
        d = np.diff(np.concatenate([[0], roll[:, k], [0]]))
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            notes.append((s * F.FRAME_SEC, e * F.FRAME_SEC, k + F.LOWEST_PITCH,
                          float(onset_p[max(s - 2, 0):s + 3, k].max()), float(frame_p[s:e, k].mean())))
    notes.sort()
    if ghosts:
        notes = drop_relative_ghosts(notes, *ghosts)
    return notes if confidence else [n[:3] for n in notes]


UP_INTERVALS = (12, 19, 24)          # octave, octave + fifth, two octaves: the strongest overtones


def drop_relative_ghosts(notes, k_up=0.8, k_low=0.8, low_pitch=60, low_len=0.25, win=0.05):
    """Remove notes much less certain than the note they ride on (phone recordings):
    - an overtone ghost: a note 12/19/24 semitones above another that starts within `win` s,
      whose onset confidence is below k_up x that note's
    - a thump / resonance ghost: a note below `low_pitch`, shorter than `low_len` s, starting
      within `win` s of a higher note, whose onset confidence is below k_low x that note's.
    notes: [(start, end, pitch, onset_conf, frame_conf)] sorted by start."""
    starts = np.array([n[0] for n in notes])
    keep = []
    for i, (s, e, p, c, _) in enumerate(notes):
        a, b = np.searchsorted(starts, [s - win, s + win + 1e-9])
        near = [notes[j] for j in range(a, b) if j != i]
        ghost = any(p - m[2] in UP_INTERVALS and c < k_up * m[3] for m in near) or \
            (p < low_pitch and e - s < low_len and any(m[2] > p and c < k_low * m[3] for m in near))
        if not ghost:
            keep.append(notes[i])
    return keep
