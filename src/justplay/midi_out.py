"""Binary (frames, 88) roll -> MIDI file."""
import numpy as np
import pretty_midi
from . import features as F


def roll_to_midi(roll: np.ndarray, path: str, velocity: int = 80) -> int:
    """Write every run of 1s in each key's column as one note. Returns note count."""
    pm = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0)   # acoustic grand piano
    for k in range(roll.shape[1]):
        col = np.concatenate([[0], roll[:, k], [0]])
        d = np.diff(col)
        for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            piano.notes.append(pretty_midi.Note(
                velocity, k + F.LOWEST_PITCH, s * F.FRAME_SEC, e * F.FRAME_SEC))
    pm.instruments.append(piano)
    pm.write(path)
    return len(piano.notes)
