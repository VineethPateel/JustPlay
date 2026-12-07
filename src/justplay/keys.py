"""Estimate the key signature from notes.

Count how long each of the 12 pitch classes sounds (C, C#, ... B), then compare that
histogram with a template for every major and minor key (a "key profile": how much
each scale degree is used in that key) by correlation. The best-matching key gives
the key signature. Profiles from music cognition research:
  krumhansl  Krumhansl & Kessler (1982), listener ratings
  temperley  Temperley (2007), from scores
  aarden     Aarden & Essen (2003), from folk song melodies
"""
import numpy as np

PROFILES = {
    "krumhansl": ([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
                  [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]),
    "temperley": ([0.748, 0.060, 0.488, 0.082, 0.670, 0.460, 0.096, 0.715, 0.104, 0.366, 0.057, 0.400],
                  [0.712, 0.084, 0.474, 0.618, 0.049, 0.460, 0.105, 0.747, 0.404, 0.067, 0.133, 0.330]),
    "aarden": ([17.77, 0.15, 14.93, 0.16, 19.80, 11.36, 0.29, 22.06, 0.15, 8.15, 0.23, 4.95],
               [18.26, 0.74, 14.05, 16.86, 0.70, 14.44, 0.70, 18.62, 4.57, 1.93, 7.38, 1.76]),
}
# key signature (sharps > 0, flats < 0) of each major key by tonic pitch class
MAJOR_SHARPS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def pitch_histogram(notes, max_dur=2.0):
    h = np.zeros(12)
    for s, e, p in notes:
        h[int(p) % 12] += min(e - s, max_dur)
    return h


def estimate_key(notes, profile="temperley"):
    """-> (name for music21, e.g. 'A' or 'f#', key-signature sharps)."""
    h = pitch_histogram(notes)
    major, minor = (np.array(v) for v in PROFILES[profile])
    best = None
    for tonic in range(12):
        for mode, prof in (("major", major), ("minor", minor)):
            r = np.corrcoef(h, np.roll(prof, tonic))[0, 1]
            if best is None or r > best[0]:
                best = (r, tonic, mode)
    _, tonic, mode = best
    rel_major = tonic if mode == "major" else (tonic + 3) % 12
    name = NAMES[tonic] if mode == "major" else NAMES[tonic].lower()
    return name, MAJOR_SHARPS[rel_major]
