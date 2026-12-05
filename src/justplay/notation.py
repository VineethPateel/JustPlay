"""MIDI -> piano sheet music (MusicXML), with a given tempo and time signature.

Steps (all rule-based, so every step can be explained):
 1. Quantize note starts/ends to a beat grid (default: sixteenth notes).
 2. Split hands at a pitch (default middle C = 60): right hand above, left below.
 3. Per hand, group notes that start together into chords, one voice per hand;
    clip each chord so it ends when the next one starts (no overlaps).
 4. Pick the key signature (music21 key analysis, or given) and spell notes to fit it.
 5. Build two staves (treble + bass), let music21 add measures, rests and ties.

Limitations: one voice per hand, fixed tempo (no tempo changes), no pickup bar
unless --offset says where beat 1 is, tuplets are not detected.
"""
from collections import defaultdict
import numpy as np
import pretty_midi
from music21 import stream, note, chord, meter, key, tempo, clef, pitch, metadata


def load_notes(midi_path):
    pm = pretty_midi.PrettyMIDI(midi_path)
    notes = [(n.start, n.end, n.pitch) for i in pm.instruments if not i.is_drum for n in i.notes]
    return sorted(notes)


def quantize(notes, bpm, grid=4, offset=None, legato_gap=2):
    """Return {hand: [(start_unit, duration_units, [pitches])]} in grid units
    (grid units per quarter note; 4 = sixteenths)."""
    if offset is None:
        offset = notes[0][0]                     # assume the piece starts on beat 1
    per_sec = bpm / 60.0 * grid
    hands = {"rh": defaultdict(list), "lh": defaultdict(list)}
    for s, e, p in notes:
        su = int(round((s - offset) * per_sec))
        if su < 0:
            continue
        du = max(1, int(round((e - s) * per_sec)))
        hands["rh" if p >= 60 else "lh"][su].append((p, du))
    out = {}
    for h, by_start in hands.items():
        events = []
        for su in sorted(by_start):
            pitches = sorted({p for p, _ in by_start[su]})
            du = int(np.median([d for _, d in by_start[su]]))
            events.append([su, max(du, 1), pitches])
        for i, ev in enumerate(events):
            if i + 1 < len(events):
                nxt = events[i + 1][0]
                ev[1] = min(ev[1], nxt - ev[0])                  # no overlap within a voice
                if 0 < nxt - ev[0] - ev[1] <= legato_gap:        # fill tiny gaps instead of tiny rests
                    ev[1] = nxt - ev[0]
        out[h] = [tuple(ev) for ev in events]
    return out


def spell(midi_pitch, k):
    """MIDI number -> music21 Pitch spelled to suit key k (flats in flat keys)."""
    p = pitch.Pitch(midi_pitch)
    if k.sharps < 0 and p.accidental is not None and p.accidental.name == "sharp":
        p = p.getEnharmonic()
    return p


def build_score(hands, bpm, grid=4, time_sig="4/4", key_name=None, title="Transcription"):
    # key: given, or analysed from all notes
    allp = [p for h in hands.values() for _, _, ps in h for p in ps]
    if key_name:
        k = key.Key(key_name)
    else:
        tmp = stream.Stream()
        for p in allp:
            tmp.append(note.Note(p))
        k = tmp.analyze("key")
    sc = stream.Score()
    sc.metadata = metadata.Metadata(title=title)
    sc.metadata.composer = " "
    for name, clef_ in (("rh", clef.TrebleClef()), ("lh", clef.BassClef())):
        part = stream.Part()
        part.insert(0, clef_)
        part.insert(0, key.KeySignature(k.sharps))
        part.insert(0, meter.TimeSignature(time_sig))
        part.insert(0, tempo.MetronomeMark(number=bpm))
        for su, du, pitches in hands[name]:
            ps = [spell(p, k) for p in pitches]
            el = note.Note(ps[0]) if len(ps) == 1 else chord.Chord(ps)
            el.quarterLength = du / grid
            part.insert(su / grid, el)
        part.makeRests(fillGaps=True, inPlace=True, hideRests=False)   # visible rests (music21 hides them by default)
        part.makeNotation(inPlace=True)          # measures, ties across barlines
        sc.insert(0, part)
    return sc, k


def render_svg(musicxml_path, svg_path):
    """Render MusicXML to an SVG you can open in a browser (needs `pip install verovio`)."""
    import verovio
    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": 2000, "pageHeight": 2800, "scale": 50,
                   "adjustPageHeight": True, "header": "auto"})
    tk.loadFile(musicxml_path)
    pages = tk.getPageCount()
    paths = []
    for i in range(1, pages + 1):
        path = svg_path if pages == 1 else svg_path.replace(".svg", f"_{i}.svg")
        open(path, "w", encoding="utf-8").write(tk.renderToSVG(i))
        paths.append(path)
    return paths
