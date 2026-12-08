"""MIDI -> piano sheet music (MusicXML), with a given tempo and time signature.

Steps (all rule-based, so every step can be explained):
 1. Quantize note starts/ends to a beat grid (default: sixteenth notes), following
    the player's tempo as it drifts (--bpm is the starting tempo). Very quick notes
    just before another note become grace notes.
 2. Split hands at a pitch (default middle C = 60): right hand above, left below.
 3. Per hand, group notes that start together into chords, one voice per hand;
    clip each chord so it ends when the next one starts (no overlaps).
 4. Pick the key signature (music21 key analysis, or given) and spell notes to fit it.
 5. Build two staves (treble + bass), let music21 add measures, rests and ties.

Limitations: one voice per hand, the starting tempo must be given, no pickup bar
unless --offset says where beat 1 is, tuplets are not detected.
"""
from collections import defaultdict
from fractions import Fraction
import numpy as np
import pretty_midi
import copy
from music21 import stream, note, chord, meter, key, tempo, clef, pitch, metadata, tie


def load_notes(midi_path):
    pm = pretty_midi.PrettyMIDI(midi_path)
    notes = [(n.start, n.end, n.pitch) for i in pm.instruments if not i.is_drum for n in i.notes]
    return sorted(notes)


def strip_cue(notes, pitch=60, silence=1.5, chord_tol=0.05):
    """Drop the sync cue that starts each recorded take (scripts/record_midi.py: a firm middle C,
    then silence): a first note of `pitch` that starts alone and is followed by at least `silence`
    seconds with nothing playing. Returns (notes, the cue or None)."""
    if len(notes) < 2:
        return notes, None
    first, rest = notes[0], notes[1:]
    if first[2] != pitch or rest[0][0] - first[0] <= chord_tol or rest[0][0] - first[1] < silence:
        return notes, None
    return rest, first


def onset_groups(notes, chord_tol=0.045):
    """Group notes that start together (within chord_tol s) into chords.
    A very short note that ends by the time the rest of its group starts is not part
    of the chord: it is a grace note just before it, so it gets its own group."""
    groups = []
    for n in notes:
        if groups and n[0] - groups[-1][0][0] <= chord_tol:
            groups[-1].append(n)
        else:
            groups.append([n])
    out = []
    for g in groups:
        last = max(s for s, _, _ in g)
        early = [n for n in g if n[0] < last and n[1] - n[0] <= chord_tol and n[1] <= last + 0.01]
        if early:
            out.append(early)
        out.append([n for n in g if n not in early])
    return out


def find_graces(groups, step, grace_frac=0.6):
    """Which onset groups are grace notes (worked backwards, so a figure of several
    quick notes is found too): a group is a grace if it ends by the next note and
    either that note follows within grace_frac of a grid step, or the next note is
    itself a grace and the whole figure fits within one step before the main note."""
    starts = [min(s for s, _, _ in g) for g in groups]
    ends = [max(e for _, e, _ in g) for g in groups]
    is_grace = [False] * len(groups)
    main = None                                     # index of the next non-grace group
    for i in range(len(groups) - 2, -1, -1):
        main = i + 1 if not is_grace[i + 1] else main
        nxt = starts[i + 1]
        if ends[i] > nxt + 0.035:
            continue
        if nxt - starts[i] < grace_frac * step:
            is_grace[i] = True
        elif is_grace[i + 1] and main is not None and starts[main] - starts[i] < step \
                and ends[i] <= starts[main] + 0.035:
            is_grace[i] = True
    i = 0                                            # a grace figure has at most MAX_GRACES notes:
    while i < len(groups):                           # a longer run of quick notes is written out
        j = i
        while j < len(groups) and is_grace[j]:
            j += 1
        if j - i > MAX_GRACES:
            is_grace[i:j] = [False] * (j - i)
        i = j + 1
    return is_grace


MAX_GRACES = 3


LEGATO_FRAC = 0.0        # a gap before the next note is filled only if the note was held this share of it
SUBDIVISIONS = (1, 2, 3, 4, 6, 8)        # ways to split one beat
TUPLET_COST = 0.0                        # extra cost of a tuplet (e.g. a triplet) per beat
SUB_COST = 0.02                          # cost per halving of the note grid (finer = harder to read)
# both tuned on ASAP validation pieces: notes placed right 0.709 (sixteenth grid) -> 0.818
# simple note values (quarter notes) that need no tie: plain, dotted, triplet
SIMPLE_Q = (0.125, 0.1875, 0.25, 0.375, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 1 / 6, 1 / 3, 2 / 3)


def _sub_cost(L, S):
    """Readability cost of splitting a beat of L quarter notes into S equal parts:
    a little for each finer level, more for tuplets (parts that are not a plain or
    dotted power-of-two fraction of a quarter note, e.g. triplets)."""
    part = L / S
    plain = any(abs(part - v) < 1e-6 for v in (2, 1.5, 1, 0.75, 0.5, 0.375, 0.25, 0.1875, 0.125))
    return SUB_COST * np.log2(S) + (0 if plain else TUPLET_COST)


def place_on_beats(groups, beat_times, beat_q, grid=24, grace_frac=0.4):
    """Place onset groups using known beat times (from annotations or a beat tracker).

    beat_times[i] is when beat i was played and beat_q[i] where it is in the score
    (in quarter notes). A note's score position is read off the straight line between
    the beats around it. Each note is placed on its own, so a mistake cannot shift the
    rest of the piece.

    Rounding is decided beat by beat: the beat is split into S equal parts for each S
    in SUBDIVISIONS (halves, triplets, sixteenths, ...), and the split that best fits
    the notes in that beat wins, with a small cost for finer and tuplet splits so a
    slightly uneven pair of eighths is not written as a triplet:
        cost(S) = sum over notes of (distance to nearest part / beat length)^2 + _sub_cost
    grid = units per quarter note of the result (24 holds 32nds and triplets).
    Returns [(position units, is_grace, group, local grid step in seconds)].
    """
    bt, bq = np.asarray(beat_times, float), np.asarray(beat_q, float)
    sec_per_q = np.diff(bt) / np.diff(bq)
    to_q = lambda t: np.interp(t, bt, bq, left=bq[0] - (bt[0] - t) / sec_per_q[0],
                               right=bq[-1] + (t - bt[-1]) / sec_per_q[-1])
    step_at = lambda t: sec_per_q[min(max(np.searchsorted(bt, t) - 1, 0), len(sec_per_q) - 1)] / grid
    starts = [min(s for s, _, _ in g) for g in groups]
    is_grace = find_graces(groups, float(np.median(sec_per_q)) / 4, grace_frac)   # step: a sixteenth
    qs = np.array([to_q(s) for s in starts])
    # which beat each note belongs to (a note played just before a beat belongs to that beat)
    ext = np.concatenate([[bq[0] - 64 * (bq[1] - bq[0])], bq, [bq[-1] + 64 * (bq[-1] - bq[-2])]])
    k = np.searchsorted(ext, qs + 0.06 * np.diff(ext).min(), side="right") - 1
    pos = [None] * len(groups)
    for b in np.unique(k[~np.array(is_grace)]):
        idx = [i for i in np.where(k == b)[0] if not is_grace[i]]
        a, L = ext[b], ext[b + 1] - ext[b]
        best = None
        for S in SUBDIVISIONS:
            unit = L / S * grid
            if abs(unit - round(unit)) > 1e-6:
                continue                            # not expressible on this grid
            r = np.clip(np.round((qs[idx] - a) / (L / S)), 0, S)
            cost = np.sum(((qs[idx] - a) / L - r / S) ** 2) + _sub_cost(L, S)
            if best is None or cost < best[0]:
                best = (cost, S, r)
        if best is None:                            # odd beat length (e.g. before the first beat)
            for i in idx:
                pos[i] = int(round(qs[i] * grid))
            continue
        _, S, r = best
        for i, j in zip(idx, r):
            pos[i] = int(round((a + j * L / S) * grid))
    out = []
    for i, g in enumerate(groups):
        out.append([pos[i], is_grace[i], g, step_at(starts[i])])
    for i in range(len(out) - 1, -1, -1):           # graces take the position of what follows
        if out[i][1]:
            out[i][0] = out[i + 1][0] if i + 1 < len(out) else None
    return [tuple(o) for o in out if o[0] is not None]


def assign_positions(groups, bpm, grid, offset, follow=True, grace_frac=0.6, rate=0.3):
    """Give every onset group a grid position (in grid units), following the tempo.

    A group is a grace note if the next group starts less than grace_frac of a grid
    step later and the group has ended by then; it takes the next group's position.
    Each gap between notes is turned into a whole number of grid steps. When the gap
    is ambiguous (e.g. 4.6 steps), the choice that lands on a beat or an eighth wins
    over an off-beat sixteenth: cost = (gap/step - n)^2 + metric_cost(new position).
    With follow=True the length of a grid step is updated after short gaps (1-2
    steps, i.e. note to note, not across rests), moving `rate` of the way toward the
    step implied by the gap, so a player who speeds up or slows down does not push
    later notes off the beat.
    Returns [(position, is_grace, group, step_seconds)].
    """
    step0 = 60.0 / bpm / grid
    step, pos, prev = step0, None, None
    half = max(grid // 2, 1)

    def metric_cost(p):                    # 0 on a beat, more for weaker positions
        return 0.0 if p % grid == 0 else (0.15 if p % half == 0 else 0.3)

    starts = [min(s for s, _, _ in g) for g in groups]
    is_grace = find_graces(groups, step0, grace_frac)
    out = []
    for i, g in enumerate(groups):
        start = starts[i]
        if is_grace[i]:
            out.append([None, True, g, step]); continue
        if pos is None:
            pos = int(round((start - offset) / step))
        else:
            gap = start - prev
            r = gap / step
            cands = range(max(1, int(r) - 1), int(r) + 3)
            n = min(cands, key=lambda c: (r - c) ** 2 + metric_cost(pos + c))
            pos += n
            if follow and n <= 2:
                step += rate * (gap / n - step)
                step = min(max(step, 0.75 * step0), 1.33 * step0)
        prev = start
        out.append([pos, False, g, step])
    for i in range(len(out) - 1, -1, -1):           # graces take the position of what follows
        if out[i][1]:
            out[i][0] = out[i + 1][0] if i + 1 < len(out) else None
    return [tuple(o) for o in out if o[0] is not None and o[0] >= 0]


def assign_hands(groups, span=12, rate=0.5):
    """Decide which hand plays each note, following where each hand currently is.

    Each hand has a "centre" pitch that moves with the notes it plays. A chord is cut
    into a lower part (left hand) and an upper part (right hand) at the point that
    keeps both parts closest to their hand's centre; a hand spanning more than `span`
    semitones (wider than a stretch) is heavily penalised. span and rate were tuned on
    ASAP validation pieces: right staff 0.823 (split at middle C) -> 0.902.
    Returns {(onset, pitch): "rh" | "lh"}.
    """
    c = {"lh": 48.0, "rh": 67.0}
    out = {}
    for g in groups:
        ps = sorted(g, key=lambda n: n[2])
        pitches = [n[2] for n in ps]
        best = None
        for cut in range(len(ps) + 1):              # notes below `cut` go to the left hand
            lo, hi = pitches[:cut], pitches[cut:]
            cost = sum(abs(p - c["lh"]) for p in lo) + sum(abs(p - c["rh"]) for p in hi)
            for part in (lo, hi):
                if part and part[-1] - part[0] > span:
                    cost += 100 * (part[-1] - part[0] - span)
            if best is None or cost < best[0]:
                best = (cost, cut)
        cut = best[1]
        for i, n in enumerate(ps):
            out[(n[0], n[2])] = "lh" if i < cut else "rh"
        if cut:
            c["lh"] += rate * (np.mean(pitches[:cut]) - c["lh"])
        if cut < len(ps):
            c["rh"] += rate * (np.mean(pitches[cut:]) - c["rh"])
    return out


def quantize(notes, bpm, grid=4, offset=None, legato_gap=4, follow=True, split=60, records=None,
             beats=None, values="held+snap", staccato=0.5, hands_by="track", bar_u=None):
    """Return ({hand: [(start_unit, duration_units, [pitches])]}, {hand: {start_unit: [grace pitches]}})
    in grid units (grid units per quarter note; 4 = sixteenths).
    If `records` is a list, one entry per written note is appended to it:
    (performance onset s, pitch, start_unit, duration_units, hand, is_grace), for evaluation.
    beats: optional (beat times s, beat positions in quarter notes); then notes are placed
    relative to those beats (place_on_beats) instead of by following the tempo, and
    start_unit counts grid units from quarter-note position 0 of `beats`.
    values: how long each note is written
      held   the time the key was held, rounded, cut at the next note in that hand,
             small gaps filled (legato_gap sixteenths)
      ioi    up to the next note in that hand (no rests between notes), unless the key
             was released before `staccato` of that gap: then the simplest note value
             at least as long as it was held, and a rest
      simple the held time rounded to the nearest simple value (no ties), cut at the next note
      held+snap  held, then a value that would need a tie becomes the nearest simple value
                 (default: best on ASAP validation, note values 0.534 -> 0.559, odd values 0.074 -> 0.006)
    hands_by: "split" = everything at or above `split` is right hand; "track" = assign_hands
    bar_u: bar length in grid units; if given, a note shorter than a sixteenth with no other
           note in its staff within a bar either side is dropped (a stray note, e.g. a
           key thump in a phone recording, alone on an otherwise empty staff)"""
    if offset is None:
        offset = notes[0][0]                     # assume the piece starts on beat 1
    hands = {"rh": defaultdict(list), "lh": defaultdict(list)}
    graces = {"rh": defaultdict(list), "lh": defaultdict(list)}
    source = {}                                  # (hand, unit, pitch) -> performance onset
    groups = onset_groups(sorted(notes))
    placed = (place_on_beats(groups, beats[0], beats[1], grid) if beats is not None
              else assign_positions(groups, bpm, grid, offset, follow))
    hand_of = assign_hands([g for _, _, g, _ in placed]) if hands_by == "track" else {}
    for pos, is_grace, g, step in placed:
        for s, e, p in g:
            h = hand_of.get((s, p), "rh" if p >= split else "lh")
            if is_grace:
                graces[h][pos].append(p)
                if records is not None:
                    records.append((s, p, pos, 0, h, True))
            else:
                hands[h][pos].append((p, max(1, int(round((e - s) / step)))))
                source.setdefault((h, pos, p), s)
    out = {}
    for h, by_start in hands.items():
        events = []
        for su in sorted(by_start):
            pitches = sorted({p for p, _ in by_start[su]})
            du = int(np.median([d for _, d in by_start[su]]))
            events.append([su, max(du, 1), pitches])
        simple_u = sorted(int(round(v * grid)) for v in SIMPLE_Q if abs(v * grid - round(v * grid)) < 1e-6)
        for i, ev in enumerate(events):
            gap = events[i + 1][0] - ev[0] if i + 1 < len(events) else None
            if values == "ioi" and gap is not None:
                if ev[1] >= staccato * gap:
                    ev[1] = gap
                else:
                    ev[1] = min([u for u in simple_u if u >= ev[1]] + [gap])
            elif values == "simple":
                ev[1] = min(simple_u, key=lambda u: abs(u - ev[1]))
                if gap is not None:
                    ev[1] = min(ev[1], gap)
            elif gap is not None:
                ev[1] = min(ev[1], gap)                          # no overlap within a voice
                if 0 < gap - ev[1] <= legato_gap * grid / 4 and ev[1] >= LEGATO_FRAC * gap:
                    ev[1] = gap                                  # fill small gaps: played legato
            if values == "held+snap" and ev[1] not in simple_u:  # a value that would need a tie:
                fits = [u for u in simple_u if gap is None or u <= gap]  # nearest simple value that fits
                ev[1] = min(fits, key=lambda u: abs(u - ev[1])) if fits else ev[1]
        if bar_u:
            su_all = np.array([ev[0] for ev in events])
            events = [ev for ev in events if ev[1] >= grid / 4
                      or (np.abs(su_all - ev[0]) <= bar_u).sum() > 1]
        out[h] = [tuple(ev) for ev in events]
        if records is not None:
            for su, du, pitches in events:
                for p in pitches:
                    records.append((source[(h, su, p)], p, su, du, h, False))
    return out, graces


def spell(midi_pitch, k):
    """MIDI number -> music21 Pitch spelled to suit key k: black keys as flats in
    flat keys, as sharps otherwise (C major / A minor use sharps: G#, D#, F#).
    The accidental is left for music21 to show only where the key signature needs it."""
    p = pitch.Pitch(midi_pitch)
    acc = p.accidental.name if p.accidental is not None else "natural"
    if (k.sharps < 0 and acc == "sharp") or (k.sharps >= 0 and acc == "flat"):
        p = p.getEnharmonic()
    elif acc == "natural":
        p.accidental = None          # music21 marks white keys as explicit naturals otherwise
    return p


def build_score(hands, bpm, grid=4, time_sig="4/4", key_name=None, title="Transcription", graces=None,
                pickup=0.0):
    """pickup: length of a pickup bar in quarter notes (0 = none). The notes must then
    start (bar length - pickup) into the first bar; that leading rest is removed."""
    # key: given, or analysed from all notes
    allp = [p for h in hands.values() for _, _, ps in h for p in ps]
    if key_name:
        k = key.Key(key_name)
    else:
        tmp = stream.Stream()
        for p in allp:
            tmp.append(note.Note(p))
        k = tmp.analyze("key")
    from .beats import beat_unit
    bar_q = meter.TimeSignature(time_sig).barDuration.quarterLength
    last = Fraction(max((su + du for h in hands.values() for su, du, _ in h), default=grid), grid)
    end = -(-last // bar_q) * bar_q                            # rounded up to a bar line
    sc = stream.Score()
    sc.metadata = metadata.Metadata(title=title)
    sc.metadata.composer = " "
    for name, clef_ in (("rh", clef.TrebleClef()), ("lh", clef.BassClef())):
        part = stream.Part()
        part.insert(0, clef_)
        part.insert(0, key.KeySignature(k.sharps))
        part.insert(0, meter.TimeSignature(time_sig))
        if name == "rh":
            part.insert(0, tempo.MetronomeMark(number=bpm))
        for su, du, pitches in hands[name]:
            for gp in sorted((graces or {}).get(name, {}).get(su, [])):
                part.insert(Fraction(su, grid), note.Note(spell(gp, k)).getGrace())   # small note before the main one
            ps = [spell(p, k) for p in pitches]
            el = note.Note(ps[0]) if len(ps) == 1 else chord.Chord(ps)
            el.quarterLength = Fraction(du, grid)     # exact fractions, so triplets come out as triplets
            part.insert(Fraction(su, grid), el)
        # both staves run to the same bar line: the end of the last note of either hand
        part.makeRests(refStreamOrTimeRange=[0, end], fillGaps=True, inPlace=True,
                       hideRests=False)          # visible rests (music21 hides them by default)
        part.makeNotation(inPlace=True)          # measures, ties across barlines
        if pickup:
            make_pickup(part, bar_q - pickup)
        group_rests(part, beat_unit(time_sig)[0])
        sc.insert(0, part)
    return sc, k


def notes_to_score(notes, time_sig=None, bpm=None, key_name=None, tracker=None, title="Transcription",
                   grid=24):
    """The whole notes -> sheet music stage, with no annotations needed.

    With a trained beat tracker (beat_model.py): find beats and bar lines (beats.beat_grid,
    bpm is only a rough hint), estimate the time signature if not given, place every
    note relative to the beats (triplets allowed), pick note values, hands and key,
    and build the score (a pickup bar is made when the music starts mid-bar).
    Without a tracker: the older tempo follower, which needs bpm and starts bar 1 at
    the first note.
    Returns (music21 score, info dict).
    """
    from .beats import beat_grid, beat_unit
    from .keys import estimate_key
    notes = sorted(notes)
    info = {}
    if tracker is not None:
        if time_sig is None:
            time_sig = estimate_time_sig(notes, tracker)
        beat_q = beat_unit(time_sig)[0]
        bt, bq, bar_q = beat_grid(notes, time_sig, bpm / beat_q if bpm else None, tracker=tracker)
        hands, graces = quantize(notes, bpm or 100, grid, beats=(bt, bq), bar_u=int(round(bar_q * grid)))
        if len(bt) > 1:                          # the tempo the beats were found at (a hint may be off)
            bpm = round(60.0 / float(np.median(np.diff(bt))) * beat_q)
    else:
        if bpm is None:
            raise ValueError("without a beat tracker, give the tempo (bpm)")
        time_sig = time_sig or "4/4"
        hands, graces = quantize(notes, bpm, 4, notes[0][0])
        hands = {h: [(su * grid // 4, du * grid // 4, ps) for su, du, ps in ev] for h, ev in hands.items()}
        graces = {h: {su * grid // 4: v for su, v in g.items()} for h, g in graces.items()}
        bar_q = meter.TimeSignature(time_sig).barDuration.quarterLength
    if key_name is None:
        key_name = estimate_key(notes)[0]
    score, k, pickup = hands_to_score(hands, graces, bpm, grid, time_sig, bar_q, key_name, title)
    info.update(time_sig=time_sig, bpm=bpm, key=str(k), pickup=pickup,
                rh=len(hands["rh"]), lh=len(hands["lh"]))
    return score, info


def hands_to_score(hands, graces, bpm, grid, time_sig, bar_q, key_name=None, title="Transcription"):
    """quantize() output -> (music21 score, key, pickup length in quarters). Moves the
    music by whole bars so the first note is in bar 0 (a pickup bar if it starts
    mid-bar), and lets the last note of each staff last at least to the next beat (a
    piece does not end on a stray 16th)."""
    from .beats import beat_unit
    bar_u = int(round(bar_q * grid))
    beat_u = int(round(beat_unit(time_sig)[0] * grid))
    first = min([su for ev in hands.values() for su, _, _ in ev] or [0])
    move = -(first // bar_u) * bar_u                 # whole bars, so the first note is in bar 0
    hands = {h: [(su + move, du, ps) for su, du, ps in ev] for h, ev in hands.items()}
    graces = {h: {su + move: v for su, v in g.items()} for h, g in graces.items()}
    first += move
    for h, ev in hands.items():
        if ev:
            su, du, ps = ev[-1]
            to_beat = -(-(su + du) // beat_u) * beat_u - su     # up to the next beat
            simple = [u for u in (v * grid for v in SIMPLE_Q) if abs(u - round(u)) < 1e-6 and du <= u <= to_beat]
            ev[-1] = (su, int(round(max(simple))) if simple else du, ps)   # longest plain value that fits
    pickup = (bar_u - first) / grid if first > 0 else 0.0   # music starts mid-bar: a pickup bar
    score, k = build_score(hands, bpm, grid, time_sig, key_name, title, graces, pickup)
    return score, k, pickup


def estimate_time_sig(notes, tracker, method="rule"):
    """Time signature from the performance. "learned": meter.estimate (several cues, weights
    fit on ASAP training pieces; names the meter right more often, 0.389 vs 0.306 on ASAP
    validation, but its mistakes cost more: notes placed 0.291 vs 0.351, so it is not the default);
    "rule": beats per bar from the tracker's bar-start
    probabilities (beat_model.beats_per_bar), compound (6/8-style) if more notes fall on
    thirds of a beat than on halves."""
    from .beat_model import activations, decode_beats_dp, beats_per_bar
    act = activations(tracker, notes)
    from .beats import DP_BIAS, DP_LAM
    span = (min(n[0] for n in notes), max(n[0] for n in notes))
    bt = decode_beats_dp(act[:, 0], bias=DP_BIAS, lam=DP_LAM, span=span)
    if method == "learned":
        from .meter import estimate
        return estimate(notes, act, bt)
    if len(bt) < 4:
        return "4/4"
    n = beats_per_bar(act[:, 1], bt)
    placed = place_on_beats(onset_groups(notes), bt, np.arange(len(bt), dtype=float), 24)
    pos = [p % 24 for p, g, _, _ in placed if not g]
    three, two = sum(p in (8, 16) for p in pos), sum(p == 12 for p in pos)
    return f"{3 * n}/8" if three > two else f"{n}/4"


def split_rest(a, b, beat_q, bar_q):
    """A rest from a to b (quarter notes from the start of a full bar) -> [(start, length)]
    in standard grouping: each piece starts on a multiple of its own length, so no rest
    starts off a beat and runs across the next one (a 16th rest on the 2nd 16th of a beat
    is followed by an 8th, then a quarter); a half rest only on beat 1 or 3 of 4/4."""
    a, b, beat_q, bar_q = (Fraction(x).limit_denominator(96) for x in (a, b, beat_q, bar_q))
    per_bar = bar_q / beat_q
    sizes = ([bar_q] + ([2 * beat_q] if per_bar >= 4 and per_bar % 2 == 0 else []) + [beat_q]
             + [Fraction(1, 2) / 2 ** i for i in range(4)
                if Fraction(1, 2) / 2 ** i < beat_q and beat_q % (Fraction(1, 2) / 2 ** i) == 0])
    out = []
    while a < b:
        v = next((v for v in sizes if a % v == 0 and a + v <= b), None)
        if v is None:                         # a tuplet position: up to the next beat (or the end)
            v = min(b, (a // beat_q + 1) * beat_q) - a
        out.append((a, v)); a += v
    return out


def group_rests(part, beat_q):
    """Re-split every rest that is not a whole-bar rest by split_rest, and every note that
    needs more than one written value into tied pieces the same way."""
    for m in part.getElementsByClass(stream.Measure):
        bar_q = m.barDuration.quarterLength
        pad = Fraction(m.paddingLeft or 0).limit_denominator(96)
        rests = [r for r in m.notesAndRests if r.isRest]
        for r in rests:
            o, L = Fraction(r.offset).limit_denominator(96), Fraction(r.quarterLength).limit_denominator(96)
            if pad == 0 and o == 0 and L == bar_q:
                continue
            pieces = split_rest(o + pad, o + pad + L, beat_q, bar_q)
            if len(pieces) == 1:
                continue
            m.remove(r)
            for a, v in pieces:
                m.insert(a - pad, note.Rest(quarterLength=v))
        # a note whose length cannot be one written value (e.g. 5 16ths, left by a bar-line
        # split) becomes tied plain values, split the same way as rests
        for n in [n for n in m.notes if not n.duration.isGrace
                  and (n.duration.type in ("complex", "inexpressible") or n.duration.dots >= 2)]:
            o, L = Fraction(n.offset).limit_denominator(96), Fraction(n.quarterLength).limit_denominator(96)
            pieces = split_rest(o + pad, o + pad + L, beat_q, bar_q)
            if len(pieces) == 1:
                continue
            was = n.tie.type if n.tie is not None else None
            m.remove(n)
            for i, (a, v) in enumerate(pieces):
                c = copy.deepcopy(n)
                c.quarterLength = v
                into = i > 0 or was in ("stop", "continue")
                out = i < len(pieces) - 1 or was in ("start", "continue")
                c.tie = tie.Tie("continue" if into and out else "start" if out else "stop") if into or out else None
                m.insert(a - pad, c)


def make_pickup(part, pad):
    """Turn the first bar into a pickup (anacrusis) bar: drop its first `pad` quarter
    notes of rest and move the rest of the bar to the start."""
    m = part.getElementsByClass(stream.Measure).first()
    bar_q = m.barDuration.quarterLength
    for el in list(m.notesAndRests):
        if el.isRest and el.offset < pad - 1e-6 < el.offset + el.quarterLength - pad:
            el.quarterLength = el.offset + el.quarterLength - pad   # keep the part after the cut
            m.coreSetElementOffset(el, pad)
        if el.offset < pad - 1e-6:
            m.remove(el)
        else:
            m.coreSetElementOffset(el, el.offset - pad)
    m.coreElementsChanged()
    if not m.notesAndRests:
        m.insert(0, note.Rest(quarterLength=bar_q - pad))
    m.paddingLeft = pad
    for i, mm in enumerate(part.getElementsByClass(stream.Measure)):
        mm.number = i                 # the pickup is bar 0, the first full bar is bar 1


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
