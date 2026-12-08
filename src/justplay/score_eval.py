"""Compare our sheet music with the real (published) score, using the ASAP dataset.

ASAP pairs each performance (MIDI, sometimes MAESTRO audio) with its score and marks
the same beats in both. That lets us map any moment in the performance to its exact
place in the score, so each note we write can be checked against the note the
composer wrote:

  placed    share of the score's notes that we wrote, at the right place (the headline number)
  content   precision / recall of written notes vs score notes (pitch matched)
  position  the note is written at the exact place in the bar the score has it
  rhythm    the gap to the next written note equals the score's gap (local: one
            early mistake does not make every later note "wrong")
  value     the written note value (eighth, quarter, ...) equals the score's
  staff     the note is on the same staff (treble/bass) as in the score

and the "readability" of what we write, next to the same numbers for the real score:

  odd_values  share of notes whose length needs a tie inside the bar (e.g. 5 sixteenths)
  ties        share of notes tied across a barline
  rests/bar   rests per bar per staff (many small rests are hard to read)

Splits are by piece and follow MAESTRO's split of the same recordings, so the test
pieces' audio was never used to train the transcriber.
"""
import csv, json
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pretty_midi

ASAP = Path("data/asap")
# note values (in quarter notes) that can be written without a tie: plain, dotted, and tuplet values
SIMPLE_Q = (0.125, 0.1875, 0.25, 0.375, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 1 / 6, 1 / 3, 2 / 3, 4 / 3)


def maestro_splits(maestro_csv="data/maestro/maestro-v3.0.0.csv"):
    return {r["midi_filename"].split("/")[-1]: r["split"]
            for r in csv.DictReader(open(maestro_csv, encoding="utf-8"))}


def asap_performances(split, root=ASAP):
    """ASAP rows whose piece belongs to `split` (train / validation / test).
    A piece's split is the MAESTRO split of its recordings; pieces with no MAESTRO
    recording are train. Performances whose score alignment ASAP marks as unreliable
    are skipped."""
    ms = maestro_splits()
    rows = list(csv.DictReader(open(root / "metadata.csv", encoding="utf-8")))
    ann = json.load(open(root / "asap_annotations.json", encoding="utf-8"))
    piece_split = {}
    for r in rows:
        s = ms.get(r["maestro_midi_performance"].split("/")[-1]) if r["maestro_midi_performance"] else None
        if s:
            piece_split[r["folder"]] = s
    return [r for r in rows if piece_split.get(r["folder"], "train") == split
            and ann.get(r["midi_performance"], {}).get("score_and_performance_aligned", True)]


def read_beats(path):
    """ASAP annotation file -> (times, is_downbeat, time signatures [(time, 'n/d')], keys [(time, sharps)])."""
    times, db, ts, keys = [], [], [], []
    for line in open(path, encoding="utf-8"):
        cols = line.strip().split("\t")
        if len(cols) < 3:
            continue
        t = float(cols[0]); lab = cols[2].split(",")
        times.append(t); db.append(lab[0] == "db")
        if len(lab) > 1 and lab[1]:
            ts.append((t, lab[1]))
        if len(lab) > 2 and lab[2]:
            keys.append((t, int(lab[2])))
    return np.array(times), np.array(db), ts, keys


def load_piece(row, root=ASAP):
    """Everything needed to score one performance."""
    perf = pretty_midi.PrettyMIDI(str(root / row["midi_performance"]))
    notes = sorted((n.start, n.end, n.pitch) for i in perf.instruments for n in i.notes)
    sc = pretty_midi.PrettyMIDI(str(root / row["midi_score"]))
    q = lambda t: sc.time_to_tick(t) / sc.resolution          # score seconds -> quarter notes
    tracks = [i for i in sc.instruments if i.notes]
    hi = max(range(len(tracks)), key=lambda i: np.mean([n.pitch for n in tracks[i].notes]))
    r24 = lambda x: round(x * 24) / 24                       # score MIDI shortens notes a little
    ref = sorted((r24(q(n.start)), max(r24(q(n.end) - q(n.start)), 1 / 24), n.pitch, "rh" if i == hi else "lh")
                 for i, tr in enumerate(tracks) for n in tr.notes)
    pb, pdb, _, _ = read_beats(root / row["performance_annotations"])
    sb, sdb, ts, keys = read_beats(root / row["midi_score_annotations"])
    sb_q = np.array([q(t) for t in sb])
    n = min(len(pb), len(sb_q))
    return dict(name=row["midi_performance"], notes=notes, ref=ref,
                perf_beats=pb[:n], score_beats=sb_q[:n], downbeats=sb_q[:n][sdb[:n]],
                time_sig=ts[0][1] if ts else "4/4", key_sharps=keys[0][1] if keys else 0,
                perf_downbeats=pb[:n][pdb[:n]])


def oracle_setup(piece, grid=4):
    """Tempo and bar start taken from the annotations (layer 1: perfect beats).
    Returns (bpm, offset seconds, quarter-note position of our unit 0 in the score, bar length in quarters)."""
    num, den = map(int, piece["time_sig"].split("/"))
    bar_q = num * 4.0 / den
    beat_q = float(np.median(np.diff(piece["score_beats"][:17])))
    beat_s = float(np.median(np.diff(piece["perf_beats"][:17])))
    bpm = 60.0 * beat_q / beat_s
    first_db_t, first_db_q = piece["perf_downbeats"][0], piece["downbeats"][0]
    bar_s = bar_q * 60.0 / bpm
    m = int(np.ceil(max(first_db_t - piece["notes"][0][0], 0) / bar_s - 1e-9))
    return bpm, first_db_t - m * bar_s, first_db_q - m * bar_q, bar_q


def typical_bpm(piece):
    """The tempo a player would quote for the piece: median quarter notes per minute over
    the whole performance (not just the opening, which may be a slow introduction)."""
    ratio = np.diff(piece["score_beats"]) / np.maximum(np.diff(piece["perf_beats"]), 1e-3)
    return 60.0 * float(np.median(ratio))


def match(records, piece, unit0_q, grid=4, with_graces=False):
    """Pair each written note with the score note it stands for: map its performance time
    into score time with the beat annotations, then take the nearest unused score note
    of the same pitch within half a beat. with_graces: grace notes may match too (they
    are in the score MIDI as short notes), for precision and recall only."""
    to_q = lambda t: np.interp(t, piece["perf_beats"], piece["score_beats"])
    by_pitch = defaultdict(list)
    for i, (q, d, p, h) in enumerate(piece["ref"]):
        by_pitch[p].append((q, i))
    used, pairs = set(), []
    for rec in sorted(records):
        s, p, su, du, h, grace = rec
        if grace and not with_graces:
            continue
        expect = to_q(s)
        best = min(((abs(q - expect), i) for q, i in by_pitch[p] if i not in used and abs(q - expect) <= 0.5),
                   default=None)
        if best is not None:
            used.add(best[1]); pairs.append((rec, piece["ref"][best[1]]))
    return pairs


def readability(events, bar_units, grid=4):
    """events: [(start_unit, duration_units, hand)] -> odd_values, ties, rests per bar per staff."""
    if not events:
        return dict(odd_values=0.0, ties=0.0, rests_per_bar=0.0)
    odd = ties = 0
    by_hand = defaultdict(list)
    for su, du, h in events:
        by_hand[h].append((su, du))
        a, e = su, su + du
        pieces = []
        while a < e:                       # split at barlines
            b = min(e, (a // bar_units + 1) * bar_units)
            pieces.append(b - a); a = b
        ties += len(pieces) > 1
        odd += any(min(abs(x / grid - v) for v in SIMPLE_Q) > 1e-6 for x in pieces)
    rests, bars = 0, set()
    for h, evs in by_hand.items():
        evs.sort()
        end = None
        for su, du in evs:
            bars.add(su // bar_units)
            if end is not None and su > end:
                a = end                     # count rests as music21 writes them: one per bar segment
                while a < su:
                    b = min(su, (a // bar_units + 1) * bar_units); rests += 1; a = b
            end = max(end or 0, su + du)
    return dict(odd_values=odd / len(events), ties=ties / len(events),
                rests_per_bar=rests / max(len(bars), 1) / max(len(by_hand), 1))


STRAIGHT = {3, 6, 9, 15, 18, 21}     # 32nd / 16th positions in a quarter of 24 units
TRIPLET = {8, 16}                     # triplet-8th positions


def shred_stats(events, grid=24):
    """events: [(start_unit, duration_units, hand)], `grid` units per quarter ->
    shreds: share of notes shorter than a 32nd or followed by a rest shorter than a 32nd;
    mixed: share of (staff, quarter) beats holding both triplet and straight 16th/32nd positions."""
    if not events:
        return dict(shreds=0.0, mixed=0.0)
    short = grid / 8 - 1e-9
    by_hand = defaultdict(list)
    for su, du, h in events:
        by_hand[h].append((su, du))
    shreds, kinds = 0, defaultdict(set)
    for h, evs in by_hand.items():
        evs.sort()
        starts = sorted({su for su, _ in evs})
        nxt = dict(zip(starts, starts[1:]))
        for su, du in evs:
            gap = nxt.get(su, None)
            rest = (gap - (su + du)) if gap is not None else 0
            shreds += du < short or 0 < rest < short
            r = su % grid
            if r in TRIPLET or r in STRAIGHT:
                kinds[(h, su // grid)].add(r in TRIPLET)
    return dict(shreds=shreds / len(events), mixed=sum(len(k) > 1 for k in kinds.values()) / max(len(kinds), 1))


def score_piece(records, piece, unit0_q, bar_q, grid=4):
    """All metrics for one performance."""
    m = len(match(records, piece, unit0_q, grid, with_graces=True))   # notes on the page, graces too
    pairs = match(records, piece, unit0_q, grid)                        # placement: full-size notes only
    written = [r for r in records if not r[5]]
    pos = sum(abs(r[2] / grid + unit0_q - q) < 1e-3 for r, (q, d, p, h) in pairs)
    val = sum(abs(r[3] / grid - d) < 1e-3 for r, (q, d, p, h) in pairs)
    staff = sum(r[4] == h for r, (q, d, p, h) in pairs)
    # rhythm: consecutive matched onsets (distinct in the score)
    on = sorted({(q, r[2]) for r, (q, d, p, h) in pairs})
    rhythm = [abs((b[1] - a[1]) / grid - (b[0] - a[0])) < 1e-3 for a, b in zip(on, on[1:]) if b[0] > a[0]]
    bar_units = int(round(bar_q * grid))
    bar0 = piece["downbeats"][0] % bar_q                      # where bars start (pickup)
    to_bar = lambda q: int(round((q - bar0) * grid))
    ours = readability([(to_bar(r[2] / grid + unit0_q), r[3], r[4]) for r in written], bar_units, grid)
    ref_ev = [(to_bar(q), max(1, int(round(d * grid))), h) for q, d, p, h in piece["ref"]]
    theirs = readability(ref_ev, bar_units, grid)
    return dict(placed=pos / max(len(piece["ref"]), 1),
                precision=m / max(len(records), 1), recall=m / max(len(piece["ref"]), 1),
                position=pos / max(len(pairs), 1), rhythm=float(np.mean(rhythm)) if rhythm else 0.0,
                value=val / max(len(pairs), 1), staff=staff / max(len(pairs), 1),
                **{k: v for k, v in ours.items()}, **{"ref_" + k: v for k, v in theirs.items()})


def best_shift(rec, piece, bar_q, grid):
    """Quarter-note position of our unit 0 in the score: of the shifts that keep our bar
    lines on the score's, the one that puts the most written notes at their score place."""
    pairs = match(rec, piece, 0.0, grid)
    if not pairs:
        return 0.0
    c = Counter(round((q - r[2] / grid) * 24) / 24 for r, (q, d, p, h) in pairs)
    db0 = piece["downbeats"][0] % bar_q
    ok = [(n, s) for s, n in c.items() if abs(((s - db0) / bar_q) - round((s - db0) / bar_q)) < 1e-6]
    return max(ok)[1] if ok else c.most_common(1)[0][0] + bar_q / 2   # no bar-consistent shift: all wrong


def placed_local(rec, piece, bar_q, grid, our_bar0=0.0, bars=8):
    """Share of score notes written at the right place when the alignment (whole bars)
    is chosen separately for each stretch of `bars` bars. our_bar0: where our own bar lines
    are (in our positions, modulo the bar length). Each note is measured from the score's
    own last bar line before it, since a few scores have an odd-length bar (free time,
    a cadenza) that moves every later bar line off the regular pattern."""
    pairs = match(rec, piece, 0.0, grid)
    db = np.asarray(piece["downbeats"], float)
    win = {}
    for r, (q, d, p, h) in pairs:
        k = max(int(np.searchsorted(db, q + 1e-6)) - 1, 0)
        s = round((q - r[2] / grid) * 24) / 24
        win.setdefault(k // bars, []).append((s, db[k] % bar_q))
    good = 0
    for items in win.values():
        # off a whole-bar shift by at most half a grid step (bar lines can be off the 1/24 grid)
        ok = lambda s, o: abs((s + our_bar0 - o) - bar_q * round((s + our_bar0 - o) / bar_q)) < 1 / 48 + 1e-6
        c = Counter(round(s - o, 3) for s, o in items if ok(s, o))
        good += max(c.values()) if c else 0
    return good / max(len(piece["ref"]), 1)


def engraving_lint(score, beat_q):
    """Engraving problems a pianist sees at once, counted on a music21 score:
    measure_mismatch  the staves have different numbers of bars (1 or 0)
    rest_across_beat  rests that start off a beat and run across the next beat
    isolated_short    notes shorter than a 16th with no other note in their staff within a bar
    odd_values        notes whose value needs two dots or cannot be written as one note
    empty_bars        bars with nothing in them (not even a rest)
    shreds            notes or rests shorter than a 32nd (e.g. 1/48 rests, 1/12 tuplet scraps)
    tuplet_ties       a tuplet note tied to a non-tuplet note (or the other way round)
    mixed_beats       beats holding both tuplet and plain values shorter than the beat"""
    from fractions import Fraction
    out = dict(measure_mismatch=0, rest_across_beat=0, isolated_short=0, odd_values=0, empty_bars=0,
               shreds=0, tuplet_ties=0, mixed_beats=0)
    counts = set()
    fr = lambda x: Fraction(x).limit_denominator(96)
    bq = fr(beat_q)
    for part in score.parts:
        ms = list(part.getElementsByClass("Measure"))
        counts.add(len(ms))
        onsets = []
        for m in ms:
            pad = fr(m.paddingLeft or 0)
            els = list(m.recurse().notesAndRests)
            if not els:
                out["empty_bars"] += 1
            beats = {}
            for e in els:
                o, L = fr(e.offset) + pad, fr(e.quarterLength)
                if not e.duration.isGrace:
                    if 0 < L < Fraction(1, 8):
                        out["shreds"] += 1
                    if L < bq:
                        beats.setdefault((id(e.activeSite), o // bq), set()).add(bool(e.duration.tuplets))
                if e.isRest:
                    if o % bq and (o // bq + 1) * bq < o + L:
                        out["rest_across_beat"] += 1
                    continue
                if e.duration.isGrace:
                    continue
                if e.duration.type in ("complex", "inexpressible") or e.duration.dots >= 2:
                    out["odd_values"] += 1
                onsets.append((float(m.offset + e.offset), float(L)))
            out["mixed_beats"] += sum(len(k) > 1 for k in beats.values())
        notes = [n for n in part.flatten().notes if not n.duration.isGrace]
        by_end = {}
        for n in notes:
            by_end.setdefault((fr(n.offset), tuple(sorted(p.midi for p in n.pitches))), []).append(n)
        for n in notes:
            if n.tie is not None and n.tie.type in ("start", "continue"):
                key = (fr(n.offset) + fr(n.quarterLength), tuple(sorted(p.midi for p in n.pitches)))
                if any(bool(x.duration.tuplets) != bool(n.duration.tuplets) for x in by_end.get(key, [])):
                    out["tuplet_ties"] += 1
        bar = float(ms[0].barDuration.quarterLength) if ms else 4.0
        t = np.array([o for o, _ in onsets])
        for o, L in onsets:
            if L < 0.25 and (np.abs(t - o) <= bar).sum() <= 1:
                out["isolated_short"] += 1
    out["measure_mismatch"] = int(len(counts) > 1)
    return out


def clip_piece(piece, seconds):
    """The first `seconds` of a performance (from its first note), with the score cut to match:
    score notes whose performed time (through the beat annotations) is in the clip."""
    t0 = piece["notes"][0][0]
    end = t0 + seconds
    notes = [n for n in piece["notes"] if n[0] < end]
    to_t = lambda q: np.interp(q, piece["score_beats"], piece["perf_beats"])
    ref = [r for r in piece["ref"] if to_t(r[0]) < end - 0.05]
    k = max(int(np.searchsorted(piece["perf_beats"], end)) + 2, 4)
    pb, sb = piece["perf_beats"][:k], piece["score_beats"][:k]
    db = piece["downbeats"][piece["downbeats"] <= sb[-1]]
    return dict(piece, notes=[(s, min(e, end + 2.0), p) for s, e, p in notes], ref=ref,
                perf_beats=pb, score_beats=sb, downbeats=db if len(db) else piece["downbeats"][:1])


def garbage(records, grid=24, grace=0.10, tuplet=0.30, fine=0.20):
    """True if the written result is unreadable: more than 10% grace notes, more than 30% of notes
    on tuplet positions, or more than 20% on 32nd positions (signs of a wrong tempo level)."""
    if not records:
        return True
    su = np.array([r[2] for r in records if not r[5]])
    g = np.mean([r[5] for r in records])
    if len(su) == 0:
        return True
    return bool(g > grace or np.mean(su % (grid // 8) != 0) > tuplet
                or np.mean((su % (grid // 8) == 0) & (su % (grid // 4) != 0)) > fine)
