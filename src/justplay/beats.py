"""Find the beats and bar lines in a performance from its notes (no annotations).

1. Note activity: a signal at 100 frames per second with a bump wherever notes start
   (bigger for chords).
2. Beats: librosa's dynamic-programming beat tracker (Ellis, 2007) on that signal. It
   picks a tempo, then the beat times that best line up with note starts while
   keeping the gaps between beats steady.
3. Bar lines: of the possible ways to group the beats into bars (beats_per_bar
   phases), take the one whose first beats carry the most weight: notes there, low
   (bass) notes, and long notes, which in written music tend to start bars.
"""
import numpy as np
import librosa

FPS = 100
DP_BIAS, DP_LAM = 0.5, 16.0     # beat decoder settings (tuned on ASAP validation)
BAR_TRACKING, BAR_SLIP = True, 8.0    # bar position tracked beat by beat (beat_model.bar_positions)
DP_COVER = True        # the beat path must run from the first note to the last
# A tempo hint is a soft prior, not a hard window: the tracker decodes at its own tempo and at
# the metrical levels around it (HINT_LEVELS x its tempo), and the level picked maximizes
# -log(tempo/hint)^2 / (2 HINT_SIGMA^2) + HINT_W * mean beat activation. HINT_EXACT also
# tries a decode forced to the hint's tempo (the old behaviour) as one more candidate.
SOFT_HINT, HINT_SIGMA, HINT_W, HINT_EXACT = False, 0.35, 5.0, True
# (off by default: on ASAP validation it recovers a hint 1.5x off, 0.125 -> 0.407 notes placed,
# but costs a correct hint 0.505 -> 0.455)
HINT_LEVELS = (0.5, 2 / 3, 1.0, 1.5, 2.0)
# A tempo hint picks among beat candidates by how readable the written result is (on by default):
# candidates are the hard window at the hint and the tracker's free tempo x HINT_LEVELS; each is
# quantized and costs READ_W[...] x (share of tuplet notes, 32nds, odd values, ties, grace notes)
# - act x mean beat activation + prior x log(tempo/hint)^2, and the hinted candidate gets `bonus`
# off. Weights picked on ASAP validation (notes placed, by hint off by x1 / 1.5 / 0.667 / 2 / 0.5:
# hard window only 0.505 / 0.125 / 0.122 / 0.035 / 0.033; with this 0.489 / 0.388 / 0.423 / 0.359 / 0.413).
READABLE_HINT = True
READ_W = dict(tup=1.0, fine=5.0, odd=2.0, ties=2.0, grace=2.0, act=2.0, prior=0.5, bonus=0.15, shred=0.0, mixed=0.0)
READABLE_NOHINT = True   # without a hint, the same choice among the free tempo's levels (no prior, no bonus),
NOHINT_LEVELS = (0.5, 2 / 3, 1.0, 1.5, 2.0, 3.0, 4.0)   # wider: on a short or sparse clip the free
NOHINT_RANGE, NOHINT_PEN = (40.0, 200.0), 1.0            # decode can sit at a 2-3x too slow level; a
                                                         # beat tempo outside the range costs NOHINT_PEN


def note_activity(notes, fps=FPS, sigma=2.0):
    """notes [(start, end, pitch)] -> (frames,) signal with a bump per note start."""
    T = int((max(e for _, e, _ in notes) + 1.0) * fps)
    env = np.zeros(T)
    for s, e, p in notes:
        env[int(round(s * fps))] += 1.0
    k = np.exp(-0.5 * (np.arange(-4 * sigma, 4 * sigma + 1) / sigma) ** 2)
    return np.convolve(env, k / k.sum(), mode="same")


def track_beats(notes, bpm_hint=None, tightness=100, fps=FPS):
    """-> beat times in seconds. bpm_hint is the beat tempo the player roughly used
    (beats as in the time signature); without it the tracker picks its own."""
    env = note_activity(notes, fps)
    _, frames = librosa.beat.beat_track(onset_envelope=env, sr=fps, hop_length=1,
                                        start_bpm=bpm_hint or 120.0, tightness=tightness,
                                        trim=False, units="frames")
    return np.asarray(frames, float) / fps


def beat_strength(notes, beat_times, window=0.05):
    """Weight of each beat: notes starting near it, extra for bass and long notes."""
    starts = np.array([s for s, _, _ in notes])
    dur = np.array([e - s for s, e, _ in notes])
    low = np.array([p < 55 for _, _, p in notes])
    w = 1.0 + 1.0 * low + np.minimum(dur, 2.0)
    order = np.argsort(starts); starts, w = starts[order], w[order]
    out = []
    for t in beat_times:
        a, b = np.searchsorted(starts, [t - window, t + window])
        out.append(w[a:b].sum())
    return np.array(out)


def find_downbeat(notes, beat_times, beats_per_bar):
    """Index (0 .. beats_per_bar-1) of the first beat that starts a bar."""
    st = beat_strength(notes, beat_times)
    return int(np.argmax([st[ph::beats_per_bar].mean() if len(st[ph::beats_per_bar]) else 0
                          for ph in range(beats_per_bar)]))


def beat_unit(time_sig):
    """-> (beat length in quarter notes, beats per bar). Compound meters (6/8, 9/8, 12/8,
    12/16 ...) count dotted beats: three of the written unit."""
    num, den = map(int, time_sig.split("/"))
    if den >= 8 and num % 3 == 0 and num > 3:
        return 3 * 4.0 / den, num // 3
    return 4.0 / den, num


def _window(bpm):
    """Beat gaps within about +-40% of a tempo (beats per minute)."""
    return dict(min_gap=0.7 * 60.0 / bpm, max_gap=1.4 * 60.0 / bpm)


def _soft_hint_beats(act, bpm_hint, kw, decode):
    """Beat times for a rough tempo hint, treated as a prior over the tracker's metrical
    levels (see SOFT_HINT). None if the tracker finds no beats at all."""
    from .beat_model import FPS as AFPS
    dec = lambda **extra: decode(act[:, 0], bias=DP_BIAS, lam=DP_LAM, **kw, **extra)
    free = dec()
    if len(free) < 4:
        return None
    est = 60.0 / float(np.median(np.diff(free)))
    targets = [(m, est * m) for m in HINT_LEVELS] + ([("hint", bpm_hint)] if HINT_EXACT else [])
    best = None
    for m, tgt in targets:
        b = free if m == 1.0 else dec(**_window(tgt))
        if len(b) < 4:
            continue
        tempo = 60.0 / float(np.median(np.diff(b)))
        idx = np.clip(np.round(b * AFPS).astype(int), 0, len(act) - 1)
        score = -np.log(tempo / bpm_hint) ** 2 / (2 * HINT_SIGMA ** 2) + HINT_W * float(act[idx, 0].mean())
        if best is None or score > best[0]:
            best = (score, b)
    return best[1]


def _readable_hint_beats(notes, time_sig, act, bpm_hint, kw, tracker, decode):
    """Beat times for a tempo hint, chosen by readability (see READABLE_HINT); None if the
    tracker finds no beats at all."""
    from .beat_model import FPS as AFPS
    from .notation import quantize
    from .score_eval import readability, shred_stats
    dec = lambda **extra: decode(act[:, 0], bias=DP_BIAS, lam=DP_LAM, **kw, **extra)
    free = dec()
    cands = [(True, dec(**_window(bpm_hint)))] if bpm_hint else []
    if len(free) >= 4:
        est = 60.0 / float(np.median(np.diff(free)))
        cands += [(False, free if m == 1.0 else dec(**_window(est * m)))
                  for m in (HINT_LEVELS if bpm_hint else NOHINT_LEVELS)]
    w, best = READ_W, None
    for hinted, b in cands:
        if len(b) < 4:
            continue
        bt, bq, bar_q = beat_grid(notes, time_sig, tracker=tracker, beat_times=b)
        rec = []
        quantize(notes, 100, 24, records=rec, beats=(bt, bq), bar_u=int(round(bar_q * 24)))
        su = np.array([r[2] for r in rec if not r[5]])
        if len(su) == 0:
            continue
        ev = [(r[2], r[3], r[4]) for r in rec if not r[5]]
        rd = readability(ev, int(round(bar_q * 24)), 24)
        sh = shred_stats(ev, 24) if (w["shred"] or w["mixed"]) else dict(shreds=0.0, mixed=0.0)
        idx = np.clip(np.round(b * AFPS).astype(int), 0, len(act) - 1)
        tempo = 60.0 / float(np.median(np.diff(b)))
        cost = (w["tup"] * np.mean(su % 3 != 0) + w["fine"] * np.mean((su % 3 == 0) & (su % 6 != 0))
                + w["odd"] * rd["odd_values"] + w["ties"] * rd["ties"] + w["grace"] * np.mean([r[5] for r in rec])
                + w["shred"] * sh["shreds"] + w["mixed"] * sh["mixed"]
                - w["act"] * float(act[idx, 0].mean())
                + (w["prior"] * np.log(tempo / bpm_hint) ** 2 if bpm_hint
                   else NOHINT_PEN * float(not NOHINT_RANGE[0] <= tempo <= NOHINT_RANGE[1]))
                - (w["bonus"] if hinted else 0.0))
        if best is None or cost < best[0]:
            best = (cost, b)
    return None if best is None else best[1]


def beat_grid(notes, time_sig="4/4", bpm_hint=None, tracker=None, choose=True, soft=True, beat_times=None):
    """Beats for place_on_beats: (beat times, beat positions in quarter notes), with
    bar lines at multiples of the bar length. Also returns the bar length in quarters.
    Compound meters (6/8, 12/16, ...) count dotted beats (beat_unit).
    tracker: a trained BeatTracker (beat_model.py); without one, librosa's tracker
    and the note-weight bar-line rule are used.
    bpm_hint: beats per minute (of the beat unit) if the player gave a tempo; without
    one, the tempo level that reads best is chosen (tempo_choice.py) when choose=True.
    soft=False: the hint is a hard window (beats within +-40% of it), as tempo_choice needs.
    beat_times: beats already decoded (with this tracker); only the bar lines are found."""
    num, den = map(int, time_sig.split("/"))
    bar_q = num * 4.0 / den
    beat_q, per_bar = beat_unit(time_sig)
    if tracker is not None and not bpm_hint and choose:
        from . import tempo_choice
        if tempo_choice.WEIGHTS is not None:
            bpm_hint = tempo_choice.choose_tempo(notes, time_sig, tracker) / beat_q
    if tracker is not None:
        from .beat_model import activations, decode_beats_dp, downbeat_phase, bar_positions
        act = activations(tracker, notes)
        kw = {}
        if DP_COVER:                     # beats from the first note to the last
            kw["span"] = (min(n[0] for n in notes), max(n[0] for n in notes))
        bt = None if beat_times is None else np.asarray(beat_times, float)
        if bt is not None:
            pass
        elif tracker is not None and not bpm_hint and READABLE_NOHINT and soft and choose:
            bt = _readable_hint_beats(notes, time_sig, act, None, kw, tracker, decode_beats_dp)
        elif bpm_hint and READABLE_HINT and soft:
            bt = _readable_hint_beats(notes, time_sig, act, bpm_hint, kw, tracker, decode_beats_dp)
        elif bpm_hint and SOFT_HINT and soft:
            bt = _soft_hint_beats(act, bpm_hint, kw, decode_beats_dp)
        elif bpm_hint:                   # beats within about +-40% of the tempo the player gave
            bt = decode_beats_dp(act[:, 0], bias=DP_BIAS, lam=DP_LAM, **_window(bpm_hint), **kw)
            if len(bt) < 4:              # the hint fits nothing the model hears: drop it
                bt = None
        if bt is None:
            bt = decode_beats_dp(act[:, 0], bias=DP_BIAS, lam=DP_LAM, **kw)
        if len(bt) < 2:
            raise ValueError("too few beats found")
        if BAR_TRACKING:
            ph = bar_positions(act[:, 1], bt, per_bar, slip=BAR_SLIP)
            bar, q, prev = 0, [], None
            for x in ph:
                if prev is not None and x <= prev:
                    bar += 1                      # a new bar started
                q.append(bar * bar_q + x * beat_q)
                prev = x
            q = np.array(q)
            keep = np.concatenate([[True], np.diff(q) > 0])
            return bt[keep], q[keep], bar_q
        ph = downbeat_phase(act[:, 1], bt, per_bar)
    else:
        bt = track_beats(notes, bpm_hint)
        if len(bt) < 2:
            raise ValueError("too few beats found")
        ph = find_downbeat(notes, bt, per_bar)
    bq = (np.arange(len(bt)) - ph) * beat_q
    return bt, bq, bar_q
