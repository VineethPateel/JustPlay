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


def beat_grid(notes, time_sig="4/4", bpm_hint=None, tracker=None, choose=True):
    """Beats for place_on_beats: (beat times, beat positions in quarter notes), with
    bar lines at multiples of the bar length. Also returns the bar length in quarters.
    Compound meters (6/8, 12/16, ...) count dotted beats (beat_unit).
    tracker: a trained BeatTracker (beat_model.py); without one, librosa's tracker
    and the note-weight bar-line rule are used.
    bpm_hint: beats per minute (of the beat unit) if the player gave a tempo; without
    one, the tempo level that reads best is chosen (tempo_choice.py) when choose=True."""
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
        if bpm_hint:                     # beats within about +-40% of the tempo the player gave
            kw = dict(min_gap=0.7 * 60.0 / bpm_hint, max_gap=1.4 * 60.0 / bpm_hint)
        if DP_COVER:                     # beats from the first note to the last
            kw["span"] = (min(n[0] for n in notes), max(n[0] for n in notes))
        bt = decode_beats_dp(act[:, 0], bias=DP_BIAS, lam=DP_LAM, **kw)
        if len(bt) < 4 and "min_gap" in kw:   # the hint fits nothing the model hears: drop it
            kw.pop("min_gap"); kw.pop("max_gap")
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
