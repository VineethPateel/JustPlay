"""A learned beat and downbeat tracker that reads notes (not audio).

Input: the notes of a performance, as two 88-key rolls at 50 frames per second:
which keys start in each frame and which keys are held. Output: for every frame,
the chance that a beat falls there and the chance that a bar starts there.
Model: per-frame projection, then a two-layer bidirectional GRU so each frame sees
the music around it (a beat is where the pattern of notes says it is, even when
no note starts exactly on it).
Trained on ASAP performances, whose beats and bar lines are annotated by hand.
"""
from bisect import bisect_left
import numpy as np
import torch
import torch.nn as nn

FPS = 50
N_KEYS, LOW = 88, 21


def note_features(notes, t0, n_frames, fps=FPS):
    """notes [(start, end, pitch)] sorted by start -> (n_frames, 176) float32:
    key starts in the frame (88) and keys held (88), for the window from t0."""
    x = np.zeros((n_frames, 2 * N_KEYS), np.float32)
    t1 = t0 + n_frames / fps
    for s, e, p in notes:
        if e < t0 or s >= t1:
            continue
        k = int(p) - LOW
        if not 0 <= k < N_KEYS:
            continue
        a = int((s - t0) * fps)
        if 0 <= a < n_frames:
            x[a, k] = 1.0
        x[max(a, 0):min(int((e - t0) * fps) + 1, n_frames), N_KEYS + k] = 1.0
    return x


def beat_targets(beats, downbeats, t0, n_frames, fps=FPS):
    """(n_frames, 2) soft targets: 1 on the beat frame, 0.5 on its neighbours."""
    y = np.zeros((n_frames, 2), np.float32)
    for col, times in ((0, beats), (1, downbeats)):
        for t in times:
            a = int(round((t - t0) * fps))
            for d, v in ((-1, 0.5), (0, 1.0), (1, 0.5)):
                if 0 <= a + d < n_frames:
                    y[a + d, col] = max(y[a + d, col], v)
    return y


class BeatTracker(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(2 * N_KEYS, 2 * hidden), nn.ReLU(), nn.Dropout(0.2))
        self.rnn = nn.GRU(2 * hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.out = nn.Linear(2 * hidden, 2)

    def forward(self, x):                      # (b, t, 176) -> (b, t, 2) logits: beat, downbeat
        h, _ = self.rnn(self.inp(x))
        return self.out(h)


def load_tracker(path="checkpoints/beats.pt", device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = BeatTracker(ck.get("hidden", 128)); m.load_state_dict(ck["model"])
    return m.to(device).eval()


@torch.no_grad()
def activations(model, notes, fps=FPS, device=None):
    """-> (frames, 2) beat / downbeat probabilities for a whole performance."""
    device = device or next(model.parameters()).device
    notes = sorted(notes)
    T = int((max(e for _, e, _ in notes) + 1.0) * fps)
    x = torch.tensor(note_features(notes, 0.0, T, fps), device=device).unsqueeze(0).contiguous()
    with torch.no_grad():
        try:
            out = model(x)
        except RuntimeError:                 # cuDNN refuses some very long sequences
            with torch.backends.cudnn.flags(enabled=False):
                out = model(x)
    return torch.sigmoid(out[0]).cpu().numpy()


def decode_beats(act, fps=FPS, thr=0.3):
    """Beat activation -> beat times: peaks above thr, at most one per 1/4 of the
    typical gap between beats, and a beat put back into any gap that is about twice
    (or three times) as long as the gaps around it."""
    a = act
    peaks = [t for t in range(1, len(a) - 1) if a[t] > thr and a[t] >= a[t - 1] and a[t] > a[t + 1]]
    if len(peaks) < 3:
        return np.array(peaks, float) / fps
    ibi = np.median(np.diff(peaks))
    kept = [peaks[0]]
    for t in peaks[1:]:
        if t - kept[-1] < 0.4 * ibi:
            if a[t] > a[kept[-1]]:
                kept[-1] = t
        else:
            kept.append(t)
    out = [kept[0]]
    for i, t in enumerate(kept[1:], 1):
        gap = t - out[-1]
        local = np.median(np.diff(kept[max(0, i - 8):i + 8])) if len(kept) > 2 else ibi
        n = int(round(gap / local))
        if n >= 2 and abs(gap / n - local) < 0.25 * local:
            out += [out[-1] + gap * j / n for j in range(1, n)]
        out.append(t)
    return np.array(out, float) / fps


def decode_beats_dp(act, fps=FPS, bias=0.2, lam=4.0, min_gap=0.2, max_gap=2.4, max_change=0.25,
                    span=None, jump=8.0):
    """Beat activation -> beat times, by dynamic programming over (time, beat length).

    A path of beats earns act - bias at each beat (so only likely frames pay off) and
    pays lam * log(new gap / previous gap)^2 whenever the gap between beats changes, so
    the tempo may drift (rubato) but not jump; gaps change by at most max_change per
    beat. This fills in beats where the music gives no clear cue (a held chord) and
    ignores stray peaks between beats.

    span=(first, last) in seconds (the first and last note): the path must start within
    max_gap of `first` and end within max_gap of `last`, so it covers the whole piece.
    Without this, a piece where the model is unsure (activations mostly below bias)
    decodes to a handful of beats, because every extra beat costs. A gap change beyond
    max_change then costs `jump` more instead of being impossible, so a sudden tempo
    change (Largo -> Allegro) does not cut the path.
    """
    a = act - bias
    T = len(a)
    gaps = np.arange(max(int(min_gap * fps), 2), int(max_gap * fps) + 1)
    D = len(gaps)
    if D == 0 or T == 0:
        return np.array([])
    lg = np.log(gaps)
    pen = lam * (lg[:, None] - lg[None, :]) ** 2                   # [new gap, previous gap]
    far = np.abs(lg[:, None] - lg[None, :]) > np.log(1 + max_change)
    pen[far] = np.inf if span is None else pen[far] + jump
    may_start = np.ones(T, bool)
    if span is not None:
        may_start[:] = False
        may_start[max(int(span[0] * fps) - 2, 0):int((span[0] + max_gap) * fps) + 1] = True
    S = np.full((T, D), -np.inf)
    back = np.full((T, D), -1, dtype=np.int64)
    for t in range(T):
        prev_t = t - gaps                                          # where the previous beat was, per gap
        ok = prev_t >= 0
        if may_start[t]:
            S[t] = a[t]                                            # a path may start here
        if ok.any():
            cand = S[prev_t[ok]] - pen[ok]                         # (gaps ok, previous gaps)
            j = np.argmax(cand, axis=1)
            best = cand[np.arange(len(j)), j] + a[t]
            better = best > S[t, ok]
            idx = np.where(ok)[0][better]
            S[t, idx] = best[better]
            back[t, idx] = j[better]
    # end at the best beat in the last max_gap seconds
    last = T if span is None else min(int(span[1] * fps) + 1, T)
    tail = max(last - int(max_gap * fps), 0)
    if not np.isfinite(S[tail:last]).any():
        return np.array([])
    t, d = np.unravel_index(np.argmax(S[tail:last]), S[tail:last].shape)
    t += tail
    beats = []
    while t >= 0 and d >= 0:
        beats.append(t)
        pd = back[t, d]
        if pd < 0:
            break
        t, d = t - gaps[d], pd
    return np.array(beats[::-1], float) / fps


def bar_positions(act_db, beat_times, beats_per_bar, fps=FPS, slip=2.0):
    """Where in the bar each beat falls (0 = bar start), tracked beat by beat (Viterbi).

    Normally each beat moves one step through the bar. A step that skips a beat or
    stays put costs `slip` (in log-probability units): this lets the bar count recover
    when the beat tracker missed or added a beat, instead of putting every later bar
    line on the wrong beat. A beat scores log p(downbeat) if it is at position 0 and
    log(1 - p) otherwise.
    """
    n = beats_per_bar
    v = np.clip(np.array([act_db[min(int(round(t * fps)), len(act_db) - 1)] for t in beat_times]), 1e-4, 1 - 1e-4)
    emit = np.stack([np.log(v) if ph == 0 else np.log(1 - v) for ph in range(n)], 1)   # (beats, n)
    trans = np.full((n, n), -slip)                         # [from, to]
    for ph in range(n):
        trans[ph, (ph + 1) % n] = 0.0
    S = emit[0].copy()
    back = np.zeros((len(v), n), int)
    for i in range(1, len(v)):
        cand = S[:, None] + trans
        back[i] = np.argmax(cand, 0)
        S = cand[back[i], np.arange(n)] + emit[i]
    ph = [int(np.argmax(S))]
    for i in range(len(v) - 1, 0, -1):
        ph.append(back[i][ph[-1]])
    return np.array(ph[::-1])


def beats_per_bar(act_db, beat_times, options=(2, 3, 4), fps=FPS):
    """How many beats in a bar: for each option, group the beats into bars at the best
    starting beat, and measure how much more likely the bar starts are to be downbeats
    than the other beats. The option with the clearest bar starts wins."""
    v = np.array([act_db[min(int(round(t * fps)), len(act_db) - 1)] for t in beat_times])
    best = None
    for n in options:
        for ph in range(n):
            on = v[ph::n]
            off = np.delete(v, np.arange(ph, len(v), n))
            if len(on) and len(off):
                c = on.mean() - off.mean()
                if best is None or c > best[0]:
                    best = (c, n)
    return best[1] if best else 4


def downbeat_phase(act_db, beat_times, beats_per_bar, fps=FPS):
    """Which beat (0 .. beats_per_bar-1) starts the bars: the phase whose beats have the
    highest average downbeat probability."""
    v = np.array([act_db[min(int(round(t * fps)), len(act_db) - 1)] for t in beat_times])
    return int(np.argmax([v[ph::beats_per_bar].mean() if len(v[ph::beats_per_bar]) else 0
                          for ph in range(beats_per_bar)]))
