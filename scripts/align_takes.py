"""Line up phone recordings with the keyboard's own MIDI of the same take, and score the
transcriber on them.

Usage: python scripts/align_takes.py recordings/unsorted          (find which MIDI takes each audio file holds)
       python scripts/align_takes.py recordings/test --by-time    (pair by file times only)
       python scripts/align_takes.py --audio a.m4a --midi take_20261207_101500.mid
Each take is recorded twice at once: the phone's audio (m4a/wav/mp3) and the keyboard's MIDI
(scripts/record_midi.py, take_YYYYmmdd_HHMMSS.mid, named by its start time). A take starts with
a firm middle C, then a few seconds of silence, then the music.

Pairing by content (folder mode, default): every audio file is transcribed; every MIDI take is
placed in every audio file at its best offsets (cross-correlation of same-pitch onsets over the
whole range, then the refinement below) and scored by note F1 inside the span it covers. Takes
go to their best place, best pairs first; a pair needs F1 >= --min-f1 and a lead of --margin
over the take's runner-up place, else file times break the tie or it is reported unpaired. One
audio file may hold several takes (they must not overlap): it is cut into
<folder>/paired/<audio>_<take>.wav clips, halfway between takes. Unpaired files are listed.
--by-time: each audio file goes with the MIDI take whose start time is closest to the audio's
start (file modified time minus its length), within --max-apart seconds.
Alignment: the transcriber's notes (no filters) vs the MIDI notes.
 1. coarse offset: the first middle C (C4) in both (else the first note), then the offset
    within +-5 s of it (20 ms steps) that lines up the most notes (same pitch, 40 ms)
 2. refine: the offset (+-50 ms, 5 ms steps) that lines up the most notes (same pitch, 25 ms)
 3. drift: a straight-line fit audio time = rate * MIDI time + offset over the matched notes
    (the phone's and the computer's clocks run at slightly different speeds), refit twice
Writes <audio>_aligned.mid (the keyboard MIDI on the audio's clock, pedal included) next to
the audio, and pairs.csv in the folder (audio, midi, offset, rate, residual, matched).

Report per take: note precision / recall / F1 (onset within 50 ms, same pitch) of the
transcription against the aligned MIDI, raw and with the phone filters of transcribe.py,
and what the extra notes are: low thumps (below C3, at most 2 frames), octave ghosts (an
octave above a played note starting together) and other.
"""
import argparse, csv, re, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import pretty_midi
import mir_eval
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay import features as F
from justplay import transcriber

AUDIO_EXT = (".m4a", ".wav", ".mp3", ".flac", ".aac")
SETTINGS = {"raw": {}, "min-frames 2": dict(min_frames=2),
            "min-pitch 55 no-octaves": dict(min_pitch=55, no_octaves=True),
            "all three": dict(min_frames=2, min_pitch=55, no_octaves=True)}


def midi_start(path):
    m = re.search(r"take_(\d{8}_\d{6})", Path(path).name)
    return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S").timestamp() if m else None


def pair_folder(folder, max_apart):
    audios = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in AUDIO_EXT)
    midis = [(midi_start(p), p) for p in Path(folder).glob("take_*.mid") if midi_start(p)]
    pairs, used = [], set()
    for a in audios:
        start = a.stat().st_mtime - len(F.load_audio(str(a))) / F.SR
        best = min(((abs(t - start), m) for t, m in midis if m not in used), default=None)
        if best and best[0] <= max_apart:
            used.add(best[1]); pairs.append((a, best[1]))
        else:
            print(f"  {a.name}: no MIDI take within {max_apart:g} s (nearest {best[0]:.0f} s)" if best
                  else f"  {a.name}: no MIDI takes")
    return pairs


def offset_peaks(est, ref, k=3, step=0.02, apart=2.0):
    """Onset cross-correlation over the whole range: a histogram of (audio onset - MIDI onset)
    over every same-pitch pair; returns the k best offsets at least `apart` s from each other."""
    eo, ep = np.array([n[0] for n in est]), np.array([n[2] for n in est])
    ro, rp = np.array([n[0] for n in ref]), np.array([n[2] for n in ref])
    lo, hi = eo.min() - ro.max() - 1, eo.max() - ro.min() + 1
    votes = np.zeros(int((hi - lo) / step) + 1)
    for p in np.unique(rp):
        e, r = eo[ep == p], ro[rp == p]
        if len(e):
            d = ((e[:, None] - r[None, :]).ravel() - lo) / step
            np.add.at(votes, np.round(d).astype(int), 1.0)
    votes = np.convolve(votes, np.ones(3), "same")            # +-1 bin: onsets within ~30 ms
    peaks = []
    for i in np.argsort(-votes):
        if votes[i] <= 0 or len(peaks) == k:
            break
        if all(abs(i - j) * step >= apart for j in peaks):
            peaks.append(i)
    return [lo + i * step for i in peaks]


def match_take(est, ref):
    """Best placement of one MIDI take inside one transcription: [(f1, rate, offset, residual,
    matched, (start, end) in audio s)] for each candidate offset, best first. F1 counts only the
    transcribed notes inside the take's span, so one phone file may hold several takes."""
    out = []
    for off0 in offset_peaks(est, ref):
        rate, off, resid, n = align(est, ref, off0, search=0.1)
        span = (rate * ref[0][0] + off, rate * max(e for _, e, _ in ref) + off)
        inside = [x for x in est if span[0] - 0.5 <= x[0] <= span[1] + 0.5]
        moved = [(rate * s + off, rate * e + off, p) for s, e, p in ref]
        out.append((prf(inside, moved)[2], rate, off, resid, n, span))
    return sorted(out, key=lambda c: -c[0])


def pair_by_content(folder, model, ck, dev, min_f1=0.5, margin=0.1):
    """Pair every audio file in `folder` with the MIDI takes it contains, by what was played.
    Each MIDI take goes to its best (audio, offset) by note F1 (greedy, best pairs first: one
    take per MIDI file, takes in one audio file must not overlap); accepted only if F1 >= min_f1
    and at least `margin` above its runner-up placement (another file or another offset).
    Ties within the margin are broken by file times (take_YYYYmmdd_HHMMSS name vs audio modified
    time minus length) when those agree. Returns [(audio, midi, rate, offset, span, f1, runner_up)]."""
    folder = Path(folder)
    audios = sorted(p for p in folder.iterdir() if p.suffix.lower() in AUDIO_EXT)
    midis = sorted(p for p in folder.glob("*.mid") if not p.stem.endswith("_aligned"))
    est, start = {}, {}
    for a in audios:
        audio = F.load_audio(str(a))
        est[a] = transcriber.to_notes(*transcriber.probabilities(audio, model, ck, dev))
        start[a] = a.stat().st_mtime - len(audio) / F.SR
    cands = {}
    for m in midis:
        ref = midi_notes(pretty_midi.PrettyMIDI(str(m)))
        if len(ref) < 10:
            print(f"  {m.name}: only {len(ref)} notes, skipped"); continue
        cands[m] = sorted(((c, a) for a in audios if len(est[a]) >= 10 for c in match_take(est[a], ref)),
                          key=lambda x: -x[0][0])
    def runner_up(m, a, off):
        return max([c[0] for c, b in cands[m] if b != a or abs(c[2] - off) > 1.0], default=0.0)
    order = sorted(((c[0], m, a, c) for m in cands for c, a in cands[m][:1]), key=lambda x: -x[0])
    taken, pairs = {a: [] for a in audios}, []
    for f1, m, a, c in order:
        ru = runner_up(m, a, c[2])
        note = ""
        if f1 < min_f1:
            print(f"  {m.name}: not paired, best F1 {f1:.2f} ({a.name}) < {min_f1}"); continue
        if f1 - ru < margin:
            t = midi_start(m)
            close = t is not None and min(audios, key=lambda b: abs(start[b] - t)) == a
            if not close:
                print(f"  {m.name}: ambiguous, F1 {f1:.2f} ({a.name}) vs runner-up {ru:.2f}; not paired"); continue
            note = " (ambiguous by content; file times agree)"
        if any(min(c[5][1], s[1]) - max(c[5][0], s[0]) > 1.0 for s in taken[a]):
            print(f"  {m.name}: its best place in {a.name} overlaps a better take; not paired"); continue
        taken[a].append(c[5]); pairs.append((a, m, c[1], c[2], c[5], f1, ru))
        print(f"  {a.name} {c[5][0]:7.1f}-{c[5][1]:7.1f} s  <-  {m.name}  F1 {f1:.3f} (runner-up {ru:.3f}){note}")
    for a in audios:
        if not taken[a]:
            print(f"  {a.name}: no MIDI take found in it")
    return sorted(pairs, key=lambda p: (p[0].name, p[4][0]))


def split_takes(pairs, out_dir):
    """Write one clip per take (audio cut halfway between takes, at most 1 s before/after) and the
    keyboard MIDI on the clip's clock. A file holding one take is not cut: its MIDI is written as
    <audio>_aligned.mid next to it. Returns [(clip audio, aligned MIDI, audio, midi, rate, offset)]."""
    import soundfile as sf
    out, by_audio = [], {}
    for p in pairs:
        by_audio.setdefault(p[0], []).append(p)
    for a, ps in by_audio.items():
        if len(ps) == 1:
            _, m, rate, off, *_ = ps[0]
            mid = a.with_name(a.stem + "_aligned.mid")
            write_aligned(pretty_midi.PrettyMIDI(str(m)), rate, off, mid)
            out.append((a, mid, a, m, rate, off)); continue
        audio = F.load_audio(str(a)); dur = len(audio) / F.SR
        out_dir.mkdir(exist_ok=True)
        for i, (_, m, rate, off, span, *_) in enumerate(ps):
            prev_end = ps[i - 1][4][1] if i else -np.inf
            next_start = ps[i + 1][4][0] if i + 1 < len(ps) else np.inf
            t0 = max(span[0] - 1.0, (prev_end + span[0]) / 2, 0.0)
            t1 = min(span[1] + 1.0, (span[1] + next_start) / 2, dur)
            clip = out_dir / f"{a.stem}_{m.stem}.wav"
            sf.write(str(clip), audio[int(t0 * F.SR):int(t1 * F.SR)], F.SR)
            mid = clip.with_name(clip.stem + "_aligned.mid")
            write_aligned(pretty_midi.PrettyMIDI(str(m)), rate, off - t0, mid)
            out.append((clip, mid, a, m, rate, off))
    return out


def midi_notes(pm):
    return sorted((n.start, n.end, n.pitch) for i in pm.instruments for n in i.notes)


def n_matched(est_on, est_p, ref_on, ref_p, tol):
    """How many reference onsets have an estimated onset of the same pitch within tol."""
    n = 0
    for p in np.unique(ref_p):
        e = np.sort(est_on[est_p == p])
        if len(e) == 0:
            continue
        r = ref_on[ref_p == p]
        k = np.clip(np.searchsorted(e, r), 1, len(e) - 1) if len(e) > 1 else np.zeros(len(r), int)
        d = np.minimum(np.abs(e[k] - r), np.abs(e[np.maximum(k - 1, 0)] - r))
        n += int((d <= tol).sum())
    return n


def pairs_of(est_on, est_p, ref_on, ref_p, tol):
    """(ref onset, est onset) for each ref note with a same-pitch est onset within tol."""
    out = []
    for p in np.unique(ref_p):
        e = np.sort(est_on[est_p == p])
        for r in ref_on[ref_p == p]:
            if len(e):
                j = np.argmin(np.abs(e - r))
                if abs(e[j] - r) <= tol:
                    out.append((r, e[j]))
    return np.array(out).reshape(-1, 2)


def align(est, ref, off0=None, search=5.0):
    """est, ref: [(start, end, pitch)] -> (rate, offset, median |residual| s, matched notes);
    audio time = rate * MIDI time + offset. off0: a first guess (default: the middle C cue)."""
    eo, ep = np.array([n[0] for n in est]), np.array([n[2] for n in est])
    ro, rp = np.array([n[0] for n in ref]), np.array([n[2] for n in ref])
    if off0 is None:
        c_e, c_r = eo[ep == 60], ro[rp == 60]
        off0 = (c_e[0] - c_r[0]) if len(c_e) and len(c_r) else eo.min() - ro.min()
    # the cue can be missed or a ghost can come first: search +-5 s around it at 20 ms, then refine
    wide = np.arange(off0 - search, off0 + search + 1e-4, 0.02)
    off0 = wide[int(np.argmax([n_matched(eo, ep, ro + o, rp, 0.04) for o in wide]))]
    offs = np.arange(off0 - 0.05, off0 + 0.0501, 0.005)
    off = offs[int(np.argmax([n_matched(eo, ep, ro + o, rp, 0.025) for o in offs]))]
    rate = 1.0
    for tol in (0.05, 0.035):
        pr = pairs_of(eo, ep, rate * ro + off, rp, tol)
        if len(pr) < 10:
            break
        src = (pr[:, 0] - off) / rate                      # back to MIDI time
        rate, off = np.polyfit(src, pr[:, 1], 1)
    pr = pairs_of(eo, ep, rate * ro + off, rp, 0.05)
    resid = float(np.median(np.abs(pr[:, 1] - pr[:, 0]))) if len(pr) else float("nan")
    return float(rate), float(off), resid, len(pr)


def write_aligned(pm, rate, off, path):
    out = pretty_midi.PrettyMIDI()
    for ins in pm.instruments:
        new = pretty_midi.Instrument(program=ins.program, is_drum=ins.is_drum, name=ins.name)
        new.notes = [pretty_midi.Note(n.velocity, n.pitch, rate * n.start + off, rate * n.end + off)
                     for n in ins.notes if rate * n.start + off >= 0]
        new.control_changes = [pretty_midi.ControlChange(c.number, c.value, max(rate * c.time + off, 0))
                               for c in ins.control_changes]
        out.instruments.append(new)
    out.write(str(path))


def prf(est, ref):
    hz = lambda ps: 440 * 2 ** ((np.asarray(ps, float) - 69) / 12)
    if not est or not ref:
        return 0.0, 0.0, 0.0, []
    ei = np.array([[s, max(e, s + 0.01)] for s, e, _ in est]); ri = np.array([[s, max(e, s + 0.01)] for s, e, _ in ref])
    m = mir_eval.transcription.match_notes(ri, hz([p for *_, p in ref]), ei, hz([p for *_, p in est]),
                                           offset_ratio=None)
    tp = len(m)
    hit = {j for _, j in m}
    extra = [est[j] for j in range(len(est)) if j not in hit]
    p, r = tp / len(est), tp / len(ref)
    return p, r, 2 * p * r / max(p + r, 1e-9), extra


def ghost_types(extra, ref):
    ro = np.array([n[0] for n in ref]); rp = np.array([n[2] for n in ref])
    kinds = {"low thump": 0, "octave": 0, "other": 0}
    for s, e, p in extra:
        if p < 48 and e - s <= 2 * F.FRAME_SEC + 1e-6:
            kinds["low thump"] += 1
        elif np.any((rp == p - 12) & (np.abs(ro - s) <= 0.05)):
            kinds["octave"] += 1
        else:
            kinds["other"] += 1
    return kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--audio"); ap.add_argument("--midi")
    ap.add_argument("--by-time", action="store_true", help="pair by file times only (old way) instead of by content")
    ap.add_argument("--max-apart", type=float, default=600, help="--by-time: seconds between audio and MIDI start to pair them")
    ap.add_argument("--min-f1", type=float, default=0.5, help="content pairing: lowest note F1 to accept a pair")
    ap.add_argument("--margin", type=float, default=0.1, help="content pairing: F1 lead needed over the runner-up")
    args = ap.parse_args()
    model, ck, dev = transcriber.load()
    info = {}
    if args.audio and args.midi:
        pairs, folder = [(Path(args.audio), Path(args.midi))], Path(args.audio).parent
    elif args.by_time:
        folder = Path(args.folder); pairs = pair_folder(folder, args.max_apart)
    else:
        folder = Path(args.folder)
        print(f"pairing by content in {folder}:")
        found = pair_by_content(folder, model, ck, dev, args.min_f1, args.margin)
        info = {(a, m): (f1, ru, span) for a, m, _, _, span, f1, ru in found}
        pairs = []
        for clip, mid, a, m, rate, off in split_takes(found, folder / "paired"):
            pairs.append((clip, m)); info[(clip, m)] = info[(a, m)] + (a, mid)
    rows = []
    for a, m in pairs:
        audio = F.load_audio(str(a))
        fp, op = transcriber.probabilities(audio, model, ck, dev)
        est = transcriber.to_notes(fp, op)
        if (a, m) in info:      # content pairing: start from its placement (MIDI already on the clip's clock)
            pm = pretty_midi.PrettyMIDI(str(info[(a, m)][4]))
            rate, off, resid, n = align(est, midi_notes(pm), 0.0, search=0.2)
        else:
            pm = pretty_midi.PrettyMIDI(str(m))
            rate, off, resid, n = align(est, midi_notes(pm))
        out = a.with_name(a.stem + "_aligned.mid")
        write_aligned(pm, rate, off, out)
        ref = midi_notes(pretty_midi.PrettyMIDI(str(out)))
        print(f"\n{a.name} + {m.name}: {'refined ' if (a, m) in info else ''}offset {off:+.3f} s, rate {rate:.6f} "
              f"({(rate - 1) * 1e6:+.0f} ppm), median |residual| {resid * 1000:.1f} ms over {n} notes")
        print(f"  {'setting':26s} {'notes':>5s} {'P':>6s} {'R':>6s} {'F1':>6s}  extra notes: thump / octave / other")
        for name, kw in SETTINGS.items():
            e = transcriber.to_notes(fp, op, **kw)
            p, r, f, extra = prf(e, ref)
            g = ghost_types(extra, ref)
            print(f"  {name:26s} {len(e):5d} {p:6.3f} {r:6.3f} {f:6.3f}  {g['low thump']:4d} / {g['octave']:4d} / {g['other']:4d}")
        f1, ru, span, src, _ = info.get((a, m), (None, None, (None, None), a, None))
        rows.append(dict(audio=a.name, midi=m.name, source_audio=src.name,
                         span_start=None if span[0] is None else round(span[0], 2),
                         span_end=None if span[1] is None else round(span[1], 2),
                         pair_f1=None if f1 is None else round(f1, 3),
                         runner_up_f1=None if ru is None else round(ru, 3),
                         offset=round(off, 4), rate=round(rate, 7),
                         residual_ms=round(resid * 1000, 1), matched=n, ref_notes=len(ref)))
    if rows:
        with open(folder / "pairs.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        print(f"\n{len(rows)} takes -> {folder / 'pairs.csv'}")


if __name__ == "__main__":
    main()
