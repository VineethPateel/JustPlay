"""Audio -> sheet music, scored against the real score (ASAP pieces with MAESTRO audio).

Usage: python scripts/eval_audio_notation.py                 (validation pieces)
       python scripts/eval_audio_notation.py --split test    (once, at the end)
       python scripts/eval_audio_notation.py --cache cache_phone/asap_audio --ckpt checkpoints/of_phone2.pt
                                                             (phone-like audio, phone fine-tuned model)
       python scripts/eval_audio_notation.py --no-hint       (no tempo given: fully automatic tempo)
The recording goes through the transcriber (checkpoints/of_full.pt, as in
transcribe.py), then through the notation stage with the trained beat tracker; the
time signature comes from ASAP (as if the player said it), the tempo hint is the
piece's typical (median) tempo rounded to 10 bpm (as if the player said "about 90"), the key
is estimated. Only recordings whose MAESTRO split matches --split are used, so the
transcriber never trained on them.

Also reported, for the same performances: the score from the performance's own
MIDI (perfect notes), so the cost of transcription errors is visible.
"""
import argparse, csv, sys, time, warnings
from pathlib import Path
import numpy as np, torch, mir_eval
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay.models import load_checkpoint
from justplay.evaluate import decode, roll_to_notes
from justplay import features as F
from justplay.notation import quantize
from justplay.beats import beat_grid, beat_unit
from justplay.beat_model import load_tracker
from justplay.score_eval import (asap_performances, load_piece, oracle_setup, score_piece,
                                 best_shift, placed_local, typical_bpm)

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="validation")
ap.add_argument("--tracker", default="checkpoints/beats_big.pt")
ap.add_argument("--cache", nargs="+", default=["cache/asap_audio", "cache"],
                help="spectrogram caches to look in (see scripts/download_asap_audio.py)")
ap.add_argument("--ckpt", default="checkpoints/of_full.pt", help="transcription model")
ap.add_argument("--no-hint", action="store_true", help="no tempo from the player: the tracker picks the tempo level")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
model, ck = load_checkpoint(args.ckpt, dev)
tracker = load_tracker(args.tracker, dev)


@torch.no_grad()
def transcribe_spec(spec):
    x = torch.tensor((np.asarray(spec, dtype=np.float32) - ck["mu"]) / ck["sd"], device=dev)
    fr, on = [], []
    for i in range(0, len(x), 3000):
        o = model(x[i:i + 3000].unsqueeze(0))
        fr.append(torch.sigmoid(o["frame"][0]).cpu().numpy()); on.append(torch.sigmoid(o["onset"][0]).cpu().numpy())
    roll = decode(np.concatenate(fr), np.concatenate(on), 0.3, 0.5, rescue=0.9)
    iv, hz = roll_to_notes(roll)
    pitches = np.round(69 + 12 * np.log2(hz / 440.0)).astype(int) if len(hz) else []
    return sorted((float(a), float(b), int(p)) for (a, b), p in zip(iv, pitches))


def sync_offset(est, ref, guess, span=5.0):
    """ASAP's MIDI is cut from the MAESTRO recording at `start`, but that number can be a
    second or so off for the audio. Find the clock offset (within span s of the guess)
    that best lines up the transcribed notes with the performance MIDI over the first
    60 s. This only syncs the clocks for scoring; the notation never sees it."""
    hz = lambda q: 440 * 2 ** ((np.asarray(q) - 69) / 12)
    est, ref = np.array(est), np.array(ref)
    rr = ref[ref[:, 0] < 60]
    best = (-1, guess)
    for off in np.arange(guess - span, guess + span, 0.02):
        m = est[(est[:, 0] >= off) & (est[:, 0] < off + 60)]
        if len(m):
            f = mir_eval.transcription.precision_recall_f1_overlap(
                rr[:, :2], hz(rr[:, 2]), m[:, :2] - off, hz(m[:, 2]), offset_ratio=None)[2]
            best = max(best, (f, off))
    return best[1]


def notate(notes, piece, bpm):
    beat_q = beat_unit(piece["time_sig"])[0]
    hint = None if args.no_hint else round(typical_bpm(piece) / 10) * 10 / beat_q
    bt, bq, bar_q = beat_grid(notes, piece["time_sig"], hint, tracker=tracker)
    rec = []
    quantize(notes, bpm, 24, records=rec, beats=(bt, bq))
    shift = best_shift(rec, piece, bar_q, 24)
    res = score_piece(rec, piece, shift, bar_q, 24)
    return {"placed": res.pop("placed"), "placed_local": placed_local(rec, piece, bar_q, 24), **res}


rows = [r for r in asap_performances(args.split) if r["maestro_audio_performance"]]
results, t0 = [], time.time()
for r in rows:
    stem = Path(r["maestro_audio_performance"]).stem
    spec_path = next((Path(c) / args.split / f"{stem}.spec.npy" for c in args.cache
                      if (Path(c) / args.split / f"{stem}.spec.npy").exists()), None)
    if spec_path is None:
        continue
    piece = load_piece(r)
    bpm, *_ = oracle_setup(piece)
    est = transcribe_spec(np.load(spec_path, mmap_mode="r"))
    start = sync_offset(est, piece["notes"], float(r["start"] or 0))
    length = piece["notes"][-1][1] + 1.0
    notes = [(s - start, e - start, p) for s, e, p in est if start - 0.5 <= s < start + length]
    results.append((r["midi_performance"], notate(notes, piece, bpm), notate(piece["notes"], piece, bpm)))
    print(f"  {r['midi_performance']}: placed_local audio {results[-1][1]['placed_local']:.3f} "
          f"/ perfect notes {results[-1][2]['placed_local']:.3f}", flush=True)

print(f"\n{len(results)} performances with audio ({args.split}), {time.time()-t0:.0f}s")
print(f"  {'':14s} {'from audio':>10s} {'from MIDI':>10s} {'real score':>10s}")
for k in results[0][1]:
    if k.startswith("ref_"):
        continue
    a = np.mean([x[1][k] for x in results]); m = np.mean([x[2][k] for x in results])
    ref = f"{np.mean([x[1]['ref_' + k] for x in results]):10.3f}" if "ref_" + k in results[0][1] else ""
    print(f"  {k:14s} {a:10.3f} {m:10.3f} {ref}")
