"""Score the notation stage against real scores (ASAP).

Usage: python scripts/eval_notation.py                        (validation pieces, our beat tracker)
       python scripts/eval_notation.py --beats oracle         (ASAP's annotated beats: the best case)
       python scripts/eval_notation.py --hint                 (tell the tracker the rough tempo, as --bpm does)
       python scripts/eval_notation.py --split test           (score the test pieces once, at the end)
       python scripts/eval_notation.py --hint --hint-scale 1.5   (a tempo hint 1.5x too fast)
       python scripts/eval_notation.py --set HINT_W=2      (try another setting of justplay.beats)
       python scripts/eval_notation.py --clip 15           (only the first 15 s of each performance)
       python scripts/eval_notation.py --est-ts learned    (time signature estimated, not from ASAP)
       python scripts/eval_notation.py --lint              (also count engraving problems in the built score)
       python scripts/eval_notation.py --show 5               (also list the 5 worst performances)
The performance's MIDI goes in; the time signature (and key) come from ASAP.

--beats follow   tempo follower from a starting tempo (the first version)
--beats oracle   ASAP's hand-annotated beats and bar lines
--beats track    librosa's beat tracker and a bar-line rule (src/justplay/beats.py)
--beats learned  our trained beat / downbeat tracker (src/justplay/beat_model.py)

placed_local re-lines up every 8 bars: how much of each passage reads right even
after a beat was missed earlier.

With follow/track our bar 1 may start anywhere relative to the score's, so the
written notes are lined up with the score by the shift (a whole number of bars,
counted from the score's first bar line) that matches the most notes. A wrong bar
line therefore counts as a wrong position.
"""
import argparse, sys, time, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay.notation import quantize, hands_to_score
from justplay.beats import beat_grid, beat_unit
from justplay.score_eval import (asap_performances, load_piece, oracle_setup, score_piece, match, typical_bpm,
                                 best_shift, placed_local, engraving_lint, clip_piece, garbage)

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="validation")
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--grid", type=int, default=24, help="units per quarter note (24 = 32nds and triplets)")
ap.add_argument("--beats", choices=["follow", "oracle", "track", "learned"], default="learned")
ap.add_argument("--tracker", default="checkpoints/beats_big.pt")
ap.add_argument("--hint", action="store_true", help="give the tracker the typical tempo, rounded to 10 bpm")
ap.add_argument("--hint-scale", type=float, default=1.0, help="multiply the hint (to test a wrong tempo from the player)")
ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                help="override a setting in justplay.beats (or notation.NAME=...), e.g. HINT_W=2 notation.LEGATO_FRAC=0.3")
ap.add_argument("--legato-gap", type=int, default=4, help="fill gaps up to this many 16ths before the next note")
ap.add_argument("--est-ts", choices=["learned", "rule"], default=None,
                help="estimate the time signature instead of taking ASAP's (reports how often it is right)")
ap.add_argument("--clip", type=float, default=None, help="score only the first S seconds of each performance")
ap.add_argument("--lint", action="store_true", help="also build the score and count engraving problems")
ap.add_argument("--show", type=int, default=0)
args = ap.parse_args()
import ast
from justplay import beats as _beats, notation as _notation
for kv in args.set:
    k, v = kv.split("=", 1)
    mod = _notation if k.startswith("notation.") else _beats
    k = k.removeprefix("notation.")
    if "." in k:                         # one entry of a dict setting, e.g. READ_W.shred=1
        k, sub = k.split(".", 1)
        assert sub in getattr(mod, k), kv
        getattr(mod, k)[sub] = ast.literal_eval(v)
        continue
    assert hasattr(mod, k), k
    setattr(mod, k, ast.literal_eval(v))


tracker = None
if args.beats == "learned":
    import torch
    from justplay.beat_model import load_tracker
    tracker = load_tracker(args.tracker, "cuda" if torch.cuda.is_available() else "cpu")

rows = asap_performances(args.split)[:args.limit]
results, t0 = [], time.time()
for row in rows:
    piece = load_piece(row)
    if args.clip:
        piece = clip_piece(piece, args.clip)
    if args.est_ts:
        from justplay.notation import estimate_time_sig
        true_ts = piece["time_sig"]
        piece["time_sig"] = estimate_time_sig(piece["notes"], tracker, args.est_ts)
    bpm, offset, unit0_q, bar_q = oracle_setup(piece, args.grid)
    rec = []
    if args.beats == "oracle":
        quantize(piece["notes"], bpm, args.grid, records=rec, beats=(piece["perf_beats"], piece["score_beats"]),
                 legato_gap=args.legato_gap)
        unit0_q = 0.0
    elif args.beats in ("track", "learned"):
        beat_q = beat_unit(piece["time_sig"])[0]
        bt, bq, bar_q = beat_grid(piece["notes"], piece["time_sig"], round(typical_bpm(piece) / 10) * 10 / beat_q * args.hint_scale if args.hint else None,
                                  tracker=tracker)
        hands, graces = quantize(piece["notes"], bpm, args.grid, records=rec, beats=(bt, bq),
                                 bar_u=int(round(bar_q * args.grid)), legato_gap=args.legato_gap)
        unit0_q = best_shift(rec, piece, bar_q, args.grid)
    else:
        quantize(piece["notes"], bpm, 4, offset, records=rec)
        rec = [(s, p, su * args.grid // 4, du * args.grid // 4, h, g) for s, p, su, du, h, g in rec]
        unit0_q = best_shift(rec, piece, bar_q, args.grid)
    res = score_piece(rec, piece, unit0_q, bar_q, args.grid)
    our_bar0 = piece["downbeats"][0] % bar_q if args.beats == "oracle" else 0.0
    res = {"placed": res.pop("placed"), "placed_local": placed_local(rec, piece, bar_q, args.grid, our_bar0), **res,
           "garbage": float(garbage(rec, args.grid))}
    if args.lint and args.beats in ("track", "learned"):
        sc = hands_to_score(hands, graces, bpm, args.grid, piece["time_sig"], bar_q, "C")[0]
        res.update({"lint_" + k: v for k, v in engraving_lint(sc, beat_unit(piece["time_sig"])[0]).items()})
    if args.est_ts:
        res["ts_exact"] = float(piece["time_sig"] == true_ts)
        res["ts_2/4~4/4"] = float(piece["time_sig"] == true_ts or {piece["time_sig"], true_ts} <= {"2/4", "4/4", "2/2"})
    results.append((row["midi_performance"], res))

keys = list(results[0][1])
print(f"{len(results)} performances ({args.split}{f', first {args.clip:g} s' if args.clip else ''}, beats: {args.beats}{f' + tempo hint x{args.hint_scale:g}' if args.hint else ''}{' ' + ' '.join(args.set) if args.set else ''}), "
      f"{time.time()-t0:.0f}s")
for k in keys:
    if not k.startswith("ref_"):
        theirs = np.mean([r["ref_" + k] for _, r in results]) if "ref_" + k in keys else None
        print(f"  {k:14s} {np.mean([r[k] for _, r in results]):.3f}" + (f"   real score: {theirs:.3f}" if theirs is not None else ""))
if args.show:
    print("worst by notes placed:")
    for name, r in sorted(results, key=lambda x: x[1]["placed"])[:args.show]:
        print(f"  {r['placed']:.2f} placed  {r['rhythm']:.2f} rhythm  {r['value']:.2f} value  {name}")
