"""MIDI -> sheet music (MusicXML + SVG). Open the .musicxml in MuseScore Studio (File > Open)
or the .svg in a browser.

Usage: python scripts/to_score.py my_piece.mid
       python scripts/to_score.py my_piece.mid --time-sig 2/4 --bpm 94 --key a
By default the trained beat tracker (checkpoints/beats_big.pt) finds the beats and bar
lines, so nothing else is required; anything you do know helps:
--time-sig  e.g. 3/4, 6/8 (default: estimated)
--bpm       rough tempo in quarter notes per minute; keeps the tracker from locking
            onto half or double the beat (default: the tracker's choice)
--key       e.g. C, G, Bb, 'a' for A minor (default: estimated)
A take that starts with the recording sync cue (a lone middle C, then >= 1.5 s of silence) has
that note dropped; --keep-cue keeps it.

--no-tracker uses the older tempo follower instead (needs --bpm; --offset / --pickup /
--fixed-tempo / --split apply only there).
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay.notation import load_notes, strip_cue, quantize, build_score, render_svg, notes_to_score
from music21 import meter

ap = argparse.ArgumentParser()
ap.add_argument("midi")
ap.add_argument("--bpm", type=float, default=None)
ap.add_argument("--time-sig", default=None)
ap.add_argument("--key", default=None, help="e.g. C, G, Bb, 'a' for A minor (default: auto)")
ap.add_argument("--tracker", default="checkpoints/beats_big.pt")
ap.add_argument("--no-tracker", action="store_true")
ap.add_argument("--offset", type=float, default=None, help="(no-tracker) time in seconds of beat 1")
ap.add_argument("--pickup", type=float, default=0, help="(no-tracker) pickup bar length in quarter notes")
ap.add_argument("--fixed-tempo", action="store_true", help="(no-tracker) do not follow tempo changes")
ap.add_argument("--split", type=int, default=60, help="(no-tracker) hand split pitch")
ap.add_argument("--out", default=None)
ap.add_argument("--keep-cue", action="store_true", help="keep a leading lone middle C followed by >= 1.5 s of silence (the recording sync cue; dropped by default)")
ap.add_argument("--no-svg", action="store_true", help="skip the browser-viewable SVG")
args = ap.parse_args()

notes = load_notes(args.midi)
if not args.keep_cue:
    notes, cue = strip_cue(notes)
    if cue:
        print(f"  dropped the sync cue: middle C at {cue[0]:.2f} s (--keep-cue to keep it)")
out = args.out or str(Path(args.midi).with_suffix(".musicxml"))
title = Path(args.midi).stem
if not args.no_tracker and Path(args.tracker).exists():
    import torch
    from justplay.beat_model import load_tracker
    tracker = load_tracker(args.tracker, "cuda" if torch.cuda.is_available() else "cpu")
    score, info = notes_to_score(notes, args.time_sig, args.bpm, args.key, tracker, title)
    score.write("musicxml", fp=out)
    print(f"{len(notes)} notes -> {out}")
    pickup = f", pickup of {info['pickup']:g} quarter notes" if info["pickup"] else ""
    print(f"  {info['time_sig']}{'' if args.time_sig else ' (estimated)'}, about {info['bpm']:.0f} bpm, "
          f"key {info['key']}{'' if args.key else ' (estimated)'}{pickup}")
else:
    if args.bpm is None:
        sys.exit("no beat tracker found: give --bpm (or train one: python scripts/train_beats.py)")
    ts = args.time_sig or "4/4"
    offset = args.offset
    if args.pickup and offset is None:   # first note is `pickup` quarters before beat 1 of bar 1
        bar_q = meter.TimeSignature(ts).barDuration.quarterLength
        offset = notes[0][0] - (bar_q - args.pickup) * 60.0 / args.bpm
    hands, graces = quantize(notes, args.bpm, 4, offset, follow=not args.fixed_tempo, split=args.split,
                             hands_by="split")
    score, k = build_score(hands, args.bpm, 4, ts, args.key, title, graces, args.pickup)
    score.write("musicxml", fp=out)
    print(f"{len(notes)} notes, key {k}, {ts} at {args.bpm:.0f} bpm -> {out}")
if not args.no_svg:
    try:
        print("  picture:", ", ".join(render_svg(out, out.replace(".musicxml", ".svg"))), "(open in a browser)")
    except ImportError:
        print("  (pip install verovio to also get a picture)")
