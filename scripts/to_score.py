"""MIDI -> sheet music (MusicXML). Open the .musicxml in MuseScore Studio (free desktop app, File > Open) or the .svg in a browser.

Usage: python scripts/to_score.py piano_test.mid --bpm 100
       python scripts/to_score.py piano_test.mid --bpm 100 --time-sig 3/4 --key C --offset 1.73
--bpm       tempo you played at (a metronome helps; see README)
--offset    time in seconds where beat 1 is (default: the first note)
--grid      subdivisions per quarter note: 4 = sixteenths (default), 2 = eighths
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay.notation import load_notes, quantize, build_score, render_svg

ap = argparse.ArgumentParser()
ap.add_argument("midi")
ap.add_argument("--bpm", type=float, required=True)
ap.add_argument("--time-sig", default="4/4")
ap.add_argument("--key", default=None, help="e.g. C, G, Bb, 'a' for A minor (default: auto)")
ap.add_argument("--offset", type=float, default=None)
ap.add_argument("--grid", type=int, default=4)
ap.add_argument("--out", default=None)
ap.add_argument("--no-svg", action="store_true", help="skip the browser-viewable SVG")
args = ap.parse_args()

notes = load_notes(args.midi)
hands = quantize(notes, args.bpm, args.grid, args.offset)
score, k = build_score(hands, args.bpm, args.grid, args.time_sig, args.key, Path(args.midi).stem)
out = args.out or str(Path(args.midi).with_suffix(".musicxml"))
score.write("musicxml", fp=out)
print(f"{len(notes)} notes, key {k}, {args.time_sig} at {args.bpm:.0f} bpm -> {out}")
for name, label in (("rh", "right hand"), ("lh", "left hand")):
    print(f"  {label}: {len(hands[name])} events")
if not args.no_svg:
    try:
        print("  picture:", ", ".join(render_svg(out, out.replace(".musicxml", ".svg"))), "(open in a browser)")
    except ImportError:
        print("  (pip install verovio to also get a picture)")
