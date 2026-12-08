"""Transcribe a piano recording to MIDI.

Usage: python scripts/transcribe.py my_recording.wav
       python scripts/transcribe.py my_recording.m4a --min-pitch 55   (right hand only: ignore notes below G3)
Writes <audio>.mid (velocity = the model's confidence in each note, 1-127) and <audio>.notes.csv
(start, end, pitch, onset and frame confidence). Works on wav/flac/mp3/m4a. Uses checkpoints/<model><tag>.pt. Default: of_phone2, of_full fine-tuned
with simulated phone recordings (MAESTRO validation note F1: phone-like 0.821 -> 0.886, clean 0.9475 ->
0.9436); --tag _full for the studio-only model.
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay import features as F
from justplay.models import load_checkpoint
from justplay.evaluate import decode, drop_short, drop_octave_ghosts
from justplay.midi_out import roll_to_midi
from justplay import transcriber
import pretty_midi

GHOSTS = (0.5, 0.7)      # fit on phone-like MAESTRO validation (logs/ghost_fit.log); 0 0 = off

ap = argparse.ArgumentParser()
ap.add_argument("audio")
ap.add_argument("--model", choices=["cnn", "crnn", "onset", "of"], default="of")
ap.add_argument("--out", default=None)
ap.add_argument("--tag", default="_phone2", help="checkpoint suffix: _phone2 (default) or _full")
ap.add_argument("--thr", type=float, default=0.3, help="frame threshold (0.3 = tuned on validation for of_full)")
ap.add_argument("--onset-thr", type=float, default=0.7, help="onset threshold; 0.7 = fit for phone recordings on the real validation takes (logs/fit_decode_9c.log: note F1 0.864 -> 0.882; clean MAESTRO validation 0.9415 -> 0.9366); 0.5 for studio audio")
ap.add_argument("--rescue", type=float, default=0.9, help="keep notes with onset probability above this even if the frame head misses them; 1 = off")
ap.add_argument("--min-pitch", type=int, default=21, help="ignore notes below this MIDI pitch (55 = G3, for right-hand-only playing)")
ap.add_argument("--max-pitch", type=int, default=108)
ap.add_argument("--min-frames", type=int, default=1, help="drop notes shorter than this many 32 ms frames; 1 = keep all (default: with of_full, 2 costs ~1 F1 point on MAESTRO validation and deletes staccato notes)")
ap.add_argument("--no-octaves", action="store_true", help="drop a note that starts together with the same note an octave below (overtone ghosts); only for music without octaves")
ap.add_argument("--no-normalize", action="store_true", help="skip peak-normalizing the loudness")
ap.add_argument("--ghosts", type=float, nargs=2, default=GHOSTS, metavar=("K_UP", "K_LOW"),
                help="drop overtone / low ghost notes much less certain than the note they ride on "
                     "(transcriber.drop_relative_ghosts); 0 0 = off")
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
model, ck = load_checkpoint(f"checkpoints/{args.model}{args.tag}.pt", dev)

audio = F.load_audio(args.audio)
if not args.no_normalize and np.abs(audio).max() > 0:
    audio = audio / np.abs(audio).max() * 0.9
spec = F.log_mel(audio)
x = torch.tensor((spec - ck["mu"]) / ck["sd"], dtype=torch.float32, device=dev)

fr, on = [], []
with torch.no_grad():
    for i in range(0, len(x), 3000):
        out = model(x[i:i + 3000].unsqueeze(0))
        fr.append(torch.sigmoid(out["frame"][0]).cpu().numpy())
        if "onset" in out:
            on.append(torch.sigmoid(out["onset"][0]).cpu().numpy())
fr, on = np.concatenate(fr), (np.concatenate(on) if on else None)
out = args.out or str(Path(args.audio).with_suffix(".mid"))
if on is None:                                   # frame-only models: no confidence, fixed velocity
    roll = drop_short(decode(fr, None, args.thr), args.min_frames)
    roll[:, :max(args.min_pitch - F.LOWEST_PITCH, 0)] = 0
    roll[:, args.max_pitch - F.LOWEST_PITCH + 1:] = 0
    n = roll_to_midi(drop_octave_ghosts(roll) if args.no_octaves else roll, out)
else:
    notes = transcriber.to_notes(fr, on, args.thr, args.onset_thr, args.rescue, args.min_frames, args.min_pitch,
                                 args.max_pitch, args.no_octaves, confidence=True,
                                 ghosts=tuple(args.ghosts) if any(args.ghosts) else None)
    pm = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(program=0)
    # velocity = the model's confidence that a note starts there (1-127), not loudness
    piano.notes = [pretty_midi.Note(int(round(1 + 126 * c)), p, s, e) for s, e, p, c, _ in notes]
    pm.instruments.append(piano)
    pm.write(out)
    with open(Path(out).with_suffix(".notes.csv"), "w") as f:
        f.write("start,end,pitch,onset_confidence,frame_confidence\n")
        for s, e, p, c, fc in notes:
            f.write(f"{s:.3f},{e:.3f},{p},{c:.3f},{fc:.3f}\n")
    n = len(notes)
print(f"{len(audio)/F.SR:.1f} s of audio -> {n} notes -> {out}")
