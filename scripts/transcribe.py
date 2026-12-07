"""Transcribe a piano recording to MIDI.

Usage: python scripts/transcribe.py my_recording.wav
       python scripts/transcribe.py my_recording.m4a --min-pitch 55   (right hand only: ignore notes below G3)
Works on wav/flac/mp3/m4a. Uses checkpoints/<model><tag>.pt (default: of_full, the best model).
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay import features as F
from justplay.models import load_checkpoint
from justplay.evaluate import decode, drop_short, drop_octave_ghosts
from justplay.midi_out import roll_to_midi

ap = argparse.ArgumentParser()
ap.add_argument("audio")
ap.add_argument("--model", choices=["cnn", "crnn", "onset", "of"], default="of")
ap.add_argument("--out", default=None)
ap.add_argument("--tag", default="_full", help="checkpoint suffix, e.g. _full")
ap.add_argument("--thr", type=float, default=0.3, help="frame threshold (0.3 = tuned on validation for of_full)")
ap.add_argument("--onset-thr", type=float, default=0.5)
ap.add_argument("--rescue", type=float, default=0.9, help="keep notes with onset probability above this even if the frame head misses them; 1 = off")
ap.add_argument("--min-pitch", type=int, default=21, help="ignore notes below this MIDI pitch (55 = G3, for right-hand-only playing)")
ap.add_argument("--max-pitch", type=int, default=108)
ap.add_argument("--min-frames", type=int, default=1, help="drop notes shorter than this many 32 ms frames; 1 = keep all (default: with of_full, 2 costs ~1 F1 point on MAESTRO validation and deletes staccato notes)")
ap.add_argument("--no-octaves", action="store_true", help="drop a note that starts together with the same note an octave below (overtone ghosts); only for music without octaves")
ap.add_argument("--no-normalize", action="store_true", help="skip peak-normalizing the loudness")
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
roll = decode(np.concatenate(fr), np.concatenate(on) if on else None, args.thr, args.onset_thr,
              rescue=None if on == [] or args.rescue >= 1 else args.rescue)
roll = drop_short(roll, args.min_frames)
roll[:, :max(args.min_pitch - F.LOWEST_PITCH, 0)] = 0
roll[:, args.max_pitch - F.LOWEST_PITCH + 1:] = 0
if args.no_octaves:
    roll = drop_octave_ghosts(roll)

out = args.out or str(Path(args.audio).with_suffix(".mid"))
n = roll_to_midi(roll, out)
print(f"{len(audio)/F.SR:.1f} s of audio -> {n} notes -> {out}")
