"""Transcribe a piano recording to MIDI.

Usage: python scripts/transcribe.py my_recording.wav
       python scripts/transcribe.py my_recording.wav --model onset --out my_recording.mid
Works on wav/flac/mp3. Uses checkpoints/<model>.pt.
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay import features as F
from justplay.models import Transcriber
from justplay.evaluate import decode, drop_short
from justplay.midi_out import roll_to_midi

ap = argparse.ArgumentParser()
ap.add_argument("audio")
ap.add_argument("--model", choices=["cnn", "crnn", "onset"], default="onset")
ap.add_argument("--out", default=None)
ap.add_argument("--tag", default="", help="checkpoint suffix, e.g. _big")
ap.add_argument("--thr", type=float, default=0.5, help="frame threshold (use the tuned value from evaluate_test.py)")
ap.add_argument("--onset-thr", type=float, default=0.5)
ap.add_argument("--min-frames", type=int, default=2, help="drop notes shorter than this many 32 ms frames (removes 1-frame ghost re-triggers but keeps fast trills); 1 = keep all")
ap.add_argument("--no-normalize", action="store_true", help="skip peak-normalizing the loudness")
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(f"checkpoints/{args.model}{args.tag}.pt", map_location=dev, weights_only=False)
model = Transcriber(ck["kind"], width=ck.get("width", 16)); model.load_state_dict(ck["model"]); model.to(dev).eval()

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
roll = decode(np.concatenate(fr), np.concatenate(on) if on else None, args.thr, args.onset_thr)
roll = drop_short(roll, args.min_frames)

out = args.out or str(Path(args.audio).with_suffix(".mid"))
n = roll_to_midi(roll, out)
print(f"{len(audio)/F.SR:.1f} s of audio -> {n} notes -> {out}")
