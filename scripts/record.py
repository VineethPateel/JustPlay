"""Record from your microphone, then transcribe.

Usage: python scripts/record.py --seconds 20
Saves recording.wav and recording.mid. Play a piece, stay quiet before/after.
"""
import argparse, subprocess, sys
import numpy as np, sounddevice as sd, soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=20)
ap.add_argument("--out", default="recording.wav")
ap.add_argument("--model", default="onset")
args = ap.parse_args()

sr = 16000
input(f"Press Enter, then play for {args.seconds:.0f} seconds...")
audio = sd.rec(int(args.seconds * sr), samplerate=sr, channels=1, dtype="float32")
sd.wait()
sf.write(args.out, audio[:, 0], sr)
print(f"saved {args.out}; peak level {np.abs(audio).max():.2f} (if near 0, mic is too quiet; if 1.0, too loud)")
subprocess.run([sys.executable, "scripts/transcribe.py", args.out, "--model", args.model], check=True)
