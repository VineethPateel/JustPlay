"""Record from your microphone, then transcribe.

Usage: python scripts/record.py --seconds 20
       python scripts/record.py --device AirPods        (name substring)
       python scripts/record.py --device 27             (number from --list)
       python scripts/record.py --list                  (show input devices)
Saves recording.wav and recording.mid. Play a piece, stay quiet before/after.
"""
import argparse, subprocess, sys
import numpy as np, sounddevice as sd, soundfile as sf, librosa

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=20)
ap.add_argument("--out", default="recording.wav")
ap.add_argument("--model", default="onset")
ap.add_argument("--device", default=None, help="input device number or name substring")
ap.add_argument("--list", action="store_true", help="list input devices and exit")
args = ap.parse_args()

devs = sd.query_devices()
if args.list:
    for i, d in enumerate(devs):
        if d["max_input_channels"] > 0:
            print(f"{i:3d} {d['name']}  ({d['default_samplerate']:.0f} Hz)")
    sys.exit()

device = None
if args.device is not None:
    if args.device.isdigit():
        device = int(args.device)
    else:
        match = [i for i, d in enumerate(devs)
                 if d["max_input_channels"] > 0 and args.device.lower() in d["name"].lower()]
        if not match:
            sys.exit(f"No input device matching '{args.device}'. Run with --list.")
        device = match[0]
d = sd.query_devices(device, "input")
sr = int(d["default_samplerate"])       # record at the device's own rate, resample after
print(f"Using: {d['name']} at {sr} Hz")

input(f"Press Enter, then play for {args.seconds:.0f} seconds...")
audio = sd.rec(int(args.seconds * sr), samplerate=sr, channels=1, dtype="float32", device=device)
sd.wait()
audio = audio[:, 0]
if sr != 16000:
    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
sf.write(args.out, audio, 16000)
print(f"saved {args.out}; peak level {np.abs(audio).max():.2f} (if near 0, mic is too quiet; if 1.0, too loud)")
subprocess.run([sys.executable, "scripts/transcribe.py", args.out, "--model", args.model], check=True)
