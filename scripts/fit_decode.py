"""Fit the note decoding thresholds (frame threshold, onset threshold, rescue, ghost filter) for
phone recordings, on phone-like MAESTRO validation (cache_phone/validation) and on the real phone
validation takes (recordings/real_validation.csv). Reports note-weighted P/R/F1 for every setting.

Usage: python scripts/fit_decode.py [--ckpt checkpoints/of_phone2.pt] [--val-pieces 35]
"""
import argparse, csv, itertools, sys, time
from pathlib import Path
import numpy as np, pretty_midi, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from justplay import transcriber, features as F
from justplay.dataset import load_split
from align_takes import prf, midi_notes

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/of_phone2.pt")
ap.add_argument("--val-pieces", type=int, default=35)
ap.add_argument("--real", default="recordings/real_validation.csv")
args = ap.parse_args()
model, ck, dev = transcriber.load(args.ckpt)


@torch.no_grad()
def probs_from_spec(spec):
    x = torch.tensor((np.asarray(spec, np.float32) - ck["mu"]) / ck["sd"], dtype=torch.float32, device=dev)
    fr, on = [], []
    for i in range(0, len(x), 3000):
        out = model(x[i:i + 3000].unsqueeze(0))
        fr.append(torch.sigmoid(out["frame"][0]).cpu().numpy()); on.append(torch.sigmoid(out["onset"][0]).cpu().numpy())
    return np.concatenate(fr), np.concatenate(on)


sets = {"phone-like": [], "real": []}
for p in load_split(Path("cache_phone/validation"), args.val_pieces):
    ref = sorted((float(s), float(e), int(q)) for s, e, q in np.asarray(p["notes"])[:, :3])
    sets["phone-like"].append((probs_from_spec(p["spec"]), ref))
for r in csv.DictReader(open(args.real)):
    sets["real"].append((transcriber.probabilities(F.load_audio(r["audio"]), model, ck, dev),
                         midi_notes(pretty_midi.PrettyMIDI(r["aligned_midi"]))))
print({k: len(v) for k, v in sets.items()}, flush=True)

grid = dict(thr=[0.3, 0.4, 0.5], onset_thr=[0.5, 0.6, 0.7, 0.8], rescue=[0.9, 1.0], ghosts=[None, (0.5, 0.7)])
print(f"{'thr':>4s} {'on':>4s} {'resc':>4s} {'ghosts':>10s}   {'phone-like P/R/F1':>20s}   {'real P/R/F1':>20s}")
t0 = time.time()
for thr, on, rs, g in itertools.product(*grid.values()):
    cells = []
    for name, data in sets.items():
        tp = n_est = n_ref = 0
        for (fp, op), ref in data:
            est = transcriber.to_notes(fp, op, thr=thr, onset_thr=on, rescue=rs, ghosts=g)
            p, r, _, _ = prf(est, ref)
            tp += r * len(ref); n_est += len(est); n_ref += len(ref)
        P, R = tp / max(n_est, 1), tp / max(n_ref, 1)
        cells.append(f"{P:.3f}/{R:.3f}/{2*P*R/max(P+R,1e-9):.4f}")
    print(f"{thr:4.1f} {on:4.1f} {rs:4.1f} {str(g):>10s}   {cells[0]:>20s}   {cells[1]:>20s}   ({time.time()-t0:.0f}s)", flush=True)
