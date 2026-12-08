"""Note precision / recall / F1 of a transcription checkpoint on cached validation pieces.

Usage: python scripts/eval_transcription.py --ckpt checkpoints/of_full.pt --cache cache cache_phone
Each --cache is scored on its <cache>/<split>/ pieces (cache_phone = phone-like copies of the same
MAESTRO pieces, scripts/make_phone_cache.py), with the decoding settings of transcribe.py.
"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay import transcriber
from justplay.dataset import load_split
from justplay.evaluate import decode, note_prf

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="checkpoints/of_full.pt")
ap.add_argument("--cache", nargs="+", default=["cache", "cache_phone"])
ap.add_argument("--split", default="validation")
args = ap.parse_args()
model, ck, dev = transcriber.load(args.ckpt)
import torch


@torch.no_grad()
def probs(spec):
    x = torch.tensor((np.asarray(spec, np.float32) - ck["mu"]) / ck["sd"], device=dev)
    fr, on = [], []
    for i in range(0, len(x), 3000):
        o = model(x[i:i + 3000].unsqueeze(0))
        fr.append(torch.sigmoid(o["frame"][0]).cpu().numpy()); on.append(torch.sigmoid(o["onset"][0]).cpu().numpy())
    return np.concatenate(fr), np.concatenate(on)


for c in args.cache:
    pieces = load_split(Path(c) / args.split)
    res = [note_prf(decode(*probs(p["spec"]), 0.3, 0.5, rescue=0.9), p["notes"]) for p in pieces]
    p, r, f = np.mean(res, axis=0)
    print(f"{args.ckpt}  {c}/{args.split} ({len(pieces)} pieces): precision {p:.4f}  recall {r:.4f}  F1 {f:.4f}", flush=True)
