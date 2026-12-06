"""Score every saved model on the validation and test splits and write logs/test_eval<tag>.md.

Thresholds are tuned on validation ONLY, then applied unchanged to test.
Run after training:  python scripts/evaluate_test.py
Options: --val-pieces N (default 50 = all), --no-tune to use 0.5 everywhere.
"""
import argparse, itertools, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay.dataset import load_split
from justplay.models import load_checkpoint
from justplay.evaluate import decode, frame_f1, note_f1, note_prf

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="cache")
ap.add_argument("--val-pieces", type=int, default=20, help="validation pieces used for tuning (20 matches training)")
ap.add_argument("--tag", default="", help="checkpoint suffix, e.g. _big")
ap.add_argument("--no-tune", action="store_true")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
val = load_split(Path(args.cache) / "validation", args.val_pieces)
test = load_split(Path(args.cache) / "test")


def load(name):
    if name == "logreg":
        ck = torch.load(f"checkpoints/{name}.pt", map_location=dev, weights_only=False)
        m = torch.nn.Linear(ck["mu"].shape[0], 88)
        m.load_state_dict(ck["model"]); m.to(dev).eval()
    else:
        m, ck = load_checkpoint(f"checkpoints/{name}.pt", dev)
    return m, ck["mu"], ck["sd"]


@torch.no_grad()
def probs(model, mu, sd, spec, name, seg=3000):
    name = "logreg" if name.startswith("logreg") else name
    x = torch.tensor((np.asarray(spec, dtype=np.float32) - mu) / sd, dtype=torch.float32, device=dev)
    if name == "logreg":
        return torch.sigmoid(model(x)).cpu().numpy().astype(np.float32), None
    fr, on = [], []
    for i in range(0, len(x), seg):
        out = model(x[i:i + seg].unsqueeze(0))
        fr.append(torch.sigmoid(out["frame"][0]).cpu().numpy())
        if "onset" in out:
            on.append(torch.sigmoid(out["onset"][0]).cpu().numpy())
    return np.concatenate(fr), (np.concatenate(on) if on else None)


def score(P, pieces, thr, othr):
    ff, nf = [], []
    for (fp, op), p in zip(P, pieces):
        roll = decode(fp, op, thr, othr)
        ff.append(frame_f1(roll.astype(bool), p["roll"].astype(bool)))
        nf.append(note_f1(roll, p["notes"]))
    return float(np.mean(ff)), float(np.mean(nf))


def precision_recall(P, pieces, thr, othr):
    pr = [note_prf(decode(fp, op, thr, othr), p["notes"])[:2] for (fp, op), p in zip(P, pieces)]
    return tuple(float(v) for v in np.mean(pr, axis=0))


rows = []
for name, label in [("logreg", "Logistic regression"), ("cnn", "CNN"),
                    ("crnn", "CNN + GRU"), ("onset", "CNN + GRU + onset head"),
                    ("of", "Onsets & Frames style")]:
    ckname = name if name == "logreg" else name + args.tag
    if not Path(f"checkpoints/{ckname}.pt").exists():
        print(f"skipping {ckname}: no checkpoint"); continue
    model, mu, sd = load(ckname)
    print(f"{label}: predicting...", flush=True)
    Pv = [probs(model, mu, sd, p["spec"], name) for p in val]
    Pt = [probs(model, mu, sd, p["spec"], name) for p in test]
    thr, othr = 0.5, 0.5
    if not args.no_tune:
        grid = [0.3, 0.4, 0.5, 0.6, 0.7]
        combos = itertools.product(grid, [0.4, 0.5, 0.6] if name in ("onset", "of") else [0.5])
        print(f"{label}: tuning thresholds...", flush=True)
        best = max(combos, key=lambda c: score(Pv, val, *c)[1])
        thr, othr = best
    vf, vn = score(Pv, val, thr, othr)
    tf, tn = score(Pt, test, thr, othr)
    tp_, tr_ = precision_recall(Pt, test, thr, othr)
    print(f"{label}: thr={thr} onset_thr={othr}  val note F1 {vn:.3f}  TEST frame F1 {tf:.3f}  note F1 {tn:.3f}  (precision {tp_:.3f}, recall {tr_:.3f})")
    rows.append((label, thr, othr, vf, vn, tf, tn, tp_, tr_))

lines = ["| Model | Frame thr | Onset thr | Val frame F1 | Val note F1 | Test frame F1 | Test note F1 | Test note P | Test note R |",
         "|---|---|---|---|---|---|---|---|---|"]
lines += [f"| {l} | {a} | {b if 'onset' in l.lower() or 'Onsets' in l else '-'} | {c:.3f} | {d:.3f} | {e:.3f} | {f:.3f} | {g:.3f} | {h:.3f} |"
          for l, a, b, c, d, e, f, g, h in rows]
# Write to logs/, not results.md: results.md is the hand-curated summary.
out = Path("logs") / f"test_eval{args.tag}.md"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(lines) + "\n")
print(f"wrote {out}")
print("\n".join(lines))
