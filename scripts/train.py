"""Train cnn / crnn / onset models on cached features.

Usage:
  python scripts/train.py --model cnn   --epochs 10
  python scripts/train.py --model crnn
  python scripts/train.py --model onset
Quick test: add --max-pieces 3 --epochs 2 --val-pieces 2
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay.dataset import load_split
from justplay.models import Transcriber
from justplay.features import notes_to_onset_roll
from justplay.evaluate import decode, frame_f1, note_f1

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["cnn", "crnn", "onset"], default="cnn")
ap.add_argument("--cache", default="cache")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--steps-per-epoch", type=int, default=500)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--chunk", type=int, default=200, help="frames per training example (200 = 6.4 s)")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--max-pieces", type=int, default=None)
ap.add_argument("--val-pieces", type=int, default=20)
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
train = load_split(Path(args.cache) / "train", args.max_pieces)
val = load_split(Path(args.cache) / "validation", args.val_pieces)
for p in train:
    p["onset"] = notes_to_onset_roll(p["notes"], len(p["spec"]))

allspec = np.concatenate([p["spec"] for p in train])
mu, sd = allspec.mean(0), allspec.std(0) + 1e-6   # train-only normalization
del allspec
lengths = np.array([len(p["spec"]) for p in train], dtype=float)

def batch():
    xs, fs, os_ = [], [], []
    for i in np.random.choice(len(train), args.batch, p=lengths / lengths.sum()):
        p = train[i]
        s = np.random.randint(0, max(len(p["spec"]) - args.chunk, 1))
        sl = slice(s, s + args.chunk)
        xs.append((p["spec"][sl] - mu) / sd); fs.append(p["roll"][sl]); os_.append(p["onset"][sl])
    f = lambda a: torch.tensor(np.stack(a), dtype=torch.float32, device=dev)
    return f(xs), f(fs), f(os_)

model = Transcriber(args.model).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
scaler = torch.amp.GradScaler(enabled=dev == "cuda")
bce = torch.nn.BCEWithLogitsLoss()
bce_onset = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0, device=dev))

@torch.no_grad()
def predict(spec, seg=3000):
    model.eval()
    fr, on = [], []
    x = torch.tensor((spec - mu) / sd, dtype=torch.float32, device=dev)
    for i in range(0, len(x), seg):
        with torch.autocast(dev, enabled=dev == "cuda"):
            out = model(x[i:i + seg].unsqueeze(0))
        fr.append(torch.sigmoid(out["frame"][0].float()).cpu().numpy())
        if "onset" in out:
            on.append(torch.sigmoid(out["onset"][0].float()).cpu().numpy())
    return np.concatenate(fr), (np.concatenate(on) if on else None)

def evaluate():
    ff, nf = [], []
    for p in val:
        fp, op = predict(p["spec"])
        roll = decode(fp, op)
        ff.append(frame_f1(roll.astype(bool), p["roll"].astype(bool)))
        nf.append(note_f1(roll, p["notes"]))
    return np.mean(ff), np.mean(nf)

Path("checkpoints").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)
log_path = Path("logs") / f"{args.model}.csv"
log_path.write_text("epoch,loss,val_frame_f1,val_note_f1,seconds\n")
best = -1
for ep in range(args.epochs):
    model.train(); t0 = time.time(); total = 0.0
    for _ in range(args.steps_per_epoch):
        x, yf, yo = batch()
        opt.zero_grad()
        with torch.autocast(dev, enabled=dev == "cuda"):
            out = model(x)
            loss = bce(out["frame"].float(), yf)
            if "onset" in out:
                loss = loss + bce_onset(out["onset"].float(), yo)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        total += loss.item()
    ff, nf = evaluate()
    print(f"epoch {ep+1}: loss {total/args.steps_per_epoch:.4f}  val frame F1 {ff:.3f}  "
          f"note F1 {nf:.3f}  ({time.time()-t0:.0f}s)")
    with open(log_path, "a") as f:
        f.write(f"{ep+1},{total/args.steps_per_epoch:.5f},{ff:.4f},{nf:.4f},{time.time()-t0:.0f}\n")
    if nf > best:
        best = nf
        torch.save({"model": model.state_dict(), "kind": args.model, "mu": mu, "sd": sd},
                   f"checkpoints/{args.model}.pt")
print(f"best validation note F1: {best:.3f}")
