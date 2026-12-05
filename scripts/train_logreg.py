"""Baseline: one logistic regression per piano key, on a single frame.

That is a single Linear(229 -> 88) layer with a sigmoid and binary
cross-entropy, i.e. 88 independent logistic regressions trained together.
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay.dataset import load_split
from justplay.evaluate import frame_f1, note_f1

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default="cache")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--stride", type=int, default=4, help="use every Nth frame (keeps RAM small)")
ap.add_argument("--max-pieces", type=int, default=None, help="small slice for quick tests")
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
train = load_split(Path(args.cache) / "train", args.max_pieces)
val = load_split(Path(args.cache) / "validation", args.max_pieces)

X = np.concatenate([np.asarray(p["spec"][::args.stride], dtype=np.float32) for p in train])
Y = np.concatenate([np.asarray(p["roll"][::args.stride]) for p in train])
mu, sd = X.mean(0), X.std(0) + 1e-6          # normalize using train stats only
Xt = torch.tensor((X - mu) / sd); Yt = torch.tensor(Y, dtype=torch.float32)

model = torch.nn.Linear(X.shape[1], 88).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
loss_fn = torch.nn.BCEWithLogitsLoss()

def predict(spec):
    with torch.no_grad():
        x = torch.tensor((np.asarray(spec, dtype=np.float32) - mu) / sd).to(dev)
        return torch.sigmoid(model(x)).cpu().numpy()

best_ff, best_state = -1, None
for ep in range(args.epochs):
    perm = torch.randperm(len(Xt))
    total = 0.0
    for i in range(0, len(perm), args.batch):
        idx = perm[i:i + args.batch]
        xb, yb = Xt[idx].to(dev), Yt[idx].to(dev)
        opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()
        total += loss.item() * len(idx)
    ff = np.mean([frame_f1(predict(p["spec"]) > 0.5, p["roll"].astype(bool)) for p in val])
    print(f"epoch {ep+1}: train loss {total/len(perm):.4f}  val frame F1 {ff:.3f}")
    if ff > best_ff:   # keep the best epoch (the baseline overfits after epoch 1)
        best_ff = ff
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
Path("checkpoints").mkdir(exist_ok=True)
torch.save({"model": model.state_dict(), "mu": mu, "sd": sd}, "checkpoints/logreg.pt")
nf = np.mean([note_f1((predict(p["spec"]) > 0.5).astype(np.uint8), p["notes"]) for p in val])
print(f"best epoch val frame F1 {best_ff:.3f}; validation note-level F1 (onset, 50 ms): {nf:.3f}")
