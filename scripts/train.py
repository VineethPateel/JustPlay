"""Train cnn / crnn / onset models on cached features.

Usage:
  python scripts/train.py --model cnn   --epochs 10
  python scripts/train.py --model crnn
  python scripts/train.py --model onset
Quick test: add --max-pieces 3 --epochs 2 --val-pieces 2
Fine-tune for phone recordings (phone-like copies from scripts/make_phone_cache.py):
  python scripts/train.py --model of --width 32 --init checkpoints/of_full.pt --phone-cache cache_phone \\
      --phone-frac 0.5 --lr 3e-4 --epochs 20 --tag _phone2
  (starts from of_full's weights and normalization; half the training clips are phone-like;
  the checkpoint kept is the best by the mean of clean and phone-like validation note F1)
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay.dataset import load_split
from justplay.models import build_model
from justplay.features import notes_to_onset_roll
from justplay.evaluate import decode, frame_f1, note_f1

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["cnn", "crnn", "onset", "of"], default="cnn")
ap.add_argument("--cache", default="cache")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--steps-per-epoch", type=int, default=500)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--chunk", type=int, default=200, help="frames per training example (200 = 6.4 s)")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--width", type=int, default=16, help="conv channels (16 = original; 32 = ~4x the compute)")
ap.add_argument("--hidden", type=int, default=None, help="RNN/projection size (default 256; 512 for of)")
ap.add_argument("--aug", action="store_true", help="random loudness augmentation")
ap.add_argument("--tag", default="", help="suffix for checkpoint/log names, e.g. _big")
ap.add_argument("--max-pieces", type=int, default=None)
ap.add_argument("--val-pieces", type=int, default=20)
ap.add_argument("--init", default=None, help="start from this checkpoint's weights (and its normalization)")
ap.add_argument("--phone-cache", default=None, help="cache of phone-like copies (same piece names)")
ap.add_argument("--phone-frac", type=float, default=0.5, help="share of training clips taken from --phone-cache")
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
train = load_split(Path(args.cache) / "train", args.max_pieces)
val = load_split(Path(args.cache) / "validation", args.val_pieces)
for p in train:
    p["onset"] = notes_to_onset_roll(p["notes"], len(p["spec"]))
val_phone = []
if args.phone_cache:
    names = lambda d: sorted(Path(d).glob("*.spec.npy"))
    ph = {sp.name: sp for sp in names(Path(args.phone_cache) / "train")}
    tr_names = [sp.name for sp in names(Path(args.cache) / "train")][:args.max_pieces]
    for p, nm in zip(train, tr_names):          # load_split keeps sorted order
        if nm in ph:
            p["phone_spec"] = np.load(ph[nm], mmap_mode="r")
    val_phone = load_split(Path(args.phone_cache) / "validation", args.val_pieces)
    print(f"{sum('phone_spec' in p for p in train)} of {len(train)} training pieces have a phone-like copy; "
          f"{len(val_phone)} phone-like validation pieces")

# train-only normalization stats, streamed piece by piece (every 4th frame is plenty)
n, s1, s2 = 0, np.zeros(229), np.zeros(229)
for p in train:
    x = np.asarray(p["spec"][::4], dtype=np.float64)
    n += len(x); s1 += x.sum(0); s2 += (x ** 2).sum(0)
mu = (s1 / n).astype(np.float32)
sd = (np.sqrt(s2 / n - (s1 / n) ** 2) + 1e-6).astype(np.float32)
init = None
if args.init:
    init = torch.load(args.init, map_location="cpu", weights_only=False)
    mu, sd = init["mu"], init["sd"]               # keep the normalization the weights were trained with
lengths = np.array([len(p["spec"]) for p in train], dtype=float)

def batch():
    xs, fs, os_ = [], [], []
    for i in np.random.choice(len(train), args.batch, p=lengths / lengths.sum()):
        p = train[i]
        s = np.random.randint(0, max(len(p["spec"]) - args.chunk, 1))
        sl = slice(s, s + args.chunk)
        src = p["phone_spec"] if "phone_spec" in p and np.random.random() < args.phone_frac else p["spec"]
        x = np.asarray(src[sl], dtype=np.float32)
        if args.aug:
            x = x + np.random.uniform(-1.0, 1.0)   # loudness change (log scale)
        xs.append((x - mu) / sd); fs.append(p["roll"][sl]); os_.append(p["onset"][sl])
    f = lambda a: torch.tensor(np.stack(a), dtype=torch.float32, device=dev)
    return f(xs), f(fs), f(os_)

model = build_model(args.model, args.width, args.hidden).to(dev)
if init is not None:
    model.load_state_dict(init["model"])
print(f"{sum(p.numel() for p in model.parameters())/1e6:.1f}M parameters")
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * args.steps_per_epoch)
scaler = torch.amp.GradScaler(enabled=dev == "cuda")
bce = torch.nn.BCEWithLogitsLoss()
bce_onset = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0, device=dev))

@torch.no_grad()
def predict(spec, seg=3000):
    model.eval()
    fr, on = [], []
    x = torch.tensor((np.asarray(spec, dtype=np.float32) - mu) / sd, dtype=torch.float32, device=dev)
    for i in range(0, len(x), seg):
        with torch.autocast(dev, enabled=dev == "cuda"):
            out = model(x[i:i + seg].unsqueeze(0))
        fr.append(torch.sigmoid(out["frame"][0].float()).cpu().numpy())
        if "onset" in out:
            on.append(torch.sigmoid(out["onset"][0].float()).cpu().numpy())
    return np.concatenate(fr), (np.concatenate(on) if on else None)

def evaluate(pieces=None):
    ff, nf = [], []
    for p in (val if pieces is None else pieces):
        fp, op = predict(p["spec"])
        roll = decode(fp, op)
        ff.append(frame_f1(roll.astype(bool), p["roll"].astype(bool)))
        nf.append(note_f1(roll, p["notes"]))
    return np.mean(ff), np.mean(nf)

Path("checkpoints").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)
log_path = Path("logs") / f"{args.model}{args.tag}.csv"
ck_path = Path("checkpoints") / f"{args.model}{args.tag}.pt"
if ck_path.exists():
    raise SystemExit(f"{ck_path} exists: use a new --tag (checkpoints are never overwritten)")
log_path.write_text("epoch,loss,val_frame_f1,val_note_f1,phone_note_f1,seconds\n")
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
        scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        scaler.step(opt); scaler.update(); sched.step()
        total += loss.item()
    ff, nf = evaluate()
    pf = evaluate(val_phone)[1] if val_phone else float("nan")
    print(f"epoch {ep+1}: loss {total/args.steps_per_epoch:.4f}  val frame F1 {ff:.3f}  note F1 {nf:.3f}"
          + (f"  phone-like note F1 {pf:.3f}" if val_phone else "") + f"  ({time.time()-t0:.0f}s)", flush=True)
    with open(log_path, "a") as f:
        f.write(f"{ep+1},{total/args.steps_per_epoch:.5f},{ff:.4f},{nf:.4f},{pf:.4f},{time.time()-t0:.0f}\n")
    score = (nf + pf) / 2 if val_phone else nf
    if score > best:
        best = score
        torch.save({"model": model.state_dict(), "kind": args.model, "width": args.width,
                    "hidden": args.hidden, "mu": mu, "sd": sd},
                   f"checkpoints/{args.model}{args.tag}.pt")
print(f"best validation note F1{' (mean of clean and phone-like)' if val_phone else ''}: {best:.3f}")
