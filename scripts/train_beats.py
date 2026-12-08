"""Train the note-based beat / downbeat tracker on ASAP (train pieces only).

Usage: python scripts/train_beats.py --epochs 30
Each example is a random 20 s window of a performance. Augmentation makes the
model robust to different tempos and keys and to transcription mistakes:
tempo x0.8-1.25, transposition -5..+6 semitones, 10% of notes dropped, 5% get an
extra copy an octave up (the octave ghosts a phone recording produces), and up to
20 ms of timing jitter.
Validation: beat F-measure (mir_eval, 70 ms) on the validation pieces, decoded the
same way as in use. The best epoch is saved to checkpoints/beats.pt.
"""
import argparse, sys, time, warnings
from bisect import bisect_left, bisect_right
from pathlib import Path
import numpy as np, torch, mir_eval
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay.score_eval import asap_performances, load_piece
from justplay.beat_model import (BeatTracker, note_features, beat_targets, activations,
                                 decode_beats, FPS)

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--steps-per-epoch", type=int, default=500)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--seconds", type=float, default=20.0)
ap.add_argument("--hidden", type=int, default=128)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--out", default="checkpoints/beats.pt")
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(0)

print("loading ASAP...", flush=True)
def load(split):
    out = []
    for r in asap_performances(split):
        p = load_piece(r)
        out.append(dict(notes=p["notes"], starts=[n[0] for n in p["notes"]],
                        beats=p["perf_beats"], downbeats=p["perf_downbeats"]))
    return out
train, val = load("train"), load("validation")
print(f"{len(train)} train / {len(val)} validation performances", flush=True)
lengths = np.array([p["notes"][-1][1] for p in train])
n_frames = int(args.seconds * FPS)


def example():
    p = train[rng.choice(len(train), p=lengths / lengths.sum())]
    stretch = rng.uniform(0.8, 1.25)
    win = args.seconds / stretch                       # seconds of the original performance
    t0 = rng.uniform(0, max(p["notes"][-1][1] - win, 0.0))
    i = max(bisect_left(p["starts"], t0 - 10.0), 0)    # notes that may still be held
    j = bisect_right(p["starts"], t0 + win)
    shift = int(rng.integers(-5, 7))
    notes = []
    for s, e, q in p["notes"][i:j]:
        if rng.random() < 0.10:
            continue
        jit = rng.normal(0, 0.01)
        n = ((s - t0) * stretch + jit, (e - t0) * stretch, q + shift)
        notes.append(n)
        if rng.random() < 0.05:
            notes.append((n[0], n[1], q + shift + 12))
    notes.sort()
    x = note_features(notes, 0.0, n_frames)
    b = [(t - t0) * stretch for t in p["beats"] if t0 <= t < t0 + win]
    d = [(t - t0) * stretch for t in p["downbeats"] if t0 <= t < t0 + win]
    return x, beat_targets(b, d, 0.0, n_frames)


def evaluate(model):
    model.eval()
    f = []
    for p in val:
        act = activations(model, p["notes"], device=dev)
        f.append(mir_eval.beat.f_measure(p["beats"], decode_beats(act[:, 0])))
    model.train()
    return float(np.mean(f))


model = BeatTracker(args.hidden).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * args.steps_per_epoch)
lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0, 10.0], device=dev))
Path(args.out).parent.mkdir(exist_ok=True); Path("logs").mkdir(exist_ok=True)
log = Path("logs/beats.csv"); log.write_text("epoch,loss,val_beat_f\n")
best = -1
for ep in range(args.epochs):
    t0, total = time.time(), 0.0
    for _ in range(args.steps_per_epoch):
        xs, ys = zip(*[example() for _ in range(args.batch)])
        x = torch.tensor(np.stack(xs), device=dev); y = torch.tensor(np.stack(ys), device=dev)
        loss = lossf(model(x), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step(); sched.step(); total += loss.item()
    f = evaluate(model)
    print(f"epoch {ep+1}: loss {total/args.steps_per_epoch:.4f}  val beat F {f:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    with open(log, "a") as fh:
        fh.write(f"{ep+1},{total/args.steps_per_epoch:.5f},{f:.4f}\n")
    if f > best:
        best = f
        torch.save({"model": model.state_dict(), "hidden": args.hidden}, args.out)
print(f"best validation beat F: {best:.3f}")
