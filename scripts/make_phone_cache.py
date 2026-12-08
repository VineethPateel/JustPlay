"""Cached features of phone-like versions of a dataset (src/justplay/phone_sim.py).

Usage: python scripts/make_phone_cache.py --data data/maestro --out cache_phone --splits train validation
       python scripts/make_phone_cache.py --data data/maestro_asap --out cache_phone/asap_audio --splits validation
Same layout as scripts/preprocess.py (<out>/<split>/<stem>.spec/.roll/.notes.npy), so training and
evaluation scripts can point at it. Each piece gets its own fixed random setting (seeded by its
name and --seed), so the set is identical on every run; an interrupted run can be re-run.
"""
import argparse, sys, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay import features as F
from justplay import phone_sim
from justplay.dataset import find_pairs_csv, _save_npy


def work(job):
    wav, mid, out_dir, seed = job
    spec_path = out_dir / f"{wav.stem}.spec.npy"
    if spec_path.exists():
        return
    notes = F.midi_to_notes(str(mid))
    audio = phone_sim.phone_like(F.load_audio(str(wav)), notes[:, 0], seed=zlib.crc32(wav.stem.encode()) + seed)
    spec = F.log_mel(audio)
    _save_npy(out_dir / f"{wav.stem}.roll.npy", F.notes_to_roll(notes, len(spec)))
    _save_npy(out_dir / f"{wav.stem}.notes.npy", notes)
    _save_npy(spec_path, spec.astype(np.float16))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "validation"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    splits = find_pairs_csv(Path(args.data))
    for split in args.splits:
        out_dir = Path(args.out) / split
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(w, m, out_dir, args.seed) for w, m in splits.get(split, [])]
        with Pool(args.workers) as pool:
            for i, _ in enumerate(pool.imap_unordered(work, jobs), 1):
                if i % 20 == 0 or i == len(jobs):
                    print(f"{split}: {i}/{len(jobs)}", flush=True)
