"""Convert wav+midi folders into cached features.

Usage: python scripts/preprocess.py --data data/maestro_subset --out cache
Expects data/<split>/ for split in train, validation, test (any subfolders ok).
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay.dataset import build_cache

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="cache")
args = ap.parse_args()
for split in ("train", "validation", "test"):
    d = Path(args.data) / split
    if d.exists():
        build_cache(d, Path(args.out) / split)
    else:
        print(f"skipping {split}: {d} not found")
