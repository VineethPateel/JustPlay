"""Convert wav+midi into cached features.

Usage: python scripts/preprocess.py --data data/maestro --out cache
--data holds audio/, midi/ and subset.csv (with a 'split' column).
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from justplay.dataset import find_pairs_csv, build_cache

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", default="cache")
args = ap.parse_args()
splits = find_pairs_csv(Path(args.data))
print({k: len(v) for k, v in splits.items()}, "pieces per split")
for split in ("train", "validation", "test"):
    if split in splits:
        build_cache(splits[split], Path(args.out) / split, split)
    else:
        print(f"no pieces for split '{split}'")
