"""Download a subset of MAESTRO v3.0.0 without fetching the 101 GB archive.

The full zip is read remotely with HTTP range requests, so only the files we
pick are transferred. Each WAV is converted to 16 kHz mono and the original is
discarded, which keeps disk use to a few GB for tens of hours of audio.

Usage:
    pip install remotezip pandas librosa soundfile tqdm
    python scripts/download_maestro_subset.py --out data/maestro \
        --train-hours 40 --val-hours 5 --test-hours 5

The script is resumable: finished files are skipped on re-run.
"""
import argparse
import tempfile
from pathlib import Path

import librosa
import pandas as pd
import requests
import soundfile as sf
from remotezip import RemoteZip
from tqdm import tqdm

BASE = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0"
ZIP_URL = f"{BASE}/maestro-v3.0.0.zip"
CSV_URL = f"{BASE}/maestro-v3.0.0.csv"


def fetch_metadata(out: Path) -> pd.DataFrame:
    csv_path = out / "maestro-v3.0.0.csv"
    if not csv_path.exists():
        resp = requests.get(CSV_URL, timeout=60)
        resp.raise_for_status()
        csv_path.write_bytes(resp.content)
    return pd.read_csv(csv_path)


def pick_subset(df: pd.DataFrame, hours: dict, seed: int) -> pd.DataFrame:
    """Sample files per official split until each split reaches its hour target."""
    parts = []
    for split, target_h in hours.items():
        rows = df[df["split"] == split].sample(frac=1.0, random_state=seed)
        total, keep = 0.0, []
        for idx, row in rows.iterrows():
            if total >= target_h * 3600:
                break
            keep.append(idx)
            total += row["duration"]
        parts.append(df.loc[keep])
        print(f"{split}: {len(keep)} files, {total / 3600:.1f} h")
    return pd.concat(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/maestro")
    ap.add_argument("--train-hours", type=float, default=40)
    ap.add_argument("--val-hours", type=float, default=5)
    ap.add_argument("--test-hours", type=float, default=5)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    (out / "midi").mkdir(parents=True, exist_ok=True)

    df = fetch_metadata(out)
    subset = pick_subset(
        df,
        {"train": args.train_hours, "validation": args.val_hours, "test": args.test_hours},
        args.seed,
    )
    subset.to_csv(out / "subset.csv", index=False)

    with RemoteZip(ZIP_URL) as z:
        for _, row in tqdm(subset.iterrows(), total=len(subset)):
            stem = Path(row["audio_filename"]).stem
            wav_out = out / "audio" / f"{stem}.wav"
            mid_out = out / "midi" / f"{stem}.midi"
            if wav_out.exists() and mid_out.exists():
                continue
            # zip members are prefixed with the archive's top-level folder
            members = {Path(n).as_posix(): n for n in z.namelist()}
            wav_member = next(n for k, n in members.items() if k.endswith(row["audio_filename"]))
            mid_member = next(n for k, n in members.items() if k.endswith(row["midi_filename"]))
            mid_out.write_bytes(z.read(mid_member))
            with tempfile.TemporaryDirectory() as tmp:
                tmp_wav = Path(tmp) / "src.wav"
                with z.open(wav_member) as src, open(tmp_wav, "wb") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
                y, _ = librosa.load(tmp_wav, sr=args.sr, mono=True)
            sf.write(wav_out, y, args.sr, subtype="PCM_16")
    print("done:", out)


if __name__ == "__main__":
    main()
