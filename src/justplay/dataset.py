"""Find (audio, midi) pairs on disk and build a cached feature file per piece."""
from pathlib import Path
import numpy as np
from tqdm import tqdm
from . import features as F


def find_pairs(split_dir: Path):
    """Pair every .wav with the .mid / .midi that has the same file stem."""
    pairs = []
    for wav in sorted(Path(split_dir).rglob("*.wav")):
        for ext in (".midi", ".mid"):
            mid = wav.with_suffix(ext)
            if mid.exists():
                pairs.append((wav, mid))
                break
    return pairs


def find_pairs_csv(root: Path, csv_name="subset.csv"):
    """Layout: root/audio/**.wav, root/midi/**.mid(i), root/subset.csv with a
    'split' column and audio_filename / midi_filename columns (MAESTRO format).
    Files are matched by name stem, so subfolders don't matter.
    Returns {split: [(wav, mid), ...]}."""
    import csv
    root = Path(root)
    audio = {p.stem: p for p in (root / "audio").rglob("*.wav")}
    midi = {p.stem: p for ext in ("*.mid", "*.midi") for p in (root / "midi").rglob(ext)}
    out = {}
    with open(root / csv_name, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stem = Path(row.get("audio_filename") or row["midi_filename"]).stem
            if stem in audio and stem in midi:
                out.setdefault(row["split"], []).append((audio[stem], midi[stem]))
    return out


def build_cache(pairs, out_dir: Path, name="split"):
    """Write one .npz (spec, roll, notes) per (wav, mid) pair into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not pairs:
        raise SystemExit(f"No wav+mid pairs found for {name}")
    for wav, mid in tqdm(pairs, desc=name):
        out = out_dir / (wav.stem + ".npz")
        if out.exists():
            continue
        spec = F.log_mel(F.load_audio(str(wav)))
        notes = F.midi_to_notes(str(mid))
        roll = F.notes_to_roll(notes, len(spec))
        np.savez_compressed(out, spec=spec, roll=roll, notes=notes)


def load_split(cache_dir: Path, max_pieces=None):
    files = sorted(Path(cache_dir).glob("*.npz"))[:max_pieces]
    return [dict(np.load(f)) for f in files]
