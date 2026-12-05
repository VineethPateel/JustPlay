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


def build_cache(split_dir: Path, out_dir: Path):
    """Write one .npz (spec, roll, notes) per piece into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = find_pairs(split_dir)
    if not pairs:
        raise SystemExit(f"No wav+mid pairs found under {split_dir}")
    for wav, mid in tqdm(pairs, desc=f"{Path(split_dir).name}"):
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
