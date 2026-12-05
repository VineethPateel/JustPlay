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


def _save_npy(path: Path, arr):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    tmp.replace(path)


def build_cache(pairs, out_dir: Path, name="split"):
    """Write per-piece files into out_dir: <stem>.roll.npy, <stem>.notes.npy and
    <stem>.spec.npy (float16). The spec file is written last and marks a piece done,
    so an interrupted run can simply be re-run."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not pairs:
        raise SystemExit(f"No wav+mid pairs found for {name}")
    for wav, mid in tqdm(pairs, desc=name):
        spec_path = out_dir / f"{wav.stem}.spec.npy"
        if spec_path.exists():
            continue
        spec = F.log_mel(F.load_audio(str(wav)))
        notes = F.midi_to_notes(str(mid))
        roll = F.notes_to_roll(notes, len(spec))
        _save_npy(out_dir / f"{wav.stem}.roll.npy", roll)
        _save_npy(out_dir / f"{wav.stem}.notes.npy", notes)
        _save_npy(spec_path, spec.astype(np.float16))


def load_split(cache_dir: Path, max_pieces=None):
    """Pieces as dicts. spec and roll are memory-mapped (read from disk on demand), so
    hundreds of hours fit without holding them in RAM."""
    out = []
    for sp in sorted(Path(cache_dir).glob("*.spec.npy"))[:max_pieces]:
        base = str(sp)[: -len(".spec.npy")]
        out.append(dict(spec=np.load(sp, mmap_mode="r"),
                        roll=np.load(base + ".roll.npy", mmap_mode="r"),
                        notes=np.load(base + ".notes.npy")))
    return out
