"""Download the MAESTRO recordings of ASAP performances (for audio -> sheet music tests).

Usage: python scripts/download_asap_audio.py --splits validation test
Files go to data/maestro_asap/{audio,midi}/ and a subset.csv, kept apart from
data/maestro so the transcriber's own validation/test sets do not change. Then:
       python scripts/preprocess.py --data data/maestro_asap --out cache/asap_audio
Only pieces in the requested splits are fetched (split = MAESTRO split of the
recording, the same rule as src/justplay/score_eval.py). Resumable.
"""
import argparse, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from download_maestro_subset import fetch_metadata, ZIP_URL
from justplay.score_eval import asap_performances

ap = argparse.ArgumentParser()
ap.add_argument("--splits", nargs="+", default=["validation", "test"])
ap.add_argument("--out", default="data/maestro_asap")
ap.add_argument("--sr", type=int, default=16000)
args = ap.parse_args()

out = Path(args.out)
(out / "audio").mkdir(parents=True, exist_ok=True); (out / "midi").mkdir(parents=True, exist_ok=True)
df = fetch_metadata(out)
want = {Path(r["maestro_midi_performance"]).name for s in args.splits for r in asap_performances(s)
        if r["maestro_midi_performance"]}
subset = df[df["midi_filename"].map(lambda f: Path(f).name in want)]
subset.to_csv(out / "subset.csv", index=False)
print(f"{len(subset)} recordings, {subset['duration'].sum() / 3600:.1f} h", flush=True)

import tempfile, librosa, soundfile as sf
from remotezip import RemoteZip
from tqdm import tqdm
with RemoteZip(ZIP_URL) as z:
    members = {Path(n).as_posix(): n for n in z.namelist()}
    for _, row in tqdm(subset.iterrows(), total=len(subset)):
        stem = Path(row["audio_filename"]).stem
        wav_out, mid_out = out / "audio" / f"{stem}.wav", out / "midi" / f"{stem}.midi"
        if wav_out.exists() and mid_out.exists():
            continue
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
