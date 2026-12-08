# JustPlay

**Demo.** ▶ [Listen: docs/demo/daffodil.mp3](docs/demo/daffodil.mp3) (26 s of "Daffodil", my own
piece, played on a digital piano and recorded on a phone)

![Sheet music produced by JustPlay for Daffodil](docs/demo/daffodil_first_bars.png)

*The first bars of the score JustPlay wrote for the same take, from the digital piano's own MIDI
recording (`python scripts/to_score.py take.mid`, no hints: time signature, tempo and key all
estimated). Unedited apart from the title; made with an earlier version of the notation step, so
the lone middle C in bar 1 is the recording's sync cue, which is now dropped automatically.
To start from audio instead: `python scripts/transcribe.py docs/demo/daffodil.mp3`, then
`python scripts/to_score.py docs/demo/daffodil.mid`.*

Automatic piano transcription: piano recording -> notes -> MIDI -> sheet music (MusicXML + SVG).

Work in progress: the notes are usually right, the rhythm notation still needs cleanup by hand.

## Results

| What | Note F1 |
|---|---|
| MAESTRO v3 test set (studio recordings, `of_full`), scored once | 0.959 |
| Real phone recordings of a digital piano (`of_phone2`, 7 takes) | 0.882 |

The second number is on **validation** takes that the decoding thresholds were tuned on, so it
is optimistic; a held-out set of new pieces has not been scored yet. Note F1 is `mir_eval`'s
onset-only note F1 (50 ms tolerance), pooled over all notes.

## How to run

### Install

Python 3.10 or newer.

```
python -m pip install -r requirements.txt
python -m pip install torch                                                      # CPU: fine for short clips
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128   # or: NVIDIA GPU
```

### Model files

Download these two files from the [v0.1.0 release](https://github.com/VineethPateel/JustPlay/releases/tag/v0.1.0)
and put them in `checkpoints/`:

| File | What it does |
|---|---|
| `checkpoints/of_phone2.pt` | transcriber, audio -> notes (the default; tuned for phone recordings) |
| `checkpoints/beats_big.pt` | beat / bar-line tracker, notes -> rhythm |

### Audio -> MIDI

```
python scripts/transcribe.py my_recording.m4a
```

Reads wav / flac / mp3 / m4a and writes `my_recording.mid` plus `my_recording.notes.csv`
(start, end, pitch and confidence of each note). Useful flags:

- `--out file.mid` choose the output name
- `--min-pitch 55` ignore notes below G3 (right hand only)
- `--onset-thr 0.5` for clean studio audio (the default 0.7 suits phone recordings)
- `--tag _full` use `checkpoints/of_full.pt`, the studio-only model (not in the release)

### MIDI -> sheet music

```
python scripts/to_score.py my_recording.mid
python scripts/to_score.py my_recording.mid --bpm 120 --time-sig 2/4 --key a
```

Writes `my_recording.musicxml` (open it in MuseScore Studio) and `my_recording.svg` (open it in a
browser). Everything is estimated by default; whatever you know helps:

- `--bpm 120` rough tempo in quarter notes per minute (a tempo hint; keeps the tracker from
  writing the piece at half or double speed)
- `--time-sig 3/4` time signature
- `--key Bb` key (lower case for minor, e.g. `a` = A minor)
- `--keep-cue` keep a leading lone middle C (dropped by default: it is the sync cue for recordings)
- `--out file.musicxml`, `--no-svg`

Any MIDI file works here, e.g. one recorded from a keyboard.

### Recording from a USB MIDI keyboard

```
python scripts/record_midi.py --out my_takes
```

Saves one `take_YYYYmmdd_HHMMSS.mid` per take; a take ends after `--gap` seconds of silence
(default 10). `--port` picks the keyboard by part of its name. Ctrl+C saves and quits.

## Pipeline

1. Audio (16 kHz mono) -> log-mel spectrogram, 32 ms frames, 229 bins.
2. An Onsets-and-Frames style network (CNN + GRU, separate onset and frame heads) predicts which
   of the 88 keys start and sound in each frame; `of_phone2` is fine-tuned on simulated phone
   recordings.
3. Frames -> notes, with low-confidence overtone / thump ghost notes removed.
4. A BiGRU beat and downbeat tracker plus a decoder that prefers readable tempos places the bar
   lines; notes are quantized to that grid, split into hands and written as MusicXML.

## Training

```
python download_maestro_subset.py
python scripts/preprocess.py --data data/maestro --out cache
python scripts/train_logreg.py --cache cache          # baseline
python scripts/train.py --model cnn                  # then crnn, onset, of
python scripts/train_beats.py                        # beat tracker (needs ASAP)
```

## Data and license

Training data: [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) (official
train / validation / test splits) and the [ASAP](https://github.com/fosfrancesco/asap-dataset)
score alignments. MAESTRO is licensed CC BY-NC-SA 4.0, so the trained models are for
**non-commercial use** only.
