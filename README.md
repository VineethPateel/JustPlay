# JustPlay

Automatic piano transcription: piano recording -> active notes -> MIDI -> rough sheet music.

Work in progress. Models are compared on note-level F1 (`mir_eval`):

| Model | Frame F1 | Note F1 |
|---|---|---|
| Logistic regression (baseline) | TBD | TBD |
| CNN | TBD | TBD |
| CNN + GRU | TBD | TBD |
| CNN + GRU + onset head | TBD | TBD |

## Pipeline

1. Audio (16 kHz mono) -> log-mel spectrogram, 32 ms frames, 229 bins.
2. MIDI -> per-frame 88-key "is this key sounding" labels on the same frame grid.
3. Model predicts the 88 labels for each frame. Each model below adds one idea to the previous one: the baseline sees a single frame, the CNN sees local spectrogram patterns, the GRU adds temporal context, and the onset head separately predicts where notes start (which also lets repeated notes be separated).
4. Frames -> notes -> MIDI -> rough sheet music.

## Setup

```
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU
```

## Usage

```
python scripts/preprocess.py --data data/maestro_subset --out cache
python scripts/train_logreg.py --cache cache          # baseline
python scripts/train.py --model cnn                  # then crnn, then onset
```

Data: a subset of [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) using its official train/validation/test splits.
