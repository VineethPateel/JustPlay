# JustPlay

Automatic piano transcription: piano recording -> active notes -> MIDI -> rough sheet music.

Work in progress. Models are compared on note-level F1 (`mir_eval`):

| Model | Frame F1 | Note F1 |
|---|---|---|
| Logistic regression (baseline) | TBD | TBD |
| Random forest | TBD | TBD |
| Small CNN | TBD | TBD |

## Pipeline

1. Audio (16 kHz mono) -> log-mel spectrogram, 32 ms frames, 229 bins.
2. MIDI -> per-frame 88-key "is this key sounding" labels on the same frame grid.
3. Model predicts the 88 labels for each frame.
4. Frames -> notes -> MIDI -> rough sheet music.

## Setup

```
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU
```

## Usage

```
python scripts/preprocess.py --data data/maestro_subset --out cache
python scripts/train_logreg.py --cache cache
```

Data: a subset of [MAESTRO v3.0.0](https://magenta.tensorflow.org/datasets/maestro) using its official train/validation/test splits.
