"""Audio -> log-mel spectrogram, and MIDI -> per-frame 88-key labels.

Both functions use the same frame grid, so row t of the spectrogram lines up
with row t of the label matrix.
"""
import numpy as np
import librosa
import pretty_midi

SR = 16000
HOP = 512            # 32 ms per frame
N_MELS = 229
FMIN, FMAX = 30.0, 8000.0
LOWEST_PITCH = 21    # A0 = MIDI note 21; piano has 88 keys (21..108)
N_KEYS = 88
FRAME_SEC = HOP / SR


def log_mel(audio: np.ndarray) -> np.ndarray:
    """(samples,) -> (frames, N_MELS) float32 log-mel spectrogram."""
    mel = librosa.feature.melspectrogram(
        y=audio, sr=SR, n_fft=2048, hop_length=HOP,
        n_mels=N_MELS, fmin=FMIN, fmax=FMAX,
    )
    return np.log(mel + 1e-6).T.astype(np.float32)


def load_audio(path: str) -> np.ndarray:
    """Load any audio file as 16 kHz mono. Formats libsndfile can't read (m4a, aac,
    some mp4) are converted with a bundled ffmpeg first."""
    try:
        audio, _ = librosa.load(path, sr=SR, mono=True)
        return audio
    except Exception:
        import os, subprocess, tempfile
        import imageio_ffmpeg
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp.close()
        try:
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", path,
                            "-ac", "1", "-ar", str(SR), tmp.name],
                           check=True, capture_output=True)
            audio, _ = librosa.load(tmp.name, sr=SR, mono=True)
        finally:
            os.unlink(tmp.name)
        return audio


def midi_to_notes(path: str) -> np.ndarray:
    """MIDI file -> array of (onset_sec, offset_sec, pitch), sorted by onset."""
    pm = pretty_midi.PrettyMIDI(path)
    notes = [(n.start, n.end, n.pitch)
             for inst in pm.instruments if not inst.is_drum
             for n in inst.notes
             if LOWEST_PITCH <= n.pitch < LOWEST_PITCH + N_KEYS]
    return np.array(sorted(notes), dtype=np.float64).reshape(-1, 3)


def notes_to_roll(notes: np.ndarray, n_frames: int) -> np.ndarray:
    """Notes -> (frames, 88) uint8 matrix; 1 where that key is sounding."""
    roll = np.zeros((n_frames, N_KEYS), dtype=np.uint8)
    for onset, offset, pitch in notes:
        a = int(round(onset / FRAME_SEC))
        b = max(int(round(offset / FRAME_SEC)), a + 1)
        roll[a:min(b, n_frames), int(pitch) - LOWEST_PITCH] = 1
    return roll


def notes_to_onset_roll(notes: np.ndarray, n_frames: int) -> np.ndarray:
    """Notes -> (frames, 88) uint8 matrix; 1 only on the frame where a key is pressed."""
    roll = np.zeros((n_frames, N_KEYS), dtype=np.uint8)
    for onset, _, pitch in notes:
        a = int(round(onset / FRAME_SEC))
        if a < n_frames:
            roll[a, int(pitch) - LOWEST_PITCH] = 1
    return roll
