"""Make a clean piano recording sound like a phone recording of a piano in a room.

Phone recordings of a real piano differ from MAESTRO's studio audio in ways that make the
transcriber invent notes: low thumps from keys and pedal (heard as one-frame bass notes),
the room's echo, the phone mic's tone (little bass, a bump around 2-5 kHz), automatic gain
control that squashes loud chords (adding harmonics, heard as octave ghosts), lossy AAC
compression and background noise. phone_like() applies all of these with random settings,
seeded, so a test set is the same on every run.

Every step is synthetic (no recorded impulse responses needed):
 1. key thumps: at a random share of note starts, a short low burst (40-180 Hz, 10-40 ms)
 2. room: an impulse response of decaying noise (RT60 0.2-0.9 s) plus early reflections
 3. phone mic: high-pass 60-150 Hz, presence bump at 2-5 kHz, random tilt
 4. gain control: a fast compressor, then a soft limiter
 5. AAC at 64-128 kbps and back (ffmpeg), as a phone app saves it
 6. noise: pink noise and mains hum at 25-45 dB below the music
"""
import os, subprocess, tempfile
import numpy as np
import scipy.signal as sig

SR = 16000


def _db(x):
    return 10 ** (x / 20)


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def thumps(audio, onsets, rng, share=None, sr=SR):
    """Add a low thump at a random share of the note starts (seconds)."""
    out = audio.copy()
    share = rng.uniform(0.2, 0.9) if share is None else share
    level = _rms(audio) * _db(rng.uniform(-18, -4))
    for t in onsets[rng.random(len(onsets)) < share]:
        n = int(rng.uniform(0.010, 0.040) * sr)
        tt = np.arange(4 * n) / sr
        f = rng.uniform(40, 180)
        burst = np.sin(2 * np.pi * f * tt + rng.uniform(0, 2 * np.pi)) * np.exp(-tt * sr / n)
        burst += 0.5 * rng.standard_normal(len(tt)) * np.exp(-tt * sr / (0.3 * n))   # click
        burst = sig.lfilter(*sig.butter(2, 400 / (sr / 2)), burst)
        i = int((t + rng.uniform(-0.005, 0.015)) * sr)
        if 0 <= i < len(out):
            seg = burst[: len(out) - i] * level * rng.uniform(0.5, 2.0) * 4
            out[i:i + len(seg)] += seg
    return out


def room_ir(rng, sr=SR):
    rt60 = rng.uniform(0.2, 0.9)
    n = int(rt60 * sr)
    t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    tail = sig.lfilter(*sig.butter(1, rng.uniform(3000, 7000) / (sr / 2)), tail)   # walls absorb highs
    ir = tail * _db(rng.uniform(-30, -12)) / _rms(tail[: sr // 20] + 1e-9)
    ir[0] = 1.0
    for _ in range(rng.integers(3, 8)):                      # early reflections
        ir[int(rng.uniform(0.002, 0.03) * sr)] += rng.uniform(0.1, 0.5) * rng.choice([-1, 1])
    return ir / np.abs(ir).sum() ** 0.5


def phone_mic(audio, rng, sr=SR):
    x = sig.sosfilt(sig.butter(2, rng.uniform(60, 150) / (sr / 2), "high", output="sos"), audio)
    f0, g = rng.uniform(2000, 5000), _db(rng.uniform(2, 7)) - 1          # presence bump
    b, a = sig.iirpeak(f0 / (sr / 2), 1.2)
    x = x + g * sig.lfilter(b, a, x)
    tilt = rng.uniform(-6, 6)                                            # brighter or duller phone
    hi = sig.sosfilt(sig.butter(1, 1500 / (sr / 2), "high", output="sos"), x)
    return x + (_db(tilt) - 1) * hi


def gain_control(audio, rng, sr=SR):
    """Fast compressor (phone AGC) then a soft limiter: squashes loud chords, adds harmonics."""
    x = audio / (np.abs(audio).max() + 1e-9)
    env = np.abs(x)
    rel = np.exp(-1 / (rng.uniform(0.05, 0.3) * sr))
    env = sig.lfilter([1 - rel], [1, -rel], env)                          # smoothed level
    thr, ratio = _db(rng.uniform(-30, -15)), rng.uniform(3, 10)
    gain = np.where(env > thr, (env / thr) ** (1 / ratio - 1), 1.0)
    y = x * gain
    y = y / (np.abs(y).max() + 1e-9) * rng.uniform(1.0, 2.5)              # makeup gain, into the limiter
    return np.tanh(y) * 0.9


def aac_round_trip(audio, rng, sr=SR):
    import imageio_ffmpeg, soundfile as sf
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    kbps = int(rng.choice([64, 96, 128]))
    d = tempfile.mkdtemp()
    a, b, c = (os.path.join(d, n) for n in ("in.wav", "x.m4a", "out.wav"))
    try:
        sf.write(a, audio.astype(np.float32), sr)
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", a, "-c:a", "aac", "-b:a", f"{kbps}k", b], check=True)
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", b, "-ac", "1", "-ar", str(sr), c], check=True)
        y, _ = sf.read(c, dtype="float32")
    finally:
        for p in (a, b, c):
            if os.path.exists(p):
                os.unlink(p)
        os.rmdir(d)
    # AAC adds a little delay at the start: cut it so notes stay where the labels are
    lag = int(np.argmax(sig.correlate(y[: sr * 5], audio[: sr * 5], mode="full", method="fft"))) - (min(len(audio), sr * 5) - 1)
    lag = int(np.clip(lag, 0, sr // 10))
    y = y[lag:lag + len(audio)]
    return np.pad(y, (0, len(audio) - len(y)))


def noise(audio, rng, sr=SR):
    n = len(audio)
    white = rng.standard_normal(n)
    pink = sig.lfilter([0.049922035, -0.095993537, 0.050612699, -0.004408786],
                       [1, -2.494956002, 2.017265875, -0.522189400], white)
    hum = sum(np.sin(2 * np.pi * k * rng.choice([50, 60]) * np.arange(n) / sr) / k for k in (1, 2, 3))
    nz = pink / _rms(pink) + rng.uniform(0, 0.5) * hum / _rms(hum)
    return audio + nz / _rms(nz) * _rms(audio) * _db(-rng.uniform(25, 45))


def phone_like(audio, onsets, seed, aac=True, sr=SR):
    """audio: mono float at 16 kHz; onsets: note start times (s) for the key thumps."""
    rng = np.random.default_rng(seed)
    x = thumps(np.asarray(audio, np.float64), np.asarray(onsets, float), rng, sr=sr)
    x = sig.fftconvolve(x, room_ir(rng, sr))[: len(x)]
    x = phone_mic(x, rng, sr)
    x = gain_control(x, rng, sr)
    if aac:
        x = aac_round_trip(x, rng, sr)
    x = noise(x, rng, sr)
    return (x / (np.abs(x).max() + 1e-9) * 0.9).astype(np.float32)
