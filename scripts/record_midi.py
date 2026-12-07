"""Record MIDI from a USB keyboard (e.g. Casio PX-S3100) to .mid files, one per take.

Setup (Mac):  python3 -m pip install mido python-rtmidi
Run:          python3 record_midi.py --out ~/OneDrive/JustPlay_recordings
A take starts at the first key press and ends after --gap seconds of silence (all keys and pedal up);
each take is saved as take_YYYYmmdd_HHMMSS.mid with the wall-clock start time in the file name.
Ctrl+C saves the current take and quits.
"""
import argparse, os, time
import mido

TPB, TEMPO = 960, 500000            # 120 bpm, 960 ticks per beat -> 1920 ticks per second


def save(events, out_dir, t0_wall):
    if not any(m.type == "note_on" and m.velocity > 0 for _, m in events):
        return
    mid = mido.MidiFile(ticks_per_beat=TPB)
    tr = mido.MidiTrack(); mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=TEMPO, time=0))
    last = events[0][0]
    for t, m in events:
        tr.append(m.copy(time=int(round((t - last) * 2 * TPB))))
        last = t
    name = time.strftime("take_%Y%m%d_%H%M%S.mid", time.localtime(t0_wall))
    path = os.path.join(out_dir, name)
    mid.save(path)
    n = sum(1 for _, m in events if m.type == "note_on" and m.velocity > 0)
    print(f"saved {path}: {n} notes, {events[-1][0] - events[0][0]:.1f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--port", default=None, help="part of the port name (default: first port)")
    ap.add_argument("--gap", type=float, default=10.0, help="seconds of silence that end a take")
    a = ap.parse_args()
    os.makedirs(os.path.expanduser(a.out), exist_ok=True)
    out = os.path.expanduser(a.out)
    ports = mido.get_input_names()
    print("MIDI inputs:", ports)
    if not ports:
        raise SystemExit("no MIDI input found: check the USB cable and Audio MIDI Setup > MIDI Studio")
    name = next((p for p in ports if a.port and a.port.lower() in p.lower()), ports[0])
    print(f"recording from {name}; play to start a take, {a.gap:g} s of silence ends it, Ctrl+C quits")
    events, down, pedal, t_last, t0_wall = [], set(), False, None, None
    with mido.open_input(name) as port:
        try:
            while True:
                for m in port.iter_pending():
                    if m.type not in ("note_on", "note_off", "control_change"):
                        continue
                    now = time.perf_counter()
                    if not events:
                        t0_wall = time.time()
                        print("take started")
                    events.append((now, m)); t_last = now
                    if m.type == "note_on" and m.velocity > 0:
                        down.add(m.note)
                    elif m.type in ("note_on", "note_off"):
                        down.discard(m.note)
                    elif m.control == 64:
                        pedal = m.value >= 64
                if events and not down and not pedal and time.perf_counter() - t_last > a.gap:
                    save(events, out, t0_wall); events = []
                time.sleep(0.001)
        except KeyboardInterrupt:
            if events:
                save(events, out, t0_wall)


if __name__ == "__main__":
    main()
