"""Print the notes in a MIDI file: start time, name, length.

Usage: python scripts/show_notes.py piano_test.mid
"""
import sys
import pretty_midi

pm = pretty_midi.PrettyMIDI(sys.argv[1])
notes = sorted((n for i in pm.instruments for n in i.notes), key=lambda n: (n.start, n.pitch))
print(f"{len(notes)} notes")
for n in notes:
    print(f"{n.start:6.2f}s  {pretty_midi.note_number_to_name(n.pitch):<4} (key {n.pitch})  {n.end - n.start:.2f}s")
