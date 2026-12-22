"""Read, edit and reopen a generated MIDI file with an independent library."""

import argparse
import hashlib
import json
from collections import defaultdict, deque
from io import BytesIO

from mido import MidiFile, tempo2bpm


def events(midi):
    notes, tempos, meters = [], [], []
    for track in midi.tracks:
        tick = 0
        programs = defaultdict(int)
        active = defaultdict(deque)
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                tempos.append((tick, msg.tempo))
            elif msg.type == "time_signature":
                meters.append((tick, msg.numerator, msg.denominator))
            elif msg.type == "program_change":
                programs[msg.channel] = msg.program
            elif msg.type == "note_on" and msg.velocity:
                program = -1 if msg.channel == 9 else programs[msg.channel]
                active[msg.channel, msg.note].append((tick, program, msg.velocity))
            elif msg.type in ("note_off", "note_on"):
                start, program, velocity = active[msg.channel, msg.note].popleft()
                assert tick > start
                notes.append((start, tick, program, msg.note, velocity))
        assert not any(active.values())
    return sorted(notes), tempos, meters


def fingerprint(midi):
    """Use musical events, ignoring layout and the choice of note-off encoding."""
    data = [midi.ticks_per_beat, *events(midi)]
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def edit(midi):
    for track in midi.tracks:
        attack = next((m for m in track if m.type == "note_on" and m.velocity), None)
        if attack is None:
            continue
        off = next(m for m in track[track.index(attack) + 1:]
                   if (m.type == "note_off" or m.type == "note_on" and not m.velocity)
                   and m.channel == attack.channel and m.note == attack.note)
        attack.note = off.note = attack.note - 1 if attack.note else 1
        copied = BytesIO()
        midi.save(file=copied)
        copied.seek(0)
        assert MidiFile(file=copied).tracks == midi.tracks
        return
    raise ValueError("No note to edit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi")
    parser.add_argument("--duet", action="store_true")
    parser.add_argument("--compare", help="MIDI file from the reference runner")
    parser.add_argument("--digest", help="Expected SHA-256 over reference events")
    parser.add_argument("--trio", action="store_true")
    parser.add_argument("--jazz", action="store_true")
    args = parser.parse_args()
    midi = MidiFile(args.midi)
    assert midi.type == 1
    notes, tempos, meters = events(midi)
    assert notes and tempos and meters
    programs = {note[2] for note in notes}
    if args.trio or args.jazz:
        assert len({(start, program, note) for start, _, program, note, _ in notes}) == len(notes)
    if args.digest:
        assert fingerprint(midi) == args.digest
    if args.trio:
        assert programs == {-1, 0, 32}
        assert meters == [(0, 3, 4)]
        assert tempos == [(0, 500000)]
    if args.jazz:
        assert {0, 65} <= programs and 30 not in programs
        assert meters == [(0, 4, 4)]
        assert tempos == [(0, 545455)]
    if args.duet:
        q = midi.ticks_per_beat
        assert notes == [(0, q, 0, 60, 79), (0, q, 32, 48, 79)]
        assert meters == [(0, 4, 4)]
        assert len(tempos) == 1 and tempos[0][0] == 0
        assert round(tempo2bpm(tempos[0][1]), 2) == 121.29
    if args.compare:
        other = MidiFile(args.compare)
        assert midi.ticks_per_beat == other.ticks_per_beat
        assert (notes, tempos, meters) == events(other)
    edit(midi)
    print(f"Verified {len(notes)} notes on {len(midi.tracks) - 1} musical tracks")


if __name__ == "__main__":
    main()
