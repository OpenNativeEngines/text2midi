use midly::{MetaMessage, MidiMessage, Smf, TrackEventKind};
use text2midi::draft::{MidiError, decode_tokens};

#[test]
fn changes_meter_and_tempo_at_the_bar_boundary_and_maps_drums_to_channel_ten() {
    let ids = [
        4, 523, 149, 366, 386, 312, 112, 136, 4, 515, 149, 354, 161, 387, 44, 112, 136,
    ];
    let bytes = decode_tokens(&ids).unwrap();
    let midi = Smf::parse(&bytes).unwrap();
    let mut notes = Vec::new();
    let mut meters = Vec::new();
    let mut tempos = Vec::new();
    for track in midi.tracks {
        let mut tick = 0;
        for event in track {
            tick += event.delta.as_int();
            match event.kind {
                TrackEventKind::Meta(MetaMessage::TimeSignature(n, d, _, _)) => {
                    meters.push((tick, n, 1 << d))
                }
                TrackEventKind::Meta(MetaMessage::Tempo(t)) => tempos.push((tick, t.as_int())),
                TrackEventKind::Midi {
                    channel,
                    message: MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. },
                } => notes.push((tick, channel.as_int(), key.as_int())),
                _ => {}
            }
        }
    }
    assert_eq!(meters, [(0, 4, 4), (96, 3, 8)]);
    assert_eq!(tempos, [(0, 494682), (96, 1500000)]);
    assert_eq!(notes, [(0, 9, 46), (24, 9, 46), (108, 0, 60), (120, 0, 60)]);
}

#[test]
fn ignores_incomplete_notes_and_rejects_empty_or_out_of_range_streams() {
    let note = [4, 523, 149, 387, 44, 112, 136];
    let partial = [note.as_slice(), &[419, 32, 112]].concat();
    assert_eq!(
        decode_tokens(&note).unwrap(),
        decode_tokens(&partial).unwrap()
    );
    assert!(matches!(decode_tokens(&note[..6]), Err(MidiError::NoNotes)));
    assert!(matches!(
        decode_tokens(&[-1]),
        Err(MidiError::InvalidToken(-1))
    ));
    assert!(matches!(
        decode_tokens(&[524]),
        Err(MidiError::InvalidToken(524))
    ));
    assert!(matches!(decode_tokens(&[1; 2001]), Err(MidiError::TooLong)));
}

#[test]
fn every_program_has_a_distinct_port_and_channel_even_with_drums() {
    let mut ids = vec![386, 312, 112, 136];
    ids.extend((0..128).flat_map(|i| [387 + i, 44, 112, 136]));
    let bytes = decode_tokens(&ids).unwrap();
    let midi = Smf::parse(&bytes).unwrap();
    assert_eq!(midi.tracks.len(), 130);
    let mut routes = std::collections::BTreeSet::new();
    for (index, track) in midi.tracks.iter().skip(1).enumerate() {
        let mut port = 0;
        for event in track {
            match event.kind {
                TrackEventKind::Meta(MetaMessage::MidiPort(p)) => port = p.as_int(),
                TrackEventKind::Midi {
                    channel,
                    message: MidiMessage::NoteOn { .. },
                } => {
                    assert_eq!(channel == 9, index == 0);
                    assert!(routes.insert((port, channel.as_int())));
                }
                _ => {}
            }
        }
    }
    assert_eq!(routes.len(), 129);
    assert_eq!(routes.last().unwrap().0, 8);
}
