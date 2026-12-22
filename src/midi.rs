use midly::{Format, Header, MetaMessage, MidiMessage, Smf, Timing, TrackEvent, TrackEventKind};

use crate::music::{Instrument, PPQ, Score};
use crate::remi::MidiError;

type Event = (u32, TrackEventKind<'static>);

pub(crate) fn write(score: &Score) -> Result<Vec<u8>, MidiError> {
    let mut smf = Smf::new(Header::new(Format::Parallel, Timing::Metrical(PPQ.into())));
    smf.tracks.push(conductor(score));

    let mut melodic = 0;
    for instrument in score.instruments() {
        let (port, channel, program) = match instrument {
            Instrument::Drums => (0, 9, 0),
            Instrument::Program(program) => {
                let port = melodic / 15;
                let slot = melodic % 15;
                melodic += 1;
                (port, if slot >= 9 { slot + 1 } else { slot }, program)
            }
        };
        let midi = |message| TrackEventKind::Midi {
            channel: channel.into(),
            message,
        };
        let mut events = Vec::new();
        if port > 0 {
            events.push((0, TrackEventKind::Meta(MetaMessage::MidiPort(port.into()))));
        }
        events.push((
            0,
            midi(MidiMessage::ProgramChange {
                program: program.into(),
            }),
        ));
        for note in score.notes.iter().filter(|n| n.instrument == instrument) {
            let key = note.pitch.into();
            events.push((
                note.start,
                midi(MidiMessage::NoteOn {
                    key,
                    vel: note.velocity.into(),
                }),
            ));
            events.push((note.end, midi(MidiMessage::NoteOff { key, vel: 0.into() })));
        }
        smf.tracks.push(track(events));
    }
    let mut bytes = Vec::new();
    smf.write_std(&mut bytes)?;
    Ok(bytes)
}

fn conductor(score: &Score) -> Vec<TrackEvent<'static>> {
    let mut events = Vec::new();
    for change in &score.meters {
        let (num, den) = change.meter.fraction();
        let meter = MetaMessage::TimeSignature(num, den.ilog2() as u8, 24, 8);
        events.push((change.tick, TrackEventKind::Meta(meter)));
    }
    for change in &score.tempos {
        let tempo = MetaMessage::Tempo(change.micros_per_quarter.into());
        events.push((change.tick, TrackEventKind::Meta(tempo)));
    }
    track(events)
}

fn track(mut events: Vec<Event>) -> Vec<TrackEvent<'static>> {
    events.sort_by_key(|(tick, kind)| {
        let attack = matches!(
            kind,
            TrackEventKind::Midi {
                message: MidiMessage::NoteOn { .. },
                ..
            }
        );
        (*tick, attack)
    });
    let mut previous = 0;
    let mut track: Vec<_> = events
        .into_iter()
        .map(|(tick, kind)| {
            let delta = (tick - previous).into();
            previous = tick;
            TrackEvent { delta, kind }
        })
        .collect();
    track.push(TrackEvent {
        delta: 0.into(),
        kind: TrackEventKind::Meta(MetaMessage::EndOfTrack),
    });
    track
}
