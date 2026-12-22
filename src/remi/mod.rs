mod vocabulary;

pub(crate) use vocabulary::{Token, VOCAB};

use crate::midi;
use crate::music::{Instrument, Meter, MeterEvent, Note, Score, TempoEvent};

#[derive(Debug, thiserror::Error)]
pub enum MidiError {
    #[error("Unknown REMI token ID {0}. Expected 0 through 523")]
    InvalidToken(i64),
    #[error("No playable MIDI notes. Try more tokens or another seed")]
    NoNotes,
    #[error("The token sequence is longer than 2000 IDs")]
    TooLong,
    #[error("Cannot write MIDI: {0}")]
    Write(#[from] std::io::Error),
}

/// Decode a complete or truncated model sequence as a type 1 Standard MIDI File.
pub fn decode_tokens(ids: &[i64]) -> Result<Vec<u8>, MidiError> {
    midi::write(&decode(ids)?)
}

pub(crate) fn decode(ids: &[i64]) -> Result<Score, MidiError> {
    if ids.len() > 2000 {
        return Err(MidiError::TooLong);
    }
    let tokens = ids
        .iter()
        .map(|&id| {
            VOCAB
                .get(id as usize)
                .copied()
                .ok_or(MidiError::InvalidToken(id))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut score = Score::default();
    let mut meter = first_meter(&tokens);
    score.meters.push(MeterEvent { tick: 0, meter });
    let mut tick = 0;
    let mut bar = None;
    let mut instrument = Instrument::Program(0);
    for (i, &token) in tokens.iter().enumerate() {
        match token {
            Token::Bar => {
                if let Some(start) = bar {
                    tick = start + meter.beat_ticks() * u32::from(meter.fraction().0);
                }
                bar = Some(tick);
            }
            Token::Position(pos) => {
                tick = *bar.get_or_insert(0) + pos * meter.beat_ticks() / 12;
            }
            Token::Program(program) => instrument = program,
            Token::Pitch(pitch) | Token::Drum(pitch) => {
                if let [Token::Velocity(velocity), Token::Duration(steps), ..] = tokens[i + 1..] {
                    let end = tick + steps * meter.beat_ticks() / 12;
                    score.notes.push(Note {
                        start: tick,
                        end,
                        pitch,
                        velocity,
                        instrument,
                    });
                }
            }
            Token::Tempo(bpm) => score.tempos.push(TempoEvent::new(tick, bpm)),
            Token::Meter(next) if next != meter => {
                meter = next;
                score.meters.push(MeterEvent { tick, meter });
            }
            _ => {}
        }
    }
    if score.notes.is_empty() {
        return Err(MidiError::NoNotes);
    }
    if score.tempos.first().is_none_or(|t| t.tick != 0) {
        score.tempos.insert(0, TempoEvent::new(0, 121.29));
    }
    Ok(score)
}

fn first_meter(tokens: &[Token]) -> Meter {
    for &token in tokens {
        match token {
            Token::Meter(meter) => return meter,
            Token::Pitch(_) | Token::Drum(_) | Token::Velocity(_) | Token::Duration(_) => break,
            _ => {}
        }
    }
    Meter::FourFour
}
