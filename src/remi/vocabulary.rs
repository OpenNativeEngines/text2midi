use std::sync::LazyLock;

use crate::music::{Instrument, Meter};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Token {
    Special,
    Bar,
    Position(u32),
    Program(Instrument),
    Pitch(u8),
    Drum(u8),
    Velocity(u8),
    Duration(u32),
    Tempo(f64),
    Meter(Meter),
}

/// Parse only the bundled, ordered REMI vocabulary. Durations use twelfths of a beat.
fn parse(token: &str) -> Token {
    let (kind, value) = token.split_once('_').expect("bundled REMI token");
    match kind {
        "BOS" | "EOS" | "PAD" | "MASK" => Token::Special,
        "Bar" => Token::Bar,
        "Position" => Token::Position(value.parse().unwrap()),
        "Program" if value == "-1" => Token::Program(Instrument::Drums),
        "Program" => Token::Program(Instrument::Program(value.parse().unwrap())),
        "Pitch" => Token::Pitch(value.parse().unwrap()),
        "PitchDrum" => Token::Drum(value.parse().unwrap()),
        "Velocity" => Token::Velocity(value.parse().unwrap()),
        "Duration" => {
            let mut numbers = value.split('.').map(|s| s.parse::<u32>().unwrap());
            let beats = numbers.next().unwrap();
            let step = numbers.next().unwrap();
            let resolution = numbers.next().unwrap();
            Token::Duration(12 * beats + 12 * step / resolution)
        }
        "Tempo" => Token::Tempo(value.parse().unwrap()),
        "TimeSig" => Token::Meter(serde_json::from_value(value.into()).unwrap()),
        _ => unreachable!("unsupported vocabulary entry {token}"),
    }
}

pub(crate) static VOCAB: LazyLock<[Token; 524]> = LazyLock::new(|| {
    #[derive(serde::Deserialize)]
    struct Vocabulary {
        tokens: Vec<String>,
    }
    let v: Vocabulary = serde_json::from_str(include_str!("../../assets/vocab_remi.json")).unwrap();
    assert_eq!(v.tokens.len(), 524);
    std::array::from_fn(|i| parse(&v.tokens[i]))
});
