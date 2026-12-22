use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Instrument {
    Program(u8),
    Drums,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Meter {
    #[serde(rename = "1/4")]
    OneFour,
    #[serde(rename = "2/4")]
    TwoFour,
    #[serde(rename = "3/4")]
    ThreeFour,
    #[serde(rename = "4/4")]
    FourFour,
    #[serde(rename = "5/4")]
    FiveFour,
    #[serde(rename = "6/4")]
    SixFour,
    #[serde(rename = "3/8")]
    ThreeEight,
    #[serde(rename = "6/8")]
    SixEight,
    #[serde(rename = "12/8")]
    TwelveEight,
}

impl Meter {
    pub fn fraction(self) -> (u8, u8) {
        match self {
            Self::OneFour => (1, 4),
            Self::TwoFour => (2, 4),
            Self::ThreeFour => (3, 4),
            Self::FourFour => (4, 4),
            Self::FiveFour => (5, 4),
            Self::SixFour => (6, 4),
            Self::ThreeEight => (3, 8),
            Self::SixEight => (6, 8),
            Self::TwelveEight => (12, 8),
        }
    }

    pub(crate) fn beat_ticks(self) -> u32 {
        u32::from(PPQ) * 4 / u32::from(self.fraction().1)
    }
}

pub const PPQ: u16 = 24;

#[derive(Clone, Debug, Serialize)]
pub struct TempoEvent {
    pub tick: u32,
    pub micros_per_quarter: u32,
}

impl TempoEvent {
    pub(crate) fn new(tick: u32, bpm: f64) -> Self {
        Self {
            tick,
            micros_per_quarter: (60_000_000.0 / bpm).round() as u32,
        }
    }

    pub fn bpm(&self) -> f64 {
        60_000_000.0 / f64::from(self.micros_per_quarter)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct MeterEvent {
    pub tick: u32,
    pub meter: Meter,
}

pub(crate) struct Note {
    pub start: u32,
    pub end: u32,
    pub pitch: u8,
    pub velocity: u8,
    pub instrument: Instrument,
}

#[derive(Default)]
pub(crate) struct Score {
    pub notes: Vec<Note>,
    pub tempos: Vec<TempoEvent>,
    pub meters: Vec<MeterEvent>,
}

impl Score {
    pub fn instruments(&self) -> Vec<Instrument> {
        let mut instruments = Vec::new();
        for note in &self.notes {
            if !instruments.contains(&note.instrument) {
                instruments.push(note.instrument);
            }
        }
        instruments
    }
}
