mod band;
mod steering;
mod tempo;
#[cfg(test)]
mod tests;

use crate::music::{Instrument, Meter, Score};
use crate::remi::{Token, VOCAB};
use serde::{Deserialize, Serialize};
pub(crate) use steering::Steering;
pub use tempo::Tempo;

#[derive(Debug, thiserror::Error)]
pub enum RuleError {
    #[error(
        "MissingInstrumentMode: choose exact, only_from, at_least or exclude for the bare list"
    )]
    MissingInstrumentMode,
    #[error("MissingPreferenceStrategy: choose weighted or prioritized")]
    MissingPreferenceStrategy,
    #[error("Use a positive integer for each preference weight")]
    InvalidWeight,
    #[error("Unsupported requirement {0:?}")]
    Unsupported(Rule),
    #[error("Conflicting {0} requirements: {1:?}")]
    Conflict(&'static str, Vec<Rule>),
    #[error("The generated composition violates {0:?}")]
    Unmet(Rule),
    #[error("Provide at least {0} tokens for these musical requirements")]
    Budget(usize),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Instruments {
    Exact(Vec<Instrument>),
    OnlyFrom(Vec<Instrument>),
    AtLeast(Vec<Instrument>),
    Exclude(Vec<Instrument>),
    #[serde(untagged)]
    List(Vec<Instrument>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeSignature {
    Exact(Meter),
    OneOf(Vec<Meter>),
    OnlyFrom(Vec<Meter>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rule {
    Tempo(Tempo),
    Meter(TimeSignature),
    Instruments(Instruments),
    #[serde(untagged)]
    Unsupported(serde_json::Value),
}

impl From<Tempo> for Rule {
    fn from(tempo: Tempo) -> Self {
        Self::Tempo(tempo)
    }
}

impl From<TimeSignature> for Rule {
    fn from(meter: TimeSignature) -> Self {
        Self::Meter(meter)
    }
}

impl From<Instruments> for Rule {
    fn from(band: Instruments) -> Self {
        Self::Instruments(band)
    }
}

impl TimeSignature {
    fn accepts(&self, value: Meter) -> bool {
        match self {
            Self::Exact(meter) => *meter == value,
            Self::OneOf(meters) | Self::OnlyFrom(meters) => meters.contains(&value),
        }
    }
}

impl Rule {
    pub(crate) fn supported(&self) -> bool {
        match self {
            Self::Tempo(t) => t.supported(),
            Self::Instruments(b) => b.supported(),
            Self::Meter(TimeSignature::Exact(_)) => true,
            Self::Meter(TimeSignature::OneOf(m) | TimeSignature::OnlyFrom(m)) => !m.is_empty(),
            Self::Unsupported(_) => false,
        }
    }

    pub(crate) fn satisfied(&self, score: &Score) -> bool {
        match self {
            Self::Tempo(t) => t.satisfied(&score.tempos),
            Self::Instruments(band) => band.satisfied(&score.instruments()),
            Self::Unsupported(_) => false,
            Self::Meter(m) => {
                score.meters.iter().all(|e| m.accepts(e.meter))
                    && (!matches!(m, TimeSignature::OneOf(_))
                        || score
                            .meters
                            .iter()
                            .all(|e| e.meter == score.meters[0].meter))
            }
        }
    }
}

pub(crate) fn meters() -> impl Iterator<Item = Meter> {
    VOCAB.iter().filter_map(|t| match t {
        Token::Meter(m) => Some(*m),
        _ => None,
    })
}
