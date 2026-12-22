use super::{Instruments, Rule, RuleError};
use crate::music::Instrument;
use crate::remi::{Token, VOCAB};

impl Instruments {
    pub(super) fn supported(&self) -> bool {
        let instruments = match self {
            Self::List(_) => return false,
            Self::Exact(v) | Self::AtLeast(v) | Self::OnlyFrom(v) | Self::Exclude(v) => v,
        };
        !instruments.is_empty()
            && instruments
                .iter()
                .all(|i| !matches!(i, Instrument::Program(128..)))
    }

    pub(super) fn satisfied(&self, actual: &[Instrument]) -> bool {
        match self {
            Self::List(_) => false,
            Self::Exact(list) => {
                list.iter().all(|p| actual.contains(p)) && actual.iter().all(|p| list.contains(p))
            }
            Self::AtLeast(list) => list.iter().all(|p| actual.contains(p)),
            Self::OnlyFrom(list) => actual.iter().all(|p| list.contains(p)),
            Self::Exclude(list) => actual.iter().all(|p| !list.contains(p)),
        }
    }
}

enum Next {
    Free,
    Pitch(Instrument),
    Velocity(Instrument),
    Duration(Instrument),
}

pub(super) struct Band {
    allowed: Vec<Instrument>,
    missing: Vec<Instrument>,
    chord: Vec<(Instrument, u8)>,
    next: Next,
    played: bool,
}

impl Band {
    /// Any guided composition needs one complete note. With no instrument
    /// rules the model can choose from every program and drums.
    pub fn new(rules: &[Rule]) -> Result<Option<Self>, RuleError> {
        if rules.is_empty() {
            return Ok(None);
        }
        let mut allowed: Vec<_> = (0..128).map(Instrument::Program).collect();
        allowed.push(Instrument::Drums);
        let mut missing = Vec::new();
        for rule in rules {
            let Rule::Instruments(band) = rule else {
                continue;
            };
            if let Instruments::OnlyFrom(v) | Instruments::Exact(v) = band {
                allowed.retain(|p| v.contains(p));
            }
            if let Instruments::Exclude(v) = band {
                allowed.retain(|p| !v.contains(p));
            }
            if let Instruments::AtLeast(v) | Instruments::Exact(v) = band {
                missing.extend_from_slice(v);
            }
        }
        missing.sort();
        missing.dedup();
        if allowed.is_empty() || missing.iter().any(|p| !allowed.contains(p)) {
            return Err(RuleError::Conflict("instrument", rules.to_vec()));
        }
        Ok(Some(Self {
            allowed,
            missing,
            chord: Vec::new(),
            next: Next::Free,
            played: false,
        }))
    }

    pub fn minimum_tokens(&self) -> usize {
        4 * self.missing.len().max(usize::from(!self.played))
    }

    pub fn advance(&mut self) {
        self.chord.clear();
    }

    fn available(&self, instrument: Instrument, token: Token) -> bool {
        match (instrument, token) {
            (Instrument::Drums, Token::Drum(key)) | (Instrument::Program(_), Token::Pitch(key)) => {
                !self.chord.contains(&(instrument, key))
            }
            _ => false,
        }
    }

    pub fn allows(&self, token: Token, remaining: usize) -> bool {
        match self.next {
            Next::Pitch(p) => self.available(p, token),
            Next::Velocity(_) => matches!(token, Token::Velocity(_)),
            Next::Duration(_) => matches!(token, Token::Duration(_)),
            Next::Free => match token {
                Token::Program(p) => {
                    remaining >= 4
                        && self.allowed.contains(&p)
                        && (self.missing.is_empty() || self.missing.contains(&p))
                        && VOCAB.iter().any(|&t| self.available(p, t))
                }
                Token::Pitch(_) | Token::Drum(_) | Token::Velocity(_) | Token::Duration(_) => false,
                _ => remaining > self.minimum_tokens(),
            },
        }
    }

    pub fn observe(&mut self, token: Token) {
        self.next = match self.next {
            Next::Free => match token {
                Token::Program(p) => Next::Pitch(p),
                _ => Next::Free,
            },
            Next::Pitch(p) => {
                if let Token::Pitch(key) | Token::Drum(key) = token {
                    self.chord.push((p, key));
                }
                Next::Velocity(p)
            }
            Next::Velocity(p) => Next::Duration(p),
            Next::Duration(p) => {
                self.played = true;
                self.missing.retain(|&item| item != p);
                Next::Free
            }
        }
    }
}
