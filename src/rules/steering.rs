use super::{Rule, RuleError, TimeSignature, band::Band, meters, tempo};
use crate::music::{Meter, Score, TempoEvent};
use crate::remi::{Token, VOCAB};

enum Header {
    Bar,
    Meter,
    Position,
    Tempo,
}

pub(crate) struct Steering {
    header: Vec<Header>,
    tempos: Vec<(usize, u16)>,
    selected: Option<u16>,
    meters: Vec<Meter>,
    meter: Meter,
    position: Option<u32>,
    in_bar: bool,
    fixed_meter: bool,
    band: Option<Band>,
    remaining: usize,
    step: usize,
}

impl Steering {
    pub fn new(rules: &[Rule], budget: u16) -> Result<Self, RuleError> {
        if let Some(rule) = rules.iter().find(|r| !r.supported()) {
            return Err(RuleError::Unsupported(rule.clone()));
        }
        let band = Band::new(rules)?;
        let mut header = Vec::new();
        let mut allowed = Vec::new();
        let mut tempos = Vec::new();
        let has_meter = rules.iter().any(|r| matches!(r, Rule::Meter(_)));
        let has_tempo = rules.iter().any(|r| matches!(r, Rule::Tempo(_)));
        if has_meter || has_tempo {
            header.push(Header::Bar);
            if has_meter {
                header.push(Header::Meter);
                allowed = meters()
                    .filter(|&m| {
                        rules.iter().all(|r| match r {
                            Rule::Meter(t) => t.accepts(m),
                            _ => true,
                        })
                    })
                    .collect();
                if allowed.is_empty() {
                    return Err(RuleError::Conflict("meter", rules.to_vec()));
                }
            }
            header.push(Header::Position);
            if has_tempo {
                header.push(Header::Tempo);
                tempos = tempo::bins((40..=250).filter(|&bpm| {
                    rules.iter().all(|r| match r {
                        Rule::Tempo(t) => t.accepts(bpm),
                        _ => true,
                    })
                }));
                if tempos.is_empty() {
                    return Err(RuleError::Conflict("tempo", rules.to_vec()));
                }
            }
        }
        let minimum = header.len() + band.as_ref().map_or(0, Band::minimum_tokens);
        if usize::from(budget) < minimum {
            return Err(RuleError::Budget(minimum));
        }
        Ok(Self {
            header,
            tempos,
            selected: None,
            meters: allowed,
            meter: Meter::FourFour,
            position: None,
            in_bar: false,
            fixed_meter: rules
                .iter()
                .any(|r| matches!(r, Rule::Meter(TimeSignature::OneOf(_)))),
            band,
            remaining: budget.into(),
            step: 0,
        })
    }

    pub fn mask(&self, logits: &mut [f32]) {
        let Some(band) = &self.band else {
            return;
        };
        for (i, logit) in logits.iter_mut().enumerate() {
            let token = VOCAB[i];
            let allowed = match self.header.get(self.step) {
                Some(Header::Bar) => token == Token::Bar,
                Some(Header::Meter) => matches!(token, Token::Meter(m) if self.meters.contains(&m)),
                Some(Header::Position) => token == Token::Position(0),
                Some(Header::Tempo) => self.tempos.iter().any(|&(id, _)| id == i),
                None => band.allows(token, self.remaining) && self.allowed(token),
            };
            if !allowed {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    fn allowed(&self, token: Token) -> bool {
        match token {
            Token::Tempo(_) => self.tempos.is_empty(),
            Token::Meter(m) => {
                self.position.is_none()
                    && (self.meters.is_empty() || self.meters.contains(&m))
                    && (!self.fixed_meter || self.meter == m)
            }
            Token::Position(pos) => {
                self.position.is_none_or(|last| pos > last)
                    && pos < u32::from(self.meter.fraction().0) * 12
            }
            _ => true,
        }
    }

    fn advance(&mut self, position: Option<u32>) {
        self.in_bar = true;
        self.position = position;
        if let Some(band) = &mut self.band {
            band.advance();
        }
    }

    pub fn observe(&mut self, id: i64) {
        if self.band.is_none() {
            return;
        }
        let token = VOCAB[id as usize];
        match token {
            Token::Meter(meter) => self.meter = meter,
            Token::Bar if self.in_bar => self.advance(None),
            Token::Bar => self.in_bar = true,
            Token::Position(pos) => self.advance(Some(pos)),
            Token::Program(_) => {
                self.position.get_or_insert(0);
            }
            _ => {}
        }
        if let Some(&(_, bpm)) = self.tempos.iter().find(|&&(i, _)| i == id as usize) {
            self.selected = Some(bpm);
        }
        if let Some(band) = &mut self.band {
            band.observe(token);
        }
        self.step += 1;
        self.remaining -= 1;
    }

    pub fn finish(self, score: &mut Score, rules: &[Rule]) -> Result<(), RuleError> {
        if let Some(bpm) = self.selected {
            score.tempos = vec![TempoEvent::new(0, bpm.into())];
        }
        for rule in rules {
            if !rule.satisfied(score) {
                return Err(RuleError::Unmet(rule.clone()));
            }
        }
        Ok(())
    }
}
