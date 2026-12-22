use std::ops::RangeInclusive;

use crate::music::TempoEvent;
use crate::remi::{Token, VOCAB};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tempo {
    Exact(u16),
    Between(RangeInclusive<u16>),
    AtLeast(u16),
    AtMost(u16),
    OneOf(Vec<u16>),
}

impl Tempo {
    pub(super) fn supported(&self) -> bool {
        let valid = |bpm: &u16| (40..=250).contains(bpm);
        match self {
            Self::Exact(t) | Self::AtLeast(t) | Self::AtMost(t) => valid(t),
            Self::Between(range) => !range.is_empty() && valid(range.start()) && valid(range.end()),
            Self::OneOf(ts) => !ts.is_empty() && ts.iter().all(valid),
        }
    }

    pub(super) fn accepts(&self, bpm: u16) -> bool {
        match self {
            Self::Exact(t) => bpm == *t,
            Self::AtLeast(t) => bpm >= *t,
            Self::AtMost(t) => bpm <= *t,
            Self::Between(r) => r.contains(&bpm),
            Self::OneOf(ts) => ts.contains(&bpm),
        }
    }

    pub(super) fn satisfied(&self, events: &[TempoEvent]) -> bool {
        let micros = |t: u16| TempoEvent::new(0, t.into()).micros_per_quarter;
        events.iter().all(|e| {
            let time = e.micros_per_quarter;
            match self {
                Self::Exact(t) => time == micros(*t),
                Self::AtLeast(t) => time <= micros(*t),
                Self::AtMost(t) => time >= micros(*t),
                Self::Between(r) => (micros(*r.end())..=micros(*r.start())).contains(&time),
                Self::OneOf(ts) => {
                    time == events[0].micros_per_quarter && ts.iter().any(|&t| time == micros(t))
                }
            }
        })
    }
}

/// Each allowed model bin maps back to the closest requested integer BPM.
pub(super) fn bins(bpms: impl Iterator<Item = u16>) -> Vec<(usize, u16)> {
    let bins: Vec<_> = VOCAB
        .iter()
        .enumerate()
        .filter_map(|(id, t)| match t {
            Token::Tempo(bpm) => Some((id, *bpm)),
            _ => None,
        })
        .collect();
    let mut chosen = std::collections::BTreeMap::new();
    for bpm in bpms {
        let distance = |value: f64| (value - f64::from(bpm)).abs();
        let &(id, center) = bins
            .iter()
            .min_by(|a, b| distance(a.1).total_cmp(&distance(b.1)))
            .unwrap();
        let old = chosen.entry(id).or_insert(bpm);
        if distance(center) < (center - f64::from(*old)).abs() {
            *old = bpm;
        }
    }
    chosen.into_iter().collect()
}
