use std::collections::BTreeMap;

use serde::Serialize;

use super::{PreferenceStrategy, Resolved, WeightedRule};
use crate::draft::Composition;
use crate::music::Score;

#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[derive(Debug, Serialize, PartialEq, Eq)]
#[serde(tag = "strategy", rename_all = "snake_case")]
pub enum PreferenceScore {
    Weighted { fulfilled: u64, total: u64 },
    Prioritized { levels: Vec<PriorityLevel> },
}

#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct PriorityLevel {
    pub weight: u32,
    pub fulfilled: u64,
    pub total: u64,
}

#[derive(Debug, Serialize)]
pub struct Miss {
    #[serde(flatten)]
    pub preference: WeightedRule,
    pub reason: &'static str,
}

#[derive(Debug, Default, Serialize)]
pub(crate) struct Report {
    preference_score: Option<PreferenceScore>,
    fulfilled_preferences: Vec<WeightedRule>,
    unfulfilled_preferences: Vec<Miss>,
    unsupported_preferences: Vec<Miss>,
}

impl Composition {
    pub fn preference_score(&self) -> Option<&PreferenceScore> {
        self.preferences.preference_score.as_ref()
    }

    pub fn fulfilled_preferences(&self) -> &[WeightedRule] {
        &self.preferences.fulfilled_preferences
    }

    pub fn unfulfilled_preferences(&self) -> &[Miss] {
        &self.preferences.unfulfilled_preferences
    }

    pub fn unsupported_preferences(&self) -> &[Miss] {
        &self.preferences.unsupported_preferences
    }
}

impl Resolved {
    /// Score actual events exactly once per rule, independently of steering.
    pub(crate) fn report(self, score: &Score) -> Report {
        let mut report = Report::default();
        let mut counts = BTreeMap::new();
        for preference in self.preferred {
            if !preference.rule.supported() {
                report.unsupported_preferences.push(Miss {
                    preference,
                    reason: "Unsupported rule or value outside the pilot range",
                });
                continue;
            }
            let weight = preference.weight;
            let level = counts.entry(weight).or_insert(PriorityLevel {
                weight,
                fulfilled: 0,
                total: 0,
            });
            level.total += 1;
            if preference.rule.satisfied(score) {
                level.fulfilled += 1;
                report.fulfilled_preferences.push(preference);
            } else {
                report.unfulfilled_preferences.push(Miss {
                    preference,
                    reason: "The composition does not satisfy this rule",
                });
            }
        }
        if !counts.is_empty() {
            report.preference_score = self.strategy.map(|strategy| match strategy {
                PreferenceStrategy::Weighted => PreferenceScore::Weighted {
                    fulfilled: counts
                        .values()
                        .map(|l| u64::from(l.weight) * l.fulfilled)
                        .sum(),
                    total: counts.values().map(|l| u64::from(l.weight) * l.total).sum(),
                },
                PreferenceStrategy::Prioritized => PreferenceScore::Prioritized {
                    levels: counts.into_values().rev().collect(),
                },
            });
        }
        report
    }
}
