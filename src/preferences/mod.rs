mod choose;
mod report;
pub(crate) use report::Report;
pub use report::{Miss, PreferenceScore, PriorityLevel};

use crate::draft::{
    Engine, Instruments, Request, Rule, RuleError, Tempo, TimeSignature, TokenBudget,
};
use crate::rules;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InstrumentMode {
    Exact,
    OnlyFrom,
    AtLeast,
    Exclude,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PreferenceStrategy {
    Weighted,
    Prioritized,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preference {
    pub rule: Rule,
    pub weight: Option<u32>,
}

impl<T: Into<Rule>> From<T> for Preference {
    fn from(rule: T) -> Self {
        Self {
            rule: rule.into(),
            weight: None,
        }
    }
}

impl Tempo {
    pub fn weight(self, weight: u32) -> Preference {
        Preference {
            rule: self.into(),
            weight: Some(weight),
        }
    }
}

impl Instruments {
    pub fn weight(self, weight: u32) -> Preference {
        Preference {
            rule: self.into(),
            weight: Some(weight),
        }
    }
}

impl TimeSignature {
    pub fn weight(self, weight: u32) -> Preference {
        Preference {
            rule: self.into(),
            weight: Some(weight),
        }
    }
}

#[derive(Default)]
pub(crate) struct Defaults {
    pub(crate) mode: Option<InstrumentMode>,
    pub(crate) strategy: Option<PreferenceStrategy>,
    pub(crate) weight: Option<u32>,
}

impl Engine {
    pub fn with_default_preference_strategy(mut self, strategy: PreferenceStrategy) -> Self {
        self.defaults.strategy = Some(strategy);
        self
    }

    pub fn with_default_instrument_mode(mut self, mode: InstrumentMode) -> Self {
        self.defaults.mode = Some(mode);
        self
    }

    pub fn with_default_preference_weight(mut self, weight: u32) -> Self {
        self.defaults.weight = Some(weight);
        self
    }
}

pub(crate) struct Resolved {
    pub required: Vec<Rule>,
    preferred: Vec<WeightedRule>,
    strategy: Option<PreferenceStrategy>,
}

#[derive(Clone, Debug, Serialize)]
pub struct WeightedRule {
    pub rule: Rule,
    pub weight: u32,
}

impl Defaults {
    pub fn resolve(&self, request: &Request) -> Result<Resolved, RuleError> {
        let mode = request.instrument_mode.or(self.mode);
        let strategy = request.preference_strategy.or(self.strategy);
        let weight = request.preference_weight.or(self.weight).unwrap_or(1);
        if weight == 0 {
            return Err(RuleError::InvalidWeight);
        }
        let required = request
            .require
            .iter()
            .map(|r| resolve_list(r, mode))
            .collect::<Result<Vec<_>, _>>()?;
        let TokenBudget::Exact(budget) = request.token_budget;
        rules::Steering::new(&required, budget)?;
        if !request.prefer.is_empty() && strategy.is_none() {
            return Err(RuleError::MissingPreferenceStrategy);
        }
        let mut preferred = Vec::new();
        for wish in &request.prefer {
            let rule = resolve_list(&wish.rule, mode)?;
            let weight = wish.weight.unwrap_or(weight);
            if weight == 0 {
                return Err(RuleError::InvalidWeight);
            }
            preferred.push(WeightedRule { rule, weight });
        }
        Ok(Resolved {
            required,
            preferred,
            strategy,
        })
    }
}

fn resolve_list(rule: &Rule, mode: Option<InstrumentMode>) -> Result<Rule, RuleError> {
    let Rule::Instruments(Instruments::List(list)) = rule else {
        return Ok(rule.clone());
    };
    let modifier = match mode.ok_or(RuleError::MissingInstrumentMode)? {
        InstrumentMode::Exact => Instruments::Exact,
        InstrumentMode::OnlyFrom => Instruments::OnlyFrom,
        InstrumentMode::AtLeast => Instruments::AtLeast,
        InstrumentMode::Exclude => Instruments::Exclude,
    };
    Ok(modifier(list.clone()).into())
}
