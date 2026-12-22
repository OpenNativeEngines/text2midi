use crate::preferences::{InstrumentMode, Preference, PreferenceStrategy};
use crate::rules::Rule;
use serde::{Deserialize, Serialize};

#[derive(Debug, Copy, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Seed {
    Fixed(u32),
    #[default]
    Random,
}

#[derive(Debug, Copy, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Temperature {
    Fixed(f32),
}

impl Default for Temperature {
    fn default() -> Self {
        Self::Fixed(1.0)
    }
}

#[derive(Debug, Copy, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenBudget {
    Exact(u16),
}

impl Default for TokenBudget {
    fn default() -> Self {
        Self::Exact(512)
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub prompt: String,
    #[serde(default)]
    pub require: Vec<Rule>,
    #[serde(default)]
    pub prefer: Vec<Preference>,
    pub instrument_mode: Option<InstrumentMode>,
    pub preference_strategy: Option<PreferenceStrategy>,
    pub preference_weight: Option<u32>,
    #[serde(default)]
    pub seed: Seed,
    #[serde(default)]
    pub temperature: Temperature,
    #[serde(default)]
    pub token_budget: TokenBudget,
}

impl Request {
    pub fn prefer(mut self, preference: impl Into<Preference>) -> Self {
        self.prefer.push(preference.into());
        self
    }

    pub fn instrument_mode(mut self, mode: InstrumentMode) -> Self {
        self.instrument_mode = Some(mode);
        self
    }

    pub fn preference_strategy(mut self, strategy: PreferenceStrategy) -> Self {
        self.preference_strategy = Some(strategy);
        self
    }

    pub fn preference_weight(mut self, weight: u32) -> Self {
        self.preference_weight = Some(weight);
        self
    }

    pub fn require(mut self, rule: impl Into<Rule>) -> Self {
        self.require.push(rule.into());
        self
    }

    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            ..Self::default()
        }
    }

    pub fn seed(mut self, seed: Seed) -> Self {
        self.seed = seed;
        self
    }

    pub fn temperature(mut self, temperature: Temperature) -> Self {
        self.temperature = temperature;
        self
    }

    pub fn token_budget(mut self, budget: TokenBudget) -> Self {
        self.token_budget = budget;
        self
    }
}
