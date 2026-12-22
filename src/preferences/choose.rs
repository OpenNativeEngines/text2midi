use super::{PreferenceStrategy, Resolved, WeightedRule};
use crate::rules::{RuleError, Steering};

impl PreferenceStrategy {
    /// Comparing sorted weights lexicographically counts ties at each priority.
    fn rank(self, mut fulfilled: Vec<u64>) -> Vec<u64> {
        match self {
            Self::Weighted => vec![fulfilled.iter().sum()],
            Self::Prioritized => {
                fulfilled.sort_unstable_by(|a, b| b.cmp(a));
                fulfilled
            }
        }
    }
}

impl Resolved {
    /// Try each wish as a starting point for a compatible set. Only one
    /// composition is sampled, with the highest-ranked set guiding the model.
    pub(crate) fn steering(&self, budget: u16) -> Result<Steering, RuleError> {
        let Some(strategy) = self.strategy else {
            return Steering::new(&self.required, budget);
        };
        let mut wishes: Vec<_> = self
            .preferred
            .iter()
            .filter(|w| w.rule.supported())
            .collect();
        wishes.sort_by_key(|w| std::cmp::Reverse(w.weight));
        let mut best = Vec::new();
        let mut selected = self.required.clone();
        for first in 0..wishes.len() {
            let mut candidates = self.required.clone();
            let mut weights = Vec::new();
            for index in std::iter::once(first).chain((0..wishes.len()).filter(|&i| i != first)) {
                let WeightedRule { rule, weight } = wishes[index];
                candidates.push(rule.clone());
                if Steering::new(&candidates, budget).is_ok() {
                    weights.push(u64::from(*weight));
                } else {
                    candidates.pop();
                }
            }
            let complete = weights.len() == wishes.len();
            let rank = strategy.rank(weights);
            if rank > best {
                selected = candidates;
                best = rank;
            }
            if complete {
                break;
            }
        }
        Steering::new(&selected, budget)
    }
}
