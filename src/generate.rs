use crate::draft::{Engine, Request, Seed, Temperature, TokenBudget};
use crate::music::{Instrument, MeterEvent, TempoEvent};
use crate::preferences::Report;
use crate::sampler::Sampler;
use crate::{midi, remi};

#[derive(Debug, serde::Serialize)]
pub struct Composition {
    #[serde(skip)]
    midi: Vec<u8>,
    pub device: crate::draft::Device,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub metal_seconds: Option<f64>,
    seed: u32,
    pub temperature: f32,
    pub token_budget: u16,
    pub tokens: Vec<i64>,
    pub instruments: Vec<Instrument>,
    pub tempos: Vec<TempoEvent>,
    pub meters: Vec<MeterEvent>,
    pub note_count: usize,
    #[serde(flatten)]
    pub(crate) preferences: Report,
}

impl Composition {
    pub fn midi(&self) -> &[u8] {
        &self.midi
    }

    pub fn seed(&self) -> u32 {
        self.seed
    }
}

#[derive(Debug, thiserror::Error)]
pub enum GenerateError {
    #[error(transparent)]
    Rule(#[from] crate::rules::RuleError),
    #[error(transparent)]
    Midi(#[from] remi::MidiError),
    #[error("Provide a non-empty prompt")]
    Empty,
    #[error("Prompt has {0} tokens including EOS. Shorten it to 512 or fewer")]
    TooLong(usize),
    #[error("Use a finite temperature between 0 and 2")]
    Temperature,
    #[error("Use a token budget between 1 and 2000")]
    Budget,
    #[error("Could not choose a seed: {0}")]
    Random(getrandom::Error),
    #[error("Cannot tokenize prompt: {0}")]
    Text(#[from] sentencepiece::SentencePieceError),
    #[error("Inference failed: {0}")]
    Inference(#[from] ort::Error),
    #[error("No token was available at step {0}")]
    NoToken(usize),
    #[error("Generation cancelled")]
    Cancelled,
}

impl Request {
    /// Check standalone parameters and constraints without loading the model.
    /// Generation also resolves engine defaults and counts the actual T5 tokens.
    pub fn validate(&self) -> Result<(), GenerateError> {
        self.validate_parameters()?;
        crate::preferences::Defaults::default().resolve(self)?;
        Ok(())
    }

    fn validate_parameters(&self) -> Result<(), GenerateError> {
        let Temperature::Fixed(temperature) = self.temperature;
        let TokenBudget::Exact(budget) = self.token_budget;
        if !(0.0..=2.0).contains(&temperature) {
            return Err(GenerateError::Temperature);
        }
        if !(1..=2000).contains(&budget) {
            return Err(GenerateError::Budget);
        }
        if self.prompt.trim().is_empty() {
            return Err(GenerateError::Empty);
        }
        Ok(())
    }
}

impl Engine {
    /// Compose one piece, enforcing all required rules before returning MIDI bytes.
    pub fn generate(&mut self, request: &Request) -> Result<Composition, GenerateError> {
        self.generate_with_cancel(request, || false)
    }

    /// Stop when the callback returns true before encoding, at a step boundary,
    /// or before MIDI conversion. A cancelled engine remains usable.
    pub fn generate_with_cancel(
        &mut self,
        request: &Request,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<Composition, GenerateError> {
        request.validate_parameters()?;
        let rules = self.defaults.resolve(request)?;
        if cancelled() {
            return Err(GenerateError::Cancelled);
        }
        let Temperature::Fixed(temperature) = request.temperature;
        let TokenBudget::Exact(budget) = request.token_budget;
        let ids = self.tokenizer.encode(&request.prompt)?;
        if ids.len() > 512 {
            return Err(GenerateError::TooLong(ids.len()));
        }
        let seed = match request.seed {
            Seed::Fixed(n) => n,
            Seed::Random => getrandom::u32().map_err(GenerateError::Random)?,
        };
        let mut controls = rules.steering(budget)?;
        let start = self.network.metal_seconds().unwrap_or_default();
        let memory = self.network.encode(&ids)?;
        let mut sampler = Sampler::new(seed, temperature);
        let mut prefix = vec![1];
        for _ in 0..budget {
            if cancelled() {
                return Err(GenerateError::Cancelled);
            }
            let mut logits = self.network.logits(&prefix, &memory)?;
            controls.mask(&mut logits);
            let id = sampler
                .next(&logits, prefix.len())
                .ok_or(GenerateError::NoToken(prefix.len()))?;
            controls.observe(id);
            prefix.push(id);
        }
        prefix.remove(0);
        if cancelled() {
            return Err(GenerateError::Cancelled);
        }
        let mut score = remi::decode(&prefix)?;
        controls.finish(&mut score, &rules.required)?;
        let preferences = rules.report(&score);
        let midi = midi::write(&score)?;
        Ok(Composition {
            metal_seconds: self.network.metal_seconds().map(|end| end - start),
            preferences,
            midi,
            seed,
            temperature,
            token_budget: budget,
            tokens: prefix,
            device: self.device,
            instruments: score.instruments(),
            tempos: score.tempos,
            meters: score.meters,
            note_count: score.notes.len(),
        })
    }
}
