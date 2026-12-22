//! Local Text2midi inference. The draft API may change.

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod accelerate;
mod capabilities;
mod device;
mod generate;
mod graph;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod metal;
mod midi;
mod model;
mod music;
mod network;
mod preferences;
#[cfg(test)]
mod reference;
mod remi;
mod request;
mod rules;
mod sampler;
mod tokenizer;

/// Experimental Text2midi interface.
///
/// Load an [Engine](draft::Engine) once, then call
/// [generate](draft::Engine::generate) for each [Request](draft::Request).
/// A [Composition](draft::Composition) contains MIDI bytes and the effective seed.
///
/// ```no_run
/// use text2midi::draft::{Engine, Request, Seed};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut engine = Engine::load("./models")?;
/// let request = Request::new("A jazz trio").seed(Seed::Fixed(133));
/// let piece = engine.generate(&request)?;
/// std::fs::write("jazz.mid", piece.midi())?;
/// # Ok(())
/// # }
/// ```
pub mod draft {
    pub use crate::capabilities::capabilities;
    pub use crate::device::Device;
    pub use crate::generate::{Composition, GenerateError};
    pub use crate::model::{Engine, ModelError};
    pub use crate::music::{Instrument, Meter, MeterEvent, TempoEvent};
    pub use crate::preferences::{
        InstrumentMode, Miss, Preference, PreferenceScore, PreferenceStrategy, PriorityLevel,
        WeightedRule,
    };
    pub use crate::remi::{MidiError, decode_tokens};
    pub use crate::request::{Request, Seed, Temperature, TokenBudget};
    pub use crate::rules::{Instruments, Rule, RuleError, Tempo, TimeSignature};
}
