use clap::ValueEnum;
use serde_json::{Value, json};

use crate::draft::{Device, Engine};
use crate::preferences::Defaults;

/// Query the draft without opening a model or loading ONNX Runtime.
pub fn capabilities() -> Value {
    describe(&Defaults::default(), Device::Cpu)
}

fn describe(defaults: &Defaults, device: Device) -> Value {
    let modes = ["exact", "only_from", "at_least", "exclude"];
    let optional: Vec<_> = Device::value_variants()
        .iter()
        .filter(|&&d| d != Device::Cpu)
        .collect();
    json!({
        "engine": "text2midi",
        "version": env!("CARGO_PKG_VERSION"),
        "status": "draft",
        "operation": "generate-midi",
        "device": {
            "default": "cpu", "selected": device,
            "optional_providers": optional,
            "requires_compatible_runtime": true
        },
        "prompt": { "unit": "T5 tokens including EOS", "max": 512 },
        "seed": { "modifiers": ["fixed", "random"], "default": "random", "min": 0, "max": u32::MAX },
        "temperature": { "modifiers": ["fixed"], "min": 0, "max": 2, "default": 1 },
        "token_budget": { "modifiers": ["exact"], "unit": "REMI tokens", "min": 1, "max": 2000, "default": 512 },
        "musical_rules": ["require", "prefer"],
        "tempo": {
            "unit": "BPM", "min": 40, "max": 250, "step": 1,
            "modifiers": ["exact", "between", "at_least", "at_most", "one_of"]
        },
        "meter": {
            "values": crate::rules::meters().collect::<Vec<_>>(),
            "modifiers": ["exact", "one_of", "only_from"]
        },
        "instruments": {
            "programs": {"min": 0, "max": 127}, "drums": true, "modifiers": modes
        },
        "instrument_mode": { "choices": modes, "default": defaults.mode },
        "preference_strategy": { "choices": ["weighted", "prioritized"], "default": defaults.strategy },
        "preference_weight": { "min": 1, "max": u32::MAX, "default": defaults.weight.unwrap_or(1) },
        "output": { "format": "SMF 1", "ticks_per_quarter": crate::music::PPQ },
    })
}

impl Engine {
    pub fn capabilities(&self) -> Value {
        describe(&self.defaults, self.device)
    }
}
