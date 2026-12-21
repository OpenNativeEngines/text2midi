# Generation requests

**Text2midi draft 0.2** · [Pilot plan](plan.md) · [Reference tests](validation.md)

These examples describe a proposed interface. The library and CLI are still
in planning. The names and behavior apply to Text2midi alone.

## One request

This session needs piano and a tempo between 100 and 130 BPM. The caller would
also like an alto saxophone, a tempo of 110 BPM and a 4/4 meter.

```rust
use text2midi::draft::{
    Engine, Instrument::*, InstrumentMode, Instruments, Meter, PreferenceStrategy,
    Request, Seed, Temperature, Tempo, TimeSignature, TokenBudget,
};

let mut engine = Engine::load(model_dir)?
    .with_default_instrument_mode(InstrumentMode::OnlyFrom)
    .with_default_preference_strategy(PreferenceStrategy::Weighted)
    .with_default_preference_weight(1);

let request = Request::new("A relaxed evening jazz session")
    .seed(Seed::Fixed(133))
    .temperature(Temperature::Fixed(0.9))
    .token_budget(TokenBudget::Exact(512))
    .require(Instruments::AtLeast(vec![AcousticPiano]))
    .require(Instruments::Exclude(vec![DistortionGuitar]))
    .require(Tempo::Between(100..=130))
    .prefer(Instruments::AtLeast(vec![AltoSax]).weight(10))
    .prefer(Tempo::Exact(110).weight(8))
    .prefer(TimeSignature::Exact(Meter::FourFour).weight(5));

let result = engine.generate(&request)?;
```

Load the engine once and reuse it across requests. A request can override
instance settings for one call, for example with
`.preference_strategy(PreferenceStrategy::Prioritized)`. No choice changes
other requests or creates a process-wide default.

## Inputs and modifiers

The UTF-8 prompt must contain text and fit in 512 T5 tokens including the final EOS.
Reject longer input with the actual count and limit. Keep the text limit
separate from the number of generated music tokens. Describe style, mood, key
and harmony in the prompt. The pilot makes no guarantees about these wishes.

| Parameter | Pilot modifiers | Meaning |
| --- | --- | --- |
| Seed | `Fixed`, `Random` | Use a `u32` or choose one and return it for replay. |
| Temperature | `Fixed` | Finite value from 0 to 2, default 1. Zero selects the highest score. |
| Token budget | `Exact` | Generate 1–2,000 REMI IDs, default 512. This counts neither seconds nor notes. |
| Tempo | `Exact`, `Between`, `AtLeast`, `AtMost`, `OneOf` | 40–250 quarter notes per minute. Bounds are inclusive. |
| Meter | `Exact`, `OneOf`, `OnlyFrom` | 1/4, 2/4, 3/4, 4/4, 5/4, 6/4, 3/8, 6/8 or 12/8 |
| Instruments | `Exact`, `OnlyFrom`, `AtLeast`, `Exclude` | General MIDI programs 0–127 plus drums |

`OneOf` selects one value for the whole piece. `OnlyFrom` permits changes
within a set. Use parameter-specific Rust types so invalid combinations such
as `Seed::Between` cannot be expressed.

For a requested trio of piano, bass and drums, `Exact` requires all three and
no other instruments. `OnlyFrom` allows a duo drawn from the trio. `AtLeast`
allows an extra saxophone but still requires the whole trio. `Exclude` forbids
the listed instruments. Count a program only when it has a note with positive
velocity and duration. An empty track cannot satisfy a requirement.

Omit the list to leave instrumentation open. A bare list uses the request's
mode, then the instance's mode. If neither exists, return `MissingInstrumentMode`
and list the supported choices. An explicit modifier always takes precedence.

Future candidates include key (`Exact`, `OneOf`, `Exclude`), temperature
(`Between`, `Linear`) and token budgets (`AtMost`, `Between`). Keep these out
of advertised capabilities until their behavior is defined and tested.

## Requirements and preferences

For each musical rule the caller chooses `Required` or `Preferred`. A parameter
can occur in several rules. Check for contradictions before inference, such as
a required minimum of 140 BPM and a required maximum of 100 BPM. With no
musical rules, bypass all steering and preserve the reference token sequence.

| Outcome | `require` | `prefer` |
| --- | --- | --- |
| Unsupported | Reject the request and identify the unsupported option. | Report it separately and exclude it from scoring. |
| Conflicts with a requirement | Explain which requirements conflict. | Honor the requirement and report the unmet wish. |
| Unmet after generation | Return an error without publishing a MIDI file. | Return the composition and the evaluation. |

During generation, remove choices that violate requirements. Use the remaining
choices to steer the music toward the caller's preferences. Apply meter limits
to positions within each bar and instrument limits to programs and drum notes.
When targeting an exact tempo, condition on the nearest of the 32 model tempo
values. Write the selected tempo to the nearest integer microsecond per quarter
note. For example, 120 BPM uses the 121.29 BPM model token and 500,000
microseconds per quarter note in MIDI.

Evaluate the final events separately. Reject a result with no playable notes.
Never add filler notes to satisfy a missing instrument. A single generation
pass cannot guarantee the best possible composition across all continuations.

## Preference strategies

Only preferences have weights. Use positive integers with an instance default
of 1 unless configured otherwise. An explicit weight overrides the default.
When preferences are present, choose a strategy on the request or the engine.
If neither supplies one, return `MissingPreferenceStrategy`. Requests without
preferences need no strategy.

- **Weighted** divides the sum of fulfilled weights by the sum of supported
  preference weights. Multiplying all weights by the same factor preserves
  the ranking. Count each rule once, regardless of how often a note occurs.
- **Prioritized** compares the number of fulfilled rules at each distinct
  weight, from highest to lowest. Only a tie advances to the next level.

For the example above, assume both pieces satisfy every requirement. Piece A
fulfills only the saxophone preference (10). Piece B fulfills tempo and meter
(8 + 5). `Weighted` favors B with 13/23 over 10/23. `Prioritized` favors A at
the highest level. Test these decisions with fixed event sequences.

## Results and CLI

Expose MIDI bytes through `result.midi()` and the effective seed through
`result.seed()`. Include the effective parameters, instruments, tempo and
meter events and note count. Report `fulfilled_preferences()`,
`unfulfilled_preferences()` and `unsupported_preferences()` with reasons for
misses. `preference_score()` returns the weighted fraction or per-level counts,
and no score when nothing can be evaluated.

`engine.capabilities()` and the CLI expose supported parameters, modifiers,
required and preferred modes, strategies, bounds, defaults and draft status.

```sh
text2midi draft capabilities --json

text2midi draft generate-midi --model-dir ./models \
  --prompt "A relaxed jazz session" --seed 133 --output song.mid

text2midi draft generate-midi --model-dir ./models \
  --request composition.json --output song.mid
```

Use the same validation and generation logic for simple flags and structured
requests. Provide machine-readable results and actionable diagnostics. Support
cancellation and replace the destination atomically only after successful validation.
