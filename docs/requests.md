# Generation requests

**Text2midi draft** · [Pilot plan](plan.md) · [Reference tests](validation.md)

The [Rust example](../examples/compose.rs) and [JSON request](../examples/composition.json)
describe the same composition. The names and behavior apply to Text2midi alone.

## One request

This session needs piano and a tempo between 100 and 130 BPM. The caller would
also like an alto saxophone, a tempo of 110 BPM and a 4/4 meter.

```rust
use text2midi::draft::{
    Engine, Instrument::Program, InstrumentMode, Instruments, Meter, PreferenceStrategy,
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
    .require(Instruments::AtLeast(vec![Program(0)]))
    .require(Instruments::Exclude(vec![Program(30)]))
    .require(Tempo::Between(100..=130))
    .prefer(Instruments::AtLeast(vec![Program(65)]).weight(10))
    .prefer(Tempo::Exact(110).weight(8))
    .prefer(TimeSignature::Exact(Meter::FourFour).weight(5));

let result = engine.generate(&request)?;
```

Load the engine once and reuse it across requests. A request can override
instance settings for one call, for example with
`.preference_strategy(PreferenceStrategy::Prioritized)`. No choice changes
other requests or creates a process-wide default.

Use `request.validate()` for a standalone preflight with the built-in defaults.
Generation resolves the engine's settings before checking the request. The
prompt token count requires the loaded tokenizer. For cooperative cancellation
call `engine.generate_with_cancel(&request, || cancelled())` with a callback
that returns true to stop. It runs before encoding, at music token boundaries
and before MIDI conversion. A cancelled engine can accept a new request.

## Inputs and modifiers

The UTF-8 prompt must contain text and fit in 512 T5 tokens including the final EOS.
Reject longer input with the actual count and limit. Keep the text limit
separate from the number of generated music tokens. Describe style, mood, key
and harmony in the prompt. The pilot makes no guarantees about these wishes.

| Parameter | Pilot modifiers | Meaning |
| --- | --- | --- |
| Seed | `Fixed`, `Random` | Use a `u32` or choose one and return it for replay. Default random. |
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

The file reserves channel 10 for drums and assigns up to 15 melodic programs
per MIDI port. A player must honor MIDI Port events to keep larger ensembles
on separate channels.

Omit the list to leave instrumentation open. A bare list uses the request's
mode, then the instance's mode. If neither exists, return `MissingInstrumentMode`
and list the supported choices. An explicit modifier always takes precedence.

In JSON the same options use snake case. With a bare list, put
`"instrument_mode": "only_from"` on the request. With an explicit modifier
use a rule like `{"instruments":{"exact":[{"program":0},{"program":32},"drums"]}}`.
The [trio](../examples/trio.json) shows a complete example.

## Requirements and preferences

For each musical rule the caller chooses `require` or `prefer`. A parameter
can occur in several rules. Check for contradictions before inference, such as
a required minimum of 140 BPM and a required maximum of 100 BPM. With no
musical rules, bypass all steering and preserve the reference token sequence.

| Outcome | `require` | `prefer` |
| --- | --- | --- |
| Unsupported | Reject the request and identify the unsupported option. | Report it separately and exclude it from scoring. |
| Conflicts with a requirement | Explain which requirements conflict. | Honor the requirement and report the unmet wish. |
| Unmet after generation | Return an error without publishing a MIDI file. | Return the composition and the evaluation. |

Constraints filter tokens during composition. Positions move forward within
each bar. A guided request reserves four tokens per missing instrument, with
room for at least one complete note including its program. Tempo alone or
meter alone needs at least seven tokens. Both together need eight. With no
instrument rules, all 128 programs and drums remain available. Chords can
use different pitches while avoiding repeated attacks on the same program
and pitch at the same tick. The pilot selects one integer
tempo for the whole piece when targeting a tempo, including ranges. It
conditions the model on the closest of its 32 tempo values and writes the
requested value to the nearest integer microsecond per quarter note.
For example, 120 BPM uses the 121.29 BPM model token and 500,000
microseconds per quarter note in MIDI.

The engine checks actual notes, tempo and meter before returning a file. It
rejects an empty composition and never inserts notes to satisfy a rule.
When tempo steering is active, use the MIDI bytes in the result. Replaying
the raw tokens alone with `decode_tokens` gives the model's approximate tempo.

## Preference strategies

Only preferences have weights. Use positive integers with an instance default
of 1 unless configured otherwise. The request's `preference_weight` overrides
the instance value. A weight on a single preference takes precedence over both.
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
the highest level.

The pilot tries each supported wish as the starting point of a compatible set,
then adds feasible wishes in descending weight order. It takes the highest-ranked
set found and samples once. Stable request order breaks ties. This is a
heuristic. It does not search every subset or generate alternative pieces.
The score in the response evaluates the actual events, including any wishes
that the composition satisfied incidentally.

## Results and CLI

Expose MIDI bytes through `result.midi()` and the effective seed through
`result.seed()`. Include the effective parameters, instruments, tempo and
meter events and note count. Report `fulfilled_preferences()`,
`unfulfilled_preferences()` and `unsupported_preferences()` with reasons for
misses. `preference_score()` returns the weighted fraction or per-level counts,
and no score when nothing can be evaluated.

Temperature uses 32-bit floating point. A JSON report may therefore show
an input of `0.7` as `0.699999988079071`. Both values select the same
temperature when replayed.

`engine.capabilities()` and the CLI expose supported parameters, modifiers,
required and preferred modes, strategies, bounds, defaults and draft status.

```sh
text2midi draft capabilities --json

text2midi draft generate-midi --model-dir ./models \
  --prompt "A relaxed jazz session" --seed 133 --output song.mid

text2midi draft generate-midi --model-dir ./models \
  --request examples/composition.json --output song.mid --json
```

Use either `--request` or `--prompt` with optional `--seed`, `--temperature`
and `--token-budget`. Choose `--device` independently. With `--json`, standard
output contains one report and command errors use an `error` field on standard
error. Exit status 2 indicates argument syntax and 1 a failed request. The CLI
writes to a temporary file beside the requested destination and replaces it
atomically after validation. The parent directory must exist.
