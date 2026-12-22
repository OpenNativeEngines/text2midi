# Text2midi pilot

**Draft** · [Request API](requests.md) · [Validation](validation.md) · [Results and gaps](results.md) · [Builds](builds.md)

The goal is an offline path from a text description to an editable Standard
MIDI File on macOS with Apple Silicon, Windows x64 and Linux x64. A Rust
library and a small CLI share the same implementation. CPU is the baseline.
Apple Silicon also has an opt-in Metal decoder.

## Design decisions

- **Five original files.** Use the [pinned checkpoint and T5 resources](validation.md#five-original-files)
  directly. Check the exact file sizes and digests before inference. Each load
  reads the tensors at reviewed byte ranges. Python objects are never evaluated.
- **Rust first.** Rust 2024 and Cargo own the model layout, graphs, sampling,
  musical rules, REMI decoding and MIDI writing. The CLI handles arguments,
  cancellation, diagnostics and atomic file replacement. CMake builds SentencePiece.
  The Apple GPU implementation uses a private Objective-C++ bridge and Metal shaders.
- **Reference behavior.** With no musical rules, compare every generated token to
  the paired platform runner. There is no cross-platform seed guarantee. A
  requested musical rule can change the composition. Validate hard conditions on
  the actual events before returning bytes. The caller chooses how to weigh wishes.
- **Scope.** Follow the [ONE design principles](https://github.com/OpenNativeEngines/spec).
  Applications opt in through `text2midi::draft` or the `draft` subcommand.
  This pilot does not establish a shared operation, SDK or stable C ABI.

## Acceptance checks

The [results](results.md) distinguish completed measurements, translated runs
and checks still requiring a target host.

| Step | Evidence |
| --- | --- |
| 0. Checkpoint | Recreate 406 tensor records over 405 storage ranges. Match tokenizer, encoder, 524 scores per prefix and isolated sampler decisions. |
| 1. MIDI | Decode the fixed duet and six full streams. Compare musical events with the reference, edit and reopen with Mido. |
| 2. Inference | Match all 512 IDs for each caption and temperature on the platform's CPU runner. Stop at the first discrepancy. |
| 3. Library and CLI | Match results and validation. Test engine reuse, random seed replay, cancellation, Unicode paths and safe replacement. |
| 4. Requirements | Verify tempo, meter and actual playing instruments. Reject impossible combinations before sampling. |
| 5. Preferences | Exercise both strategies, equal priorities, scaling, overrides, unsupported rules and unmet wishes. |
| 6. Portability | Generate with packaged CPU builds on all targets with the network disabled and read-only model files. |
| 7. Performance | Report size, cold startup, median and range for 512 tokens, controls and peak memory. Target a CPU median at least as fast as the local reference and less than 4 GiB peak RSS. |
| 8. Distribution | Verify a clean extraction, licenses, locked dependency inventory, checksums and signed build provenance before release. |

## Inference

The native loader uses [SentencePiece](https://docs.rs/sentencepiece/) with T5
legacy token handling. It constructs small, in-memory ONNX graphs for FLAN-T5
and the custom decoder. The encoder projects cross-attention keys and values
once per prompt. At each step, the decoder recomputes all rows that can
influence the next prediction. It skips [independent groups](validation.md#decoder-layout)
and projects only the final row to the vocabulary. The sampler advances
the CPU generator for every position in the original prefix.

The FP32 CPU path uses [ONNX Runtime](https://github.com/microsoft/onnxruntime)
through [ort](https://github.com/pykeio/ort). On Apple Silicon the CPU decoder
uses Accelerate for dense projections. On Metal, one command buffer handles
the full decoder at each step. The sampler and MIDI conversion stay on CPU.
The [device table](builds.md#devices) lists additional experimental providers.

## Distribution boundaries

Original ONE code uses [MIT-0](../LICENSE). Keep the [notices](../NOTICE) and
third-party licenses with the package. Distribute software separately from
weights. The pilot has no model manager, audio renderer, GUI, quantization or
desktop release integration. It samples one composition per request.
