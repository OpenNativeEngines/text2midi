# Text2midi CPU pilot

**Draft 0.2 · 21 December 2026** · [Request design](requests.md) · [Model and reference tests](validation.md)

The pilot will turn a text description into an editable Standard MIDI File on
macOS with Apple Silicon, Windows x64 and Linux x64. A Rust library and a small CLI
will run locally on the CPU. Once the five original model files are available,
generation must work offline without Python, PyTorch, a GPU or a conversion step
for the user. We will distribute the software separately from the weights.

## First experiment

**Can we reproduce the next token from the original checkpoint?** Start on Apple
Silicon with a fixed caption and short, known sequences of music tokens. Verify
that we can read the tensors at fixed byte offsets without evaluating pickle.
Run the encoder once and compare the decoder's 524 scores and the sampled ID
with the reference at each prefix length. Check the sampler separately with
recorded scores to isolate differences in random number use.

The proposed weight mapping and exact token agreement are unverified. If either
fails, identify the first mismatch before building the rest of the interface.
The [reference procedure](validation.md) defines the inputs and checks.

## Design decisions

- **Rust first.** Use Rust 2024 and one Cargo package with a library and a CLI.
  Keep model loading, inference, sampling, musical rules and MIDI conversion in
  small modules. The CLI handles arguments, diagnostics and file output.
- **C++ where it helps.** Reuse native libraries through Rust bindings. Introduce
  custom C++ where it simplifies the implementation or profiling demonstrates a
  gain. Use CMake for native dependencies as needed.
- **Applications choose the policy.** Callers decide which conditions must hold,
  which are preferences and how to weigh them. With no musical conditions, the
  same prompt, seed, temperature and budget must reproduce the token sequence
  from that platform's reference runner. Different platforms may disagree.
- **Follow the [ONE design principles](https://github.com/OpenNativeEngines/spec).**
  Use the same names, units, defaults and recovery guidance in code, CLI help and
  examples. Mark draft features explicitly and let callers opt in. Each feature
  needs its own decision to become stable. This API belongs to Text2midi.

| Component | Planned implementation |
| --- | --- |
| Text input | [SentencePiece](https://docs.rs/sentencepiece/) with T5 legacy token handling |
| Inference | FP32 ONNX Runtime CPU via [`ort`](https://github.com/pykeio/ort), with a pinned binding and runtime pair |
| Sampling | Rust implementation of the reference CPU draws |
| Music output | A small decoder for the 524 REMI IDs and [`midly`](https://docs.rs/midly/) for MIDI writing |
| Integrity | SHA-256 via [`sha2`](https://docs.rs/sha2/) |
| Verification | Cargo tests and an independent MIDI reader in the test environment |

## Milestones

| Step | Evidence to collect |
| --- | --- |
| 0. Feasibility | Verified tensor mapping, matching next-token decisions on fixed prefixes and a standalone sampler comparison |
| 1. MIDI | The fixed token stream yields the expected notes, programs, timing and tempo. An independent reader can edit and reopen the file. |
| 2. Inference | All 512 generated IDs match each platform's reference for the agreed cases. |
| 3. Library and CLI | The same request produces equivalent results and errors through both interfaces. Loading once, cancellation and safe output replacement work. |
| 4. Requirements | Tempo, meter and instrumentation pass independent checks. Impossible requests fail explicitly. |
| 5. Preferences | Both strategies pass the [scoring examples](requests.md#preference-strategies) and report unmet and unsupported wishes. |
| 6. Portability | The packaged CPU engine completes real generation with networking blocked on all three platforms. |
| 7. Performance | Per-platform measurements cover package size, cold start, 512-token generation, peak memory and the cost of musical controls. |
| 8. Release | A clean installation passes the offline checks. The release includes verifiable build provenance and license notices. |

## Licensing and distribution

**Most Permissive FIRST!** Prefer [MIT-0](https://opensource.org/license/mit-0)
for original ONE code. When dependencies meet the same needs, prefer the one
with fewer redistribution obligations. This is a licensing proposal.

Keep the [AMAAI code's MIT notice](https://github.com/AMAAI-Lab/Text2midi/blob/f3245ee402b29ba00b86c6eb9813032f3f05954f/LICENSE)
with any adapted code. Track the Apache-2.0 terms of the [checkpoint](https://huggingface.co/amaai-lab/text2midi)
and [FLAN-T5 resources](https://huggingface.co/google/flan-t5-base) separately.
Document the REMI vocabulary's origin and changes and include its Apache-2.0 license.
Review direct and transitive dependencies, including native libraries, and
document any terms affecting generated music separately.

Pin toolchains, dependency versions and checksums. Build on each target with
ONNX Runtime telemetry disabled. Publish a software bill of materials, SHA-256
checksums and [signed build attestations](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/use-artifact-attestations).
Use Developer ID signing and notarization on macOS and Authenticode on Windows
when the relevant certificates are available. Document how to verify each package.

## Outside the pilot

A common ONE API, general SDK and stable C ABI can follow experience with the
library. GPU acceleration, quantization, automatic downloads, model management,
audio rendering, a GUI, generating multiple compositions to pick a winner and
integration with a desktop release are outside this pilot.
