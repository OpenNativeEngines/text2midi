# Pilot measurements

**22 December 2026** · [Procedure and inputs](validation.md) · [Builds](builds.md)

## Compatibility

Each full comparison uses seeds 133 and 337 at temperatures 1, 0 and 0.7,
512 generated IDs per request. A prefix comparison checks 524 last-position
scores at six lengths for each of the two prompts. Values below are the
largest absolute differences before sampling. The reference uses the paired
runner's evaluation model and sampler with the same checkpoint bound from
verified FP32 slices.

| Device and environment | CPU reference | Identical IDs | Largest logit difference |
| --- | --- | ---: | ---: |
| Apple Silicon CPU, native | PyTorch 2.7.1 | 3,072 / 3,072 | 0.00001431 |
| Apple Silicon Metal, native | PyTorch 2.7.1 | 3,072 / 3,072 | 0.00001431 |
| Linux x64, translated | PyTorch 2.8.0+cpu | 3,072 / 3,072 | 0.00001050 |
| Windows x64, translated | PyTorch 2.8.0+cpu | 3,072 / 3,072 | 0.00000859 |

The Mac used macOS 26.6.2 arm64 on an M5 Pro with 64 GiB of unified memory,
Python 3.11.14, Transformers 4.57.6 and SentencePiece 0.1.99 for reference
generation. The x64 reference environments use Python 3.12.14, Transformers
4.55.4 and SentencePiece 0.2.1. The native library uses SentencePiece C++ 0.2.1
and ONNX Runtime 1.31.0. CPU comparisons configure four intra-op threads.
The six cases are regression evidence. Other prompts, devices, kernels and
runtime versions may differ.

All four paths produced byte-identical MIDI files and identical token IDs
for each of the six reference cases and both guided compositions. Guided
requests were checked against their musical requirements and each other.
The original runner has no corresponding controls.

## What was exercised

- The macOS CLI runs with the network denied and model directories read-only.
  The library checks every original file before binding its contents. Tests
  cover altered data of the expected length, excessive prompt length, missing
  files, random seed replay, cancellation, Unicode paths and replacement safety.
- Linux x64 ELF and Windows x64 PE executables ran on Apple Silicon under
  Rosetta in isolated Linux guests with no network adapter. The Windows executable
  used Wine 10 and the Windows reference used Wine 12-rc2. The executable
  guests had read-only application and model mounts, with no Python or PyTorch
  installed. The reference interpreters ran separately. Both guests wrote
  the same MIDI bytes to a path containing spaces and an umlaut. Wine required
  a UTF-8 locale to pass that path through from the Linux guest. Its own
  `user32.dll` also needed Wine's zlib dependency.
  Translation and compatibility layers limit what these results establish.
- Mido 1.3.3 independently read, edited and reopened the fixed duet and six
  512-token pieces. Time division, notes, instruments, durations, velocities,
  meters and tempos matched the reference MIDI events. The six cases contain
  116, 118, 111, 115, 117 and 117 notes in the order specified above.
- The [trio](../examples/trio.json) yielded 110 notes on piano, bass and drums,
  3/4 and 500,000 µs per quarter. The [weighted request](../examples/composition.json)
  yielded 117 notes, all three wishes and 23/23, with 4/4 and 545,455 µs per
  quarter. Both passed independent checks for repeated attacks, required and
  excluded programs and their tempo and meter maps.
  The macOS CPU library example produced the same bytes as the CLI for
  the weighted request.
- The packaged macOS Core ML provider passed a 32-token smoke test. Metal reports
  command-buffer durations. CUDA and DirectML require separate hardware and
  provider-enabled runtimes. The CPU packages rejected unavailable CUDA and
  DirectML providers without writing a MIDI file.
- Each decoder accepted 1,999 and 2,000 music tokens with a 512-token text
  input and returned 524 finite scores. Across 23 [prefix lengths](validation.md#decoder-layout),
  skipping independent groups gave identical scores to a full pass on the
  Mac CPU and Metal. The largest absolute difference for this comparison
  on translated x64 was below 0.000008.
- With the Mac package on Metal, Mido verified a complete note for every
  supported meter at the minimum eight tokens for meter and tempo together.
  The tempo cases included 40 and 250 BPM. An exact roster of all 128 programs
  and drums gave 129 notes in 520 tokens. A budget of 519 was rejected and
  the previous file remained intact.
- In a conflict between a 110 BPM wish with weight 10 and compatible 120 BPM
  and minimum 115 BPM wishes with weights 8 and 5, the weighted strategy
  selected 120 BPM (13/23). The prioritized strategy selected 110 BPM.
  Both excluded the unsupported key preference from the score.

## 512-token runs on Apple Silicon

The [benchmark](validation.md#offline-and-performance-checks) launched the unpacked CLI three times
per configuration with networking denied, a fresh home and an empty executable
search path. It used the [same caption, temperature and seed](../examples/reference.json)
in every run. The controlled runs added only the [trio rules](../examples/trio.json).
Each CLI process loaded its own model. The filesystem cache could be warm.

Values are seconds, except for peak process memory. Each cell gives the median
and range. Startup includes file verification and model loading. Wall time
includes process launch and MIDI output.

| Measurement | CPU | CPU with trio rules |
| --- | ---: | ---: |
| Verify files | 0.40 (0.35–0.41) | 0.39 (0.38–0.40) |
| Startup | 0.72 (0.69–0.83) | 0.66 (0.65–0.70) |
| Generation | 23.42 (22.83–27.03) | 23.94 (22.71–37.70) |
| Wall time | 24.31 (23.55–27.78) | 24.67 (23.40–38.38) |
| Peak RSS in GiB | 1.91 (1.91–1.92) | 1.91 (1.91–1.92) |

The paired PyTorch 2.7.1 reference generated the same 512 IDs in a median of
33.53 seconds (32.77–39.30). Its three calls shared a single Python process,
which peaked at 1.51 GiB RSS. The CPU generation median was 30% lower than
the reference on this host. Adding the trio constraints changed the median
by +2.2%. Individual runs varied more than this difference.

| Measurement | Metal | Metal with trio rules |
| --- | ---: | ---: |
| Verify files | 0.39 (0.38–0.39) | 0.39 (0.38–0.39) |
| Startup | 0.68 (0.67–0.70) | 0.65 (0.64–0.67) |
| Generation | 6.95 (6.92–7.13) | 6.84 (6.77–6.93) |
| GPU commands within generation | 5.25 (5.24–5.27) | 5.18 (5.17–5.23) |
| Wall time | 7.70 (7.66–7.86) | 7.53 (7.47–7.65) |
| Peak RSS in GiB | 1.94 (1.94–1.94) | 1.94 (1.94–1.94) |

The Metal generation median was 3.37 times as fast as the native CPU path.
With constraints it varied by −1.6%. RSS excludes separate GPU allocations.
The six runs of each request gave identical MIDI bytes across CPU and Metal.
Mido independently checked, edited and reopened all twelve files.

## Translated x64 diagnostics

The two guests shared the Mac with other workloads. Each row summarizes
the six different 512-token compatibility cases above, one run per case.
The times include translation overhead. Native x64 benchmarking still
requires three repetitions of the same request on each target.

| Guest process | Median startup in s (range) | Median generation in s (range) | Highest reported process memory |
| --- | ---: | ---: | ---: |
| Linux x64 via Rosetta | 5.59 (4.21–9.35) | 162.98 (113.04–201.88) | 2.015 GiB |
| Windows x64 via Wine and Rosetta | 6.54 (5.26–7.04) | 166.93 (121.93–235.66) | 1.781 GiB |

Memory figures exclude the rest of the virtual machine. Windows reports
the process peak working set as exposed by Wine.

## Local packages

These are local draft builds without model weights. Sizes are rounded.
The inventory includes build dependencies and the CLI.

| Target | ZIP size | CycloneDX components |
| --- | ---: | ---: |
| macOS arm64 | 13.4 MiB | 85 |
| Linux x64 | 12.7 MiB | 82 |
| Windows x64 | 8.4 MiB | 80 |

Two independent Cargo builds with remapped paths on the same Mac produced
identical CLI bytes. Each inventory passed the CycloneDX 1.5 schema and
dependency graph checks. The [package checks](builds.md#package) verify
the runtime files against their pinned archives.

## Release status

The local Windows build uses the GNU target. CI targets MSVC. Linux and Windows
still require clean installations on native x64 hosts and timing comparisons
against their own CPU runners. GitHub-hosted CI and the tag-triggered provenance
job have not run for these local builds. The local macOS executable has an
ad hoc signature. The runtime has a verified Microsoft Developer ID signature.
No package has been notarized or signed with a project distribution identity.
