# Model compatibility and validation

**Text2midi draft** · [Pilot plan](plan.md) · [Requests](requests.md) · [Results](results.md)

Run the following checks from the repository root. Python, PyTorch, reference
tools and model weights stay outside the software packages.

## Five original files

Resolve these paths under the caller's model directory. Use the pinned
[AMAAI checkpoint](https://huggingface.co/amaai-lab/text2midi/tree/9bc91479c4a9b08a9a28a7dcfb3f1a56ee2ded36)
and [Google FLAN-T5 Base resources](https://huggingface.co/google/flan-t5-base/tree/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2).
The checkpoint already contains the encoder weights.

| Relative path | Bytes | SHA-256 |
| --- | ---: | --- |
| `text2midi/pytorch_model.bin` | 901867614 | `d94e8d7dda9207ed734268933629d4a4b7a1a6ce84c77299f610d3470448bfc1` |
| `text2midi/flan-t5-base/config.json` | 1404 | `7c1853dbfa0e4aac093eb109a358b6ab25fe86b7c15185a91322f0ed26f0f940` |
| `text2midi/flan-t5-base/special_tokens_map.json` | 2201 | `5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f` |
| `text2midi/flan-t5-base/spiece.model` | 791656 | `d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86` |
| `text2midi/flan-t5-base/tokenizer_config.json` | 2537 | `4c55124402e4ce48c7125d04b9af152a125eda9e7c80829f8f99f2ec69f3f68d` |

## Manual x64 CPU regression check

Open [Native pilot](https://github.com/OpenNativeEngines/text2midi/actions/workflows/native.yml),
choose **Run workflow** and select the branch or tag to check. There are no
other inputs. Only manual runs download the five files above, and only in
the Windows Server 2022 and Ubuntu 24.04 x64 jobs. The existing macOS job
stays model-free. Each x64 job checks its own ZIP independently.

After package upload, `tools/check_models.py` extracts and verifies that ZIP
again, logs the CPU and highest required GLIBC version per Linux binary and
downloads the files into temporary storage. It checks every size and SHA-256
before running `tools/check_build.py` on CPU with a 90-minute step limit.
The six 512-token sequences and MIDI event digests come from the published
fixtures. The two controlled requests use independent MIDI checks. This
does not run PyTorch on the host or enforce offline operation. Investigate
any fixture mismatch against a reference captured on the same host before
drawing conclusions about PyTorch parity.

Inspect the job log for the first differing token (one-based) and the
`model-check-<target>` artifact for completed JSON reports and MIDI files,
including partial results on failure. Model files are never cached or
uploaded. Load, generation and wall times and peak process memory on shared
runners are diagnostics only. Use the separate procedure below for benchmarks.

## Verify the loading path

1. Inspect the verified [PyTorch archive layout](https://docs.pytorch.org/docs/2.8/notes/serialization.html)
   during development. Treat pickle instructions as data. Never execute objects
   or functions named by the checkpoint. Confirm the tensor data is accessible
   as uncompressed byte ranges and account for shared embedding storage.
2. Check each expected name, type, shape, stride, byte order, offset and length.
   Reject unexpected tensors, unexplained overlap and out-of-bounds ranges.
   Generate reviewable tensor metadata and separate encoder and decoder ONNX
   graphs containing external references instead of learned weights.
3. At runtime, verify sizes and SHA-256 before use. Pass the same verified
   checkpoint buffer to both graphs via [external initializers in memory](https://docs.rs/ort/latest/ort/session/builder/struct.SessionBuilder.html#method.with_external_initializer_file_in_memory).
   Test this with the pinned Rust binding on each platform and measure copying
   during session creation. The native loader must never interpret pickle.

The development tool only examines the archive after verifying the checkpoint
digest. It reads opcode records as data with `pickletools.genops`. The shipped
engine uses the compiled index and does not parse the archive or pickle.
Recreate and compare the index with Python 3.11 or newer on a POSIX host.

```sh
export TEXT2MIDI_MODELS=/absolute/path/to/models
python tools/index_checkpoint.py "$TEXT2MIDI_MODELS/text2midi/pytorch_model.bin" > target/review.tsv
cmp assets/tensors.tsv target/review.tsv
```

## Reproduce the reference

Use the [pinned model architecture](https://github.com/AMAAI-Lab/Text2midi/blob/f3245ee402b29ba00b86c6eb9813032f3f05954f/model/transformer_model.py).
Capture reference data separately on each target using the corresponding
released CPU runner. Record the runner revision, tokenizer packages, CPU,
operating system and thread count with each fixture.

| Target | Reference PyTorch |
| --- | --- |
| macOS arm64 | 2.7.1 |
| Windows x64 | 2.8.0 |
| Linux x64 | 2.8.0 |

Use the separately provisioned runner environment. The reference script
expects its `decoder.py` on Python's module path, with SHA-256
`d07fe7060238f184049c3c3951bf645317ee6b4953f04e47886a05740a2be63a`.
The optional `--midi` flag also needs the paired `text2midi.py`, vocabulary,
MidiTok and Symusic. The script constructs the same model on the meta device
and binds FP32 views of verified ranges using `torch.frombuffer`. It never calls
`torch.load`. Store the generated files locally and keep a separate directory
per platform.

```sh
export TEXT2MIDI_REFERENCE="$PWD/target/reference"
python tools/reference.py "$TEXT2MIDI_MODELS" "$TEXT2MIDI_REFERENCE" --midi
```

Set `ORT_DYLIB_PATH` as described in [Builds](builds.md#build-from-source).
Run the Rust tests from a shell with the independent MIDI test dependencies.
On Windows use PowerShell `$env:NAME = "value"` for environment variables.

```sh
python -m pip install --only-binary=:all: --require-hashes -r tools/requirements-test.txt
export PYTHON=python
cargo test --locked --release --offline -- --include-ignored --skip requested_device --test-threads=1
```

To compare a specific optional device with the platform CPU fixtures, set
`TEXT2MIDI_TEST_DEVICE` and run the reference tests alone. Use
`TEXT2MIDI_GPU` for the separate CLI smoke test.

```sh
TEXT2MIDI_TEST_DEVICE=metal cargo test --locked --release --offline --lib reference:: -- --ignored --nocapture --test-threads=1
TEXT2MIDI_GPU=metal cargo test --locked --release --offline --test cli requested_device -- --ignored
```

### What the comparison covers

1. Compare exact prompt IDs and attention masks using T5 legacy tokenization.
   Include Unicode, whitespace, special tokens, final EOS and the 512/513-token
   boundary. Compare the encoder output before checking the decoder.
2. Feed the same known music prefixes of lengths 1, 2, 8, 32, 128 and 512 to
   both decoders. Compare the 524 last-position logits. Use absolute and relative
   tolerances of `1e-4` initially to locate FP32 differences.
3. Preserve the dense decoder's 18 layers, width 768, eight heads and feed-forward
   width 1,024. Self-attention directly reshapes each contiguous Q, K and V
   projection to `[batch, 8, length, 96]`. The positional lookup uses the batch
   dimension. For one request, every position gets the first row. Compare
   the optimized decoder with a full pass over the same prefix.
4. Compare the sampler independently on fixed logits. Start with `BOS_None`
   (ID 1). At positive temperatures the reference scales the logits, applies
   `log_softmax` followed by `exp` and runs `torch.multinomial` once across
   all prefix positions, retaining only the last draw. Match the generator
   advancement across steps. At zero use the last position's argmax. Exclude
   the initial BOS from the output and run the full budget even if the model
   emits EOS.
5. With no musical rules, compare **all 512 generated IDs** for the captions
   below at temperature 1. Include additional runs at 0 and 0.7. A single ID
   mismatch against the corresponding platform reference fails the check.
   Record the first differing step and replay its shared prefix.

| Seed | Caption |
| ---: | --- |
| 133 | A melodic electronic piece with piano, acoustic guitar, alto saxophone, strings and electric bass. G minor, 4/4, medium tempo around 120 BPM. |
| 337 | A melodic ambient piece with soft piano, acoustic guitar and electric bass in G minor, 4/4, at 115 beats per minute. |

### Decoder layout

The direct view has a useful consequence. For a prefix of length `L`, one
self-attention head reads `L` consecutive blocks of 96 values. Each token row
contains eight such blocks. Every boundary that ends both a complete head and
a complete row divides the input into independent groups. Cross-attention
reads the same caption for every row. Residuals, normalization and feed-forward
layers operate within a row, so no layer crosses these boundaries.

Only the last group contributes to the final score. Its size in rows is
`L / gcd(L, 8)`. At 512 tokens this leaves 64 rows with one 512-position head.
At 511 tokens all rows remain. The decoder keeps the original head length
and causal order. It recalculates the group at each step. The sampler still
consumes draws for all `L` positions.

The model-free test checks every length from 1 to 2,000. The model-backed
test compares all 524 scores with a full pass at 23 lengths, including
nonmultiples of eight. Separate boundary tests use 1,999 and 2,000 music
tokens with a 512-token caption.

## Test MIDI without inference

Bundle the REMI configuration and 524 tokens in checkpoint order as data.
Use the following fingerprints to check the source and derived vocabulary.
Neither file is an extra download for the user.

| Artifact | Bytes | SHA-256 |
| --- | ---: | --- |
| AMAAI `vocab_remi.pkl` at the checkpoint revision | 27256 | `877d4511d6b9d5eea1c706199fe13a0de3d984c8f5d09c75d727ffe7f6f54ee6` |
| Derived `vocab_remi.json` | 13691 | `ba7c3f890496896bd22f67b9be11e645126791c45a8a5b59ff75c3cb3b941843` |

Verify every token is unique and maps to the expected ID. Decode this sequence
directly without loading the model.

```text
4 523 149 366 387 44 112 136 419 32 112 136
```

Read the resulting type 1 MIDI file with Mido 1.3.3 in a separate test environment.
Expect programs 0 and 32 playing pitches 60 and 48 respectively at tick zero,
both at velocity 79 for one quarter note, in 4/4 at 121.29 BPM. Edit one note,
save and reopen the copy. Confirm that only its note-on and note-off pitches
changed. Also test drums, meter and tempo changes, truncated note groups and
output with no playable notes.

With musical rules enabled, token sequences may change. Test the final events
against all requirements and compare preference reports with independent
counts. Cover conflicting constraints, unsupported options, missing instrument
modes and strategies, equal priorities, weight scaling and request overrides
that leave the next request unchanged.

The model-free Rust tests run with `cargo test --locked --release --offline`.
The following checks also need Mido and the `PYTHON` variable above. The
fixtures use SHA-256 over decoded time division, notes, programs, meter and
tempo from the reference MIDI files. Track layout and encoding details can vary.

```sh
cargo test --locked --release --offline --test midi -- --ignored
python tools/check_midi.py trio.mid --trio
python tools/check_midi.py jazz.mid --jazz
```

Use `examples/trio.json` and `examples/composition.json` respectively for these
two MIDI files. The reader also checks for duplicate attacks on a voice and
tick. For an unconstrained run use `--compare path/to/reference.mid`.

## Offline and performance checks

Run the packaged CLI and a library client with networking denied, empty caches,
no Python or PyTorch installed and no GPU dependency. Check for attempted network
access. Exercise read-only model directories, custom paths with spaces and Unicode,
missing or altered files, cancellation and repeated generation. Confirm failed
jobs leave any existing destination intact.

To test an extracted CLI directly, install the test dependencies above and
run the following in the source checkout. The default check uses the six
published token sequences and MIDI event digests in `tests/fixtures/remi.json`.
The test harness needs Python and Mido. The executable runs in a fresh
directory with an empty search path and loads the library from its package.
This check needs neither Cargo nor PyTorch on the test host.

```sh
python tools/check_build.py /path/to/text2midi "$TEXT2MIDI_MODELS" target/package-check
```

For the platform acceptance check, use a separate reference captured on
the target host. The verifier checks the operating system, CPU runner
version, thread count and decoder and checkpoint hashes.

```sh
python tools/check_build.py /path/to/text2midi "$TEXT2MIDI_MODELS" target/platform-check \
  --reference "$TEXT2MIDI_REFERENCE"
```

The check stops at the first differing token, independently reads and edits
each MIDI file and verifies both controlled requests. Reference MIDI files
from `--midi` enable an additional event-by-event comparison. The report
directory keeps the eight generated pieces and JSON results. Use a separate
output directory for each device. Append `--device metal` to check the Apple
GPU against the same CPU references.

Measure the native build and its reference on the same host with the same
caption, seed, temperature, four CPU threads and 512 generated IDs. Report
median and range over at least three runs. Separate file verification, cold
start, inference and total wall time. Record package size without models, peak
resident memory and the extra cost of enabling musical controls.

The benchmark helper runs the CLI as a new process each time with an empty
search path, a fresh home and a new working directory. Supply the executable
from an extracted package. Block networking externally. The helper does not
change the host's network settings. It uses the seed 133 caption, first
unchanged and then with the trio's rules applied to the same caption.

```sh
python tools/benchmark.py /path/to/text2midi "$TEXT2MIDI_MODELS" target/timing --runs 3
python tools/reference.py "$TEXT2MIDI_MODELS" target/baseline --seed 133 133 133 --temperature 1
```

For Metal use another output directory and append `--device metal` to the
benchmark command. File verification is included in startup time. The CLI
reports generation separately from the write and process startup. Peak RSS
measures process memory. Dedicated GPU memory needs separate instrumentation.
