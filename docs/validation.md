# Model compatibility and validation

**Text2midi draft 0.2** · [Pilot plan](plan.md) · [Request design](requests.md)

These are planned checks. The native engine has yet to run them. Keep Python,
PyTorch, reference tools and model weights outside the software packages.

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

### Prove the loading path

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

If the layout cannot support this approach, revisit the loader before proceeding.
Keep the original files unchanged and reject unrecognized revisions.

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

1. Compare exact prompt IDs and attention masks using T5 legacy tokenization.
   Include Unicode, whitespace, special tokens, final EOS and the 512/513-token
   boundary. Compare the encoder output before checking the decoder.
2. Feed the same known music prefixes of lengths 1, 2, 8, 32, 128 and 512 to
   both decoders. Compare the 524 last-position logits. Use absolute and relative
   tolerances of `1e-4` initially to locate FP32 differences.
3. Preserve the dense decoder's 18 layers, width 768, eight heads and feed-forward
   width 1,024. Self-attention directly reshapes each contiguous Q, K and V
   projection to `[batch, 8, length, 96]`. The positional lookup uses the batch
   dimension. For one request, every position gets the first row. Recompute the
   full prefix until any proposed cache proves equivalent.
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

## Offline and performance checks

Run the packaged CLI and a library client with networking denied, empty caches,
no Python or PyTorch installed and no GPU dependency. Check for attempted network
access. Exercise read-only model directories, custom paths with spaces and Unicode,
missing or altered files, cancellation and repeated generation. Confirm failed
jobs leave any existing destination intact.

Measure the native build and its reference on the same host with the same
caption, seed, temperature, four CPU threads and 512 generated IDs. Report
median and range over at least three runs. Separate file verification, cold
start, inference and total wall time. Record package size without models, peak
resident memory and the extra cost of enabling musical controls.

The proposed targets are a median inference time no slower than the local
reference and peak memory below 4 GiB. A historical M5 Pro run with seed 337
took 299.91 s with PyTorch 2.8.0. Establish a fresh macOS baseline with 2.7.1.
