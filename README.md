# Text2midi

Turn a music description into an editable Standard MIDI File on your own computer.
This [Open Native Engines](https://github.com/OpenNativeEngines) pilot implements
[AMAAI Lab’s Text2midi](https://github.com/AMAAI-Lab/Text2midi) in a Rust library
and a small command-line tool. Both work offline with the five original files.
No Python, PyTorch, GPU, internet connection or model conversion is needed at runtime.

**Draft 0.1.0** · [Build and verify](docs/builds.md) · [Test results](docs/results.md) · [Pilot plan](docs/plan.md)

## Generate a MIDI file

1. [Build the CLI](docs/builds.md) or unpack a matching build. Keep its ONNX
   Runtime library beside the executable. On Windows use `text2midi.exe`.
2. Place the [five pinned files](docs/validation.md#five-original-files) under
   a model directory of your choice. Model weights stay separate from the software.
3. Run the CLI from the unpacked directory. Pass the **parent** of `text2midi/`
   to `--model-dir`. For a source build, replace `./text2midi` with
   `./target/release/text2midi`.

```text
models/
  text2midi/
    pytorch_model.bin
    flan-t5-base/
      config.json
      special_tokens_map.json
      spiece.model
      tokenizer_config.json
```

```sh
./text2midi draft generate-midi --model-dir ./models \
  --prompt "A relaxed jazz session with piano and bass" \
  --seed 133 --token-budget 512 --output jazz.mid
```

The CPU is the default. On Apple Silicon add `--device metal` to run the
18-layer music decoder on the GPU. See [devices and limits](docs/builds.md#devices).
The engine checks file sizes and SHA-256 digests before inference. It never
loads Python objects from the checkpoint.

With the same five files you can [check an extracted CLI](docs/validation.md#offline-and-performance-checks)
against six recorded token sequences and two guided compositions. The
independent test harness uses Python and Mido.

## Choose musical constraints

Use the prompt for creative direction. A [structured request](docs/requests.md)
lets you require tempo, meter or instrumentation, weight preferences and select
a scoring strategy. [The trio](examples/trio.json) requires 120 BPM in 3/4 with
piano, acoustic bass and drums. [The jazz request](examples/composition.json)
combines requirements with three weighted wishes.

```sh
./text2midi draft capabilities --json
./text2midi draft generate-midi --model-dir ./models \
  --request examples/trio.json --output trio.mid --json
```

A successful run replaces the requested `.mid` file. The JSON report includes
the seed, music tokens, actual events, preferences, timings and peak process
memory. Errors go to standard error. Press Ctrl-C to cancel.

## Use the Rust library

Add this checkout to the application's Cargo dependencies and [stage the
runtime](docs/builds.md#build-from-source) beside the application's executable.

```toml
[dependencies]
text2midi = { path = "../text2midi" }
```

Use the [Rust example](examples/compose.rs) to load an engine, generate MIDI
and read the seed. Reuse the engine for successive requests. To decode existing
REMI IDs without loading a model, call `text2midi::draft::decode_tokens(&ids)`.
The draft is specific to Text2midi and can change.

## License

Original ONE code uses [MIT-0](LICENSE). The [notices](NOTICE) cover adapted code,
the REMI data, third-party libraries and the separately supplied model files.
