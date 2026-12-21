# Text2midi

An [Open Native Engines](https://github.com/OpenNativeEngines) project to turn a text description into a MIDI file on your own computer.

Our first goal is to run [AMAAI Lab’s Text2midi](https://github.com/AMAAI-Lab/Text2midi) locally on macOS, Windows and Linux using only the CPU. We plan to offer a native library for applications and a command-line tool for standalone use.

Model weights will stay separate from the software. Once the model files are on your machine, you should be able to generate MIDI offline without Python or a GPU.

**Status** — Early development. No runnable build is available yet.

The [CPU pilot plan](docs/plan.md) covers the proposed API, how we will test compatibility with the original model and what a release must pass.
