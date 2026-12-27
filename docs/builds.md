# Build, package and verify

[Quick start](../README.md) · [Validation](validation.md) · [Results](results.md)

## Build from source

Use Rust 1.100.1, Cargo and a C++ compiler with CMake for the static
SentencePiece dependency. The repository pins the Rust toolchain for rustup.
Use the Apple command line tools for macOS 14+ arm64, a GNU toolchain on Linux x64
or Visual Studio with Desktop development with C++ on Windows x64. Packaging
uses Python 3.11 or newer, Git and curl. These are development tools.

Run from the checkout. Use `python3` or `py -3.12` if appropriate.

```sh
cargo build --release --locked
python tools/runtime.py --download
./target/release/text2midi draft capabilities --json
```

The second command fetches only the platform-specific
[ONNX Runtime 1.31.0 archive](https://github.com/microsoft/onnxruntime/releases/tag/v1.31.0).
It verifies the pinned SHA-256 before copying the runtime and notices beside
the binary. To prepare an offline build, run `cargo fetch --locked` and cache
the archive in `target/` first. Then use `cargo build --release --locked --offline`
and `python tools/runtime.py`. Neither step retrieves weights.

The CLI and Rust library look for `libonnxruntime.dylib`, `libonnxruntime.so`
or `onnxruntime.dll` beside the host executable. For a different location,
set `ORT_DYLIB_PATH` to the absolute path of a trusted library **before**
the first engine load. All engines in the process share that runtime.
Windows needs the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist).
Provision it before going offline.
Linux needs glibc, libgcc and libstdc++. Check the binary and the runtime
with `readelf --version-info` when targeting an older distribution. The
minimum symbol versions depend on the build toolchain.

For Cargo's example and test executables the runtime is in a different directory.
For example, on macOS run

```sh
export ORT_DYLIB_PATH="$PWD/target/release/libonnxruntime.dylib"
cargo run --locked --offline --release --example compose -- ./models jazz.mid
```

## Devices

Select an accelerator explicitly using `--device` or `Engine::load_on`.

| CLI value | Rust variant | Requirements and execution |
| --- | --- | --- |
| `cpu` | `Device::Cpu` | Default on all targets. FP32 ONNX Runtime. macOS arm64 uses Accelerate for decoder projections. |
| `metal` | `Device::Metal` | Apple Silicon. The packaged runtime encodes the text on CPU. Metal Performance Shaders and custom Metal kernels run the decoder. |
| `coreml` | `Device::CoreMl` | Experimental macOS Core ML provider. It may split the graphs between CPU and GPU. |
| `cuda` | `Device::Cuda` | Experimental Windows and Linux integration. Supply a compatible [CUDA-enabled runtime and dependencies](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html). |
| `directml` | `Device::DirectMl` | Experimental Windows integration. Supply a compatible [DirectML-enabled runtime](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html). |

The CPU packages include no CUDA or DirectML provider. The optional provider
list describes build support. It does not detect hardware. A provider registration
error fails the request. An active ONNX provider can assign individual operations
to CPU. Only `metal_seconds` measures completed GPU commands directly.
Use CPU for the platform reference comparison.

## Package

To avoid embedding a developer's registry path in runtime diagnostics, the CI
build remaps Cargo's home directory. For a local distribution build on macOS
or Linux, run these commands before packaging.

```sh
registry="${CARGO_HOME:-$HOME/.cargo}"
RUSTFLAGS="--remap-path-prefix=$registry=cargo" \
  CXXFLAGS="-ffile-prefix-map=$registry=cargo" \
  cargo build --release --locked --offline
```

Verify the executable and package from the same build.

```sh
python tools/package.py
python tools/verify_package.py
```

The first command creates a host ZIP, a CycloneDX inventory and a SHA-256
manifest in `target/dist/`. The ZIP includes the same inventory, dependency
notices, example requests and `build.json` with source revision, working-tree
status, compiler, target, runtime archive and lockfile digest. Files have
fixed order and timestamps. Native compiler output can vary across hosts.
The verifier extracts the archive into a new directory and checks its digests,
notices, target, runtime files, lockfile and dependency graph. In GitHub Actions
it also requires a clean working tree at the workflow revision. On the host
target it checks the runtime version and starts the CLI with an empty search
path. For a cross-build, pass its Rust target, for example
`python tools/verify_package.py --target x86_64-unknown-linux-gnu`.
The verifier skips execution when the target differs from the host.
Full generation needs the [separate offline tests](validation.md#offline-and-performance-checks).

From the directory containing all three files, verify the checksums with
`shasum -a 256 -c text2midi-0.1.0-macos-arm64.sha256` or `sha256sum -c`
with the matching filename on Linux. On Windows compare both values from
`Get-FileHash -Algorithm SHA256 .\*.zip, .\*.cdx.json` to the manifest.

## Provenance

The [native workflow](https://github.com/OpenNativeEngines/text2midi/blob/main/.github/workflows/native.yml)
builds on each target, runs model-free tests and uploads artifacts. Manual
runs also [check x64 CPU inference](validation.md#manual-x64-cpu-regression-check)
with the pinned files. The workflow checks
Microsoft's signature on the prebuilt Windows and macOS libraries and verifies
the local macOS executable signature before archiving the same binaries. For a
`v*` tag push, a separate job checks the manifests and requests GitHub artifact
attestations for the ZIPs, inventories and manifests. Verify an attested file
before opening it, for example with

```sh
gh attestation verify text2midi-0.1.0-macos-arm64.zip --repo OpenNativeEngines/text2midi
```

Check the reported workflow, revision and tag against the intended source.
Local builds have no GitHub attestation. Developer ID signing, notarization and
Authenticode require separate signing credentials and are outside this workflow.
