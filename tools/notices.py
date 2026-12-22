"""Build a target-specific software inventory from Cargo.lock and installed sources."""

import json
import os
import subprocess
import tomllib
from pathlib import Path

import runtime


def cargo_metadata(target):
    command = ["cargo", "metadata", "--locked", "--offline", "--format-version", "1",
               "--filter-platform", target]
    return json.loads(subprocess.check_output(command))


def notices(package):
    base = Path(package["manifest_path"]).parent
    for path in sorted(base.iterdir()):
        if path.name.upper().startswith(("LICENSE", "UNLICENSE", "NOTICE", "COPYING", "COPYRIGHT")):
            if path.is_file():
                yield path.name, path.read_bytes()
    if package["name"] == "sentencepiece-sys":
        for path in sorted((base / "source").rglob("LICENSE")):
            yield path.relative_to(base).as_posix(), path.read_bytes()


def component(name, version, license_id, digest=None):
    item = {
        "type": "library", "name": name, "version": version,
        "bom-ref": f"{name}@{version}", "licenses": [{"expression": license_id.replace("/", " OR ")}],
    }
    if digest:
        item["hashes"] = [{"alg": "SHA-256", "content": digest}]
    return item


def inventory(target):
    """Include build dependencies and the licenses for bundled native code."""
    metadata = cargo_metadata(target)
    lock = tomllib.loads(Path("Cargo.lock").read_text())
    hashes = {(p["name"], p["version"]): p["checksum"] for p in lock["package"] if "source" in p}
    files, components, refs = {}, {}, {}
    root = metadata["resolve"]["root"]
    for package in metadata["packages"]:
        name, version = package["name"], package["version"]
        digest = None if package["id"] == root else hashes[name, version]
        item = component(name, version, package["license"], digest)
        if digest:
            item["purl"] = f"pkg:cargo/{name}@{version}"
            texts = dict(notices(package))
            if not texts and name not in ("objc2", "objc2-encode", "block2", "dispatch2", "midly", "sentencepiece"):
                raise ValueError(f"No license found for {name}")
            for path, data in texts.items():
                files[f"licenses/crates/{name}-{version}/{path}"] = data
        components[package["id"]] = item
        refs[package["id"]] = item["bom-ref"]
    edges = {refs[p["id"]]: {refs[dep] for dep in p["dependencies"]} for p in metadata["resolve"]["nodes"]}
    platform = runtime.PLATFORMS[target]
    archive, digest, _ = runtime.ARCHIVES[platform]
    ort = component("onnxruntime", runtime.VERSION, "MIT", digest)
    ort["externalReferences"] = [{"type": "distribution", "url": f"{runtime.RELEASE}/{archive}"}]
    edges[refs[root]].add(ort["bom-ref"])
    edges[ort["bom-ref"]] = set()
    components["onnxruntime"] = ort
    binding = next(p for p in metadata["packages"] if p["name"] == "sentencepiece-sys")
    version = Path(binding["manifest_path"]).parent / "source/VERSION.txt"
    spm = component("sentencepiece-cpp", version.read_text().strip(), "Apache-2.0")
    edges[refs[binding["id"]]].add(spm["bom-ref"])
    edges[spm["bom-ref"]] = set()
    components["sentencepiece-cpp"] = spm
    main = components.pop(root)
    main["type"] = "application"
    inventory = {
        "bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1,
        "metadata": {"component": main},
        "components": sorted(components.values(), key=lambda c: c["bom-ref"]),
        "dependencies": [{"ref": name, "dependsOn": sorted(deps)} for name, deps in sorted(edges.items())],
    }
    files["sbom.cdx.json"] = json.dumps(inventory, indent=2).encode() + b"\n"
    return files


def toolchain_licenses(zig_dir):
    compiler = os.environ.get("RUSTC", "rustc")
    sysroot = Path(subprocess.check_output([compiler, "--print", "sysroot"], text=True).strip())
    docs = sysroot / "share/doc/rust"
    if not (docs / "COPYRIGHT-library.html").is_file():
        docs = sysroot / "share/doc/rustc"
    for name in ("COPYRIGHT-library.html", "COPYRIGHT.html"):
        yield "licenses/rust/" + name, (docs / name).read_bytes()
    for path in sorted((docs / "licenses").glob("*.txt")):
        yield "licenses/rust/licenses/" + path.name, path.read_bytes()
    if zig_dir:
        for name in ("LICENSE", "lib/libcxx/LICENSE.TXT", "lib/libcxxabi/LICENSE.TXT",
                     "lib/libunwind/LICENSE.TXT", "lib/libc/mingw/COPYING"):
            yield "licenses/zig/" + name, (zig_dir / name).read_bytes()
