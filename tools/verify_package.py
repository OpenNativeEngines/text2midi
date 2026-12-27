"""Verify a freshly built package. Only run executables matching the host."""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import runtime


def check_runtime(path):
    dll = ctypes.CDLL(str(path))
    dll.OrtGetApiBase.restype = ctypes.POINTER(ctypes.c_void_p)
    get_version = ctypes.CFUNCTYPE(ctypes.c_char_p)(dll.OrtGetApiBase()[1])
    if get_version().decode() != runtime.VERSION:
        raise ValueError(f"Incorrect runtime in {path}")


def check_inventory(path):
    bom = json.loads(path.read_bytes())
    items = [bom["metadata"]["component"], *bom["components"]]
    refs = {item["bom-ref"] for item in items}
    edges = {entry["ref"]: entry["dependsOn"] for entry in bom["dependencies"]}
    if len(refs) != len(items) or refs != set(edges):
        raise ValueError("Check component IDs and the dependency graph")
    if any(dep not in refs for deps in edges.values() for dep in deps):
        raise ValueError("Unknown component in dependency graph")


def check_build(base, target):
    info = json.loads((base / "build.json").read_bytes())
    archive = runtime.ARCHIVES[runtime.PLATFORMS[target]][0]
    if info["target"] != target or info["runtime"] != archive:
        raise ValueError("Unexpected target or runtime archive")
    if info["lock_sha256"] != runtime.checksum(Path("Cargo.lock")):
        raise ValueError("The package uses a different Cargo.lock")
    if os.environ.get("GITHUB_ACTIONS") == "true":
        if info["modified"] or info["source"] != os.environ["GITHUB_SHA"]:
            raise ValueError("The package must come from the clean workflow revision")


def verify(archive, target, root):
    platform = runtime.PLATFORMS[target]
    base = root / archive.stem
    checks = archive.with_suffix(".sha256").read_text().splitlines()
    paths = (archive, archive.with_suffix(".cdx.json"))
    if checks != [f"{runtime.checksum(path)}  {path.name}" for path in paths]:
        raise ValueError(f"Incorrect checksum manifest for {archive.name}")
    with zipfile.ZipFile(archive) as package:
        names = package.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate package entries")
        for name in names:
            if not name.startswith(archive.stem + "/") or ".." in name.split("/") or "\\" in name:
                raise ValueError(f"Invalid package path {name}")
            if name.lower().endswith((".bin", ".model", ".py", ".pkl", ".onnx", ".safetensors")):
                raise ValueError(f"Unexpected package entry {name}")
        package.extractall(root)
    check_build(base, target)
    if (base / "sbom.cdx.json").read_bytes() != archive.with_suffix(".cdx.json").read_bytes():
        raise ValueError("The published inventory differs from the packaged one")
    check_inventory(base / "sbom.cdx.json")
    for notice in ("LICENSE", "NOTICE", "licenses/AMAAI-MIT.txt", "licenses/Apache-2.0.txt",
                   "licenses/rust/COPYRIGHT-library.html", "licenses/rust/licenses/MIT.txt",
                   "licenses/onnxruntime/ThirdPartyNotices.txt"):
        if not (base / notice).stat().st_size:
            raise ValueError(f"Empty {notice}")
    for name, data in runtime.runtime(platform).items():
        if (base / name).read_bytes() != data:
            raise ValueError(f"Incorrect runtime file {name}")
    cli = base / ("text2midi.exe" if platform == "windows-x64" else "text2midi")
    if not cli.stat().st_size:
        raise ValueError("Empty CLI executable")
    if target == runtime.host():
        library = base / next(iter(runtime.ARCHIVES[platform][2].values()))
        smoke_test(cli, library, root)
    print(f"Verified {archive.name} with ONNX Runtime {runtime.VERSION}")
    return cli


def smoke_test(cli, library, root):
    # A separate process releases the DLL before Windows removes the test directory.
    subprocess.run([sys.executable, __file__, "--check-runtime", str(library)], check=True)
    cli.chmod(0o755)
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
    env.update(PATH="", HOME=str(root), USERPROFILE=str(root), TEMP=str(root), TMP=str(root))
    result = subprocess.check_output([cli, "draft", "capabilities", "--json"], cwd=root, env=env)
    if json.loads(result)["device"]["default"] != "cpu":
        raise ValueError("CPU must be the default")
    print("Host runtime and CLI smoke test passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=runtime.PLATFORMS)
    parser.add_argument("--check-runtime", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.check_runtime:
        check_runtime(args.check_runtime)
        sys.exit(0)
    target = args.target or runtime.host()
    archive, = Path("target/dist").glob(f"*-{runtime.PLATFORMS[target]}.zip")
    with tempfile.TemporaryDirectory(prefix="Text2midi test ") as temp:
        verify(archive, target, Path(temp))
