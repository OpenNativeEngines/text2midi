"""Package an already built CLI with a verified runtime. Run from the repository root."""

import argparse
import json
import os
import stat
import subprocess
import tomllib
import zipfile
from pathlib import Path

import notices
import runtime


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def build_info(target, zig):
    info = {
        "target": target,
        "source": output("git", "rev-parse", "HEAD"),
        "modified": bool(output("git", "--no-optional-locks", "status", "--porcelain")),
        "compiler": output(os.environ.get("RUSTC", "rustc"), "-V"),
        "cargo": output("cargo", "-V"),
        "lock_sha256": runtime.checksum(Path("Cargo.lock")),
        "runtime": runtime.ARCHIVES[runtime.PLATFORMS[target]][0],
    }
    if zig:
        info["zig"] = output(zig / "zig", "version")
    return json.dumps(info, indent=2).encode() + b"\n"


def contents(args, executable):
    binary = args.bin_dir / executable
    files = {executable: binary.read_bytes(), "build.json": build_info(args.target, args.zig)}
    files.update(runtime.runtime(runtime.PLATFORMS[args.target], args.download))
    files.update(notices.inventory(args.target))
    files.update(notices.toolchain_licenses(args.zig))
    for pattern in ("README.md", "LICENSE", "NOTICE", "licenses/*", "docs/*.md",
                    "examples/*.json", "examples/compose.rs"):
        for path in Path().glob(pattern):
            files[path.as_posix()] = path.read_bytes()
    return files


def package(args):
    platform = runtime.PLATFORMS[args.target]
    executable = "text2midi.exe" if "windows" in platform else "text2midi"
    version = tomllib.loads(Path("Cargo.toml").read_text())["package"]["version"]
    name = f"text2midi-{version}-{platform}"
    files = contents(args, executable)
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / f"{name}.zip"
    with zipfile.ZipFile(archive, "w") as dest:
        for path, data in sorted(files.items()):
            info = zipfile.ZipInfo(f"{name}/{path}")
            info.create_system = 3
            mode = 0o755 if path == executable else 0o644
            info.external_attr = (stat.S_IFREG | mode) << 16
            dest.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    sbom = args.output / f"{name}.cdx.json"
    sbom.write_bytes(files["sbom.cdx.json"])
    sums = "".join(f"{runtime.checksum(path)}  {path.name}\n" for path in (archive, sbom))
    (args.output / f"{name}.sha256").write_text(sums, encoding="utf-8", newline="\n")
    print(archive, archive.stat().st_size, "bytes")
    print(sums, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=runtime.PLATFORMS, default=runtime.host())
    parser.add_argument("--bin-dir", type=Path, default=runtime.BUILD / "release")
    parser.add_argument("--output", type=Path, default=runtime.BUILD / "dist")
    parser.add_argument("--download", action="store_true", help="Fetch the runtime archive if missing")
    parser.add_argument("--zig", type=Path, help="Zig root for a local cross build")
    package(parser.parse_args())
