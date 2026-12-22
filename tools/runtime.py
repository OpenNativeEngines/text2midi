"""Stage the pinned CPU runtime for a developer build. No model downloads."""

import argparse
import hashlib
import subprocess
import tarfile
import zipfile
from pathlib import Path

VERSION = "1.31.0"
RELEASE = f"https://github.com/microsoft/onnxruntime/releases/download/v{VERSION}"
BUILD = Path("target")
PLATFORMS = {
    "aarch64-apple-darwin": "macos-arm64",
    "x86_64-unknown-linux-gnu": "linux-x64",
    "x86_64-pc-windows-msvc": "windows-x64",
    "x86_64-pc-windows-gnu": "windows-x64",
}
ARCHIVES = {
    "macos-arm64": (
        f"onnxruntime-osx-arm64-{VERSION}.tgz",
        "1031b36dd3bdaa8d976a6130d9cf2a05e9be320b93ae804f8427b91dc3432afc",
        {f"libonnxruntime.{VERSION}.dylib": "libonnxruntime.dylib"},
    ),
    "linux-x64": (
        f"onnxruntime-linux-x64-{VERSION}.tgz",
        "cc5c72baf5ae5c8238a6841f0897227be2d02826b9cf98eaf02fdefaeeb03a57",
        {f"libonnxruntime.so.{VERSION}": "libonnxruntime.so",
         "libonnxruntime_providers_shared.so": "libonnxruntime_providers_shared.so"},
    ),
    "windows-x64": (
        f"onnxruntime-win-x64-{VERSION}.zip",
        "3958d8a44984160692c1b4ffd0de3cb48f8c39f9d34bb31e433db06e30b82195",
        {"onnxruntime.dll": "onnxruntime.dll",
         "onnxruntime_providers_shared.dll": "onnxruntime_providers_shared.dll"},
    ),
}


def host():
    info = subprocess.check_output(["rustc", "-vV"], text=True)
    return next(s.split()[1] for s in info.splitlines() if s.startswith("host:"))


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def runtime(platform, download=False):
    """Read only named libraries and notices from an authenticated archive."""
    filename, digest, libraries = ARCHIVES[platform]
    path = BUILD / filename
    if download and not path.exists():
        BUILD.mkdir(exist_ok=True)
        subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https",
                        "-fsSL", "--retry", "3", f"{RELEASE}/{filename}", "-o", str(path)], check=True)
    if not path.is_file() or checksum(path) != digest:
        raise ValueError(f"Expected {path} with SHA-256 {digest}. Source {RELEASE}/{filename}")
    members = {f"lib/{source}": dest for source, dest in libraries.items()}
    for name in ("LICENSE", "Privacy.md", "ThirdPartyNotices.txt", "GIT_COMMIT_ID"):
        members[name] = f"licenses/onnxruntime/{name}"
    prefix = path.stem + "/"
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            return {dest: archive.read(prefix + name) for name, dest in members.items()}
    with tarfile.open(path) as archive:
        result = {}
        for member in archive:
            name = member.name.removeprefix("./").removeprefix(prefix)
            if name in members and member.isfile():
                result[members[name]] = archive.extractfile(member).read()
        if result.keys() != set(members.values()):
            raise ValueError("Incomplete ONNX Runtime archive")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=PLATFORMS, default=host())
    parser.add_argument("--output", type=Path, default=BUILD / "release")
    parser.add_argument("--download", action="store_true", help="Fetch the archive if missing")
    args = parser.parse_args()
    for name, data in runtime(PLATFORMS[args.target], args.download).items():
        dest = args.output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(dest)
