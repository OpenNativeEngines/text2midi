"""Run CPU regression checks on the host ZIP with temporary, verified model files."""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import runtime
from index_checkpoint import CHECKPOINT
from verify_package import verify

AMAAI = "amaai-lab/text2midi/resolve/9bc91479c4a9b08a9a28a7dcfb3f1a56ee2ded36"
FLAN = "google/flan-t5-base/resolve/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2"
FILES = (
    ("pytorch_model.bin", 901867614, CHECKPOINT),
    ("flan-t5-base/config.json", 1404,
     "7c1853dbfa0e4aac093eb109a358b6ab25fe86b7c15185a91322f0ed26f0f940"),
    ("flan-t5-base/special_tokens_map.json", 2201,
     "5c87151ef0f72a99d1f766a4c418bd2a1f90aaa30a8e22fe5eca9641daebb64f"),
    ("flan-t5-base/spiece.model", 791656,
     "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
    ("flan-t5-base/tokenizer_config.json", 2537,
     "4c55124402e4ce48c7125d04b9af152a125eda9e7c80829f8f99f2ec69f3f68d"),
)


def download(models):
    for name, size, digest in FILES:
        path = models / "text2midi" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        source = FLAN if name.startswith("flan-t5-base/") else AMAAI
        url = f"https://huggingface.co/{source}/{path.name}"
        subprocess.run(["curl", "--proto", "=https", "--proto-redir", "=https",
                        "-fsSL", "--retry", "3", "--retry-all-errors",
                        "--speed-limit", "1024", "--speed-time", "60", url, "-o", path], check=True)
        if path.stat().st_size != size or runtime.checksum(path) != digest:
            raise ValueError(f"Expected {name} with {size} bytes and SHA-256 {digest}")
        print(f"Verified {name}", flush=True)


def report_glibc(binary):
    info = subprocess.check_output(["readelf", "--version-info", binary], text=True)
    versions = re.findall(r"Name: GLIBC_([0-9.]+)", info)
    if versions:
        highest = max(versions, key=lambda version: tuple(map(int, version.split("."))))
        print(f"{binary.name} requires GLIBC_{highest}", flush=True)
    else:
        print(f"{binary.name} has no versioned GLIBC requirements", flush=True)


def main():
    target = runtime.host()
    archive, = Path("target/dist").glob(f"*-{runtime.PLATFORMS[target]}.zip")
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        cli = verify(archive, target, root)
        if sys.platform == "linux":
            subprocess.run(["lscpu"], check=True)
            for binary in (cli, *cli.parent.glob("*.so")):
                report_glibc(binary)
        elif sys.platform == "win32":
            subprocess.run(["pwsh", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                           check=True)
        models = root / "models"
        download(models)
        subprocess.run([sys.executable, "tools/check_build.py", cli, models,
                        "target/model-check"], check=True)


if __name__ == "__main__":
    main()
