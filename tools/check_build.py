"""Test an extracted CLI with the published cases or local CPU fixtures."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from benchmark import run
from reference_data import cases


def check_midi(path, *checks):
    reader = Path(__file__).with_name("check_midi.py")
    subprocess.run([sys.executable, reader, path, *checks], check=True)


def generate(args, request, name):
    report = run(args, request, name)
    print(f"{name}: wall {report['wall_seconds']:.3f} s, load {report['load_seconds']:.3f} s, "
          f"generation {report['generation_seconds']:.3f} s, peak RSS {report['peak_rss_bytes']} bytes",
          flush=True)
    return report


def check_case(args, name, request, expected, checks):
    report = generate(args, request, name)
    for step, (actual, wanted) in enumerate(zip(report["tokens"], expected, strict=True), 1):
        if actual != wanted:
            raise ValueError(f"{name}, token {step}: expected {wanted}, got {actual}")
    print(f"{name} matched all 512 tokens", flush=True)
    check_midi(args.output / f"{name}.mid", *checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, help="Local platform fixtures from reference.py")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.reference and args.reference.resolve() == args.output.resolve():
        parser.error("Use a separate output directory to preserve the reference")
    print("Comparing against", args.reference or "the published regression cases", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for case in cases(args.reference):
        check_case(args, *case)
    for name, flag in (("trio", "--trio"), ("composition", "--jazz")):
        request = json.loads(Path(f"examples/{name}.json").read_bytes())
        report = generate(args, request, name)
        if name == "composition" and report["preference_score"] != {
            "strategy": "weighted", "fulfilled": 23, "total": 23
        }:
            raise ValueError("Expected the weighted request to satisfy all three preferences")
        check_midi(args.output / f"{name}.mid", flag)


if __name__ == "__main__":
    main()
