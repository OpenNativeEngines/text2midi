"""Time fresh CLI processes with empty user caches, using the packaged runtime."""

import argparse
import json
import os
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


def run(args, request, name):
    """Keep the CLI independent from the test interpreter and any developer runtime."""
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        path = tmp / "request.json"
        path.write_text(json.dumps(request), encoding="utf-8")
        midi = args.output / f"{name}.mid"
        command = [
            str(args.cli.resolve()), "draft", "generate-midi", "--json",
            "--device", args.device, "--model-dir", str(args.models.resolve()),
            "--request", str(path), "--output", str(midi.resolve()),
        ]
        env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
        env.update(HOME=temp, USERPROFILE=temp, TMPDIR=temp, TEMP=temp, TMP=temp, PATH="")
        start = time.perf_counter()
        result = subprocess.run(command, cwd=tmp, env=env, stdout=subprocess.PIPE, check=True)
        elapsed = time.perf_counter() - start
        report = json.loads(result.stdout)
        report["wall_seconds"] = elapsed
        if (not midi.read_bytes().startswith(b"MThd") or len(report["tokens"]) != 512
                or report["device"] != args.device or report["seed"] != request["seed"]["fixed"]):
            raise ValueError(f"Incomplete generation in {name}")
        (args.output / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
        return report


def series(args, request, name):
    reports = []
    for i in range(1, args.runs + 1):
        report = run(args, request, f"{name}-{i}")
        if reports and report["tokens"] != reports[0]["tokens"]:
            raise ValueError(f"Different tokens on repetition {i} of {name}")
        reports.append(report)
        print(name, i, round(report["generation_seconds"], 3), "s", flush=True)
    stats = {}
    for key in ("verification_seconds", "load_seconds", "generation_seconds",
                "metal_seconds", "wall_seconds", "peak_rss_bytes"):
        if key in reports[0] and reports[0][key] is not None:
            values = [report[key] for report in reports]
            stats[key] = dict(min=min(values), median=statistics.median(values), max=max(values))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("Use a positive run count")
    args.output.mkdir(parents=True, exist_ok=True)
    request = json.loads(Path("examples/reference.json").read_bytes())
    controls = json.loads(Path("examples/trio.json").read_bytes())["require"]
    plain = series(args, request, "plain")
    trio = series(args, dict(request, require=controls), "trio")
    summary = json.dumps(dict(device=args.device, plain=plain, trio=trio), indent=2)
    (args.output / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
