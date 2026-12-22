"""Inputs and fingerprints shared by reference recording and CLI checks."""

import json
import sys
from pathlib import Path

from index_checkpoint import CHECKPOINT


CAPTIONS = {
    133: "A melodic electronic piece with piano, acoustic guitar, alto saxophone, strings and electric bass. G minor, 4/4, medium tempo around 120 BPM.",
    337: "A melodic ambient piece with soft piano, acoustic guitar and electric bass in G minor, 4/4, at 115 beats per minute.",
}
DECODER = "d07fe7060238f184049c3c3951bf645317ee6b4953f04e47886a05740a2be63a"
PLATFORM, TORCH = {
    "darwin": ("macOS-", "2.7.1"),
    "linux": ("Linux-", "2.8.0"),
    "win32": ("Windows-", "2.8.0"),
}[sys.platform]


def check_runner(reference):
    runner = json.loads((reference / "runner.json").read_bytes())
    if (not runner["platform"].startswith(PLATFORM)
            or runner["torch"].split("+")[0] != TORCH or runner["threads"] != 4
            or runner["checkpoint_sha256"] != CHECKPOINT or runner["decoder_sha256"] != DECODER):
        raise ValueError(f"Expected {PLATFORM} PyTorch {TORCH}, four threads and the pinned model and decoder")


def cases(reference):
    """Keep local platform comparisons separate from the published regression set."""
    if reference is None:
        recorded = json.loads(Path("tests/fixtures/remi.json").read_bytes())
        fixtures = {(r["seed"], r["temperature"]): r for r in recorded}
    else:
        check_runner(reference)
    for temperature in (1, 0, 0.7):
        for seed, prompt in CAPTIONS.items():
            name = f"{seed}-{temperature:g}"
            if reference is None:
                data = fixtures[seed, temperature]
                checks = ["--digest", data["events_sha256"]]
            else:
                data = json.loads((reference / f"{name}.json").read_bytes())
                if data["prompt"] != prompt:
                    raise ValueError(f"Wrong reference prompt for {name}")
                midi = reference / f"{name}.mid"
                checks = ["--compare", midi] if midi.exists() else []
            if (data["seed"], data["temperature"], len(data["tokens"])) != (seed, temperature, 512):
                raise ValueError(f"Inconsistent reference data for {name}")
            request = dict(prompt=prompt, seed=dict(fixed=seed),
                           temperature=dict(fixed=temperature), token_budget=dict(exact=512))
            yield name, request, data["tokens"], checks
