"""Record CPU fixtures with the pinned runner's decoder on PYTHONPATH."""

import argparse
import hashlib
import importlib.util
import json
import mmap
import os
import platform
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import torch
import sentencepiece
import transformers
from transformers import T5Config, T5EncoderModel, T5Tokenizer

from index_checkpoint import CHECKPOINT, inspect
from reference_data import CAPTIONS, DECODER, TORCH


def load(root, decoder):
    flan = root / "flan-t5-base"
    config = T5Config.from_json_file(flan / "config.json")
    tokenizer = T5Tokenizer.from_pretrained(str(flan), local_files_only=True, legacy=True)
    with torch.device("meta"):
        model = decoder.Text2Midi(524, T5EncoderModel(config))
    path = root / "pytorch_model.bin"
    index = inspect(path)
    with path.open("rb") as file:
        data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY)
    if hashlib.sha256(data).hexdigest() != CHECKPOINT:
        raise ValueError("Unexpected checkpoint")
    weights = {}
    for name, parameter in model.state_dict().items():
        offset, *dims = index[name]
        if dims != list(parameter.shape) or parameter.dtype != torch.float32:
            raise ValueError(name)
        weights[name] = torch.frombuffer(
            data, dtype=torch.float32, count=parameter.numel(), offset=offset
        ).reshape(dims)
    if weights.keys() != index.keys():
        raise ValueError("Unexpected tensors")
    model.load_state_dict(weights, strict=True, assign=True)
    return tokenizer, model.eval()


@torch.inference_mode()
def record(model, tokenizer, seed, temperature, output, remi):
    prompt = CAPTIONS[seed]
    inputs = tokenizer(prompt, return_tensors="pt", truncation=False)
    stem = output / f"{seed}-{temperature:g}"

    def save_memory(_module, _args, result):
        result.last_hidden_state[0].numpy().tofile(f"{stem}-encoder.f32")

    def save_scores(_module, _args, logits):
        length = logits.shape[1]
        if length in (1, 2, 8, 32, 128, 512):
            logits[0, -1].numpy().tofile(f"{stem}-{length}.f32")

    encoder_hook = model.encoder.register_forward_hook(save_memory)
    hook = model.projection.register_forward_hook(save_scores)
    generator = torch.Generator().manual_seed(seed)
    start = time.perf_counter()
    tokens = model.generate(inputs, 1, 512, generator, temperature)
    elapsed = time.perf_counter() - start
    hook.remove()
    encoder_hook.remove()
    fixture = dict(
        prompt=prompt, seed=seed, temperature=temperature, tokens=tokens,
        ids=inputs.input_ids[0].tolist(), mask=inputs.attention_mask[0].tolist(),
    )
    Path(f"{stem}.json").write_text(json.dumps(fixture) + "\n")
    if remi is not None:
        remi.decode(tokens).dump_midi(Path(f"{stem}.mid"))
    print(f"{stem} {elapsed:.3f}s {tokens[:12]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, nargs="+", choices=CAPTIONS, default=list(CAPTIONS))
    parser.add_argument("--temperature", type=float, nargs="+", default=[1, 0, 0.7])
    parser.add_argument("--midi", action="store_true", help="Also run the paired REMI reader")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if torch.__version__.split("+")[0] != TORCH:
        parser.error(f"Expected PyTorch {TORCH} for this platform")
    spec = importlib.util.find_spec("decoder")
    if not spec or not spec.origin:
        parser.error("Put the pinned runner's decoder.py on PYTHONPATH")
    decoder_hash = hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest()
    if decoder_hash != DECODER:
        parser.error(f"Use the paired runner decoder.py with SHA-256 {DECODER}")
    import decoder
    remi = None
    if args.midi:
        from text2midi import load_vocabulary
        remi = load_vocabulary()
    metadata = dict(
        platform=platform.platform(), cpu=platform.processor(), python=platform.python_version(),
        threads=torch.get_num_threads(), torch=torch.__version__, transformers=transformers.__version__,
        sentencepiece=sentencepiece.__version__, checkpoint_sha256=CHECKPOINT,
        decoder_sha256=decoder_hash,
    )
    (args.output / "runner.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(platform.platform(), torch.__version__, torch.get_num_threads(), flush=True)
    tokenizer, model = load(args.models / "text2midi", decoder)
    for temperature in args.temperature:
        for seed in args.seed:
            record(model, tokenizer, seed, temperature, args.output, remi)


if __name__ == "__main__":
    main()
