"""Inspect the pinned archive as data and emit a reviewable tensor index."""

import hashlib
import math
import pickletools
import struct
import sys
import zipfile
from pathlib import Path


CHECKPOINT = "d94e8d7dda9207ed734268933629d4a4b7a1a6ce84c77299f610d3470448bfc1"


def check(ok):
    if not ok:
        raise ValueError("Unexpected Text2midi checkpoint layout")


def records(data):
    """Match only the fixed protocol-2 records, without an unpickler."""
    ops = [(op.name, arg) for op, arg, _ in pickletools.genops(data)
           if op.name not in ("BINPUT", "LONG_BINPUT")]
    check([v for op, v in ops if op == "GLOBAL"] == [
        "collections OrderedDict", "torch._utils _rebuild_tensor_v2", "torch FloatStorage"
    ])
    for i, (op, _) in enumerate(ops):
        if op != "BINPERSID":
            continue
        name = ops[i - 10][1]
        key_op, key = ops[i - 4]
        if (key_op, key) == ("BINGET", 24):
            check(name == "encoder.encoder.embed_tokens.weight")
            key = "2"
        check(type(key) is str and key.isdecimal())
        check(ops[i - 5] in (("GLOBAL", "torch FloatStorage"), ("BINGET", 5)))
        check(ops[i + 1] == ("BININT1", 0))
        start = i + 2
        dims = []
        while ops[start][0].startswith("BININT"):
            dims.append(ops[start][1])
            start += 1
        check(ops[start][0] == f"TUPLE{len(dims)}")
        check(math.prod(dims) == ops[i - 2][1])
        for j, dim in enumerate(dims):
            stride = ops[start + j + 1][1]
            check(dim == 1 or stride == math.prod(dims[j + 1:]))
        yield name, key, dims


def inspect(path):
    with path.open("rb") as f:
        check(hashlib.file_digest(f, "sha256").hexdigest() == CHECKPOINT)
        with zipfile.ZipFile(f) as archive:
            check(archive.read("pytorch_model/byteorder") == b"little")
            data = archive.read("pytorch_model/data.pkl")
            tensors = {}
            ranges = {}
            for name, key, dims in records(data):
                info = archive.getinfo(f"pytorch_model/data/{key}")
                check(info.compress_type == zipfile.ZIP_STORED)
                check(info.file_size == math.prod(dims) * 4)
                f.seek(info.header_offset + 26)
                name_len, extra_len = struct.unpack("<HH", f.read(4))
                offset = f.tell() + name_len + extra_len
                check(name not in tensors and offset % 64 == 0)
                tensors[name] = (offset, *dims)
                ranges[key] = (offset, offset + info.file_size)
            check(len(tensors) == 406 and len(ranges) == 405)
            check(tensors["encoder.shared.weight"] == tensors["encoder.encoder.embed_tokens.weight"])
            end = 0
            for start, stop in sorted(ranges.values()):
                check(end <= start < stop <= archive.start_dir)
                end = stop
            return tensors


if __name__ == "__main__":
    for tensor, layout in inspect(Path(sys.argv[1])).items():
        print(tensor, *layout, sep="\t")
