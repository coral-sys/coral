#!/usr/bin/env python3
"""The files that a server with a trained drafter reads beside the model's own: drafter.safetensors, and the model's config.json with the drafter's settings under the key `drafter`.

Usage: make_drafter.py KIND DRAFTER_DIR MODEL_DIR OUT_DIR       KIND: one of KINDS
DRAFTER_DIR has the published files, held against the sums in KINDS before anything is read: config.json and pytorch_model.bin or model.safetensors. OUT_DIR must not have the two files yet.

- Every tensor stands under its own name behind `drafter.`, in 16-bit brain floats: as it is, or rounded to the nearest, a tie to the even one. How many numbers the rounding changed is said.
- A copy of the model's table of the tokens is left out, once every number of it is the model's.
- A drafter that picks among fewer tokens than the model has: `d2t`, the distance from a row of its head to the token, becomes `drafter.vocabulary`, the token itself.
- NOTICE.drafter says whose work it is.
No code of the publisher runs: a pytorch_model.bin is a pickle, and this reads it by a reader that knows a few names and refuses all others.
It needs Python alone, and some 20 s for 100 million numbers that are rounded.
"""
from __future__ import annotations

import array
import collections
import hashlib
import itertools
import json
import math
import mmap
import pickle
import struct
import sys
import zipfile
from pathlib import Path
from typing import NamedTuple

KINDS = {
    "deepseek-v2-lite": dict(
        source="huggingface.co/Momorami/EAGLE-DeepSeek-V2-Lite-Chat-v2 at 14ca7759e1ae4e7cd436e0b2f4ce36c0f7a5b8ca",
        license="Apache-2.0 by the tag of its page; the repository has no licence file",
        sums={"config.json": "227261e2a00f50941ff64a5bede108aa305b2a471b4571b733bc1f27f58326a6", "pytorch_model.bin": "0273b88379d448cc17bf60abc572a543f1f8d0e05cb20c740dd0dceee2cf3693"},
        table="embed_tokens.weight", tensors=10),
    "llama-3.1-8b": dict(
        source="huggingface.co/nebius/EAGLE3-Llama-3.1-8B-Instruct at debc7c5b3743475f52d5526facc19917d653d5d4",
        license="CC-BY-4.0, by Nebius: changed here: other names, and tokens in the place of distances.\n"
        "Trained with answers of meta-llama/Llama-3.1-8B-Instruct, so its use is subject to the Llama 3.1 Community License Agreement too.\n"
        "Llama 3.1 is licensed under the Llama 3.1 Community License, Copyright (c) Meta Platforms, Inc. All Rights Reserved",
        sums={"config.json": "a383d3b7ba6808f22ad7c4bd247afb7fa3eb73f12165aad8be0aade21d499611", "model.safetensors": "3a6efdcb20eb4c8359ecd2760e04af259102a1b9c97ba3811f75146bd19d1c21"},
        table=None, tensors=13),
}
BYTES = {"F32": 4, "BF16": 2, "I32": 4, "I64": 8, "BOOL": 1}
STORED = {"FloatStorage": "F32", "BFloat16Storage": "BF16", "IntStorage": "I32", "LongStorage": "I64", "BoolStorage": "BOOL"}
CHUNK = 1 << 22  # numbers


class Tensor(NamedTuple):
    stored: str
    shape: tuple[int, ...]
    raw: memoryview | bytes


Tensors = dict[str, Tensor]


class Reader(pickle.Unpickler):
    """The table of tensors of a pytorch_model.bin. Every name but these is refused, so nothing of the file's choice is called."""

    def __init__(self, archive: zipfile.ZipFile, folder: str, raw: memoryview):
        super().__init__(archive.open(f"{folder}/data.pkl"))
        self.archive, self.folder, self.raw = archive, folder, raw

    def find_class(self, module: str, name: str) -> object:
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return rebuilt
        if module == "torch" and name in STORED:
            return STORED[name]
        raise SystemExit(f"the file asks for {module}.{name}, which no table of tensors needs")

    def persistent_load(self, pid: tuple) -> Tensor:
        kind, stored, key, _device, count = pid
        if kind != "storage" or stored not in BYTES:
            raise SystemExit(f"a storage that is none: {pid}")
        info = self.archive.getinfo(f"{self.folder}/data/{key}")
        if info.compress_type or info.file_size != count * BYTES[stored]:
            raise SystemExit(f"storage {key} is packed, or not {count} numbers long")
        name, extra = struct.unpack("<HH", self.raw[info.header_offset + 26:info.header_offset + 30])
        start = info.header_offset + 30 + name + extra
        return Tensor(stored, (count,), self.raw[start:start + info.file_size])


def rebuilt(storage: Tensor, offset: int, size: tuple, stride: tuple, *_more: object) -> Tensor:
    dense = tuple(math.prod(size[i + 1:]) for i in range(len(size)))
    n, width = math.prod(size), BYTES[storage.stored]
    if tuple(stride) != dense or offset + n > storage.shape[0]:
        raise SystemExit(f"a tensor of {tuple(size)} that is a view of another")
    return Tensor(storage.stored, tuple(size), storage.raw[offset * width:(offset + n) * width])


def mapped(path: Path) -> memoryview:
    with path.open("rb") as f:
        return memoryview(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))


def safetensors(path: Path) -> Tensors:
    raw = mapped(path)
    start = 8 + struct.unpack("<Q", raw[:8])[0]
    rows = {k: v for k, v in json.loads(bytes(raw[8:start])).items() if k != "__metadata__"}
    out = {k: Tensor(v["dtype"], tuple(v["shape"]), raw[start + v["data_offsets"][0]:start + v["data_offsets"][1]]) for k, v in rows.items()}
    if wrong := [k for k, t in out.items() if t.stored not in BYTES or len(t.raw) != math.prod(t.shape) * BYTES[t.stored]]:
        raise SystemExit(f"{path.name}: {wrong[0]} is no tensor that this reads")
    return out


def published(folder: Path) -> Tensors:
    if (folder / "model.safetensors").exists():
        return safetensors(folder / "model.safetensors")
    path = folder / "pytorch_model.bin"
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith("/data.pkl")).rsplit("/", 1)[0]
        return dict(Reader(archive, name, mapped(path)).load())


def bf16(t: Tensor) -> tuple[bytes | memoryview, int]:
    """The nearest 16-bit brain floats of `t`, of two equally near the one that ends in 0, and how many numbers that changed."""
    if t.stored == "BF16":
        return t.raw, 0
    if t.stored != "F32":
        raise SystemExit(f"a weight of {t.stored}")
    out, changed = bytearray(), 0
    for at in range(0, len(t.raw), 4 * CHUNK):
        part = memoryview(t.raw)[at:at + 4 * CHUNK]
        # A half is 0x8000 behind the upper 16 bits: 0x7FFF more goes over it only from above, and from the half itself where the last upper bit is 1.
        rounded = array.array("H", [(x + 0x7FFF + (x >> 16 & 1)) >> 16 for x in part.cast("I")])
        if any(x & 0x7F80 == 0x7F80 for x in rounded):
            raise SystemExit("a weight that is no number, or that 16 bits cannot hold")
        changed += len(rounded) - array.array("H", part.cast("H")[::2]).count(0)
        out += rounded.tobytes()
    return bytes(out), changed


def as32(raw: bytes | memoryview) -> bytes:
    """16-bit brain floats as 32-bit floats."""
    out = bytearray(2 * len(raw))
    out[2::4], out[3::4] = raw[0::2], raw[1::2]
    return bytes(out)


def equal(a: Tensor, b: Tensor) -> bool:
    """Whether two tensors, one of them in 16 bits perhaps, have the same numbers, bit for bit."""
    def wide(t: Tensor, at: int) -> bytes:
        width = BYTES[t.stored]
        part = t.raw[at * width:(at + CHUNK) * width]
        return as32(part) if t.stored == "BF16" else bytes(part)

    return {a.stored, b.stored} <= {"F32", "BF16"} and a.shape == b.shape and all(wide(a, at) == wide(b, at) for at in range(0, math.prod(a.shape), CHUNK))


def model_table(folder: Path, name: str) -> Tensor:
    index = folder / "model.safetensors.index.json"
    file = json.loads(index.read_text())["weight_map"][name] if index.exists() else "model.safetensors"
    return safetensors(folder / file)[name]


def vocabulary(distance: Tensor, head_rows: int, vocab: int) -> Tensor:
    """The token of each row of the drafter's head."""
    if distance.stored not in ("I32", "I64") or distance.shape != (head_rows,):
        raise SystemExit(f"d2t is {distance.stored} {distance.shape}")
    token = [row + d for row, d in enumerate(memoryview(distance.raw).cast("i" if distance.stored == "I32" else "q"))]
    # Row 0 is what a pick gives where a row is no number, and a server reads token 0 as that sign.
    if token[0] != 0 or any(a >= b for a, b in itertools.pairwise(token)) or token[-1] >= vocab:
        raise SystemExit("the tokens of the drafter's rows do not begin with 0 and rise below the model's vocabulary")
    return Tensor("I32", (head_rows, 1), array.array("i", token).tobytes())


def make(kind: str, drafter: Path, model: Path, out: Path) -> None:
    of = KINDS[kind]
    for name, digest in of["sums"].items():
        with (drafter / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise SystemExit(f"{name} is not the published file")
    files = [out / "drafter.safetensors", out / "config.json", out / "NOTICE.drafter"]
    if there := [str(f) for f in files if f.exists()]:
        raise SystemExit(f"already there: {there}")
    config, own = (json.loads((d / "config.json").read_text()) for d in (model, drafter))
    if "drafter" in config:
        raise SystemExit("the model's config.json has a drafter already")
    given = published(drafter)
    if of["table"]:
        table = given.pop(of["table"])
        if not equal(table, model_table(model, "model.embed_tokens.weight")):
            raise SystemExit("the drafter's table of the tokens is not the model's")
        print(f"left out: its copy of the model's table, {math.prod(table.shape):,} numbers, all the same")
    distance = given.pop("d2t", None)
    given.pop("t2d", None)
    if len(given) != of["tensors"]:
        raise SystemExit(f"{len(given)} tensors, not {of['tensors']}")
    made: Tensors = {}
    changed = total = 0
    if distance:
        made["drafter.vocabulary"] = vocabulary(distance, given["lm_head.weight"].shape[0], config["vocab_size"])
    for name, t in given.items():
        raw, more = bf16(t)
        changed, total = changed + more, total + math.prod(t.shape)
        made[f"drafter.{name}"] = Tensor("BF16", t.shape, raw)
    head, at = {}, 0
    for name, t in sorted(made.items()):
        head[name] = {"dtype": t.stored, "shape": list(t.shape), "data_offsets": [at, at + len(t.raw)]}
        at += len(t.raw)
    top = json.dumps({"__metadata__": {"format": "pt", "source": of["source"]}, **head}, separators=(",", ":")).encode()
    top += b" " * (-len(top) % 8)
    out.mkdir(parents=True, exist_ok=True)
    with files[0].open("xb") as f:
        f.write(struct.pack("<Q", len(top)) + top)
        for _, t in sorted(made.items()):
            f.write(t.raw)
    files[1].write_text(json.dumps(config | {"drafter": own}, indent=2) + "\n")
    files[2].write_text(f"drafter.safetensors is made from {of['source']}.\nLicence: {of['license']}.\n")
    print(f"{files[0].name}: {len(made)} tensors, {total:,} weights, {changed:,} of them rounded, {at:,} bytes")
    for path in files:
        with path.open("rb") as f:
            print(hashlib.file_digest(f, "sha256").hexdigest(), path.name)


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] not in KINDS:
        raise SystemExit(__doc__)
    make(sys.argv[1], *map(Path, sys.argv[2:]))
