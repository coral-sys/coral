#!/usr/bin/env python3
"""CPU test, without torch, of make_drafter.py on small made-up drafters: a pytorch_model.bin written as torch writes it, and a model.safetensors.

Run: python3 -m unittest coral/tools/drafters/test_make_drafter.py
"""

# bar-reads: coral/tools/drafters
import array
import collections
import json
import math
import pickle
import random
import struct
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_drafter as maker  # noqa: E402

RNG = random.Random(5)
KIND = {"F32": ("FloatStorage", "f"), "BF16": ("BFloat16Storage", "H"), "I32": ("IntStorage", "i"), "BOOL": ("BoolStorage", "b")}


def tensor(stored, shape, numbers):
    raw = array.array(KIND[stored][1], numbers).tobytes()
    assert len(raw) == math.prod(shape) * maker.BYTES[stored]
    return maker.Tensor(stored, shape, raw)


def drawn(*shape):
    return tensor("F32", shape, [RNG.gauss(0, 1) for _ in range(math.prod(shape))])


def floats(raw):
    return list(memoryview(raw).cast("f"))


def names() -> dict:
    """Stand-ins for the names that torch's own file asks for."""
    torch, utils = types.ModuleType("torch"), types.ModuleType("torch._utils")
    for name in maker.STORED:
        setattr(torch, name, type(name, (), {"__module__": "torch"}))
    exec("def _rebuild_tensor_v2(*a): pass", utils.__dict__)
    utils._rebuild_tensor_v2.__module__ = "torch._utils"
    return {"torch": torch, "torch._utils": utils}


class Storage:
    def __init__(self, kind, key, count):
        self.kind, self.key, self.count = kind, key, count


class Pickled:
    def __init__(self, storage, shape, stride=None):
        self.storage, self.shape = storage, shape
        self.stride = stride or tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))


def write_bin(path, tensors, more=None, stride=None):
    fake = names()
    old = {k: sys.modules.get(k) for k in fake}
    sys.modules.update(fake)
    try:
        class Writer(pickle.Pickler):
            def persistent_id(self, x):
                return ("storage", getattr(fake["torch"], x.kind), x.key, "cpu", x.count) if isinstance(x, Storage) else None

            def reducer_override(self, x):
                if isinstance(x, Pickled):
                    return fake["torch._utils"]._rebuild_tensor_v2, (x.storage, 0, x.shape, x.stride, False, collections.OrderedDict())
                return NotImplemented

        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
            table = collections.OrderedDict()
            for i, (k, x) in enumerate(tensors.items()):
                table[k] = Pickled(Storage(KIND[x.stored][0], str(i), math.prod(x.shape)), x.shape, stride)
                z.writestr(f"x/data/{i}", x.raw)
            if more is not None:
                table["more"] = more
            with z.open("x/data.pkl", "w") as f:
                Writer(f, 2).dump(table)
    finally:
        for k, v in old.items():
            sys.modules.pop(k) if v is None else sys.modules.update({k: v})


def write_safetensors(path, tensors):
    head, at = {}, 0
    for k, x in tensors.items():
        head[k] = {"dtype": x.stored, "shape": list(x.shape), "data_offsets": [at, at + len(x.raw)]}
        at += len(x.raw)
    top = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(top)) + top + b"".join(x.raw for x in tensors.values()))


class Evil:
    def __reduce__(self):
        import os
        return os.system, ("touch ran",)


class Makes(unittest.TestCase):
    def setUp(self):
        self.held = tempfile.TemporaryDirectory()
        self.d = Path(self.held.name)
        for name in ("drafter", "model"):
            (self.d / name).mkdir()
        table = tensor("BF16", (9, 4), [RNG.randrange(0x3000, 0x4000) for _ in range(36)])
        write_safetensors(self.d / "model/model.safetensors", {"model.embed_tokens.weight": table})
        (self.d / "model/config.json").write_text(json.dumps(dict(vocab_size=9, hidden_size=4)))
        (self.d / "drafter/config.json").write_text(json.dumps(dict(hidden_size=4, eos_token_id=3)))
        self.weights = {"embed_tokens.weight": maker.Tensor("F32", (9, 4), maker.as32(table.raw)), "fc.weight": drawn(4, 8), "fc.bias": drawn(4)}
        self.kinds = maker.KINDS
        maker.KINDS = {"bin": dict(source="a", license="b", sums={}, table="embed_tokens.weight", tensors=2), "fewer": dict(source="a", license="b", sums={}, table=None, tensors=1)}

    def tearDown(self):
        maker.KINDS = self.kinds
        self.held.cleanup()

    def make(self, kind="bin"):
        maker.make(kind, self.d / "drafter", self.d / "model", self.d / "out")
        return maker.safetensors(self.d / "out/drafter.safetensors")

    def refused(self, why, kind="bin"):
        with self.assertRaisesRegex(SystemExit, why):
            self.make(kind)
        self.assertFalse((self.d / "out").exists(), "nothing is written")

    def test_a_pickled_drafter(self):
        write_bin(self.d / "drafter/pytorch_model.bin", self.weights)
        made = self.make()
        self.assertEqual(sorted(made), ["drafter.fc.bias", "drafter.fc.weight"])
        for name in ("fc.weight", "fc.bias"):
            x, want = made[f"drafter.{name}"], self.weights[name]
            self.assertEqual((x.stored, x.shape), ("BF16", want.shape))
            self.assertLessEqual(max(abs(a / b - 1) for a, b in zip(floats(maker.as32(x.raw)), floats(want.raw), strict=True)), 2**-8)
        config = json.loads((self.d / "out/config.json").read_text())
        self.assertEqual(config, dict(vocab_size=9, hidden_size=4, drafter=dict(hidden_size=4, eos_token_id=3)))

    def test_rounding_is_to_the_nearest_and_a_tie_to_the_even(self):
        def rounded(*bits):
            raw, changed = maker.bf16(maker.Tensor("F32", (len(bits),), struct.pack(f"<{len(bits)}I", *bits)))
            return [hex(b) for b in memoryview(raw).cast("H")], changed

        self.assertEqual(rounded(0x3F800000, 0x3F808000, 0x3F818000, 0x3F807FFF, 0x3F808001, 0xBF808001, 0x00000001), (["0x3f80", "0x3f80", "0x3f82", "0x3f80", "0x3f81", "0xbf81", "0x0"], 6))
        for wrong in (0x7F800000, 0xFF800000, 0x7FC00000, 0x7F7FFFFF):  # both infinities, no number, and the largest number, which the rounding takes over the edge
            with self.assertRaises(SystemExit):
                rounded(0x3F800000, wrong)

    def test_tokens_in_the_place_of_distances(self):
        rows = {"lm_head.weight": tensor("BF16", (4, 4), range(16)), "t2d": tensor("BOOL", (9,), [0] * 9)}
        write_safetensors(self.d / "drafter/model.safetensors", rows | {"d2t": tensor("I32", (4,), [0, 1, 1, 5])})
        made = self.make("fewer")
        self.assertEqual(sorted(made), ["drafter.lm_head.weight", "drafter.vocabulary"])
        tokens = made["drafter.vocabulary"]
        self.assertEqual((tokens.stored, tokens.shape, list(memoryview(tokens.raw).cast("i"))), ("I32", (4, 1), [0, 2, 3, 8]))
        self.assertEqual(bytes(made["drafter.lm_head.weight"].raw), rows["lm_head.weight"].raw, "what has 16 bits stays as it is")
        for wrong in ([1, 1, 1, 5], [0, 1, 0, 5], [0, 1, 1, 6]):
            (self.d / "out").rename(self.d / f"old{sum(wrong)}{wrong[0]}") if (self.d / "out").exists() else None
            write_safetensors(self.d / "drafter/model.safetensors", rows | {"d2t": tensor("I32", (4,), wrong)})
            self.refused("do not begin with 0 and rise", "fewer")

    def test_a_pickle_that_calls_something_is_refused(self):
        write_bin(self.d / "drafter/pytorch_model.bin", self.weights, more=Evil())
        self.refused("which no table of tensors needs")
        self.assertFalse(Path("ran").exists())

    def test_another_table_of_the_tokens_is_refused(self):
        table = self.weights["embed_tokens.weight"]
        self.weights["embed_tokens.weight"] = table._replace(raw=table.raw[:-4] + bytes([table.raw[-4] ^ 1]) + table.raw[-3:])
        write_bin(self.d / "drafter/pytorch_model.bin", self.weights)
        self.refused("is not the model's")

    def test_a_tensor_that_is_turned_is_refused(self):
        write_bin(self.d / "drafter/pytorch_model.bin", {"fc.weight": self.weights["fc.weight"]}, stride=(1, 4))
        self.refused("a view of another", "fewer")

    def test_a_tensor_less_and_another_file_are_refused(self):
        del self.weights["fc.bias"]
        write_bin(self.d / "drafter/pytorch_model.bin", self.weights)
        self.refused("1 tensors, not 2")
        maker.KINDS["bin"]["sums"] = {"config.json": "0" * 64}
        self.refused("config.json is not the published file")

    def test_a_folder_is_made_once(self):
        write_bin(self.d / "drafter/pytorch_model.bin", self.weights)
        self.make()
        with self.assertRaisesRegex(SystemExit, "already there"):
            self.make()


if __name__ == "__main__":
    unittest.main()
