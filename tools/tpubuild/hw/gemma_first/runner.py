"""The programs of a step folder on eight chips, real or simulated: their weights, the pools, and one step after another.

A step folder has `step-<rows>.json`, `texts/<sha256>.mlir`, `config.json` and the two tables of angles. Each array of a step file says what it is; one that two step files have (a weight, a pool) lies on its chip once.
Compiled programs come from a folder of `tpubuild build`, by the digest of their text, or are compiled here."""
import hashlib
import json
import mmap
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import backend
from jaxlib import _jax, xla_client

N = 8
TYPES = {k: np.dtype(v) for k, v in dict(bf16=jnp.bfloat16, ui16="u2", f32="f4", i32="i4", ui32="u4", i64="i8").items()}
HANDS = ThreadPoolExecutor(16)


class Bad(Exception):
    pass


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Checkpoint:
    """The tensors of the safetensors files of a folder, as the bits of 16-bit numbers."""

    def __init__(self, folder):
        self.at = {}
        for path in sorted(Path(folder).glob("*.safetensors")):
            with open(path, "rb") as h:
                n = struct.unpack("<Q", h.read(8))[0]
                head = json.loads(h.read(n))
                m = mmap.mmap(h.fileno(), 0, access=mmap.ACCESS_READ)
            for name, v in head.items():
                if name == "__metadata__":
                    continue
                if name in self.at:
                    raise Bad(f"{name} is in two files")
                a, b = v["data_offsets"]
                self.at[name] = v["dtype"], tuple(v["shape"]), m, 8 + n + a, b - a
        if not self.at:
            raise Bad(f"no tensor in {folder}")

    def slice(self, of, shape):
        """The slice of a weight that the plan's load says, in its rank's shape."""
        if of["weight"] not in self.at:
            raise Bad(f"no tensor {of['weight']} in the checkpoint")
        dtype, whole, m, at, size = self.at[of["weight"]]
        if dtype != "BF16" or whole != tuple(of["shape"]) or size != 2 * int(np.prod(whole)):
            raise Bad(f"{of['weight']} is {dtype} {whole}, and the plan reads {of['shape']} of bf16")
        x = np.frombuffer(m, np.uint16, size // 2, at)
        if of["cut"]:
            rows, columns, first, count = of["cut"]
            x = x.reshape(rows, columns)[:, first : first + count]
        return np.ascontiguousarray(x).reshape(shape)


#: Each replica's number, added to what it is given.
ORDER = """module @order attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 8 : i32} {
func.func public @main(%a: tensor<i32>) -> tensor<i32> {
  %r = stablehlo.replica_id : tensor<ui32>
  %n = stablehlo.convert %r : (tensor<ui32>) -> tensor<i32>
  %s = stablehlo.add %a, %n : tensor<i32>
  return %s : tensor<i32>
}
}
"""


class Programs:
    """The programs by the digest of their text."""

    def __init__(self, folder, built=None):
        self.folder, self.made, self.envelopes = Path(folder), {}, {}
        self.client, self.devices = backend.get_backend(), sorted(jax.devices(), key=lambda d: d.id)
        if [d.id for d in self.devices] != list(range(N)):
            raise Bad(f"the chips have the numbers {[d.id for d in self.devices]}, wanted {N} from 0 on")
        self.list = _jax.DeviceList(tuple(self.devices))
        self.options = xla_client.CompileOptions()
        self.options.num_replicas, self.options.num_partitions = N, 1
        self.options.executable_build_options.device_assignment = xla_client.DeviceAssignment.create(np.arange(N).reshape(N, 1))
        self.everywhere = jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(self.devices), ("chip",)), jax.sharding.PartitionSpec())
        self.files, self.own = {}, 0
        self.prove_order()
        if built:
            manifest = json.loads((Path(built) / "manifest.json").read_text())
            for p in manifest["programs"]:
                self.files[p["text_sha256"]] = p, Path(built) / p["file"]

    def prove_order(self):
        """A program is made for replica c on the chip with the number c. That is asked of the chips, with a small program that gives each one's own number."""
        made = self.client.compile_and_load(ORDER, self.list, self.options)
        self.named(made, "the small program")
        given = jax.device_put(np.int32(100), self.everywhere)
        out = made.execute_sharded([given]).disassemble_into_single_device_arrays()[0]
        told = {next(iter(x.devices())).id: int(x) - 100 for x in out}
        if told != {c: c for c in range(N)} or [next(iter(x.devices())).id for x in out] != list(range(N)):
            raise Bad(f"chip -> replica is {told}")

    def named(self, made, what):
        """Refuses a loaded program that names the chips in another order than the arrays have."""
        order = [d.id for d in made.local_devices()]
        if order != [d.id for d in self.devices]:
            raise Bad(f"{what} names the chips {order}, and the arrays lie on {[d.id for d in self.devices]}")

    def text(self, d):
        text = (self.folder / "texts" / f"{d}.mlir").read_bytes()
        if digest(text) != d:
            raise Bad(f"the text {d} has other bytes")
        return text.decode()

    def get(self, d):
        if d not in self.made:
            if self.files:
                if d not in self.files:
                    raise Bad(f"no compiled file for the text {d}")
                p, path = self.files[d]
                raw = path.read_bytes()
                if digest(raw) != p["sha256"]:
                    raise Bad(f"{path.name} has other bytes")
                self.made[d] = self.client.deserialize_executable(self.envelope(p) + raw, self.list, self.options)
                self.own += 1
            else:
                self.made[d] = self.client.compile_and_load(self.text(d), self.list, self.options)
            self.named(self.made[d], d)
        return self.made[d]

    def envelope(self, p):
        """The files are raw programs, and JAX wants its own front before them, which says what a program gives: it is taken from a small module of the very same arguments and results, compiled here."""
        takes, gives = [(a["dtype"], a["shape"], a["donated"]) for a in p["inputs"]], [(a["dtype"], a["shape"]) for a in p["outputs"]]
        key = json.dumps([takes, gives])
        if key not in self.envelopes:
            ty = lambda e, s: f"tensor<{''.join(f'{n}x' for n in s)}{e}>"  # noqa: E731
            args = ", ".join(f"%a{i}: {ty(e, s)}" + (f" {{tf.aliasing_output = {d} : i32}}" if d is not None else "") for i, (e, s, d) in enumerate(takes))
            back = {d: i for i, (_, _, d) in enumerate(takes) if d is not None}
            zero = lambda e: "0.0" if e in ("bf16", "f32") else "0"  # noqa: E731
            made = "".join(f"  %r{k} = stablehlo.constant dense<{zero(e)}> : {ty(e, s)}\n" for k, (e, s) in enumerate(gives) if k not in back)
            names, types = ", ".join(f"%a{back[k]}" if k in back else f"%r{k}" for k in range(len(gives))), ", ".join(ty(*g) for g in gives)
            text = f"module @m attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = {N} : i32}} {{\nfunc.func public @main({args}) -> ({types}) {{\n{made}  return {names} : {types}\n}}\n}}"
            small = self.client.compile_and_load(text, self.list, self.options)
            b = self.client.serialize_executable(small) if hasattr(self.client, "serialize_executable") else small.serialize()
            self.envelopes[key] = b[: front(b)]
        return self.envelopes[key]


def front(b):
    n = s = i = 0
    while True:
        c = b[i]
        i, n, s = i + 1, n | (c & 127) << s, s + 7
        if c < 128:
            break
    if n < len(b) - i and b"pjrt_ifrt" in b[i : i + n]:
        return i + n
    raise Bad("a serialized program has no front that is known")


class Launch:
    """One call: for each argument and result of a chip's program the arrays that the eight chips have there."""

    def __init__(self, of, arrays, keys):
        self.unit, self.text = of["unit"], of["text"]

        def by_place(those):
            chips = [[i for i in those if arrays[i]["chip"] in (None, c)] for c in range(N)]
            if len({len(c) for c in chips}) != 1:
                raise Bad(f"unit {self.unit}: the chips have different numbers of arrays")
            groups = list(zip(*chips))
            for g in groups:
                if len({(arrays[i]["type"], tuple(arrays[i]["shape"])) for i in g}) != 1:
                    raise Bad(f"unit {self.unit}: the chips have arrays of different types at one place")
            return groups

        def group(g):
            a = arrays[g[0]]
            return tuple(keys[i] for i in g), TYPES[a["type"]], tuple(a["shape"])

        self.takes = [group(g) for g in by_place([i for _, i, _ in of["takes"]])]
        self.gives = [group(g) for g in by_place([i for _, i, _ in of["gives"]])]
        self.gone = {keys[i] for _, i, donated in of["takes"] if donated}
        back = {keys[of["takes"][a][1]] for _, _, a in of["gives"] if a is not None}
        if self.gone != back:
            raise Bad(f"unit {self.unit}: what it donates does not come back in place")


class Model:
    """The steps of a folder, ready to run. `swap`: a planted fault, two chips whose slices of a weight are exchanged, with a piece of the weight's name."""

    def __init__(self, folder, weights, built=None, swap=None, say=print):
        self.folder, self.programs = Path(folder), Programs(folder, built)
        self.steps, self.launches, self.words = {}, {}, {}
        self.single, self.group, lay = {}, {}, {}
        for path in sorted(self.folder.glob("step-*.json")):
            step = json.loads(path.read_text())
            if step["format"] != "gemma-step/1":
                raise Bad(f"{path.name}: {step['format']}")
            rows, keys = step["rows"], []
            for a in step["arrays"]:
                of, chip = a["from"], a["chip"]
                if "weight" in of or "file" in of:
                    key = "weight", of.get("weight", of.get("file")), json.dumps(of.get("cut")), a["type"], chip
                elif "pool" in of:
                    key = "pool", of["pool"], chip
                elif "table" in of:
                    key = ("table", of["table"], of["store"], rows) if chip is None else None
                else:
                    key = "made", rows, of["made"], chip
                if key is None or lay.setdefault(key, a) != a:
                    raise Bad(f"{path.name}: {a} is another array than {lay.get(key)}")
                keys.append(key)
            self.steps[rows] = step
            self.launches[rows] = [Launch(l, step["arrays"], keys) for l in step["launches"]]
            self.words[rows] = [keys[i] for i in step["words"]]
            if len(self.words[rows]) != N:
                raise Bad(f"{path.name}: the tokens lie at {self.words[rows]}, wanted one array a chip")
        if not self.steps:
            raise Bad(f"no step in {folder}")
        begin = time.monotonic()
        for l in (l for rows in self.launches for l in self.launches[rows]):
            self.programs.get(l.text)
        say(f"{len(self.programs.made)} programs in {time.monotonic() - begin:.1f} s, {self.programs.own} from compiled files")
        begin, checkpoint, files = time.monotonic(), Checkpoint(weights), {}
        for t in next(iter(self.steps.values()))["tables"]:
            data = (self.folder / t["name"]).read_bytes()
            if digest(data) != t["sha256"]:
                raise Bad(f"the angles {t['name']} have other bytes")
            files[t["name"]] = np.frombuffer(data, np.uint16).reshape(t["shape"])
        bytes_ = [0] * N

        def put(item):
            key, a = item
            of, chip, shape = a["from"], a["chip"], tuple(a["shape"])
            if "pool" in of:
                with jax.default_device(self.programs.devices[chip]):
                    x = jnp.zeros(shape, TYPES[a["type"]])
            else:
                if "file" in of:
                    host = files[of["file"]].reshape(shape)
                else:
                    if swap and swap[0] in of["weight"] and chip in swap[1:]:
                        other = swap[1] + swap[2] - chip
                        same = lambda b: b["from"].get("weight") == of["weight"] and b["chip"] == other and b["type"] == a["type"]  # noqa: E731
                        of = next(b for b in lay.values() if same(b))["from"]
                    host = checkpoint.slice(of, shape)
                host = host.view(TYPES[a["type"]])
                x = jax.device_put(host, self.programs.devices[chip])
            x.block_until_ready()
            bytes_[chip] += x.nbytes
            return key, x

        kept = [(k, a) for k, a in lay.items() if k[0] in ("weight", "pool")]
        self.single.update(HANDS.map(put, kept))
        say(f"{len(kept)} arrays that stay, at most {max(bytes_) / 1e9:.2f} GB a chip, in {time.monotonic() - begin:.1f} s")
        self.kept = {k: a for k, a in kept}

    def global_of(self, keys, shape):
        """The array of the eight chips' own at one place of a program."""
        parts = [self.single[k] for k in keys]
        had = self.group.get(keys)
        if had is None or any(a is not b for a, b in zip(had[0], parts)):
            had = self.group[keys] = parts, jax.make_array_from_single_device_arrays(shape, self.programs.everywhere, parts)
        return had[1]

    def clear_pools(self):
        for k, a in self.kept.items():
            if k[0] == "pool":
                self.single[k].delete()
                with jax.default_device(self.programs.devices[k[2]]):
                    self.single[k] = jnp.zeros(tuple(a["shape"]), TYPES[a["type"]])
        self.group.clear()

    def run(self, rows, tables, everywhere=True):
        """One step on the host's tables. Its tokens, held equal on all chips if `everywhere`."""
        here = {}

        def table(key, dtype, shape):
            if key not in here:
                name, store = key[1], key[2]
                x = tables.get((name, store), tables.get(name))
                if x is None:
                    raise Bad(f"the host has no table {name} of store {store}")
                if x.dtype != dtype or x.shape != shape:
                    raise Bad(f"the table {name} of store {store} is {x.dtype} {x.shape}, and the step takes {dtype} {shape}")
                here[key] = jax.device_put(x, self.programs.everywhere)
            return here[key]

        for l in self.launches[rows]:
            given = [table(k[0], d, s) if k[0][0] == "table" else self.global_of(k, s) for k, d, s in l.takes]
            out = self.programs.made[l.text].execute_sharded(given).disassemble_into_single_device_arrays()
            for (keys, dtype, shape), parts in zip(l.gives, out, strict=True):
                if parts[0].dtype != dtype or tuple(parts[0].shape) != shape:
                    raise Bad(f"unit {l.unit} gave {parts[0].dtype} {parts[0].shape}, wanted {dtype} {shape}")
                for k, x in zip(keys, parts, strict=True):
                    self.single[k] = x
        words = self.words[rows]
        first = np.asarray(self.single[words[0]])
        for k in words[1:] if everywhere else []:
            if not np.array_equal(first, np.asarray(self.single[k])):
                raise Bad(f"the chips chose different tokens: {first}, {np.asarray(self.single[k])}")
        return first
