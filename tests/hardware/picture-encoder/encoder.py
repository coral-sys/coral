#!/usr/bin/env python3
"""Gemma 3's whole picture encoder on one MI210, from our own kernel objects and the pinned hipBLASLt, against the authors' rows.

    encoder.py [--faults]

It runs the vision tower (27 layers) and the projector with the 4B weights over a set of pictures. It is no server, and nothing it shows is proved.
README.md says what the files are, how the limit was set and what one run shows.

Environment: LIB (the pinned ROCm libraries), WEIGHTS (the 4B's safetensors), OBJECTS (<entry>.hsaco of each manifest used),
REFERENCE (the folder that authors.py wrote, with the limit).
"""
import argparse
import ctypes
import glob
import hashlib
import json
import os
import pathlib
import struct

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
MI210 = HERE.parents[2] / "std/kernels/mi210/kernels"
PATCHES, WIDTH, WIDE, LAYERS, TEXT, PLACES = 4096, 1152, 4304, 27, 2560, 256
PTR = ctypes.c_void_p
SCALE = 72**-0.5 * 1.4426950216  # the attention's exponent is to the base 2

# Which buffer each parameter of a kernel gets: read from the call site and the generated text, never from a result.
ATTENTION = {"Q": "q", "K": "k", "V": "v", "Sinks": "q", "sm_scale": SCALE, "B_Start_Loc": "first", "B_Seqlen": "count", "Out": "out",
             "stride_qbs": WIDTH, "stride_qh": 72, "stride_kbs": WIDTH, "stride_kh": 72, "stride_vbs": WIDTH, "stride_vh": 72, "stride_obs": WIDTH, "stride_oh": 72}
KERNELS = {
    "patches": ("ind_d950b47b", PATCHES * 588, {"in_ptr0": "pixels", "out_ptr0": "out", "xnumel": PATCHES * 588}),
    "add_norm": ("ind_6d55453e", PATCHES, {"in_ptr0": "r", "in_ptr1": "a", "in_ptr2": "b", "in_ptr3": "w", "in_ptr4": "c", "out_ptr0": "sum", "out_ptr3": "norm",
                                           "xnumel": PATCHES, "r0_numel": WIDTH}),
    "bias": ("ind_b344cc49", PATCHES * WIDTH, {"in_ptr0": "x", "in_ptr1": "b", "out_ptr0": "out", "xnumel": PATCHES * WIDTH}),
    "attention": ("vit_fwd_bf16_d72_m128_n32", None, ATTENTION),
    "gelu": ("ind_2e2abe9d", PATCHES * WIDE, {"in_ptr0": "x", "in_ptr1": "b", "out_ptr0": "out", "xnumel": PATCHES * WIDE}),
    "mean": ("ind_5e0a4a05", PLACES * WIDTH, {"in_ptr0": "x", "out_ptr1": "out", "xnumel": PLACES * WIDTH, "r0_numel": 16}),
    "rms_norm": ("ind_f6acc0c1", PLACES, {"in_ptr0": "x", "in_ptr1": "w", "out_ptr1": "out", "xnumel": PLACES, "r0_numel": WIDTH}),
}


def f32(a):
    """bf16 words as 32-bit numbers."""
    return (a.astype(np.uint32) << 16).view(np.float32)


def read_manifest(path):
    """A manifest's lines: each key's words, and the lists of its `param`, `const` and `family` lines."""
    lines = [line.split() for line in path.read_text().splitlines()]
    one = {line[0]: line[1:] for line in lines if line[0] not in ("param", "const", "family")}
    one["param"] = [line[1:3] for line in lines if line[0] == "param"]
    one["const"] = {line[1]: line[2] for line in lines if line[0] == "const"}
    one["family"] = [line[1:] for line in lines if line[0] == "family"]
    return one


class Buffer:
    """Device memory: where it starts, its shape and its element."""

    def __init__(self, at, shape, kind=np.uint16):
        self.at, self.shape, self.kind = at, shape, kind
        self.bytes = int(np.prod(shape)) * np.dtype(kind).itemsize

    def part(self, first, shape):
        """The buffer that starts `first` elements further."""
        return Buffer(self.at + first * np.dtype(self.kind).itemsize, shape, self.kind)


class Card:
    """One MI210 through the pinned HIP and hipBLASLt, one stream."""

    def __init__(self, lib):
        self.hip = ctypes.CDLL(str(lib / "libamdhip64.so.7"), mode=ctypes.RTLD_GLOBAL)
        pin = (MI210 / "hipblaslt/library").read_text().split()[1]
        if hashlib.sha256((lib / "libhipblaslt.so.1").read_bytes()).hexdigest() != pin:
            raise SystemExit("libhipblaslt.so.1 is not the pinned one")
        self.blas = ctypes.CDLL(str(lib / "libhipblaslt.so.1"))
        self.blas.hipblasLtMatmul.argtypes = [PTR] * 14 + [ctypes.c_size_t, PTR]
        self.blas.hipblasLtMatrixLayoutCreate.argtypes = [PTR, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64]
        self.ok(self.hip.hipInit(0), "hipInit")
        count = ctypes.c_int()
        self.ok(self.hip.hipGetDeviceCount(ctypes.byref(count)), "count")
        if count.value != 1:
            raise SystemExit(f"{count.value} GPUs are visible, not one")
        self.stream, self.handle = PTR(), PTR()
        self.ok(self.hip.hipStreamCreate(ctypes.byref(self.stream)), "stream")
        self.ok(self.blas.hipblasLtCreate(ctypes.byref(self.handle)), "hipBLASLt")
        self.keep = []

    @staticmethod
    def ok(code, what):
        if code:
            raise SystemExit(f"{what}: error {code}")

    def buffer(self, shape, kind=np.uint16):
        at, b = PTR(), Buffer(0, shape, kind)
        self.ok(self.hip.hipMalloc(ctypes.byref(at), ctypes.c_size_t(b.bytes)), "hipMalloc")
        return Buffer(at.value, shape, kind)

    def put(self, b, a):
        a = np.ascontiguousarray(a)
        if a.nbytes != b.bytes or a.dtype != b.kind:
            raise SystemExit(f"an array of {a.shape} {a.dtype} for a buffer of {b.shape} {b.kind}")
        self.sync()
        self.ok(self.hip.hipMemcpy(PTR(b.at), PTR(a.ctypes.data), ctypes.c_size_t(a.nbytes), 1), "upload")

    def get(self, b):
        a = np.empty(b.shape, b.kind)
        self.sync()
        self.ok(self.hip.hipMemcpy(PTR(a.ctypes.data), PTR(b.at), ctypes.c_size_t(a.nbytes), 2), "download")
        return a

    def sync(self):
        self.ok(self.hip.hipStreamSynchronize(self.stream), "synchronize")

    def mark(self):
        event = PTR()
        self.ok(self.hip.hipEventCreate(ctypes.byref(event)), "event")
        self.ok(self.hip.hipEventRecord(event, self.stream), "record")
        return event

    def between(self, first, last):
        """Milliseconds from one mark to another, on the card's clock."""
        ms = ctypes.c_float()
        self.ok(self.hip.hipEventSynchronize(last), "event")
        self.ok(self.hip.hipEventElapsedTime(ctypes.byref(ms), first, last), "elapsed")
        return ms.value

    def kernel(self, name, objects):
        """The launch of one of our kernels, by its manifest: a function of the buffers it names."""
        entry, cells, args = KERNELS[name]
        m = read_manifest(MI210 / f"gfx90a/manifests/{entry}.manifest")
        code = (objects / f"{entry}.hsaco").read_bytes()
        if hashlib.sha256(code).hexdigest() != m["code-sha256"][0]:
            raise SystemExit(f"{entry}.hsaco is not the manifest's object")
        module, function = PTR(), PTR()
        self.ok(self.hip.hipModuleLoadData(ctypes.byref(module), code), entry)
        self.ok(self.hip.hipModuleGetFunction(ctypes.byref(function), module, m["symbol"][0].encode()), entry)
        self.keep.append(code)
        grid = (1, 16, PATCHES // int(m["const"]["BLOCK_M"])) if cells is None else (-(-cells // int(m["const"]["XBLOCK"])), 1, 1)
        kinds = {"i32": ctypes.c_int32, "i64": ctypes.c_int64, "f32": ctypes.c_float}

        def launch(**given):
            value = {p: given[v] if isinstance(v, str) else v for p, v in args.items()}
            named = {p for p, kind in m["param"] if kind != "null"}
            if named != set(value):
                raise SystemExit(f"{name}: the object takes {sorted(named)}, the launch names {sorted(value)}")
            words = [PTR(None) if kind == "null" else PTR(value[p].at) if kind == "ptr" else kinds[kind](value[p]) for p, kind in m["param"]]
            slots = (PTR * len(words))(*[ctypes.cast(ctypes.byref(w), PTR) for w in words])
            block, shared = int(m["block"][0]), int(m["shared"][0])
            self.ok(self.hip.hipModuleLaunchKernel(function, *grid, block, 1, 1, shared, self.stream, slots, None), name)

        launch.args = args
        return launch

    def product(self, path):
        """The launch of a recorded matrix product, by its manifest: a function of weight, x and result."""
        m = read_manifest(path)
        algorithm = ctypes.create_string_buffer(bytes.fromhex(next(f[1] for f in m["family"] if f[0] == "lt-algo")), 64)
        if next(f[1] for f in m["family"] if f[0] == "lt-workspace-max") != "0":
            raise SystemExit(f"{path.name} wants a workspace")
        op, rows = next(f[1:] for f in m["family"] if f[0] == "lt-op"), int(m["rows"][1])
        desc, layouts = PTR(), []
        self.ok(self.blas.hipblasLtMatmulDescCreate(ctypes.byref(desc), int(op[0]), int(op[1])), "product")
        for at, word in enumerate(op[2:4]):
            self.ok(self.blas.hipblasLtMatmulDescSetAttribute(desc, at, ctypes.byref(ctypes.c_uint(int(word))), ctypes.c_size_t(4)), "product")
        for _, which, kind, height, columns, lead, _ in (f for f in m["family"] if f[0] == "lt-matrix"):
            layout = PTR()
            self.ok(self.blas.hipblasLtMatrixLayoutCreate(ctypes.addressof(layout), int(kind), int(height), int(columns) if which == "a" else rows, int(lead)), "layout")
            layouts.append(layout)
        one, zero, at = ctypes.c_float(1), ctypes.c_float(0), ctypes.addressof
        self.keep.append((algorithm, one, zero))

        def launch(w, x, d):
            a, b, c, e = layouts
            self.ok(self.blas.hipblasLtMatmul(self.handle, desc, at(one), w.at, a, x.at, b, at(zero), d.at, c, d.at, e, at(algorithm), None, 0, self.stream), path.name)

        return launch


def read_weights(folder):
    """The encoder's 439 tensors by the names of this file, each used once. q, k and v lie one behind the other."""
    raw, used, w = {}, set(), {}
    for path in sorted(glob.glob(f"{folder}/*.safetensors")):
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            for name, t in json.loads(f.read(size)).items():
                if "vision_tower" in name or "multi_modal_projector" in name:
                    if t["dtype"] != "BF16":
                        raise SystemExit(f"{name} is {t['dtype']}")
                    f.seek(8 + size + t["data_offsets"][0])
                    data = f.read(t["data_offsets"][1] - t["data_offsets"][0])
                    raw[name.split("vision_model.")[-1].split("projector.")[-1]] = np.frombuffer(data, np.uint16).reshape(t["shape"])

    def take(name):
        used.add(name)
        return raw[name]

    def both(name):
        return take(f"{name}.weight"), take(f"{name}.bias")

    w["patch"], w["patch_b"] = both("embeddings.patch_embedding")
    w["patch"], w["position"] = w["patch"].reshape(WIDTH, 588), take("embeddings.position_embedding.weight")
    for i in range(LAYERS):
        at = f"encoder.layers.{i}."
        w["qkv", i], w["qkv_b", i] = (np.concatenate(p) for p in zip(*(both(f"{at}self_attn.{c}_proj") for c in "qkv")))
        for ours, theirs in (("n1", "layer_norm1"), ("n2", "layer_norm2"), ("o", "self_attn.out_proj"), ("fc1", "mlp.fc1"), ("fc2", "mlp.fc2")):
            w[ours, i], w[f"{ours}_b", i] = both(at + theirs)
    w["n1", LAYERS], w["n1_b", LAYERS] = both("post_layernorm")
    w["soft"], w["projection"] = take("mm_soft_emb_norm.weight"), take("mm_input_projection_weight")
    if used != set(raw) or len(raw) != 439:
        raise SystemExit(f"{len(raw)} tensors, without a use: {sorted(set(raw) - used)}")
    return w


class Encoder:
    """The launches of one picture, in order."""

    def __init__(self, card, weights, objects):
        self.card = card
        self.w = {name: card.buffer(a.shape) for name, a in weights.items()}
        for name, a in weights.items():
            card.put(self.w[name], a)
        self.ours = {name: card.kernel(name, objects) for name in KERNELS}
        self.products = {p: card.product(MI210 / f"hipblaslt/manifests/lt_g3v_{p}_8c4e3458.manifest") for p in ("patch_m4096", "o_m4096", "fc1_m4096", "fc2_m4096")}
        self.products["proj_m256"] = card.product(HERE / "lt_g3v_proj4b_m256_8c4e3458.manifest")
        self.pixels, self.first, self.count = card.buffer((3, 896, 896), np.uint8), card.buffer((1,), np.int32), card.buffer((1,), np.int32)
        card.put(self.first, np.array([0], np.int32))
        card.put(self.count, np.array([PATCHES], np.int32))
        rows = [card.buffer((PATCHES, WIDTH)) for _ in range(5)]
        self.a, self.y, self.att, self.sums = rows[0], rows[1], rows[2], rows[3:]
        self.patches, self.qkv, self.qkv_biased = card.buffer((PATCHES, 588)), card.buffer((PATCHES, 3 * WIDTH)), card.buffer((PATCHES, 3 * WIDTH))
        self.wide, self.act = card.buffer((PATCHES, WIDE)), card.buffer((PATCHES, WIDE))
        self.means, self.normed, self.rows = card.buffer((PLACES, WIDTH)), card.buffer((PLACES, WIDTH)), card.buffer((PLACES, TEXT))
        self.done, self.before = lambda name: None, lambda name: None

    def run(self, name, **given):
        self.before(name)
        self.ours[name](**given)
        self.done(name)

    def multiply(self, name, w, x, d):
        self.products[name](w, x, d)
        self.done(name)

    def attend(self, i):
        """q, k and v of layer `i`, one behind the other, each a product and its bias; then the attention of every patch to every patch."""
        cells, parts = PATCHES * WIDTH, []
        for j in range(3):
            x, y = (t.part(j * cells, (PATCHES, WIDTH)) for t in (self.qkv, self.qkv_biased))
            self.multiply("o_m4096", self.w["qkv", i].part(j * WIDTH * WIDTH, (WIDTH, WIDTH)), self.y, x)
            self.run("bias", x=x, b=self.w["qkv_b", i].part(j * WIDTH, (WIDTH,)), out=y)
            parts.append(y)
        q, k, v = parts
        self.run("attention", q=q, k=k, v=v, first=self.first, count=self.count, out=self.att)

    def picture(self, look=lambda place, b: None):
        """One picture, from the bytes in `pixels` to its places in `rows`. `look` sees the sum behind the patches (0) and behind each layer."""
        w, (now, new) = self.w, self.sums
        self.run("patches", pixels=self.pixels, out=self.patches)
        self.multiply("patch_m4096", w["patch"], self.patches, self.a)
        self.run("add_norm", a=self.a, b=w["patch_b"], r=w["position"], w=w["n1", 0], c=w["n1_b", 0], sum=now, norm=self.y)
        look(0, now)
        for i in range(LAYERS):
            self.attend(i)
            self.multiply("o_m4096", w["o", i], self.att, self.a)
            self.run("add_norm", a=self.a, b=w["o_b", i], r=now, w=w["n2", i], c=w["n2_b", i], sum=new, norm=self.y)
            self.multiply("fc1_m4096", w["fc1", i], self.y, self.wide)
            self.run("gelu", x=self.wide, b=w["fc1_b", i], out=self.act)
            self.multiply("fc2_m4096", w["fc2", i], self.act, self.a)
            self.run("add_norm", a=self.a, b=w["fc2_b", i], r=new, w=w["n1", i + 1], c=w["n1_b", i + 1], sum=now, norm=self.y)
            look(i + 1, now)
        self.run("mean", x=self.y, out=self.means)
        self.run("rms_norm", x=self.means, w=w["soft"], out=self.normed)
        self.multiply("proj_m256", w["projection"], self.normed, self.rows)


def off(ours, authors, axis=None):
    """Root mean square of the difference over that of the authors' numbers."""
    return np.sqrt(((ours - authors) ** 2).sum(axis) / (authors**2).sum(axis))


class Judge:
    """The pictures, the authors' rows and the limit, all from the reference folder; each file is held against the sums in it."""

    def __init__(self, encoder, reference):
        self.e, self.limit = encoder, json.loads((reference / "limit.json").read_text())
        for name, pin in self.limit["sha256"].items():
            if hashlib.sha256((reference / name).read_bytes()).hexdigest() != pin:
                raise SystemExit(f"{name} is not the file that the limit was made with")
        self.pictures = np.fromfile(reference / "pictures.u8", np.uint8).reshape(-1, 3, 896, 896)
        self.want = np.fromfile(reference / "want.f32", np.float32).reshape(-1, PLACES, TEXT).astype(np.float64)
        self.inner = np.fromfile(reference / "inner.u8", np.uint8).reshape(3, 896, 896)
        if not len(self.pictures) == len(self.want) == self.limit["pictures"]:
            raise SystemExit(f"{len(self.pictures)} pictures, {len(self.want)} results, a limit for {self.limit['pictures']}")
        self.inside = {int(p): np.fromfile(reference / f"x{p}.f32", np.float32).reshape(PATCHES, WIDTH) for p in self.limit["behind_layer"]}

    def ask(self, name, turn=lambda p: p):
        """All pictures once. Prints each number and those over the limit; returns whether none is, and the rows."""
        got, have, card = [], {}, self.e.card

        def look(place, b):
            if place in self.inside:
                have[f"behind layer {place}"] = (float(off(f32(card.get(b)).astype(np.float64), self.inside[place])), self.limit["behind_layer"][str(place)])

        card.put(self.e.pixels, turn(self.inner))
        self.e.picture(look)
        for p in self.pictures:
            card.put(self.e.pixels, turn(p))
            self.e.picture()
            got.append(f32(card.get(self.e.rows)).astype(np.float64))
        got = np.stack(got)
        rows = off(got, self.want, -1)
        have["median picture"] = float(np.median(off(got, self.want, (1, 2)))), self.limit["median_picture"]
        have["99th percentile of rows"] = float(np.quantile(rows, 0.99)), self.limit["rows_99"]
        have["largest row"] = float(rows.max()), self.limit["largest_row"]
        over = [k for k, (v, most) in have.items() if not v <= most]
        print(f"{name}: " + ", ".join(f"{k} {v:.4f} of {most:.4f}" for k, (v, most) in have.items()) + (f" -> OVER: {'; '.join(over)}" if over else " -> PASS"), flush=True)
        return not over, got


def plant(judge, weights):
    """Ten mistakes, one at a time; each must be over the limit. Returns how many were, and of how many."""
    e, card, seen = judge.e, judge.e.card, 0

    def exchanged(a, b):
        return {a: weights[b], b: weights[a]}

    bias = weights["qkv_b", 3]
    other = {
        "positions one row late": {"position": np.roll(weights["position"], 1, 0)},
        "no bias behind fc2 in layer 13": {("fc2_b", 13): np.zeros_like(weights["fc2_b", 13])},
        "q and k biases exchanged in layer 3": {("qkv_b", 3): np.concatenate([bias[WIDTH : 2 * WIDTH], bias[:WIDTH], bias[2 * WIDTH :]])},
        "layers 12 and 13 have each other's fc1": exchanged(("fc1", 12), ("fc1", 13)),
        "norm2 of layer 5 with norm1's weight": {("n2", 5): weights["n1", 5]},
    }
    for name, changed in other.items():
        for k, v in changed.items():
            card.put(e.w[k], v)
        seen += not judge.ask(f"PLANTED {name}")[0]
        for k in changed:
            card.put(e.w[k], weights[k])
    seen += not judge.ask("PLANTED the picture upside down", lambda p: p[:, ::-1])[0]

    def late(name):
        if name == "mean":
            card.put(e.y, np.roll(card.get(e.y), 1, 0))

    def lost(name):
        if name == "patches":
            p = card.get(e.patches)
            p[2080] = 0
            card.put(e.patches, p)

    e.before = late
    seen += not judge.ask("PLANTED blocks of the mean one patch late")[0]
    e.before, e.done = lambda name: None, lost
    seen += not judge.ask("PLANTED one patch of 4,096 left at zero")[0]
    e.done = lambda name: None
    for name, a, b in (("attention", "K", "V"), ("add_norm", "in_ptr3", "in_ptr4")):
        args = e.ours[name].args
        args[a], args[b] = args[b], args[a]
        seen += not judge.ask(f"PLANTED pointers {a} and {b} of {name} exchanged")[0]
        args[a], args[b] = args[b], args[a]
    return seen, len(other) + 5


def clock(e):
    """Milliseconds a picture on the card's clock, ten times; then by kernel, with a mark behind each launch, which makes the picture longer."""
    card, whole = e.card, []
    for _ in range(12):
        first = card.mark()
        e.picture()
        whole.append(card.between(first, card.mark()))
    whole = sorted(whole[2:])
    print(f"TIME a picture: median {(whole[4] + whole[5]) / 2:.1f} ms [{whole[0]:.1f}, {whole[-1]:.1f}] of 10", flush=True)
    marks, times = [], {}
    e.done = lambda name: marks.append((name, card.mark()))
    for _ in range(3):
        marks[:] = [("", card.mark())]
        e.picture()
        for (_, before), (name, after) in zip(marks, marks[1:]):
            times.setdefault(name, []).append(card.between(before, after))
    e.done = lambda name: None
    for name, t in sorted(times.items(), key=lambda p: -sum(p[1])):
        print(f"  {name:12s} {len(t) // 3:3d} launches {sum(t) / 3:7.2f} ms a picture {1e3 * float(np.median(t)):7.1f} us each", flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--faults", action="store_true", help="also ten planted mistakes, each of which must be over the limit")
    o = q.parse_args()
    folder = {k: pathlib.Path(os.environ[k]) for k in ("LIB", "WEIGHTS", "OBJECTS", "REFERENCE")}
    weights = read_weights(folder["WEIGHTS"])
    judge = Judge(Encoder(Card(folder["LIB"]), weights, folder["OBJECTS"]), folder["REFERENCE"])
    good, first = judge.ask("HONEST")
    clock(judge.e)
    seen, of = plant(judge, weights) if o.faults else (0, 0)
    again, last = judge.ask("HONEST again")
    same = bool((first == last).all())
    print(f"the last honest run equals the first bit for bit: {same}")
    good = good and again and same and seen == of
    print(f"RESULT: {'PASS' if good else 'NOT PASSED'}, {seen} of {of} planted mistakes refused")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
