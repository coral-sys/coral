"""Two kernels of a step at once on one card: does each leave the bytes that it leaves when they run one behind the other?

    python3 -I pairs.py OUT [--minutes 4.5] [--card 0] [--lt libcublasLt.so.13] [--stand-in stand_in.so] [--plant pair|alone|scratch|result|ties]

A graph of two lines lets two launches run at once that no wait of the plan orders. This program takes the launches of one card in a step, as `record_h100_deepseek4` of tests/fake-driver wrote them down (record/steps.txt,
record/memory.bin), with made-up numbers for every weight and kept row. From what the plan says that each launch reads and writes it finds every two that no path of shared bytes orders. For each such pair it runs the
step up to there, then the two one behind the other, then again from the same bytes as a captured graph whose two lines are forked and joined by events, and compares every byte that either writes.

Before the rounds each kernel runs alone, twice on the same numbers, to find what it does not leave the same. Range by range of what it writes: where only the order of the 4-byte words is another (a list made by an atomic add), the words are compared
as a bag; of the picks of the top 512, whose order and whose choice among equal scores is free, the scores that they name are compared, row by row; where not even that holds the range is named, with the kernels that read it, and not judged. A range
that no launch reads is a kernel's scratch and holds no result; if a launch does read it the verdict is PART. A library's workspace is not compared.

What each round does: new numbers; then every two kernels, by their names, that some step of the recording would leave side by side, once, and those with a launch of the experts in every step that has them. For launches i and k of one step, the launches
before i run in their order, then i, then those behind i that nothing orders with i, and k runs beside i when its turn comes. A pair of names that stands at several places is taken at another one each round, as far as the covers go (COVERS). A pair that
leaves other bytes is looked at once more (the first 12 such pairs): each of the two alone, 300 times at that place.

Planted, in each step, and each has to be seen: a wait left out between two launches of which the second reads what the first writes; an experts' product that runs before its codes are made; a second line that is not joined (the driver refuses the capture, 904).
`--plant pair`: one byte is changed behind one pair's graph, and the verdict has to be WRONG. `--plant alone`: a launch fails while nothing runs beside it, and the verdict has to be PART, NO ANSWER, with its name. `--plant scratch` and
`--plant result`: the kernel of the top 512 leaves another byte each time in what no launch reads, which is told and changes nothing, or in what one reads, which is PART. `--plant ties`: it picks the one or the other of two equal scores by turns; that stays RIGHT.

What it does not say: anything of the sums over four cards, which run on no line here; of a product without --lt; of three launches at once; of time in a served step.

The experts' products add in a free order, so with codes at random their results are others each time. Here an output has codes for the 128 inputs of one block of the kernel alone, the others are 0 (h_codes): at most one part of a sum is not 0, so the order changes no bit, and they are
compared byte for byte like all else. Their scales are 1 to 12. The program reads the codes of one expert back and holds the zeros against `mask` before anything is asked.

The other made-up numbers are floats of size 0.03 to 2 of either sign. What the server's host wrote stays as it wrote it: its tables, the uploads and the scales of the weights. A sum over the cards leaves the card's own part, a gather that part four
times. Of a store of pages that a launch may write anywhere by its contract, the pages that the recorded step has are compared.

OUT gets pairs.json and log.txt. The last line is `VERDICT RIGHT|WRONG|PART: ..`, exit 0, 1 or 3; REFUSED, exit 2, before anything has run.
"""
import ctypes as C, hashlib, json, os, re, struct, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
U64, U32, INT = C.c_uint64, C.c_uint32, C.c_int
PAGE = 4096
# A pair is asked in at least so many rounds, or the verdict is PART.
LEAST = 100
# How many choices of places for the pairs of names are made, used in turn.
COVERS = 4
# A pair of launches that writes more than twice this many bytes (less on a card with little room) is left out and said.
MOST = 3 << 30


# The launches of the experts' contract (`sorted_fp4_experts`), which the served plans have on the second line.
SECOND_LINE = ("v4_live_choices", "act8_rm_", "vllm034_moe_", "v4_fp4_", "v4_silu_fp8_")


class Refused(Exception):
    pass


class FailedAlone(Exception):
    """A launch that the driver ends while nothing runs beside it: these made-up numbers are none for that kernel, and nothing is known of two at once."""


def options(words):
    o = {"minutes": "4.5", "card": "0", "lt": None, "stand-in": None, "plant": None, "record": os.path.join(HERE, "record"), "objects": os.path.join(HERE, "objects"), "steps": None}
    rest = []
    it = iter(words)
    for w in it:
        if w.startswith("--"):
            if w[2:] not in o:
                raise Refused(f"unknown option {w}")
            o[w[2:]] = next(it, None)
        else:
            rest.append(w)
    if len(rest) != 1:
        raise Refused("one folder for what comes out")
    o["out"] = rest[0]
    return o


class Driver:
    """The calls of the CUDA driver; each raises an error with its name when it gives another number than 0."""

    SIG = {
        "cuInit": [U32], "cuDriverGetVersion": [C.c_void_p], "cuDeviceGet": [C.c_void_p, INT], "cuDeviceGetName": [C.c_char_p, INT, INT], "cuDevicePrimaryCtxRetain": [C.c_void_p, INT],
        "cuCtxSetCurrent": [U64], "cuCtxSynchronize": [], "cuMemGetInfo_v2": [C.c_void_p, C.c_void_p], "cuMemAlloc_v2": [C.c_void_p, C.c_size_t], "cuMemcpyHtoD_v2": [U64, C.c_void_p, C.c_size_t],
        "cuMemcpyDtoH_v2": [C.c_void_p, U64, C.c_size_t], "cuMemcpyDtoDAsync_v2": [U64, U64, C.c_size_t, U64], "cuMemsetD8Async": [U64, C.c_ubyte, C.c_size_t, U64],
        "cuModuleLoadData": [C.c_void_p, C.c_char_p], "cuModuleGetFunction": [C.c_void_p, U64, C.c_char_p], "cuFuncSetAttribute": [U64, INT, INT],
        "cuLaunchKernel": [U64, U32, U32, U32, U32, U32, U32, U32, U64, C.c_void_p, C.c_void_p], "cuLaunchKernelEx": [C.c_void_p, U64, C.c_void_p, C.c_void_p],
        "cuTensorMapEncodeTiled": [C.c_void_p, U32, U32, U64, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, U32, U32, U32, U32],
        "cuStreamCreate": [C.c_void_p, U32], "cuStreamSynchronize": [U64], "cuStreamBeginCapture_v2": [U64, INT], "cuStreamEndCapture": [U64, C.c_void_p], "cuStreamWaitEvent": [U64, U64, U32],
        "cuEventCreate": [C.c_void_p, U32], "cuEventRecord": [U64, U64], "cuEventElapsedTime_v2": [C.c_void_p, U64, U64],
        "cuGraphInstantiateWithFlags": [C.c_void_p, U64, U64], "cuGraphDestroy": [U64], "cuGraphExecDestroy": [U64], "cuGraphLaunch": [U64, U64],
        "cuGraphGetNodes": [U64, C.c_void_p, C.c_void_p], "cuGraphGetEdges_v2": [U64, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p],
    }

    def __init__(self, path):
        self.lib = C.CDLL(path)
        for name, sig in self.SIG.items():
            # A driver that has a call by its older name alone; the two calls that this may be are the same but for the name.
            old = name[:-3] if name in ("cuEventElapsedTime_v2",) and not hasattr(self.lib, name) else name
            f = getattr(self.lib, old)
            f.argtypes, f.restype = sig, INT
            setattr(self, "raw_" + name, f)

    def __getattr__(self, name):
        raw = self.__dict__["raw_" + name]

        def call(*a):
            r = raw(*a)
            if r:
                raise RuntimeError(f"{name} gave {r}")

        self.__dict__[name] = call
        return call

    def new(self, name, *a, kind=U64):
        x = kind(0)
        getattr(self, name)(C.byref(x), *a)
        return x.value


def product_of(s):
    """The number that `32x8` or `256` says."""
    n = 1
    for x in s.split("x"):
        n *= int(x)
    return n


def three(s):
    return tuple(int(x) for x in s.split(","))


class Call:
    """One call of the step on the card."""

    def __init__(self, w):
        self.kind, self.i = w[0], int(w[1])
        self.touches, self.name, self.sum, self.lost = [], "", False, False
        if self.kind == "K":
            self.sum, self.name = w[2] == "1", w[3]
            self.grid, self.block, self.shared = three(w[4]), three(w[5]), int(w[6])
            self.cluster = None if w[7] == "-" else three(w[7])
            self.args = [bytes.fromhex(x) for x in w[8].split(",")] if len(w) > 8 and w[8] else []
        elif self.kind == "P":
            self.name = "product " + w[2]
            self.ops, self.shapes = [int(x) for x in w[3:7]], [tuple(int(y) for y in x.split("x")) for x in w[7].split(",")]
            self.space = (int(w[8]), int(w[9]))
            how = dict((k, [int(x) for x in v.split(",")]) for k, v in re.findall(r"(\w+): \[([^\]]*)\]", " ".join(w[10:])))
            self.how = how
        else:
            self.sum, self.name = True, "library's " + w[2]
            # NCCL's types by their numbers, in bytes.
            self.part = int(w[3]) * {0: 1, 1: 1, 2: 4, 3: 4, 4: 8, 5: 8, 6: 2, 7: 4, 8: 8, 9: 2}[int(w[4])]
            self.send, self.receive = int(w[5]), int(w[6])
            self.gathers = w[2] == "AllGather"
            if w[2] not in ("AllGather", "AllReduce"):
                raise Refused(f"call {self.i}: a library's {w[2]}, which this program does not know")

    def spans(self, write):
        return [(a, n) for rw, a, n, _ in self.touches if (rw == "w") == write]


def record(folder, wanted):
    allocs, steps, pages, pool = [], [], [], None
    for line in open(os.path.join(folder, "steps.txt")):
        w = line.split()
        if w[0] == "ALLOC":
            allocs.append((int(w[1]), int(w[2])))
        elif w[0] == "POOL":
            pool = [int(x) for x in w[1:]]
        elif w[0] == "STEP":
            steps.append({"plan": int(w[3]), "calls": [], "mem": pages, "pool": pool})
        elif w[0] in "KPC":
            steps[-1]["calls"].append(Call(w))
        elif w[0] == "T":
            c = steps[-1]["calls"][-1]
            if w[1] == "?":
                # An allocation that no plain pointer of a launch names. Its bytes order the calls, by a place of their own; a launch of ours that touches one is refused when it is bound.
                c.touches.append(("w", -((int(w[2]) + 1) << 44) + int(w[3]), int(w[4]) - int(w[3]), int(w[5])))
                c.lost = True
                continue
            c.touches.append((w[1], int(w[2]), int(w[3]), int(w[4])))
        elif w[0] == "MEM":
            # What the lines before said holds on, so each step has the pages of all steps up to it.
            if steps[-1]["mem"] is pages:
                steps[-1]["mem"] = list(pages)
            steps[-1]["mem"].append((int(w[1]), int(w[2]), int(w[3])))
            pages = steps[-1]["mem"]
    for s in steps:
        s["mem"] = cut(s["mem"], allocs)
        for a, n, _ in s["mem"]:
            if any((a - b) % PAGE for b, m in allocs if b <= a < b + m):
                raise Refused(f"the memory at {a:#x} does not begin at a page of its allocation")
    if wanted:
        steps = [steps[int(x)] for x in wanted.split(",")]
    return allocs, steps


def cut(spans, allocs):
    """`spans` with none over the border of two allocations: on the pretend card one begins where another ends, on a card they lie apart."""
    out = []
    for a, n, *more in spans:
        while n > 0:
            base, whole = next((b, m) for b, m in allocs if b <= a < b + m)
            here = min(n, base + whole - a)
            out.append((a, here, *more))
            a, n, more = a + here, n - here, [f + here for f in more]
    return out


def merged(spans, slack=0):
    out = []
    for a, n in sorted(spans):
        if out and a <= out[-1][0] + out[-1][1] + slack:
            out[-1][1] = max(out[-1][1], a + n - out[-1][0])
        else:
            out.append([a, n])
    return [tuple(x) for x in out]


def meet(x, y):
    i = j = 0
    while i < len(x) and j < len(y):
        if x[i][0] + x[i][1] <= y[j][0]:
            i += 1
        elif y[j][0] + y[j][1] <= x[i][0]:
            j += 1
        else:
            return True
    return False


def order(calls):
    """For each call the calls that come before it by a path of shared bytes, as bits, and those that share bytes with it."""
    r, w = [merged(c.spans(False)) for c in calls], [merged(c.spans(True)) for c in calls]
    before, direct = [], []
    for k in range(len(calls)):
        d = [i for i in range(k) if meet(w[i], r[k]) or meet(w[i], w[k]) or meet(r[i], w[k])]
        b = 0
        for i in d:
            b |= before[i] | 1 << i
        before.append(b)
        direct.append(d)
    return before, direct, r, w


# The experts of a card and the outputs of each, and the beginning of their products' names.
EXPERTS, OUTPUTS, PRODUCTS = 64, 4096, ("v4_fp4_up_", "v4_fp4_down_")


def mask(inputs):
    """One expert's codes as a byte each, 1 where they may be other than 0: as `h_codes` of helper.cu makes them. In a plane of 64 inputs cell y of 256 bytes stays if y mod
    the number of windows is the plane's window of 128 inputs."""
    windows = inputs // 128
    plane = lambda w: b"".join((b"\x01" if y % windows == w else b"\x00") * 256 for y in range(OUTPUTS // 8))
    planes = [plane(w) for w in range(windows)]
    return b"".join(planes[p * 64 // 128] for p in range(inputs // 64))


class Card:
    def __init__(self, o, say):
        self.stand_in = o["stand-in"]
        # So that --card is the number that nvidia-smi gives.
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        # How a second line comes in: by an event recorded on the first before any call, as the server's capture does it; or behind a launch that does nothing.
        self.served = True
        self.d = d = Driver(self.stand_in or "libcuda.so.1")
        self.touches = None
        if self.stand_in:
            self.touches = d.lib.st_touches
            self.touches.argtypes = [U64, INT, C.c_void_p]
        d.cuInit(0)
        dev = d.new("cuDeviceGet", int(o["card"]), kind=INT)
        name = C.create_string_buffer(96)
        d.cuDeviceGetName(name, 96, dev)
        d.cuCtxSetCurrent(d.new("cuDevicePrimaryCtxRetain", dev))
        free, total = C.c_size_t(), C.c_size_t()
        d.cuMemGetInfo_v2(C.byref(free), C.byref(total))
        say(f"card {o['card']}: {name.value.decode()}, driver {d.new('cuDriverGetVersion', kind=INT)}, {free.value >> 20} of {total.value >> 20} MiB free")
        if total.value - free.value > 2 << 30:
            raise Refused("the card is in use: over 2 GiB are taken")
        self.free = free.value
        self.lines = [d.new("cuStreamCreate", 1), d.new("cuStreamCreate", 1)]
        self.keep, self.mods, self.funcs = [], {}, {}
        self.lt = None
        help_ = self.module(os.path.join(HERE, "helper.cubin"))
        self.h = {n: self.function(help_, n) for n in ("h_fill", "h_diff", "h_bag", "h_nothing", "h_table", "h_codes", "h_scales", "h_top")}
        if o["lt"]:
            # The library's own neighbour, where it lies beside it; it finds another one by itself.
            beside = os.path.join(os.path.dirname(os.path.abspath(o["lt"])), "libcudart.so.13")
            if os.path.exists(beside):
                self.keep.append(C.CDLL(beside, mode=C.RTLD_GLOBAL))
            self.lt = C.CDLL(o["lt"])
            self.lt_sha = hashlib.sha256(open(o["lt"], "rb").read()).hexdigest()
            for f in ("cublasLtCreate", "cublasLtMatmulDescCreate", "cublasLtMatmulDescSetAttribute", "cublasLtMatrixLayoutCreate", "cublasLtMatmul"):
                getattr(self.lt, f).restype = INT
            self.lt.cublasLtMatrixLayoutCreate.argtypes = [C.c_void_p, INT, U64, U64, C.c_int64]
            self.lt.cublasLtMatmulDescSetAttribute.argtypes = [U64, INT, C.c_void_p, C.c_size_t]
            self.lt.cublasLtMatmul.argtypes = [U64, U64, C.c_void_p, U64, U64, U64, U64, C.c_void_p, U64, U64, U64, U64, C.c_void_p, U64, C.c_size_t, U64]
            h = U64()
            self.ok("cublasLtCreate", self.lt.cublasLtCreate(C.byref(h)))
            self.lt_h = h.value

    @staticmethod
    def ok(name, r):
        if r:
            raise RuntimeError(f"{name} gave {r}")

    def module(self, path):
        if path not in self.mods:
            image = open(path, "rb").read()
            self.keep.append(image)
            self.mods[path] = self.d.new("cuModuleLoadData", image)
        return self.mods[path]

    def function(self, module, symbol):
        return self.d.new("cuModuleGetFunction", module, symbol.encode())

    def params(self, values):
        """The array of pointers that a launch takes, and what keeps it."""
        cells = []
        for v in values:
            # A tensor map stands on 64 bytes.
            raw = C.create_string_buffer(len(v) + 64)
            at = (C.addressof(raw) + 63) & ~63
            C.memmove(at, v, len(v))
            cells.append((raw, at))
        arr = (C.c_void_p * max(1, len(cells)))(*[at for _, at in cells])
        self.keep.append((cells, arr))
        return C.addressof(arr)

    def helper(self, name, line, blocks, *words):
        cells = (U64 * max(1, len(words)))(*words)
        arr = (C.c_void_p * max(1, len(words)))(*[C.addressof(cells) + 8 * i for i in range(len(words))])
        self.d.cuLaunchKernel(self.h[name], blocks, 1, 1, 256 if words else 1, 1, 1, 0, line, C.addressof(arr), None)

    def fill(self, at, bytes_, seed, keep=0):
        off = -at % 8
        at, bytes_ = at + off, max(0, bytes_ - off)
        self.helper("h_fill", self.lines[0], max(1, min(8192, bytes_ // (8 * 256))), at, bytes_ // 8, seed & (1 << 64) - 1, keep)

    def copy(self, to, at, n):
        self.d.cuMemcpyDtoDAsync_v2(to, at, n, self.lines[0])


class Step:
    """One recorded step on the card: its calls bound to the card's own memory."""

    def __init__(self, card, n, allocs, at, step, objects, say):
        self.card, self.n, self.calls, self.at, self.allocs, self.say = card, n, step["calls"], at, allocs, say
        self.before, self.direct, self.r, self.w = order(self.calls)
        self.launch = [self.bind(c, objects) for c in self.calls]
        self.mem = step["mem"]
        # What is copied and compared: pieces that lie close together as one, and of a store of pages those in use.
        self.w = [cut([x for x in w if x[0] >= 0], allocs) for w in self.w]
        # Each buffer of the plan by itself: a scratch store may lie right before a result.
        self.held, self.buffer = [], []
        for c in self.calls:
            by = {}
            for rw, a, n, b in c.touches:
                if rw == "w" and a >= 0:
                    by.setdefault(b, []).append(self.used(a, n, step["pool"]))
            # In the order in which the contract names them, which is one for every launch of a kernel.
            some = [(x, b) for b in by for x in cut(merged(by[b], PAGE), allocs)]
            self.held.append([x for x, _ in some])
            self.buffer.append([b for _, b in some])
        self.graphs = {}
        # Planted: the top 512 leaves another byte each time, in its "scratch" or in its "result".
        self.unsteady = None
        d = card.d
        self.fork, self.join = d.new("cuEventCreate", 0), d.new("cuEventCreate", 0)

    def used(self, a, n, pool):
        """Bytes `a` to `a + n`, cut to the pages in use if they are nearly all of a store: `pool` is its pages, the first in use and the last."""
        if pool:
            base, whole = next((b, m) for b, m in self.allocs if b <= a < b + m)
            step = whole // pool[0]
            if whole % pool[0] == 0 and step >= 128 and n > whole - 4 * step:
                lo, hi = max(a, base + pool[1] * step), min(a + n, base + (pool[2] + 1) * step)
                return lo, hi - lo
        return a, n

    def readers(self, i, x):
        """The kernels of the step that read of what call `i` writes as its range `x`, by the plan's buffer."""
        a, n = self.held[i][x]
        reads = lambda c: any(rw == "r" and b == self.buffer[i][x] and y < a + n and a < y + m for rw, y, m, b in c.touches)
        return sorted({c.name for c in self.calls if c.i != i and reads(c)})

    def both(self, i, k):
        """What either of two calls writes, each byte once."""
        return cut(merged(self.held[i] + self.held[k]), self.allocs)

    def there(self, a):
        """Where an address of the recording lies on this card; None: in no allocation of it."""
        for base, n in self.allocs:
            if base <= a < base + n:
                return self.at[base] + a - base
        return None

    def tensor_map(self, c, k, v):
        """The driver's 128 bytes for what `v`, a map of the pretend driver that made the recording, asked for, at the card's own address."""
        addr, *dims = struct.unpack_from("<6Q", v)
        strides, box = struct.unpack_from("<4Q", v, 48), struct.unpack_from("<5I", v, 80)
        elem, n, _, swizzle, l2, fill = v[105:111]
        to = self.there(addr)
        if to is None or not 1 <= n <= 5:
            raise Refused(f"call {c.i} {c.name}: argument {k} is no tensor map that the stand-in made")
        raw = C.create_string_buffer(192)
        m = (C.addressof(raw) + 63) & ~63
        self.card.d.cuTensorMapEncodeTiled(m, elem, n, to, (U64 * n)(*dims[:n]), (U64 * max(1, n - 1))(*strides[: n - 1]), (U32 * n)(*box[:n]), (U32 * n)(*[1] * n), 0, swizzle, l2, fill)
        return C.string_at(m, 128)

    def moved(self, c, k, v):
        """Argument `k` of `c` with the card's own addresses: a pointer, a tensor map, or a struct with either in it."""
        out, x = bytearray(v), 0
        while x + 8 <= len(v):
            # The pretend driver that made the recording fills what a map does not say with 0xee: byte 104 and bytes 111 on.
            m = v[x : x + 128]
            if x % 64 == 0 and len(m) == 128 and m[104] == 0xEE and m[111:] == b"\xee" * 17:
                out[x : x + 128] = self.tensor_map(c, k, m)
                x += 128
                continue
            a = struct.unpack_from("<Q", v, x)[0]
            if a >> 40 and a >> 47 == 0:
                to = self.there(a)
                if to is not None:
                    struct.pack_into("<Q", out, x, to)
                elif len(v) == 8:
                    raise Refused(f"call {c.i} {c.name}: argument {k} points to {a:#x}, which is not this card's")
                elif any(abs(a - b) < 1 << 38 for b, _ in self.allocs):
                    raise Refused(f"call {c.i} {c.name}: argument {k} has {a:#x} at byte {x}, near this card's memory and in none of it")
            x += 8
        return bytes(out)

    def tell(self, key, c):
        if self.card.touches:
            t = [x for rw, a, n, _ in c.touches for x in (self.there(a), n, int(rw == "w"))]
            arr = (U64 * len(t))(*t)
            self.card.keep.append(arr)
            if self.card.touches(key, len(t) // 3, arr):
                raise Refused(f"call {c.i} {c.name} touches bytes that are not whole in one allocation")

    def bind(self, c, objects):
        """What launches call `c` on a line; None for a call that is not made here."""
        d = self.card.d
        if c.lost and not c.sum:
            raise Refused(f"call {c.i} {c.name} touches an allocation whose place the recording does not say")
        if c.kind == "K" and not c.sum:
            names = [n for n in c.name.split("|") if os.path.exists(os.path.join(objects, n + ".cubin"))]
            symbol = None
            for n in names:
                text = open(os.path.join(objects, n + ".manifest")).read()
                has = dict(l.split(" ", 1) for l in text.splitlines() if " " in l)
                if product_of(has["block"]) == c.block[0] * c.block[1] * c.block[2]:
                    symbol, entry = has["symbol"], n
            if symbol is None:
                raise Refused(f"call {c.i}: no object for {c.name} with a block of {c.block}")
            c.name = entry
            f = self.card.function(self.card.module(os.path.join(objects, entry + ".cubin")), symbol)
            if c.shared > 48 << 10:
                d.cuFuncSetAttribute(f, 8, c.shared)
            p = self.card.params([self.moved(c, k, v) for k, v in enumerate(c.args)])
            self.tell(p, c)
            if c.cluster:
                attr = struct.pack("<iiIII52x", 4, 0, *c.cluster)
                raw = C.create_string_buffer(attr, len(attr))
                self.card.keep.append(raw)

                def go(line):
                    cfg = C.create_string_buffer(struct.pack("<7I4xQQI4x", *c.grid, *c.block, c.shared, line, C.addressof(raw), 1))
                    d.cuLaunchKernelEx(cfg, f, p, None)

                return go
            return lambda line: d.cuLaunchKernel(f, *c.grid, *c.block, c.shared, line, p, None)
        if c.kind == "P" and self.card.lt:
            return self.product(c)
        return None

    def product(self, c):
        if not self.card.stand_in and not all(n.endswith(self.card.lt_sha[:8]) for n in c.name.split("|")):
            raise Refused(f"call {c.i} {c.name}: --lt is another library, {self.card.lt_sha[:8]}")
        lt, ok, h = self.card.lt, self.card.ok, c.how
        desc = U64()
        ok("cublasLtMatmulDescCreate", lt.cublasLtMatmulDescCreate(C.byref(desc), *h["types"]))
        for which, x in enumerate(h["trans"]):  # CUBLASLT_MATMUL_DESC_TRANSA 3, TRANSB 4
            v = C.c_int32(x)
            ok("cublasLtMatmulDescSetAttribute", lt.cublasLtMatmulDescSetAttribute(desc, 3 + which, C.byref(v), 4))
        layouts = []
        for t, (rows, cols), ld in zip(h["elements"], c.shapes, h["leads"]):
            l = U64()
            ok("cublasLtMatrixLayoutCreate", lt.cublasLtMatrixLayoutCreate(C.byref(l), t, rows, cols, ld))
            layouts.append(l.value)
        alpha, beta = ((U32 * 1)(x) for x in h["scalars"])
        algo = (U64 * 8)(*h["algorithm"])
        a, b, cc, dd = (self.there(x) for x in c.ops)
        space = self.there(c.space[0]) if c.space[1] else 0
        self.card.keep.append((alpha, beta, algo))
        self.tell(C.addressof(alpha), c)
        return lambda line: ok("cublasLtMatmul", lt.cublasLtMatmul(self.card.lt_h, desc.value, alpha, a, layouts[0], b, layouts[1], beta, cc, layouts[2], dd, layouts[3], algo, space, c.space[1], line))

    def go(self, i, seed):
        """Call `i` in its turn. What is not made here leaves made-up numbers where a product would leave its own; a sum leaves the card's own part, a gather that part for each of the four."""
        if self.launch[i]:
            self.shaken(i, True)
            self.launch[i](self.card.lines[0])
            self.shaken(i)
            if self.unsteady in ("scratch", "result") and self.calls[i].name.startswith("topk"):
                self.turn = getattr(self, "turn", 0) + 1
                for x, (a, _) in enumerate(self.held[i]):
                    if bool(self.readers(i, x)) == (self.unsteady == "result"):
                        self.card.d.cuMemsetD8Async(self.there(a), self.turn % 251, 1, self.card.lines[0])
        elif self.calls[i].kind == "P":
            for a, n in self.w[i]:
                self.card.fill(self.there(a), n, seed * 1000003 + i)
        elif self.calls[i].kind == "C":
            c = self.calls[i]
            send, receive = self.there(c.send), self.there(c.receive)
            for part in range(4 if c.gathers else 1):
                if receive + part * c.part != send:
                    self.card.copy(receive + part * c.part, send, c.part)

    def shaken(self, i, before=False):
        """Planted: the first two scores of a row are equal, and its first pick is the one or the other by turns."""
        c = self.calls[i]
        if self.unsteady == "ties" and c.name.startswith("topk") and before:
            self.card.d.cuMemsetD8Async(self.there(max(c.spans(False), key=lambda x: x[1])[0]), 0x3D, 8, self.card.lines[0])
        elif self.unsteady == "ties" and c.name.startswith("topk"):
            self.turn = getattr(self, "turn", 0) + 1
            picks = next(self.held[i][x][0] for x in range(len(self.held[i])) if self.readers(i, x))
            self.card.d.cuMemsetD8Async(self.there(picks), 0, 4, self.card.lines[0])
            self.card.d.cuMemsetD8Async(self.there(picks), self.turn % 2, 1, self.card.lines[0])

    def graph(self, i, k, turned, fault=None):
        """The captured graph of two lines with `i` on one and `k` on the other. `fault` "join": the second line is not joined."""
        key = (i, k, turned, fault)
        if key in self.graphs:
            return self.graphs[key]
        d, (a, b) = self.card.d, self.card.lines
        if fault == "join":
            # Streams of its own: nobody says what state a refused capture leaves its second one in.
            a, b = d.new("cuStreamCreate", 1), d.new("cuStreamCreate", 1)
        x, y = (k, i) if turned else (i, k)
        served = self.card.served
        d.cuStreamBeginCapture_v2(a, 0)
        if not served:
            self.card.helper("h_nothing", a, 1)
        d.cuEventRecord(self.fork, a)
        d.cuStreamWaitEvent(b, self.fork, 0)
        self.launch[x](a)
        self.launch[y](b)
        if fault != "join":
            d.cuEventRecord(self.join, b)
            d.cuStreamWaitEvent(a, self.join, 0)
        if not served:
            self.card.helper("h_nothing", a, 1)
        g = U64()
        r = d.raw_cuStreamEndCapture(a, C.byref(g))
        if fault == "join":
            return r
        if r:
            raise RuntimeError(f"cuStreamEndCapture gave {r}")
        n, m = C.c_size_t(4096), C.c_size_t(4096)
        f, t, e, all_ = (U64 * 4096)(), (U64 * 4096)(), (C.c_ubyte * (8 * 4096))(), (U64 * 4096)()
        d.cuGraphGetEdges_v2(g, f, t, e, C.byref(n))
        d.cuGraphGetNodes(g, all_, C.byref(m))
        # In the server's form the two lines are two parts of the graph that no edge joins, however many nodes a library's call has.
        part = {all_[q]: all_[q] for q in range(m.value)}

        def root(x):
            while part[x] != x:
                x = part[x]
            return x

        for q in range(n.value):
            part[root(f[q])] = root(t[q])
        parts = len({root(x) for x in part})
        if parts != (2 if served else 1):
            raise RuntimeError(f"calls {i} and {k}: the graph of {m.value} nodes and {n.value} edges has {parts} parts")
        ex = d.new("cuGraphInstantiateWithFlags", g, 0)
        d.cuGraphDestroy(g)
        self.graphs[key] = ex
        return ex


class Look:
    """What the card found in this round, read at its end."""

    def __init__(self, card, places):
        self.card, self.n, self.at, self.asked = card, places, card.d.new("cuMemAlloc_v2", 16 * places), []
        self.zero = (U64 * (2 * places))(*[0, (1 << 64) - 1] * places)

    def begin(self):
        self.card.d.cuStreamSynchronize(self.card.lines[0])
        self.card.d.cuMemcpyHtoD_v2(self.at, self.zero, 16 * self.n)
        self.asked = []

    def place(self, what):
        self.asked.append(what)
        if len(self.asked) > self.n:
            raise RuntimeError("more places than were made")
        return self.at + 16 * (len(self.asked) - 1)

    def end(self):
        self.card.d.cuStreamSynchronize(self.card.lines[0])
        got = (U64 * (2 * self.n))()
        self.card.d.cuMemcpyDtoH_v2(got, self.at, 16 * len(self.asked) or 16)
        return [(w, got[2 * i], got[2 * i + 1]) for i, w in enumerate(self.asked)]


# A launch of these reads numbers alone, so it may be given old ones: the second of a planted pair. A list that is read too early could send a kernel out of its memory.
NUMBERS = ("mhc_", "fi_rmsnorm", "hc_head", "hc_prenorm", "hc_tf32")


class Trial:
    def __init__(self, card, step, room, look, say, plant):
        self.card, self.s, self.room, self.look, self.say, self.plant = card, step, room, look, say, plant
        n = len(step.calls)
        self.made = [i for i in range(n) if step.launch[i]]
        self.beside, self.waited, left = {}, {}, {}
        for i in range(n):
            for k in range(i + 1, n):
                if step.before[k] >> i & 1:
                    # Ordered by this one pair alone: no third call stands between them.
                    alone = i in step.direct[k] and not any(step.before[x] >> i & 1 for x in step.direct[k] if x != i)
                    reads = meet(step.w[i], step.r[k])
                    # The experts' product may be given old codes, which are numbers; its lists other kernels make, for which it waits.
                    codes = step.calls[i].name.startswith(("act8", "v4_silu_fp8")) and step.calls[k].name.startswith(PRODUCTS)
                    if alone and reads and step.launch[i] and step.launch[k] and (step.calls[k].name.startswith(NUMBERS) or codes):
                        self.waited.setdefault(i, []).append(k)
                elif step.launch[i] and step.launch[k]:
                    self.beside.setdefault(i, []).append(k)
                else:
                    a, b = sorted((step.calls[i].name, step.calls[k].name))
                    left[a, b] = left.get((a, b), 0) + 1
        self.left = left
        step.unsteady = plant if plant in ("scratch", "result", "ties") else None
        self.worked = {}    # the experts' products: [rounds in which they had an expert to run beside another kernel, rounds]
        self.old = {}       # the experts' products launched before their codes were made: [seen, asked]
        self.kind = {}      # what a launch leaves twice alone, range by range: "same", "bag", "top", "loose", "scratch"
        self.rounds = {}    # (name, name) -> rounds
        self.odd = {}       # (i, k) -> [rounds, first round, bytes, first place]
        self.seen, self.sent, self.places = {}, {}, set()
        self.big = set()
        for i in list(self.beside):
            w = sum(m for _, m in step.held[i])
            for k in list(self.beside[i]):
                if w + sum(m for _, m in step.held[k]) > room[1]:
                    self.big.add((step.calls[i].name, step.calls[k].name))
                    self.beside[i].remove(k)
        keep_pages(self, step)

    def names(self, i, k):
        return tuple(sorted((self.s.calls[i].name, self.s.calls[k].name)))

    def numbers(self, seed):
        """New numbers in all of the card's memory, but what the host wrote is put back as it was."""
        for base, n in self.s.allocs:
            self.card.fill(self.s.at[base], n, seed ^ base, self.keep_at[base])
        for to, at, n in self.pages:
            self.card.copy(to, at, n)
        for a, inputs in self.codes:
            self.card.helper("h_codes", self.card.lines[0], 8192, self.s.there(a), EXPERTS * inputs * OUTPUTS // 16, seed ^ a, inputs)
        for a, n in self.scales:
            self.card.helper("h_scales", self.card.lines[0], 4096, self.s.there(a), n, seed ^ a)
        for a, n in self.tables:
            self.card.helper("h_table", self.card.lines[0], 512, self.s.there(a), n // 48, seed, 6, 256)

    def codes_as_said(self):
        """Refused unless the first expert's codes on the card are 0 where `mask` says so, and elsewhere mostly not."""
        self.numbers(5)
        self.card.d.cuStreamSynchronize(self.card.lines[0])
        for a, inputs in self.codes:
            m = mask(inputs)
            b = C.create_string_buffer(len(m))
            self.card.d.cuMemcpyDtoH_v2(b, self.s.there(a), len(m))
            some = b.raw.translate(bytes([0]) + bytes([1]) * 255)
            # Of random bytes one of 256 is 0.
            if int.from_bytes(some, "little") & ~int.from_bytes(m, "little") or some.count(1) < 0.99 * m.count(1):
                raise Refused(f"step {self.s.n}: the experts' codes at {a:#x} do not lie as `mask` says")
        return len(self.codes)

    def held(self, spans, to):
        """Copies the bytes at `spans` behind each other to `to`; gives the places."""
        out = []
        for a, n in spans:
            here = self.s.there(a)
            to += (here - to) % 16
            self.card.copy(to, here, n)
            out.append((here, to, n))
            to += n
        return out, to

    def back(self, places):
        for here, at, n in places:
            self.card.copy(here, at, n)

    def compared(self, places, kinds, what):
        """Asks the card for the difference between each range and its copy, as `kinds` says of it: all alike, or by the range's number."""
        for x, (here, at, n) in enumerate(places):
            kind = kinds if isinstance(kinds, str) else kinds[x]
            if kind == "same":
                self.card.helper("h_diff", self.card.lines[0], max(1, min(4096, n // 4096)), here, at, n, self.look.place((what if len(what) > 2 else (*what, x), "diff", here)))
            elif kind == "top":
                i = what[1] if what[0] in ("top", "again") else next(q for q in what[1:3] if here in {self.s.there(a) for a, _ in self.s.held[q]})
                scores, size = max(self.s.calls[i].spans(False), key=lambda x: x[1])
                for y in (here, at):
                    self.card.helper("h_top", self.card.lines[0], max(1, min(4096, n // 1024)), y, n // 2048, self.s.there(scores), size // 4 // (n // 2048), self.look.place((what if len(what) > 2 else (*what, x), "bag", here)))
            elif kind == "bag":
                # A copy lies as far from 16 bytes as what it is of, so both begin their words at one place.
                off = -here % 4
                for y in (here, at):
                    self.card.helper("h_bag", self.card.lines[0], max(1, min(4096, n // 1024)), y + off, max(0, n - off) // 4, self.look.place((what if len(what) > 2 else (*what, x), "bag", here)))

    def verdicts(self):
        """{what: (bytes, first place)} of this round, those without a difference too."""
        out, bags = {}, {}
        for (what, how, here), a, b in self.look.end():
            if how == "work":
                out[what] = (a, None)
            elif how == "diff":
                was = out.get(what, (0, None))
                out[what] = (was[0] + a, was[1] if was[0] else (here + b if a else None))
            else:
                bags.setdefault((what, here), []).append(a)
        for (what, here), sums in bags.items():
            was = out.get(what, (0, None))
            out[what] = (was[0] + (sums[0] != sums[1]), was[1] if was[0] else here)
        return out

    def each(self):
        """The step once, each launch waited for, so that one that fails is named."""
        s, line = self.s, self.card.lines[0]
        self.numbers(0)
        for i, c in enumerate(s.calls):
            try:
                self.card.d.cuStreamSynchronize(line)
                s.go(i, 0)
                self.card.d.cuStreamSynchronize(line)
                if self.plant == "alone" and i == 5:
                    raise RuntimeError("planted")
            except RuntimeError as e:
                raise FailedAlone(f"step {s.n}, call {i} {c.name}, alone: {e}")

    def alone(self, rounds):
        """Which launches leave the same bytes twice, alone."""
        s, first = self.s, self.room[0]
        unlike = {"same": {}, "bag": {}, "top": {}}
        for r in range(rounds):
            self.look.begin()
            self.numbers(r + 1)
            for i in range(len(s.calls)):
                if s.launch[i] and sum(n for _, n in s.held[i]) <= self.room[1]:
                    was, to = self.held(s.held[i], first)
                    s.go(i, r)
                    one, _ = self.held(s.held[i], to)
                    self.back(was)
                    s.go(i, r)
                    self.compared(one, "same", ("same", i))
                    self.compared(one, "bag", ("bag", i))
                    if s.calls[i].name.startswith("topk"):
                        self.compared(one, ["top" if s.readers(i, x) else "none" for x in range(len(one))], ("top", i))
                else:
                    s.go(i, r)
            for (how, i, x), (n, _) in self.verdicts().items():
                unlike[how][i, x] = unlike[how].get((i, x), 0) + (n > 0)
        rank, by = ["same", "bag", "top", "loose", "scratch"], {}
        for i in self.made:
            c = s.calls[i]
            space = (c.space[0], c.space[0] + c.space[1]) if c.kind == "P" else (0, 0)
            kinds = []
            for x, (a, n) in enumerate(s.held[i]):
                kind = "same" if not unlike["same"].get((i, x)) else "bag" if not unlike["bag"].get((i, x)) else "top" if unlike["top"].get((i, x), 1) == 0 else "loose"
                kinds.append("scratch" if space[0] <= a and a + n <= space[1] else kind)
            self.kind[i] = kinds
            by.setdefault((c.name, len(kinds)), []).append(kinds)
        # What one launch of a kernel shows holds for the others that write as many ranges.
        for i in self.made:
            same = by[s.calls[i].name, len(self.kind[i])]
            self.kind[i] = [max((k[x] for k in same), key=rank.index) for x in range(len(self.kind[i]))]
        self.by_name, loose = {}, {}
        for i in self.made:
            name = s.calls[i].name
            # A kernel is as good as its worst range that a launch reads; where none is read, as its best.
            read = [k for x, k in enumerate(self.kind[i]) if k != "scratch" and s.readers(i, x)]
            this = max(read, key=rank.index) if read else min(self.kind[i], key=rank.index, default="loose")
            self.by_name[name] = max(self.by_name.get(name, "same"), this, key=rank.index)
            for x, k in enumerate(self.kind[i]):
                if k == "loose":
                    loose.setdefault((name, x, s.held[i][x][1]), set()).update(s.readers(i, x))
        self.loose = [[n, x, f"{b} bytes", "read by " + (", ".join(sorted(who)) or "no launch")] for (n, x, b), who in sorted(loose.items())]

    def cover(self, wanted, turn):
        """Places for the pairs of names `wanted`, few launches i in all: [(i, {k})] by i. Another `turn` gives other places where there are any."""
        left, out = set(wanted), {}
        by = {i: [(k, self.names(i, k)) for k in ks] for i, ks in self.beside.items()}
        while left:
            def worth(i):
                return len({p for _, p in by[i]} & left) + ((i * 2654435761 + turn * 40503) % 997) / 997 * 3
            i = max(by, key=worth)
            some = {}
            for k, p in sorted(by[i], key=lambda x: (x[0] * 7919 + turn * 104729) % 1009):
                if p in left and p not in some:
                    some[p] = k
            if not some:
                i = next(i for i in by if any(p in left for _, p in by[i]))
                some = {p: k for k, p in by[i] if p in left}
            out.setdefault(i, set()).update(some.values())
            left -= set(some)
        return sorted(out.items())

    def round(self, r, some, plants):
        """One round over the places `some`, and with `plants` a planted pair for each launch that has one."""
        s, first = self.s, self.room[0]
        self.look.begin()
        self.numbers(1000 + r * 131)
        early = {}
        if plants:
            # Six launches that have one behind them to plant, others at each such round, whether or not they stand in the cover.
            have, some = sorted(self.waited), dict(some)
            for x in range(min(6, len(have))):
                some.setdefault(have[(r // 10 * 6 + x) % len(have)], set())
            # And of each of the experts' two products one that begins before its codes are made, in another layer each time.
            for product in PRODUCTS:
                mine = [(i, k) for i in have for k in self.waited[i] if s.calls[k].name.startswith(product)]
                if mine:
                    i, k = mine[r // 10 % len(mine)]
                    some.setdefault(i, set())
                    early[i] = k
            some = sorted(some.items())
        for i, beside in some:
            for x in range(i):
                s.go(x, r)
            waited = set(self.waited.get(i, [])[:2]) | ({early[i]} if i in early else set()) if plants else set()
            last = max(beside | waited, default=i)
            for k in range(i + 1, last + 1):
                if k in waited:
                    self.planted(i, k, r)
                if s.before[k] >> i & 1:
                    continue
                if k not in beside:
                    s.go(k, r)
                    continue
                turned = r % 2 == 1
                w = s.both(i, k)
                was, to = self.held(w, first)
                s.go(i, r)
                s.go(k, r)
                mine, to = self.held(s.held[i], to)
                its, to = self.held(s.held[k], to)
                self.back(was)
                self.card.d.cuGraphLaunch(s.graph(i, k, turned), self.card.lines[0])
                s.shaken(i)
                s.shaken(k)
                if self.plant == "pair" and not self.sent.get("byte"):
                    self.sent["byte"] = self.names(i, k)
                    self.card.d.cuMemsetD8Async(its[0][0] + 1, 0x5a, 1, self.card.lines[0])
                self.compared(mine, self.kind[i], ("pair", i, k))
                self.compared(its, self.kind[k], ("pair", i, k))
                for x in (i, k):
                    if s.calls[x].name.startswith(PRODUCTS):
                        self.work(x, ("work", x, x))
                self.back(was)
                s.go(k, r)
                p = self.names(i, k)
                self.rounds[p] = self.rounds.get(p, 0) + 1
                self.places.add((i, k))
        found = self.verdicts()
        for (what, a, b), (bytes_, at) in found.items():
            if what == "work":
                x = self.worked.setdefault(s.calls[a].name, [0, 0])
                x[0] += bytes_ > 0
                x[1] += 1
            if what == "old" and not found["oldwork", a, b][0]:
                continue
            if what == "pair" and bytes_:
                o = self.odd.setdefault((a, b), [0, r, bytes_, at])
                o[0] += 1
            elif what in ("wait", "old"):
                p = (s.calls[a].name, s.calls[b].name)
                x = (self.seen if what == "wait" else self.old).setdefault(p, [0, 0])
                x[0] += bytes_ > 0
                x[1] += 1

    def work(self, k, what):
        """Notes how many places of its list the experts' product `k` has to do here. A round whose rows choose no expert of this card gives it none, and then it writes nothing."""
        # `num_tokens_padded_ptr`, the twelfth argument, by its manifest.
        count = self.s.there(struct.unpack("<Q", self.s.calls[k].args[11])[0])
        self.card.copy(self.look.place((what, "work", count)), count, 4)

    def planted(self, i, k, r):
        """`k` reads what `i` writes, and both start at once: the bytes of `k` have to be others than behind `i`."""
        s, first = self.s, self.room[0]
        w = s.both(i, k)
        if sum(n for _, n in w) > self.room[1] or "same" not in self.kind[k]:
            return
        was, to = self.held(w, first)
        s.go(i, r)
        s.go(k, r)
        its, to = self.held(s.held[k], to)
        # The old numbers where `i` writes.
        for a, n in s.held[i]:
            self.card.fill(s.there(a), n, r * 7919 + 5)
        self.card.d.cuGraphLaunch(s.graph(i, k, r % 2 == 1), self.card.lines[0])
        self.compared(its, self.kind[k], ("wait", i, k))
        if s.calls[k].name.startswith(PRODUCTS):
            # Where `i` is short it may have ended before `k` reads. So once more with `k` wholly before `i`, which has to be seen each time.
            self.back(was)
            for a, n in s.held[i]:
                self.card.fill(s.there(a), n, r * 7919 + 5)
            s.go(k, r)
            s.go(i, r)
            self.compared(its, self.kind[k], ("old", i, k))
            self.work(k, ("oldwork", i, k))
        self.back(was)

    def again(self, i, k, r, much):
        """At the place where `i` beside `k` left other bytes: how often of `much` each leaves others than before when it runs alone."""
        s = self.s
        self.look.begin()
        self.numbers(1000 + r * 131)
        for x in [*range(i), *(x for x in range(i + 1, k) if not s.before[x] >> i & 1)]:
            s.go(x, r)
        out = {i: 0, k: 0}
        for x in (i, k):
            was, to = self.held(s.held[x], self.room[0])
            s.go(x, r)
            one, _ = self.held(s.held[x], to)
            for q in range(much):
                self.back(was)
                s.go(x, r)
                self.compared(one, self.kind[x], ("again", x, q))
            self.back(was)
        for (_, x, _), (bytes_, _) in self.verdicts().items():
            out[x] += bytes_ > 0
        return out[i], out[k]

    def times(self, much):
        """For each pair of names once: each alone and both at once, in microseconds, the least of `much`."""
        s, d, a = self.s, self.card.d, self.card.lines[0]
        e = [d.new("cuEventCreate", 0) for _ in range(4)]
        out, done = [], set()
        for i in self.beside:
            todo = [k for k in self.beside[i] if self.names(i, k) not in done and self.names(i, k) in self.rounds]
            if not todo:
                continue
            self.numbers(77 + i)
            for x in range(i):
                s.go(x, 1)
            for k in range(i + 1, max(todo) + 1):
                if s.before[k] >> i & 1:
                    continue
                if k in todo and self.names(i, k) not in done:
                    done.add(self.names(i, k))
                    was, _ = self.held(s.both(i, k), self.room[0])
                    least = [1e9] * 3
                    for _ in range(much):
                        self.back(was)
                        d.cuEventRecord(e[0], a)
                        s.go(i, 1)
                        d.cuEventRecord(e[1], a)
                        s.go(k, 1)
                        d.cuEventRecord(e[2], a)
                        self.back(was)
                        d.cuEventRecord(e[3], a)
                        d.cuGraphLaunch(s.graph(i, k, False), a)
                        end = self.end = getattr(self, "end", None) or d.new("cuEventCreate", 0)
                        d.cuEventRecord(end, a)
                        d.cuStreamSynchronize(a)
                        for x, (p, q) in enumerate(((e[0], e[1]), (e[1], e[2]), (e[3], end))):
                            ms = C.c_float()
                            d.cuEventElapsedTime_v2(C.byref(ms), p, q)
                            least[x] = min(least[x], ms.value * 1000)
                    self.back(was)
                    out.append((s.calls[i].name, s.calls[k].name, *[round(x, 1) for x in least]))
                s.go(k, 1)
        return out


def keep_pages(t, step):
    """The bits of the pages that the host wrote, by allocation, and those pages once on the card, from where each round takes them. Also finds the step's tables of the host's and the experts' codes and scales."""
    card, d = t.card, t.card.d
    where = {}
    for a, n, f in step.mem:
        for x in range(0, n, PAGE):
            where[a + x] = (f + x, min(PAGE, n - x))
    t.tables, t.codes, t.scales = [], [], []
    for c in step.calls:
        for rw, a, n, _ in c.touches:
            if rw != "r" or a < 0:
                continue
            base, whole = next((b, m) for b, m in step.allocs if b <= a < b + m)
            pages = [p for p in range(base + (a - base) // PAGE * PAGE, a + n, PAGE)] if n <= 1 << 20 else []
            # A table of the host's is its own to the end, zeros too; and a word that a launch reads and writes is an error's, which begins as 0.
            if any(p in where for p in pages) or n <= 4 and any(x == ("w", a, n) for x in [(q, y, m) for q, y, m, _ in c.touches]):
                for p in pages:
                    where.setdefault(p, (None, min(PAGE, base + whole - p)))
            if c.name.startswith(PRODUCTS):
                inputs = 4096 if "_up_" in c.name else 2048
                if n == EXPERTS * inputs * OUTPUTS // 2 and (a, inputs) not in t.codes:
                    t.codes.append((a, inputs))
                if n == EXPERTS * inputs * OUTPUTS // 32 and (a, n) not in t.scales:
                    t.scales.append((a, n))
            if c.name == "v4_table_rows_i32" and n % 48 == 0 and n > 1 << 20 and (a, n) not in t.tables:
                t.tables.append((a, n))
    t.keep_at, bits = {}, {}
    for base, n in step.allocs:
        b = bytearray((n // PAGE // 32 + 2) * 4)
        bits[base] = b
    runs = []
    for a in sorted(where):
        base = max(b for b, _ in step.allocs if b <= a)
        page = (a - base) // PAGE
        bits[base][page >> 3] |= 1 << (page & 7)
        f, n = where[a]
        if runs and runs[-1][0] + runs[-1][1] == a and a != base:
            runs[-1][1] += n
            runs[-1][2].append((f, n))
        else:
            runs.append([a, n, [(f, n)]])
    data = open(t.card.record, "rb")
    whole = sum(r[1] for r in runs)
    at = d.new("cuMemAlloc_v2", whole + PAGE)
    buf, t.pages = bytearray(), []
    for a, n, parts in runs:
        t.pages.append((step.there(a), at + len(buf), n))
        for f, m in parts:
            if f is None:
                buf += bytes(m)
                continue
            data.seek(f)
            buf += data.read(m)
    if len(buf) != whole:
        raise Refused("record/memory.bin is shorter than steps.txt says")
    if whole:
        d.cuMemcpyHtoD_v2(at, bytes(buf), whole)
    for base, b in bits.items():
        t.keep_at[base] = d.new("cuMemAlloc_v2", len(b))
        d.cuMemcpyHtoD_v2(t.keep_at[base], bytes(b), len(b))


def main():
    begun = time.time()
    try:
        o = options(sys.argv[1:])
        os.makedirs(o["out"], exist_ok=True)
    except (Refused, OSError) as e:
        print(f"VERDICT REFUSED: {e}")
        return 2
    log = open(os.path.join(o["out"], "log.txt"), "w")

    def say(x):
        line = f"{time.time() - begun:6.1f} {x}"
        print(line, flush=True)
        print(line, file=log, flush=True)

    end = begun + float(o["minutes"]) * 60

    def late():
        say("VERDICT PART: NO ANSWER, a minute over the time and not done: a launch hangs, or the card is another's too. What the rounds found, if they ended, is in pairs.json")
        os._exit(3)

    watch = threading.Timer(end + 60 - time.time(), late)
    watch.daemon = True
    watch.start()
    of = "REHEARSED, no kernel ran, on a card it would be " if o["stand-in"] else ""
    result = {"steps": [], "stand_in": bool(o["stand-in"])}
    try:
        for line in open(os.path.join(HERE, "SHA256SUMS")):
            sha, name = line.split()
            if hashlib.sha256(open(os.path.join(HERE, name), "rb").read()).hexdigest() != sha:
                raise Refused(f"{name} is not the file that was packed")
        allocs, steps = record(o["record"], o["steps"])
        card = Card(o, say)
        card.record = os.path.join(o["record"], "memory.bin")
        size = sum(n for _, n in allocs)
        say(f"{len(allocs)} allocations of {size >> 20} MiB, {len(steps)} steps")
        room = min(2 * MOST, (card.free - size - (3 << 30)) // 2)
        if room < 1 << 28:
            raise Refused(f"the card has no room for {size >> 20} MiB and what is compared")
        at = {base: card.d.new("cuMemAlloc_v2", n) for base, n in allocs}
        first = card.d.new("cuMemAlloc_v2", 2 * room + (1 << 20))
        # Of `room` bytes twice: what was there and what the two left.
        look, trials = Look(card, 1 << 16), []
        for n, step in enumerate(steps):
            s = Step(card, n, allocs, at, step, o["objects"], say)
            trials.append(Trial(card, s, (first, room), look, say, o["plant"]))
            t = trials[-1]
            if len(t.codes) != 8 or len(t.scales) != 8 or t.codes_as_said() != 8:
                raise Refused(f"step {n}: {len(t.codes)} codes and {len(t.scales)} scales of experts, not of two products in four layers")
            kinds = {t.names(i, k) for i in t.beside for k in t.beside[i]}
            say(f"step {n} (plan {step['plan']}): {len(s.calls)} calls, {len(t.made)} made here, {sum(map(len, t.beside.values()))} pairs that nothing orders, {len(kinds)} by their names; {sum(map(len, t.waited.values()))} planted; left out: {sum(t.left.values())} with a sum or a library's call")
    except Refused as e:
        say(f"VERDICT REFUSED: {e}")
        return 2
    except (RuntimeError, OSError, KeyError, ValueError, AttributeError, StopIteration) as e:
        say(f"VERDICT REFUSED: {type(e).__name__}: {e}")
        return 2

    bad, part = [], []
    try:
        for n, t in enumerate(trials):
            t.each()
            try:
                t.alone(12)
            except RuntimeError as e:
                raise FailedAlone(f"step {n}, on another round's numbers: {e}")
            odd = {k: sorted(x for x, y in t.by_name.items() if y == k) for k in ("bag", "top", "loose")}
            say(f"step {n}: alone and twice, 12 rounds: {sum(v == 'same' for v in t.by_name.values())} kernels leave the same bytes somewhere; the same words in another order alone: {odd['bag'] or 'none'}; the same scores by other picks: {odd['top'] or 'none'}; others each time: {odd['loose'] or 'none'}; single ranges that are others each time: {t.loose or 'none'}")
            i, k = next((i, ks[0]) for i, ks in t.beside.items() if ks)
            if n == 0:
                try:
                    t.s.graph(i, k, False)
                    say("the second line comes in by an event recorded before the first call, and the graph reads back without an edge between the two: the server's form is taken")
                except RuntimeError as e:
                    say(f"THE SERVER'S FORM OF THE FORK IS NOT TAKEN: {e}. The pairs run behind a launch that does nothing")
                    part.append("the fork by an event before the first call is not taken, so the server's form was not asked")
                    card.served, card.lines[0], card.lines[1] = False, card.d.new("cuStreamCreate", 1), card.d.new("cuStreamCreate", 1)
        # Each pair of names belongs to the first step that has it, the steps with fewer calls first. One with a launch of the experts, the second line, belongs to every step that has it.
        done, covers = set(), []
        for t in sorted(trials, key=lambda t: len(t.s.calls)):
            here = {t.names(i, k) for i in t.beside for k in t.beside[i]}
            line = {p for p in here if any(x.startswith(SECOND_LINE) for x in p)}
            mine = here - done | line
            done |= mine
            covers.append((t, [t.cover(mine, turn) for turn in range(COVERS)]))
            say(f"step {t.s.n}: {len(mine)} pairs of names are asked here, {len(line)} of them with a launch of the experts, at {[sum(len(k) for _, k in c) for c in covers[-1][1]][0]} places of {len(covers[-1][1][0])} launches a round")
        r, spent = 0, {t.s.n: 0.0 for t in trials}
        last = end - 20
        while True:
            for t, places in covers:
                b = time.time()
                if places[0] or r % 10 == 0:
                    t.round(r, places[r % COVERS], r % 10 == 0)
                spent[t.s.n] += time.time() - b
            r += 1
            if r in (1, 10) or r % 50 == 0:
                say(f"round {r}: " + ", ".join(f"step {t.s.n} {spent[t.s.n] / r:.2f} s, {len(t.odd)} pairs with other bytes" for t in trials))
            if time.time() + sum(spent.values()) / r > last or (o["stand-in"] and r >= 3):
                break
        looked = []

        def write():
            with open(os.path.join(o["out"], "pairs.json"), "w") as f:
                json.dump(result, f, indent=1)

        # What the rounds found stands on the disk before the times and the second looks, which a hang could keep from their end.
        result["rounds"] = [{"step": t.s.n, "rounds": r, "pairs": [[*p, x] for p, x in sorted(t.rounds.items())], "other_bytes": [[i, k, t.names(i, k), *v] for (i, k), v in t.odd.items()], "wait_left_out": [[*p, *x] for p, x in t.seen.items()]} for t in trials]
        write()
        for n, t in enumerate(trials):
            i, k = next((i, ks[0]) for i, ks in t.beside.items() if ks)
            r_ = t.s.graph(i, k, False, "join")
            say(f"step {n}: planted, the second line not joined: the capture's end gave {r_}, " + ("refused as it has to be" if r_ == 904 else "NOT 904"))
            if r_ != 904:
                part.append(f"step {n}: a line that is not joined gave {r_} and not 904")
        for n, t in enumerate(trials):
            times = t.times(3)
            faster = [x for x in times if x[4] < 0.97 * (x[2] + x[3])]
            low = min(t.rounds.values(), default=r)
            say(f"step {n}: {r} rounds, {sum(t.rounds.values())} pairs run at {len(t.places)} places, each pair of names {low} times at the least; {len(faster)} of {len(times)} pairs of names took less at once than one behind the other")
            for (i, k), (m, one, b, where) in sorted(t.odd.items()):
                a, z = t.s.calls[i].name, t.s.calls[k].name
                alone = t.again(i, k, one, 300) if len(looked) < 12 else None
                looked.append((i, k))
                say(f"  OTHER BYTES: calls {i} {a} and {k} {z}: {m} rounds, first in round {one}: {b} at {where:#x}; alone at that place, of 300 times others: {alone or 'not asked'}")
                if alone and any(alone):
                    part.append(f"step {n}: {a} beside {z} left other bytes, but alone one of them does so too")
                else:
                    bad.append(f"step {n}: {a} beside {z}")
            never = [p for p, x in t.seen.items() if not x[0]]
            for product in PRODUCTS:
                alone = sorted({k for q, k in t.by_name.items() if q.startswith(product)})
                many = [x for p, x in t.rounds.items() if any(q.startswith(product) for q in p)]
                early, old = ([x for p, x in q.items() if p[1].startswith(product)] for q in (t.seen, t.old))
                say(f"step {n}: {product}*: alone and twice: {alone}; beside another: {len(many)} pairs of names, run {sum(many)} times; with an expert of this card to run in {sum(x[0] for q, x in t.worked.items() if q.startswith(product))} of {sum(x[1] for q, x in t.worked.items() if q.startswith(product))} rounds and places; planted, where it had one: launched before its codes were made, seen in {sum(x[0] for x in old)} of {sum(x[1] for x in old)}; at once with what makes them, seen in {sum(x[0] for x in early)} of {sum(x[1] for x in early)}")
                if not old or any(x[0] != x[1] for x in old):
                    part.append(f"step {n}: {product}* on old codes was not seen each time, so nothing shows that its comparison sees a fault")
            say(f"step {n}: planted, a wait left out: seen in {sum(x[0] for x in t.seen.values())} of {sum(x[1] for x in t.seen.values())} launches, {len(t.seen) - len(never)} of {len(t.seen)} pairs of names; never: {never or 'none'}")
            if len(t.seen) - len(never) < 1:
                # The second may start behind the first's end where both are short. Then this step does not show that the comparison sees anything.
                part.append(f"step {n}: a wait left out was never seen")
            loose = [x for x, y in t.by_name.items() if y == "loose"]
            unread = sorted({x[0] for x in t.loose if x[3] != "read by no launch"} - set(loose))
            if unread:
                part.append(f"step {n}: a result is not judged, for it is another each time alone: {unread}")
            if loose:
                part.append(f"step {n}: not judged, for they are not the same alone: {loose}")
            if t.big:
                part.append(f"step {n}: {len(t.big)} pairs write too much to be kept")
            if low < LEAST and not o["stand-in"]:
                part.append(f"step {n}: a pair was run {low} times, not {LEAST}")
            if not card.lt:
                part.append(f"step {n}: no product was asked, for --lt was not given")
            result["steps"].append({
                "rounds": r, "alone": t.by_name, "ranges_not_judged": t.loose, "pairs": [[*p, x] for p, x in sorted(t.rounds.items())], "other_bytes": [[i, k, t.s.calls[i].name, t.s.calls[k].name, *v] for (i, k), v in t.odd.items()],
                "wait_left_out": [[*p, *x] for p, x in t.seen.items()], "products_with_work": t.worked, "products_on_old_codes": [[*p, *x] for p, x in t.old.items()], "microseconds_first_second_both": times, "left_out": [[*p, x] for p, x in sorted(t.left.items())]})
        if not any(x[0] for t in trials for x in t.seen.values()):
            bad.append("a wait left out was seen in no step, so the comparison sees nothing")
    except FailedAlone as e:
        say(f"NO ANSWER about two at once: {e}")
        bad, part = [], [f"NO ANSWER, no pair was run: {e}"]
    except (RuntimeError, OSError, StopIteration) as e:
        # An error of this program or of the driver is no word on two kernels at once. A pair that had left other bytes by then is told all the same.
        found = [t.names(i, k) for t in trials for i, k in t.odd]
        bad = []
        say(f"the run ended before its time: {type(e).__name__}: {e}; pairs with other bytes until then: {found or 'none'}")
        part = [f"NO ANSWER, the run ended before its time: {type(e).__name__}: {e}; pairs with other bytes until then, not looked at again: {found or 'none'}"]
    with open(os.path.join(o["out"], "pairs.json"), "w") as f:
        json.dump(result, f, indent=1)
    if bad:
        say(f"VERDICT {of}WRONG: " + "; ".join(bad[:12]) + (f"; and {len(bad) - 12} more" if len(bad) > 12 else ""))
        return 1
    if part:
        say(f"VERDICT {of}PART: " + ("" if part[0].startswith("NO ANSWER") else "no pair left other bytes that are not told here; ") + "; ".join(part))
        return 3
    say(f"VERDICT {of}RIGHT: every pair left the bytes that it leaves one behind the other")
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    # The driver's own end of a process with thousands of graphs takes long.
    os._exit(code)
