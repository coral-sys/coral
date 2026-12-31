"""The words of TileLang that DeepSeek-V4's published kernel.py uses, carried out on a CPU by torch, so that file runs unchanged without a card and without its compiler.

`install()` puts this module in the place of `tilelang` and `tilelang.language`, and a `fast_hadamard_transform` beside it (a CUDA extension that model.py calls).
A kernel's text runs once for all blocks and all loop indices together: an index is an axis (`Axis`), a read gives a `Value` over the axes in its indices, a write rounds
to the number format of its buffer. Loops that carry a value (`Pipelined`, `serial`) run one round after another.

Where a card has a choice, the choice here is the nearest one: a product of two matrices is summed in 64 bits and rounded once into its buffer, a sum over a dimension too.
A read outside of an array gives NaN and a write there is left out, as for the rows that fill up a last block; a NaN in a finished output is an error.

`install(wide=True)`: bfloat16 and float32 are 64-bit numbers, in this file and in torch's own names, so only the FP8, FP4 and E8M0 rounding of the model is left.
"""
from __future__ import annotations

import functools
import itertools
import sys
import types

import torch

BF16, FP32, FP8, FP4, FE8M0, INT32 = "bfloat16", "float32", "float8_e4m3", "float4_e2m1fn", "float8_e8m0fnu", "int32"
REAL32, REAL64, REAL16 = torch.float32, torch.float64, torch.bfloat16  # torch's own names may be bound anew by install()
E4M3, E8M0 = torch.float8_e4m3fn, torch.float8_e8m0fnu
WIDE = False
_ids = itertools.count()
_run: list[Run] = []


def plain(kind: str) -> torch.dtype:
    """What holds a value of the format here. FP8, FP4 and E8M0 values are held as the numbers they mean."""
    if kind == INT32:
        return torch.int64
    if WIDE:
        return REAL64
    return REAL16 if kind == BF16 else REAL32


def on_grid(x: torch.Tensor, least: int, bits: int) -> torch.Tensor:
    """x rounded to `bits` bits after the first, halves to the even one; below 2^least the steps are those at 2^least. In 64 bits, where each step here is exact."""
    kind, x = x.dtype, x.to(REAL64)
    power = torch.frexp(x.nan_to_num(1.0))[1].long() - 1
    step = (power.clamp(min=least) - bits + 1023 << 52).view(REAL64)
    return (torch.round(x / step) * step).to(kind)


def rounded(x: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == FP8:
        x = on_grid(x, -6, 3).to(plain(FP8))
        if (x.abs() > 448).any():
            raise ValueError("a number is beyond the largest of E4M3")
        return x
    if kind == FP4:
        x = on_grid(x, 0, 1).to(plain(FP4))
        if (x.abs() > 6).any():
            raise ValueError("a number is beyond the largest of E2M1")
        return x
    return x.to(plain(kind))


# ---------------------------------------------------------------- values over axes
class Value:
    def __init__(self, data: torch.Tensor, axes: tuple[int, ...]):
        self.data, self.axes = data, axes

    def over(self, axes: tuple[int, ...]) -> torch.Tensor:
        """The data with one dimension for each of `axes`, of size 1 where it has none."""
        if self.axes == axes:
            return self.data
        have = [a for a in axes if a in self.axes]
        data = self.data.permute([self.axes.index(a) for a in have])
        return data[tuple(slice(None) if a in self.axes else None for a in axes)]


class Axis(Value):
    def __init__(self, extent: int):
        super().__init__(torch.arange(extent), (next(_ids),))
        self.extent = extent


def value(x: object) -> object:
    return x.read() if isinstance(x, Place) else x


def together(*xs: object) -> tuple[list[object], tuple[int, ...]]:
    xs = [value(x) for x in xs]
    axes = tuple(dict.fromkeys(a for x in xs if isinstance(x, Value) for a in x.axes))
    return [x.over(axes) if isinstance(x, Value) else x for x in xs], axes


def of(f: object, *xs: object) -> Value:
    data, axes = together(*xs)
    return Value(f(*data), axes)


def _binary(f: object) -> object:
    return lambda a, b: of(f, a, b)


def _swapped(f: object) -> object:
    return lambda a, b: of(f, b, a)


class Place:
    """`buffer[indices]`: read as a value, or the corner of a region in a copy."""

    def __init__(self, buffer: Buffer, index: tuple[object, ...]):
        if len(index) != len(buffer.shape):
            raise IndexError(f"{len(index)} indices for {len(buffer.shape)} dimensions")
        self.buffer, self.index = buffer, index

    def read(self) -> Value:
        return self.buffer.at(self.index)


for _name, _f in {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b, "truediv": lambda a, b: a / b, "floordiv": lambda a, b: a // b,
                  "mod": lambda a, b: a % b, "rshift": lambda a, b: a >> b, "lshift": lambda a, b: a << b, "and": lambda a, b: a & b}.items():
    for _class in (Value, Place):
        setattr(_class, f"__{_name}__", _binary(_f))
        setattr(_class, f"__r{_name}__", _swapped(_f))
for _name, _f in {"lt": lambda a, b: a < b, "le": lambda a, b: a <= b, "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b, "eq": lambda a, b: a == b,
                  "ne": lambda a, b: a != b}.items():
    for _class in (Value, Place):
        setattr(_class, f"__{_name}__", _binary(_f))
for _class in (Value, Place):
    _class.__neg__ = lambda a: of(lambda x: -x, a)
    _class.__hash__ = None


# ---------------------------------------------------------------- buffers
class Buffer:
    """An array of one number format. One that a kernel allocates has the axes of the kernel's blocks in front."""

    def __init__(self, data: torch.Tensor, kind: str, blocks: tuple[Axis, ...] = ()):
        self.data, self.kind, self.blocks, self.written = data, kind, blocks, False
        self.shape = tuple(data.shape[len(blocks):])

    def _direct(self, index: tuple[object, ...]) -> bool:
        ids = [i.axes[0] for i in index if isinstance(i, Axis)]
        return len(ids) == len(index) == len(set(ids)) and all(i.extent == n for i, n in zip(index, self.shape))

    def _cells(self, index: tuple[object, ...]) -> tuple[list[torch.Tensor], torch.Tensor, tuple[int, ...]]:
        """The index tensor of each dimension clamped into the array, where all of them were inside it before, and the axes."""
        data, axes = together(*self.blocks, *index)
        data = [torch.as_tensor(x) for x in data]
        inside = functools.reduce(torch.logical_and, [(0 <= x) & (x < n) for x, n in zip(data, self.data.shape)])
        return [x.clamp(0, n - 1) for x, n in zip(data, self.data.shape)], inside, axes

    def __getitem__(self, index: object) -> Place:
        return Place(self, index if isinstance(index, tuple) else (index,))

    def at(self, index: tuple[object, ...]) -> Value:
        if self._direct(index):
            return Value(self.data, tuple(a.axes[0] for a in (*self.blocks, *index)))
        cells, inside, axes = self._cells(index)
        found = self.data[tuple(cells)]
        none = float("nan") if found.is_floating_point() else -(2**31)
        return Value(found if bool(inside.all()) else torch.where(inside, found, none), axes)

    def __setitem__(self, index: object, x: object) -> None:
        if not self.written and not self.blocks:  # an output array: what was in it before does not count
            self.data = torch.full_like(self.data, float("nan"))
        index, self.written = index if isinstance(index, tuple) else (index,), True
        x = value(x)
        if not isinstance(x, Value):
            x = Value(torch.tensor(x, dtype=plain(self.kind)), ())
        if self._direct(index):
            axes = tuple(a.axes[0] for a in (*self.blocks, *index))
            if set(x.axes) - set(axes):
                raise IndexError("a value has an axis that its place has not")
            self.data = rounded(x.over(axes), self.kind).expand(self.data.shape)
            return
        cells, inside, axes = self._cells(index)
        if set(x.axes) - set(axes):
            raise IndexError("a value has an axis that its place has not")
        new = rounded(x.over(axes), self.kind)
        *cells, inside, new = torch.broadcast_tensors(*cells, inside, new)
        self.data = self.data.clone()
        self.data[tuple(c[inside] for c in cells)] = new[inside]


class Run:
    """One call of a kernel: the sizes of its arrays and the axes of its blocks."""

    def __init__(self, sizes: dict[str, int] | None):
        self.sizes, self.blocks = sizes, ()


class Unknown:
    """A size before the arrays are there: any arithmetic on it gives another unknown size."""

    def __init__(self, name: str | None = None):
        self.name = name


for _name in ("add", "radd", "sub", "rsub", "mul", "rmul", "floordiv", "rfloordiv", "neg"):
    setattr(Unknown, f"__{_name}__", lambda self, *_: Unknown())


class Program:
    """What a jit function gives for its arguments. Called with arrays it reads their sizes, then runs the text."""

    def __init__(self, make: object, args: tuple, kwargs: dict):
        self.make, self.args, self.kwargs = make, args, kwargs
        self.parameters = self._arrays(None)[1]

    def _arrays(self, sizes: dict[str, int] | None) -> tuple[object, list[tuple[tuple, str]]]:
        _run.append(Run(sizes))
        try:
            body = self.make(*self.args, **self.kwargs)
            return body, list(body.__annotations__.values())
        finally:
            _run.pop()

    def __call__(self, *arrays: torch.Tensor) -> None:
        sizes: dict[str, int] = {}
        for x, (shape, kind) in zip(arrays, self.parameters, strict=True):
            for n, named in zip(x.shape, shape, strict=True):
                if isinstance(named, Unknown) and named.name and sizes.setdefault(named.name, n) != n:
                    raise ValueError(f"{named.name} has two sizes")
        body, parameters = self._arrays(sizes)
        buffers = [loaded(x, shape, kind) for x, (shape, kind) in zip(arrays, parameters, strict=True)]
        _run.append(Run(sizes))
        try:
            body(*buffers)
        finally:
            _run.pop()
        for x, b in zip(arrays, buffers, strict=True):
            if b.written:
                if b.data.isnan().any():
                    raise ValueError(f"{self.make.__name__}: a finished output has a NaN")
                if b.kind == FE8M0 and (torch.frexp(b.data)[0] != 0.5).any():
                    raise ValueError(f"{self.make.__name__}: a scale is no power of two")
                x.copy_(b.data.to(REAL32).to(x.dtype) if x.dtype in (E4M3, E8M0) else b.data)


def loaded(x: torch.Tensor, shape: tuple[int, ...], kind: str) -> Buffer:
    kinds = {BF16: torch.bfloat16, FP32: torch.float32, FP8: E4M3, FP4: torch.float4_e2m1fn_x2, FE8M0: E8M0, INT32: torch.int32}
    if x.dtype != kinds[kind]:
        raise TypeError(f"an array of {x.dtype} where the kernel takes {kind}")
    if kind == FP4:  # two in a byte, the low half first
        byte = x.view(torch.uint8).long()
        code = torch.stack([byte % 16, byte // 16], dim=-1).flatten(-2)
        size = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=REAL64)[code % 8]
        data = torch.where(code >= 8, -size, size).to(plain(FP4))
    else:
        data = (x.to(REAL32) if kind in (FP8, FE8M0) else x).to(plain(kind))
    if tuple(data.shape) != tuple(shape):
        raise ValueError(f"an array of {tuple(data.shape)} where the kernel takes {tuple(shape)}")
    return Buffer(data, kind)


# ---------------------------------------------------------------- the words
def jit(**_: object) -> object:
    def wrap(make: object) -> object:
        return functools.lru_cache(None)(lambda *args, **kwargs: Program(make, args, kwargs))
    return wrap


def cdiv(a: object, b: int) -> object:
    return -(-a // b)


def symbolic(name: str) -> object:
    sizes = _run[-1].sizes
    return Unknown(name) if sizes is None else sizes[name]


class Tensor:
    def __class_getitem__(cls, what: tuple) -> tuple[tuple, str]:
        return what


class Kernel:
    def __init__(self, *extents: int, threads: int):
        self.axes = tuple(Axis(n) for n in extents)

    def __enter__(self) -> object:
        _run[-1].blocks = self.axes
        return self.axes if len(self.axes) > 1 else self.axes[0]

    def __exit__(self, *_: object) -> None:
        _run[-1].blocks = ()


def alloc(shape: object, kind: str) -> Buffer:
    shape, blocks = shape if isinstance(shape, tuple) else (shape,), _run[-1].blocks
    data = torch.zeros((), dtype=plain(kind)) + (0 if kind == INT32 else float("nan"))  # nothing is there before a write
    return Buffer(data.expand(*(a.extent for a in blocks), *shape), kind, blocks)


def parallel(*extents: int) -> list[object]:
    axes = tuple(Axis(n) for n in extents)
    return [axes if len(axes) > 1 else axes[0]]


def pipelined(n: int, num_stages: int = 0) -> range:
    return range(n)


def fill(b: Buffer, x: object) -> None:
    b[tuple(Axis(n) for n in b.shape)] = x


def copy(a: object, b: object) -> None:
    """Between a buffer and a region: the region starts at its indices and is as large as the buffer; a `:` is a whole dimension, and an index beside a `:` is one entry."""
    small = a if isinstance(a, Buffer) else b
    axes = tuple(Axis(n) for n in small.shape)

    def index(x: object) -> tuple[object, ...]:
        if isinstance(x, Buffer):
            return axes
        left = iter(axes)
        whole = any(isinstance(i, slice) for i in x.index)
        out = tuple((next(left) if i == slice(None) else _refuse()) if isinstance(i, slice) else i if whole else i + next(left) for i in x.index)
        return out if next(left, None) is None else _refuse()

    def _refuse() -> object:
        raise IndexError("a copy between two shapes")

    source, target = (x if isinstance(x, Buffer) else x.buffer for x in (a, b))
    target[index(b)] = source.at(index(a))


def reduced(f: object, clear: bool = True) -> object:
    def word(a: Buffer, b: Buffer, dim: int, clear: bool = clear) -> None:
        x = f(a.data, len(a.blocks) + dim)
        if tuple(x.shape) != tuple(b.data.shape):
            raise ValueError("a reduction into another shape")
        b.data = rounded(x if clear else torch.maximum(x, b.data), b.kind)
    return word


def gemm(a: Buffer, b: Buffer, c: Buffer, transpose_B: bool = False, policy: object = None) -> None:
    right = b.data.to(REAL64)
    c.data = rounded(c.data.to(REAL64) + a.data.to(REAL64) @ (right.mT if transpose_B else right), c.kind)


def reinterpret(kind: str, x: object) -> Value:
    def bits(x: torch.Tensor) -> torch.Tensor:
        if kind == FP32:
            return x.to(torch.int32).view(REAL32).to(plain(FP32))
        if x.dtype != REAL64:
            return x.contiguous().view(torch.int32).long() & 0xFFFFFFFF
        wide = x.contiguous().view(torch.int64)  # the same three fields, and a last bit for all that a float32 has no place for
        power, rest = (wide >> 52 & 0x7FF) - 1023 + 127, wide & (1 << 52) - 1
        return power << 23 | rest >> 29 | ((rest & (1 << 29) - 1) != 0).long()
    if kind not in (FP32, "uint32"):
        raise TypeError(kind)
    return of(bits, x)


def if_then_else(test: object, a: object, b: object) -> Value:
    def pick(t: torch.Tensor, a: object, b: object) -> torch.Tensor:
        kind = next((x.dtype for x in (a, b) if isinstance(x, torch.Tensor)), plain(FP32) if isinstance(a, float) or isinstance(b, float) else torch.int64)
        return torch.where(t, *(torch.as_tensor(x, dtype=kind) for x in (a, b)))
    return of(pick, test, a, b)


def cast(kind: str, x: object) -> Value:
    return of(lambda x: rounded(x, kind), x)


def language() -> types.ModuleType:
    t = types.ModuleType("tilelang.language")
    words = dict(
        symbolic=symbolic, prim_func=lambda f: f, Tensor=Tensor, Kernel=Kernel, ceildiv=cdiv, alloc_shared=alloc, alloc_fragment=alloc, Pipelined=pipelined,
        serial=lambda n: range(n), Parallel=parallel, fill=fill, clear=lambda b: fill(b, 0), copy=copy, gemm=gemm, reinterpret=reinterpret, if_then_else=if_then_else,
        Cast=cast, infinity=lambda _: float("inf"), use_swizzle=lambda panel_size: None, GemmWarpPolicy=types.SimpleNamespace(FullRow=None),
        exp=lambda x: of(torch.exp, x), sigmoid=lambda x: of(torch.sigmoid, x), max=lambda x, y: of(lambda x: x.clamp(min=y), x),
        clamp=lambda x, a, b: of(lambda x: x.clamp(a, b), x), reduce_absmax=reduced(lambda x, d: x.abs().amax(d)), reduce_max=reduced(lambda x, d: x.amax(d)),
        reduce_sum=reduced(lambda x, d: x.to(REAL64).sum(d)))
    for name, word in words.items():
        setattr(t, name, word)
    return t


def hadamard_transform(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """The library's own definition: F.linear(x, hadamard(n)) * scale, the matrix doubled from [[1, 1], [1, -1]]. Here the sum is taken in 64 bits and rounded to float32 once, before the scale."""
    n = x.size(-1)
    if n & (n - 1) or n % 8:
        raise ValueError("a length that is no power of two")
    matrix = torch.ones(1, 1, dtype=REAL64)
    while matrix.size(0) < n:
        matrix = torch.cat([torch.cat([matrix, matrix], 1), torch.cat([matrix, -matrix], 1)])
    return ((x.to(REAL64) @ matrix).to(plain(FP32)) * scale).to(x.dtype)


def install(wide: bool = False) -> None:
    """Before `import kernel` and `import model`. `wide` binds torch's names anew for the whole process."""
    global WIDE
    WIDE = wide
    top = types.ModuleType("tilelang")
    top.jit, top.cdiv, top.set_log_level, top.language = jit, cdiv, lambda _: None, language()
    top.PassConfigKey = types.SimpleNamespace(TL_DISABLE_WARP_SPECIALIZED=0, TL_DISABLE_TMA_LOWER=1)
    hadamard = types.ModuleType("fast_hadamard_transform")
    hadamard.hadamard_transform = hadamard_transform
    sys.modules |= {"tilelang": top, "tilelang.language": top.language, "fast_hadamard_transform": hadamard}
    if wide:
        torch.bfloat16 = torch.float32 = REAL64
        torch.Tensor.float = torch.Tensor.double
