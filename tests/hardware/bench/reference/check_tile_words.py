#!/usr/bin/env python3
"""Is tile_words.py the same function as the published kernel.py means? Each of its six functions against a formula written by hand in plain torch, from the kernels' comments.

Usage: check_tile_words.py --authors DIR [--wide] [--fault NAME]     needs torch; ends with 1 at a difference and names the function
The six functions are those of kernel.py, run on tile_words.py. It runs with the code's own bfloat16 and float32, and with --wide as the reference files are made: both names are 64-bit numbers. What is allowed is then 1e-12 of the largest
number in place of a rounding to 8 or 24 bits, and what is rounded to FP8, FP4 or a power of two has to be the very same.
The rounding of tile_words is also held against a search over all FP8 and all FP4 numbers. --fault plants a mistake in one of tile_words' words, which has to be seen. Arrays have sizes that fill no block (kernels work in blocks of 32 rows and 128 columns), groups of zeros, and numbers at the middle between two codes; with --wide also 2^-40 beside a middle and beside a power of two, where a
number that went through 32 bits on its way comes out as another.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import sys
from pathlib import Path

import torch

import tile_words
from tiny_deepseek4_reference import PUBLISHED

F64, REAL32 = torch.float64, torch.float32
HALF, SINGLE, WIDE = torch.bfloat16, torch.float32, False  # what the code under these two names gets: main sets them
FP4 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=F64)
FP8 = torch.cat([torch.arange(8, dtype=F64) / 2**9, *((1 + torch.arange(8, dtype=F64) / 8) * 2.0 ** (e - 7) for e in range(1, 16))])[:127]
BESIDE = 1 + 2.0**-40


def two_above(x: torch.Tensor) -> torch.Tensor:
    """The least power of two that is at least x."""
    p = torch.floor(torch.log2(x)) - 1
    for _ in range(3):
        p = torch.where(2.0**p < x, p + 1, p)
    return 2.0**p


def nearest(x: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    """By search in 64 bits: the nearest of the format's sizes, which stand in the order of their codes; of two that are as near the one with an even code."""
    far = (x.to(F64).abs().unsqueeze(-1) - sizes).abs()
    odd = torch.arange(len(sizes)) % 2
    return sizes[torch.where(far == far.amin(-1, keepdim=True), odd, 2).argmin(-1)].copysign(x.to(F64))


def fp8(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([nearest(part, FP8) for part in x.split(10_000)])


def nearest_fp4(x: torch.Tensor) -> torch.Tensor:
    return nearest(x, FP4)


def by_group(x: torch.Tensor, n: int, floor: float, top: float, code: object) -> tuple[torch.Tensor, torch.Tensor]:
    g = x.to(F64).unflatten(-1, (-1, n))
    s = two_above((g.abs().amax(-1).clamp(min=floor).to(SINGLE) * (1 / top)).to(F64))  # the product in the kernel's own numbers: in 32 bits 1.5 / 6 is a power of two
    return code((g / s.unsqueeze(-1)).clamp(-top, top)), s


def ulps(a: torch.Tensor, b: torch.Tensor, bits: int) -> float:
    """The farthest that two arrays lie apart, in last places of numbers with `bits` bits; numbers below 2^-20 of the largest count as that."""
    size = b.abs().clamp(min=float(b.abs().max()) * 2**-20 + 1e-300)
    return float(((a.to(F64) - b).abs() / 2.0 ** (torch.floor(torch.log2(size)) - bits + 1)).max())


def packed(rows: int, columns: int) -> tuple[torch.Tensor, torch.Tensor]:
    byte = torch.randint(0, 256, (rows, columns // 2), dtype=torch.uint8)
    code = torch.stack([byte % 16, byte // 16], -1).flatten(1).long()
    return byte.view(torch.float4_e2m1fn_x2), torch.where(code > 7, -FP4[code % 8], FP4[code % 8])


def powers(shape: tuple[int, ...], low: int, high: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = 2.0 ** torch.randint(low, high, shape).to(F64)
    return x.to(REAL32).to(torch.float8_e8m0fnu), x


def differences(k: object) -> dict[str, tuple[float, float]]:
    """The largest distance of each function from its formula, and the largest that it may have."""
    out = {}
    x = torch.cat([torch.randn(200_000, dtype=F64) * 2.0 ** torch.randint(-12, 9, (200_000,)), torch.arange(-3584, 3585) / 8, torch.arange(-512, 513) / 2**11]).clamp(-448, 448).to(SINGLE)
    if WIDE:
        x = torch.cat([x, (FP8[1:] + FP8[:-1]) / 2 * BESIDE, (FP8[1:] + FP8[:-1]) / 2 / BESIDE])
    out["rounding to FP8"] = float((tile_words.rounded(x, "float8_e4m3").to(F64) - fp8(x)).abs().max()), 0.0
    x = torch.cat([torch.randn(100_000) * 3, torch.arange(-48, 49) / 8]).clamp(-6, 6).to(SINGLE)
    if WIDE:
        x = torch.cat([x, (FP4[1:] + FP4[:-1]) / 2 * BESIDE, (FP4[1:] + FP4[:-1]) / 2 / BESIDE])
    out["rounding to FP4"] = float((tile_words.rounded(x, "float4_e2m1fn").to(F64) - nearest_fp4(x.to(F64))).abs().max()), 0.0

    x = (torch.randn(1, 45, 384, dtype=F64) * 2.0 ** torch.randint(-20, 6, (1, 45, 1))).to(HALF)
    x[0, 7, 128:256] = 0
    if WIDE:  # a largest number just above one whose scale is a power of two: the next power is right
        x[0, 8:11] = x[0, 8:11] / x[0, 8:11].abs().amax(-1, keepdim=True)
        x[0, 8, ::32], x[0, 9, ::32], x[0, 10, ::32] = 448 / 2**5 * BESIDE, 6 / 2**2 * BESIDE, 448 / 2**5
    codes, s = by_group(x, 128, 1e-4, 448.0, fp8)
    y, ys = k.act_quant(x, 128, "ue8m0", torch.float8_e8m0fnu)
    out["act_quant"] = max(float((y.to(REAL32).to(F64) - codes.flatten(-2)).abs().max()), float((ys.to(REAL32).to(F64) - s).abs().max())), 0.0
    codes, s = by_group(x, 64, 1e-4, 448.0, fp8)
    out["act_quant in place"] = float((k.act_quant(x.clone(), 64, "ue8m0", torch.float8_e8m0fnu, True) - (codes * s.unsqueeze(-1)).flatten(-2).to(HALF)).abs().max()), 0.0
    codes, s = by_group(x, 32, 6 * 2.0**-126, 6.0, nearest_fp4)
    out["fp4_act_quant in place"] = float((k.fp4_act_quant(x.clone(), 32, True) - (codes * s.unsqueeze(-1)).flatten(-2).to(HALF)).abs().max()), 0.0

    def groups(s: torch.Tensor, n: int, dim: int, size: int) -> torch.Tensor:
        return s.repeat_interleave(n, dim).narrow(dim, 0, size)

    def over(got: torch.Tensor, real: torch.Tensor) -> tuple[float, float]:
        """A product, over its largest number; in bfloat16 each number over itself: one rounding, and the sums in 32 bits below it."""
        most = real.abs().max()
        far = (got.to(F64) - real).abs()
        return (float(far.max() / most), 1e-12) if WIDE else (float((far / (real.abs() + most * 2**-10)).max()), 2**-8)

    a = fp8((torch.randn(37, 384) * 40).clamp(-448, 448))
    (sa, na), (sb, nb), (s4, n4) = powers((37, 3), -9, -3), powers((2, 3), -9, -3), powers((160, 12), -6, 0)
    w = fp8((torch.randn(160, 384) * 40).clamp(-448, 448))
    real = (a * groups(na, 128, 1, 384)) @ (w * groups(groups(nb, 128, 0, 160), 128, 1, 384)).T
    as8 = lambda x: x.to(REAL32).to(torch.float8_e4m3fn)  # noqa: E731
    out["fp8_gemm"] = over(k.fp8_gemm(as8(a), sa, as8(w), sb, torch.float8_e8m0fnu), real)
    w4, n = packed(160, 384)
    real = (a * groups(na, 128, 1, 384)) @ (n * groups(n4, 32, 1, 384)).T
    out["fp4_gemm"] = over(k.fp4_gemm(as8(a), sa, w4, s4, torch.float8_e8m0fnu), real)

    for heads in (16, 3):
        q, kv, sink, d = torch.randn(1, 5, heads, 96, dtype=F64).to(HALF), torch.randn(1, 150, 96, dtype=F64).to(HALF), torch.randn(heads, dtype=F64).to(SINGLE) * 2, 96
        chosen = torch.stack([torch.randperm(150)[:77] for _ in range(5)])[None].int()
        chosen[0, 1, 3:70] = -1
        chosen[0, 2, 1:] = -1
        real = torch.zeros(1, 5, heads, d, dtype=F64)
        for w_ in range(5):
            keys = kv[0, chosen[0, w_][chosen[0, w_] >= 0].long()].to(F64)
            scores = torch.cat([q[0, w_].to(F64) @ keys.T * d**-0.5, sink.to(F64)[:, None]], 1).softmax(-1)
            real[0, w_] = scores[:, :-1] @ keys
        got = k.sparse_attn(q, kv, sink, chosen, d**-0.5)
        out[f"sparse_attn, {heads} heads"] = float((got.to(F64) - real).abs().max()), 1e-12 if WIDE else 0.02  # its weights are cut to bfloat16 before the sum
    m, s, b = (torch.randn(*n, dtype=F64).to(SINGLE) * by for n, by in (((1, 70, 24), 4), ((3,), 1), ((24,), 1)))
    pre, post, comb = k.hc_split_sinkhorn(m, s, b, 4, 20, 0.002)
    g = m.to(F64) * s.to(F64).repeat_interleave(torch.tensor([4, 4, 16])) + b.to(F64)
    c = g[..., 8:].unflatten(-1, (4, 4)).softmax(-1) + 0.002
    c = c / (c.sum(-2, keepdim=True) + 0.002)
    for _ in range(19):
        c = c / (c.sum(-1, keepdim=True) + 0.002)
        c = c / (c.sum(-2, keepdim=True) + 0.002)
    out["hc_split_sinkhorn"] = max(float((x.to(F64) - y).abs().max()) for x, y in ((pre, g[..., :4].sigmoid() + 0.002), (post, 2 * g[..., 4:8].sigmoid()), (comb, c))), 1e-12 if WIDE else 1e-6
    x = torch.randn(9, 64, dtype=F64).to(HALF)
    y = x.to(F64)
    for i in range(6):  # the butterflies of the library's kernel: sum and difference at each distance
        y = y.unflatten(-1, (-1, 2, 2**i))
        y = torch.stack([y[..., 0, :] + y[..., 1, :], y[..., 0, :] - y[..., 1, :]], -2).flatten(-3)
    far = (tile_words.hadamard_transform(x, 64**-0.5).to(F64) - y / 8).abs()
    out["hadamard_transform"] = float(far.max()) if WIDE else ulps(tile_words.hadamard_transform(x, 64**-0.5), y / 8, 8), 1e-12 if WIDE else 0.51
    types = [torch.zeros(1, dtype=torch.bfloat16), torch.zeros(1, dtype=torch.float32), torch.zeros(1, dtype=torch.bfloat16).float()]
    out["what the names bfloat16, float32 and .float() stand for"] = float([t.dtype for t in types] != [HALF, SINGLE, SINGLE]), 0.0
    return out


FAULTS = {
    "halves-away-from-zero": lambda: setattr(tile_words, "on_grid", lambda x, least, bits, f=tile_words.on_grid: f(x * (1 + 2.0**-20), least, bits)),
    "high-half-first": lambda: setattr(tile_words, "loaded", lambda x, s, k, f=tile_words.loaded: f((x.view(torch.uint8) % 16 * 16 + x.view(torch.uint8) // 16).view(x.dtype) if k == "float4_e2m1fn" else x, s, k)),
    "max-forgets": lambda: setattr(sys.modules["tilelang.language"], "reduce_max", lambda a, b, dim, clear=True, f=sys.modules["tilelang.language"].reduce_max: f(a, b, dim)),
    "serial-stops-early": lambda: setattr(sys.modules["tilelang.language"], "serial", lambda n: range(2)),  # of 19: one round less changes nothing that 32 bits show
    "bits-of-the-wrong-width": lambda: setattr(sys.modules["tilelang.language"], "reinterpret", lambda kind, x, f=sys.modules["tilelang.language"].reinterpret: f(  # --wide alone
        kind, tile_words.of(lambda v: v.to(REAL32).to(v.dtype), x) if kind == "uint32" else x)),
}


def main() -> None:
    global HALF, SINGLE, WIDE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--authors", type=Path, required=True)
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--fault", choices=FAULTS)
    a = ap.parse_args()
    if hashlib.sha256((a.authors / "kernel.py").read_bytes()).hexdigest() != PUBLISHED["kernel.py"]:
        raise SystemExit("kernel.py is not the published file")
    sys.dont_write_bytecode = True
    tile_words.install(a.wide)
    WIDE = a.wide
    HALF, SINGLE = (F64, F64) if a.wide else (HALF, SINGLE)
    sys.path.insert(0, str(a.authors))
    kernel = importlib.import_module("kernel")
    torch.manual_seed(5)
    torch.set_num_threads(1)
    if a.fault:
        FAULTS[a.fault]()
    call = {n: getattr(kernel, n) for n in ("fp8_gemm", "fp4_gemm")}
    for n, f in call.items():  # these two take their output's type from torch's default
        def in_half(*args: object, f: object = f) -> object:
            torch.set_default_dtype(HALF)
            try:
                return f(*args)
            finally:
                torch.set_default_dtype(REAL32)
        setattr(kernel, n, in_half)
    try:
        found = differences(kernel)
    except ValueError as e:  # a kernel refuses to give out what was never computed
        print(f"DIFFERS {e}")
        sys.exit(1)
    bad = [n for n, (d, may) in found.items() if not d <= may]
    for n, (d, may) in found.items():
        print(f"{'DIFFERS' if n in bad else 'same   '} {n}: largest distance {d:.2g}, allowed {may:.2g}")
    print(f"{len(found) - len(bad)} of {len(found)} the same, with {'64-bit numbers for both names' if a.wide else 'bfloat16 and float32'}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
