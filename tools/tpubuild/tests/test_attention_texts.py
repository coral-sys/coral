"""Attention over pages: the pinned texts compiled for their chip, in a module that JAX did not make. None may copy the pool."""
import functools
import math
import re
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from kernels.attention import kernel, pins
from tpu_inference.kernels.ragged_paged_attention.v3 import kernel as upstream
from tpubuild import calls
from tpubuild.compiler import compile_text
from tpubuild.lower import Kernel, text_of
from tpubuild.targets import TARGETS, seen_as


def pools_made(hlo: str, shape) -> list[str]:
    """The instructions of a compiled program that make another array of the pool's size."""
    made = re.compile(r"= \(?(?:bf16|u16)\[([0-9,]+)\]\S* ([a-z-]+)\(")
    found = [m.groups() for m in map(made.search, hlo.splitlines()) if m]
    whole = [op for dims, op in found if math.prod(map(int, dims.split(","))) == math.prod(shape)]
    return [op for op in whole if op not in ("parameter", "get-tuple-element", "bitcast")]


def program(k: Kernel, pool: str = "mesh") -> str:
    """A module that JAX did not make around the kernel. Its `pool` is a chip's part of the mesh's (keys, then values, then the one
    head), or `own`, the kernel's argument as it is, or `cast`, a `ui16` argument that the module makes `bf16`."""
    words = {"bfloat16": "bf16", "int32": "i32", "uint16": "ui16"}
    word = lambda a: "tensor<" + "x".join([*map(str, a.shape), words[np.dtype(a.dtype).name]]) + ">"
    with seen_as(TARGETS[f"{k.generation}-1"]):
        result = word(jax.eval_shape(k.function, *k.arguments))
    ins = [word(a) for a in k.arguments]
    outer, given = list(ins), [f"%a{i}" for i in range(len(ins))]
    before = ""
    if pool == "mesh":
        pages, page, heads, two, width = k.arguments[1].shape
        outer[1], given[1] = f"tensor<{pages}x{page}x{two}x{heads}x{width}xui16>", "%pool"
        before = f"  %pool = stablehlo.reshape %a1 : ({outer[1]}) -> {ins[1]}\n"
    elif pool == "cast":
        outer[1], given[1] = ins[1].replace("xbf16", "xui16"), "%pool"
        before = f"  %pool = stablehlo.bitcast_convert %a1 : ({outer[1]}) -> {ins[1]}\n"
    return (
        "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\n"
        f"func.func public @main({', '.join(f'%a{i}: {t}' for i, t in enumerate(outer))}) -> {result} {{\n"
        + before
        + f"  %r = func.call @{k.name}({', '.join(given)}) : ({', '.join(ins)}) -> {result}\n"
        f"  return %r : {result}\n}}\n{text_of(k)}}}\n"
    )


def upstream_read(q, pool, pages, lens, starts, *, running, prompts):
    """Upstream's own function in the mode that stores nothing: it names the pool as an output all the same."""
    unused = jnp.zeros((q.shape[0], pool.shape[2], q.shape[2]), q.dtype)
    lens, pages, starts, distribution = kernel.upstream_tables(pages, lens, starts)
    return upstream.ragged_paged_attention(
        q, unused, unused, pool, lens, pages, starts, distribution, update_kv_cache=False, sm_scale=q.shape[2] ** -0.5,
        d_block_sizes=running, m_block_sizes=prompts, vmem_limit_bytes=kernel.VECTOR_MEMORY,
    )[0]


#: (rows, requests) of Llama's sizes for eight v6e chips whose blocks are longer than upstream's formula and `WIDE`, and their blocks for
#: requests of one row. The formula knows a request's most tokens (131,072) alone. Measured on one v6e chip, the time of a call:
#: 32 requests of 200 to 30,450 tokens: 122.3 us with 1-2048-1-2048, 106.8 with 1-4096-1-4096, 223.4 with the formula's 1-32768-1-32768;
#: 256 requests of 2,000 tokens: 299.0, 338.6 and 1,713.9, and 294.9 with 1-4096-1-2048, which steps for many short requests have.
LONGER = {
    **{size: (1, 4096, 1, 4096) for size in ((32, 32), (256, 32), (512, 32), (1024, 32), (2048, 32), (512, 256), (1024, 256), (2048, 256))},
    **{size: (1, 4096, 1, 2048) for size in ((64, 64), (128, 128), (256, 256))},
}
#: The blocks of prompts in those sizes from 512 rows on, by whether the kernel masks in the last block alone (`last_block.py`). 30 requests
#: beside 990 rows of a prompt with 23,600 tokens before them, 32 layers: 17.90 ms with `WIDE` and the formula's 256-1024-128-512. With
#: 1-4096-1-4096 for the 30: upstream's masks 15.11 with 256-2048-256-2048 and 15.82 with 256-2048-256-512, masks in the last block alone
#: 14.58 with 256-2048-256-512.
LONGER_PROMPTS = {False: (256, 2048, 256, 2048), True: (256, 2048, 256, 512)}


class Compiled(unittest.TestCase):
    def test_block_sizes_are_upstreams_formula_or_measured(self):
        longer = set()
        for s in pins.SIZES:
            with self.subTest(s.name), seen_as(TARGETS[f"{s.generation}-1"]):
                t = jnp.bfloat16
                w = upstream.get_default_block_sizes(t, t, s.H, s.G, s.D, s.C, s.R, s.Q, s.M, case=upstream.RpaCase.MIXED)
                running = upstream.get_default_block_sizes(t, t, s.H, s.G, s.D, s.C, s.R, s.Q, s.M, case=upstream.RpaCase.DECODE)
                widest = min(s.M * s.C, (1 << 22) // s.D)
                self.assertEqual((1, widest, 1, widest), tuple(running[n] for n in ("bq_sz", "bkv_sz", "bq_csz", "bkv_csz")))
                formula = (w["bq_sz"], w["bkv_sz"], min(w["bq_csz"], w["bq_sz"]), w["bkv_csz"])
                if (s.generation, s.H, s.G, s.D, s.C, s.M) == ("v6e", 4, 1, 128, 256, 512):
                    longer.add((s.R, s.Q))
                    self.assertEqual(s.running, LONGER.get((s.R, s.Q)))
                    self.assertEqual(s.prompts, LONGER_PROMPTS[getattr(s, "last_block_masks", False)] if s.R > 256 else formula)
                else:
                    self.assertEqual(s.running, pins.WIDE)
                    self.assertEqual(s.prompts, formula)
        self.assertEqual(longer, set(LONGER))

    def test_pinned_texts_compile_and_copy_no_pool(self):
        pinned = calls.pinned()
        for k in (k for k in pins.kernels() if k.role == "attend_paged_read"):
            with self.subTest(k.name):
                self.assertIn(pinned[k.name], program(k))
                self.check(k, k.name, second=False)

    def test_the_two_forms_that_make_a_second_pool(self):
        s = pins.SIZES[0]
        q, pool, *tables = s.shapes()
        sizes = dict(running=s.running, prompts=s.prompts)
        numbers = (q, jax.ShapeDtypeStruct(pool.shape, q.dtype), *tables)
        for name, function, form in (
            ("an argument cast before the call", kernel.attend_paged_read, "cast"),
            ("upstream's own call", upstream_read, "own"),
        ):
            with self.subTest(name):
                k = Kernel("control", "control", s.generation, functools.partial(function, **sizes), numbers, {})
                self.check(k, name, second=True, form=form)

    def check(self, k, name, second, form="mesh"):
        pool = k.arguments[1]
        size = int(np.prod(pool.shape)) * 2
        made = compile_text(program(k, form), TARGETS[f"{k.generation}-1"])
        found = pools_made(made.hlo, pool.shape)
        print(f"{name}: pool {size} bytes, temp {made.temporary}, makes a pool by {found}")
        if second:
            self.assertTrue(found)
            self.assertGreaterEqual(made.temporary, size)
        else:
            self.assertEqual(found, [])
            self.assertLess(made.temporary, size // 4)


if __name__ == "__main__":
    unittest.main()
