"""Attention over pages of latents: the pinned texts compiled for their chip, in a module that JAX did not make. None may copy the pool."""
import dataclasses
import unittest

import jax
import numpy as np

from kernels.latent import kernel, pins
from kernels.latent.times import FORMS
from tests.test_attention_texts import pools_made
from tpubuild import calls
from tpubuild.compiler import compile_text
from tpubuild.lower import Kernel, text_of
from tpubuild.targets import TARGETS

WORDS = {"bfloat16": "bf16", "int32": "i32", "uint16": "ui16"}


def word(shape, dtype) -> str:
    return "tensor<" + "x".join([*map(str, shape), WORDS[np.dtype(dtype).name]]) + ">"


def program(k: Kernel, size: pins.Size, given=None, by="") -> str:
    """A module around the kernel. `given` is the pool's type at the program's border, and `by` the operation that makes the kernel's of it."""
    ins = [word(a.shape, a.dtype) for a in k.arguments]
    outer, names = list(ins), [f"%a{i}" for i in range(len(ins))]
    before = ""
    if given:
        outer[2], names[2] = given, "%pool"
        before = f"  %pool = stablehlo.{by} %a2 : ({given}) -> {ins[2]}\n"
    result = word((size.R, size.H, size.V), k.arguments[0].dtype)
    return (
        "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\n"
        f"func.func public @main({', '.join(f'%a{i}: {t}' for i, t in enumerate(outer))}) -> {result} {{\n{before}"
        f"  %r = func.call @{k.name}({', '.join(names)}) : ({', '.join(ins)}) -> {result}\n  return %r : {result}\n}}\n{text_of(k)}}}\n"
    )


def compiled(k: Kernel, name: str, text: str):
    pool = k.arguments[2]
    made = compile_text(text, TARGETS[f"{k.generation}-1"])
    found, size = pools_made(made.hlo, pool.shape), int(np.prod(pool.shape)) * 2
    print(f"{name}: pool {size} bytes, temp {made.temporary}, code {made.code}, makes a pool by {found}")
    return found, made.temporary, size


class Compiled(unittest.TestCase):
    def test_pinned_texts_compile_and_copy_no_pool(self):
        pinned = calls.pinned()
        for size, k in zip(pins.SIZES, pins.kernels(), strict=True):
            with self.subTest(k.name):
                text = program(k, size)
                self.assertIn(pinned[k.name], text)
                found, temporary, pool = compiled(k, k.name, text)
                self.assertEqual(found, [])
                self.assertLess(temporary, pool // 4)

    def test_the_forms_that_make_a_second_pool(self):
        """The chip lays pairs of positions beside each other, so a pool of whole positions is not the kernel's by another name."""
        size, k = pins.SIZES[0], pins.kernels()[0]
        q, weight, pool, *tables = k.arguments
        P, pairs, two, cell = pool.shape
        cast = Kernel("control", "control", k.generation, k.function, (q, weight, jax.ShapeDtypeStruct(pool.shape, q.dtype), *tables), {})
        for name, control, given, by in (
            ("a pool of whole positions", k, word((P, pairs * two, cell), pool.dtype), "reshape"),
            ("an argument cast before the call", cast, word(pool.shape, pool.dtype), "bitcast_convert"),
        ):
            with self.subTest(name):
                found, temporary, held = compiled(control, name, program(control, size, given, by))
                self.assertTrue(found)
                self.assertGreaterEqual(temporary, held)

    def test_the_other_block_sizes_compile(self):
        """What `times.py` tries beside the pinned ones."""
        for size, form in [(size, form) for size in pins.SIZES for form in FORMS[size.R]]:
            name = f"{size.R} rows, {form}"
            with self.subTest(name):
                k = Kernel("tried", "tried", size.generation, size.call(**form), kernel.shapes(**size.sizes), {})
                found, _, _ = compiled(k, name, program(k, size))
                self.assertEqual(found, [])

    def test_the_chip_that_the_runs_ask_for(self):
        self.assertEqual({TARGETS[f"{s.generation}-1"].devices()[0].device_kind for s in pins.SIZES}, {pins.CHIP})

    def test_a_kernel_that_needs_more_than_is_kept_free_is_refused(self):
        self.assertEqual(kernel.VECTOR_MEMORY, 16 << 20)
        size = dataclasses.replace(pins.SIZES[1], prompts=(512, 8))
        k = Kernel("tried", "tried", size.generation, size.call(), kernel.shapes(**size.sizes), {})
        self.assertIn(f"{kernel.VECTOR_MEMORY}", text_of(k))
        with self.assertRaisesRegex(Exception, "Vmem"):
            compiled(k, "512 rows at once", program(k, size))


if __name__ == "__main__":
    unittest.main()
