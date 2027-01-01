"""Attention over pages of latents that are dealt to the chips: the pinned texts compiled for their chip. None may copy the pool, and the tables of two calls in one program are made once."""
import dataclasses
import re
import unittest

import numpy as np

from kernels.latent_part import on_chip, pins
from tests.test_attention_texts import pools_made
from tests.test_latent_texts import word
from tpubuild import calls
from tpubuild.compiler import compile_text
from tpubuild.lower import Kernel, text_of
from tpubuild.targets import TARGETS

#: other block sizes: (rows of queries, pages of 256 positions) at once, for prompts and for requests of one row
OTHERS = {2048: [dict(prompts=(16, 4)), dict(prompts=(32, 4))], 256: [dict(running=(1, 4)), dict(running=(1, 8))]}


def program(k: Kernel, times: int = 1) -> str:
    """A module that calls the kernel `times` times, over a pool each and the same tables."""
    ins = [word(a.shape, a.dtype) for a in k.arguments]
    R, H, _ = k.arguments[0].shape
    V = k.arguments[1].shape[0] // H - 128
    outs = [f"tensor<{R}x{H}xf32>"] * 2 + [f"tensor<{R}x{H}x{V}xf32>"]
    given = [f"%a{i}: {t}" for i, t in enumerate(ins)] + [f"%pool{n}: {ins[2]}" for n in range(1, times)]
    lines, results = [], []
    for n in range(times):
        names = [f"%a{i}" if i != 2 or not n else f"%pool{n}" for i in range(len(ins))]
        lines.append(f"  %r{n}:3 = func.call @{k.name}({', '.join(names)}) : ({', '.join(ins)}) -> ({', '.join(outs)})\n")
        results += [f"%r{n}#{i}" for i in range(3)]
    types = ", ".join(outs * times)
    return (
        "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {\n"
        f"func.func public @main({', '.join(given)}) -> ({types}) {{\n{''.join(lines)}  return {', '.join(results)} : {types}\n}}\n{text_of(k)}}}\n"
    )


class Compiled(unittest.TestCase):
    def compiled(self, k: Kernel, name: str, times: int = 1):
        pool = k.arguments[2]
        made = compile_text(program(k, times), TARGETS[f"{k.generation}-1"])
        found, size = pools_made(made.hlo, pool.shape), int(np.prod(pool.shape)) * 2
        print(f"{name}: pool {size} bytes, temp {made.temporary}, code {made.code}, makes a pool by {found}", flush=True)
        self.assertEqual(found, [])
        self.assertLess(made.temporary, size // 4)
        return made

    def test_pinned_texts(self):
        """As a chip is asked: the pinned file in a program of its own. It is the kernel that the Python makes, too."""
        pinned = calls.pinned()
        for size, k in zip(pins.SIZES, pins.kernels(), strict=True):
            with self.subTest(k.name):
                self.assertIn(pinned[k.name], program(k))
                self.assertEqual(on_chip.module_of(size, k.name, pinned[k.name]), program(k))
                self.compiled(k, k.name)

    def test_the_tables_of_two_calls_are_made_once(self):
        k = pins.kernels()[0]
        sorts = [len(re.findall(r" sort\(", self.compiled(k, f"{times} calls", times).hlo)) for times in (1, 2)]
        print(f"sorts in a program of one call and of two: {sorts}")
        self.assertGreater(sorts[0], 0)
        self.assertEqual(*sorts)

    def test_other_block_sizes(self):
        for size in pins.SIZES:
            for form in OTHERS.get(size.R, []):
                with self.subTest(size.R, **form):
                    k = Kernel("tried", "tried", size.generation, dataclasses.replace(size, **form).call(), size.shapes(), {})
                    self.compiled(k, f"{size.R} rows, {form}")

    def test_a_kernel_that_needs_more_than_is_kept_free_is_refused(self):
        size = next(s for s in pins.SIZES if s.R == 2048)
        k = Kernel("tried", "tried", size.generation, dataclasses.replace(size, prompts=(64, 4)).call(), size.shapes(), {})
        with self.assertRaisesRegex(Exception, "Vmem"):
            self.compiled(k, "64 rows over 1,024 positions")


if __name__ == "__main__":
    unittest.main()
