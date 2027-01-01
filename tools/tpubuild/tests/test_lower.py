"""A text depends on its kernel and chip alone, not on what the process lowered before: JAX remembers what it learned of a chip."""
import subprocess
import sys
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
from jax._src.pallas.mosaic import tpu_info
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from kernels.attention import kernel as attention, pins as attention_pins
from tpubuild import lower
from tpubuild.lower import Held, Kernel, Transfer, text_of
from tpubuild.targets import TARGETS, seen_as


def _asks(x):
    """A kernel that has the chip's generation in its body, as Pallas and upstream's kernels ask for it."""

    def body(x, out):
        out[...] = x[...] + float(tpu_info.get_tpu_info().generation)

    return pl.pallas_call(body, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype))(x)


def text(generation: str) -> str:
    return text_of(Kernel("asks", "same", generation, _asks, [jax.ShapeDtypeStruct((8, 128), jnp.float32)], {}))


def alone(generation: str) -> subprocess.Popen:
    line = f"import sys; from tests.test_lower import text; sys.stdout.write(text({generation!r}))"
    return subprocess.Popen([sys.executable, "-c", line], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)


class Lower(unittest.TestCase):
    def test_one_chip_after_another(self):
        started = {g: alone(g) for g in ("v5e", "v6e")}
        after = [(g, text(g)) for g in ("v5e", "v6e", "v5e")]
        wanted = {g: p.communicate()[0] for g, p in started.items()}
        self.assertTrue(all(w.startswith("func.func private @same(") for w in wanted.values()))
        for g, made in after:
            self.assertEqual(made == wanted[g], True, g)
        self.assertEqual(wanted["v5e"] == wanted["v6e"], False)
        # The fault that this looks for: the second chip gets what was remembered of the first. It has to show in the text.
        with seen_as(TARGETS["v5e-1"]):
            first = tpu_info.get_tpu_info()
        with mock.patch.object(tpu_info, "get_tpu_info", lambda: first):
            self.assertEqual(text("v6e") == wanted["v6e"], False)

    def test_a_table_stays_in_the_text(self):
        """JAX makes one more argument of a table of numbers, unless it is told otherwise."""
        table = jnp.arange(4 * 8 * 128, dtype=jnp.float32).reshape(32, 128)
        kernel = Kernel("adds", "adds", "v6e", lambda x: _asks(x + table), [jax.ShapeDtypeStruct((32, 128), jnp.float32)], {})
        self.assertTrue(text_of(kernel).startswith("func.func private @adds(%arg0: tensor<32x128xf32>) ->"))
        told = lower.mlir.LoweringParameters
        moved = lambda **_: told(hoist_constants_as_args=True)
        with mock.patch.object(lower.mlir, "LoweringParameters", moved):
            with self.assertRaisesRegex(RuntimeError, "adds: the text takes 2 arguments, the kernel 1"):
                text_of(kernel)


class Transfers(unittest.TestCase):
    """What no pinned text may do, planted in the pinned kernels themselves. That they pass as they are is shown wherever their texts are made."""

    def test_an_array_that_is_held(self):
        """The attentions of one and of two key heads, with the word on the first operand of their call."""
        made = pl.pallas_call

        def holding(*args, **named):
            call = made(*args, **named)
            return lambda first, *rest: call(pltpu.with_memory_space_constraint(first, pltpu.HBM), *rest)

        reads = [k for k in attention_pins.kernels() if k.role == "attend_paged_read"]
        for heads in (1, 2):
            kernel = next(k for k in reads if k.arguments[1].shape[2] == heads and k.arguments[1].shape[3] == 2)
            with self.subTest(kernel.name), mock.patch.object(pl, "pallas_call", holding):
                with self.assertRaisesRegex(Held, "^" + kernel.name + ": call 0 says where an array is held: input_memory_space_colors"):
                    text_of(kernel)

    def test_a_store_into_the_pool(self):
        """The attention that only reads, with upstream's store of keys and values left on."""
        body = attention.upstream._ragged_paged_attention_kernel
        storing = lambda *refs, update_kv_cache, **named: body(*refs, update_kv_cache=True, **named)
        reads = [k for k in attention_pins.kernels() if k.role == "attend_paged_read"]
        one, two = (next(k for k in reads if k.arguments[1].shape[2] == heads and (k.arguments[1].shape[3] == 2)) for heads in (1, 2))  # two: seen through `_Paired`
        for kernel in (one, two):
            with self.subTest(kernel.name), mock.patch.object(attention.upstream, "_ragged_paged_attention_kernel", storing):
                with self.assertRaisesRegex(Transfer, "^a transfer into an array that the call only reads"):
                    text_of(kernel)


if __name__ == "__main__":
    unittest.main()
