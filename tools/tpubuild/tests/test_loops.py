"""A program with a compiled loop is asked the same as any other: a kept array stays in its place in every turn, is not cast, and a pinned kernel in the loop's body has its fast memory to itself."""
import re
import unittest

from tpubuild import calls, compiler, regions
from tpubuild.folder import Refused
from tpubuild.targets import TARGETS

V6E = TARGETS["v6e-1"]
POOL, ROW = "tensor<65536x256xui16>", "tensor<1x256xui16>"
LOOP = """module @loop attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%p0: POOL {tf.aliasing_output = 1 : i32}, %x0: X, OTHERS) -> (X, POOL) {
    %zero = stablehlo.constant dense<0> : tensor<i32>
    %one = stablehlo.constant dense<1> : tensor<i32>
    %n = stablehlo.constant dense<4> : tensor<i32>
    %r:3 = stablehlo.while(%i = %zero, %x = %x0, %p = %p0) : tensor<i32>, X, POOL
    cond {
      %more = stablehlo.compare LT, %i, %n, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %more : tensor<i1>
    } do {
      %next = stablehlo.add %i, %one : tensor<i32>
BODY
      stablehlo.return %next, %y, %q : tensor<i32>, X, POOL
    }
    return %r#1, %r#2 : X, POOL
  }
TEXT}
"""
#: Each turn writes the row and reads another.
IN_PLACE = """      %q = stablehlo.dynamic_update_slice %p, %x, %i, %zero : (POOL, X, tensor<i32>, tensor<i32>) -> POOL
      %y = stablehlo.dynamic_slice %q, %next, %zero, sizes = [1, 256] : (POOL, tensor<i32>, tensor<i32>) -> X"""


def loop(body: str, pool: str = POOL, x: str = ROW, others: str = "%at: tensor<i32>", text: str = "") -> str:
    made = LOOP.replace("BODY", body).replace("OTHERS", others).replace("TEXT", text)
    return re.sub(r"\bPOOL\b", pool, re.sub(r"\bX\b", x, made))


def kernel(kept: bool = True):
    """Llama's pinned kernel that stores, in a loop."""
    name = "attend_paged_h4g1d128_c256r512q32m512p6400_bf16_v6e"
    pool, q, new, tables = "tensor<6400x256x1x2x128xui16>", "tensor<512x4x128xbf16>", "tensor<512x1x128xbf16>", "tensor<32x512xi32>, tensor<32xi32>, tensor<33xi32>"
    body = f"""      %k = stablehlo.slice %x [0:512, 0:1, 0:128] : ({q}) -> {new}
      %y, %q0 = func.call @{name}(%x, %k, %k, %p, %pages, %lens, %starts) : ({q}, {new}, {new}, {pool}, {tables}) -> ({q}, {pool})
      %q = stablehlo.{'reshape' if kept else 'not'} %q0 : {f'({pool}) -> {pool}' if kept else pool}"""
    return loop(body, pool, q, "%pages: tensor<32x512xi32>, %lens: tensor<32xi32>, %starts: tensor<33xi32>", calls.pinned()[name])


class Loops(unittest.TestCase):
    def refused(self, why: str, text: str, **named) -> None:
        with self.assertRaisesRegex(Refused, why):
            compiler.compile_text(text, V6E, **named)

    def test_a_pool_that_stays_in_its_place(self):
        made = compiler.compile_text(loop(IN_PLACE), V6E)
        self.assertIn(" while(", made.hlo)
        self.assertEqual(made.copied, {})
        self.assertLess(made.temporary, 1 << 20)

    def test_a_pool_that_is_copied_in_each_turn(self):
        """The old pool is read after the new row is written, so a second one is made in the body."""
        body = """      %w = stablehlo.dynamic_update_slice %p, %x, %i, %zero : (POOL, X, tensor<i32>, tensor<i32>) -> POOL
      %some = stablehlo.dynamic_slice %w, %at, %zero, sizes = [1, 256] : (POOL, tensor<i32>, tensor<i32>) -> X
      %q = stablehlo.dynamic_update_slice %p, %some, %next, %zero : (POOL, X, tensor<i32>, tensor<i32>) -> POOL
      %y = stablehlo.dynamic_slice %q, %i, %zero, sizes = [1, 256] : (POOL, tensor<i32>, tensor<i32>) -> X"""
        self.refused("argument 0, a kept array, is copied by the compiled program in each turn of a loop", loop(body))

    def test_a_pool_that_is_cast_in_a_turn(self):
        """The cast is found in the text, whatever the compiler makes of it."""
        body = """      %b = stablehlo.bitcast_convert %p : (POOL) -> tensor<65536x256xbf16>
      %c = stablehlo.bitcast_convert %b : (tensor<65536x256xbf16>) -> POOL
      %q = stablehlo.dynamic_update_slice %c, %x, %i, %zero : (POOL, X, tensor<i32>, tensor<i32>) -> POOL
      %y = stablehlo.dynamic_slice %q, %next, %zero, sizes = [1, 256] : (POOL, tensor<i32>, tensor<i32>) -> X"""
        self.refused("argument 0, a kept array, is cast as a whole", loop(body))

    def test_a_pool_that_is_cast_behind_the_loop(self):
        text = loop(IN_PLACE).replace("    return %r#1, %r#2", """    %b = stablehlo.bitcast_convert %r#2 : (POOL) -> tensor<65536x256xbf16>
    %c = stablehlo.bitcast_convert %b : (tensor<65536x256xbf16>) -> POOL
    return %r#1, %c""".replace("POOL", POOL))
        self.refused("argument 0, a kept array, is cast as a whole", text)

    def test_a_pinned_kernel_in_the_body(self):
        """One text of the body holds two calls. The pool is neither copied nor moved, and an array laid into the kernel's memory during a turn is found."""
        made = compiler.compile_text(kernel(), V6E)
        self.assertEqual((made.clear, made.copied), (2, {}))
        program, _, order = made.plan
        moved, name = regions.planted(*made.plan)
        with self.assertRaisesRegex(Refused, f"{re.escape(name.removesuffix('{}'))}.* lies in the fast memory"):
            regions.check(program, moved, order, 2)

    def test_a_kernel_s_pool_that_a_turn_changes_as_a_whole(self):
        self.refused("a kept array, passes through", kernel(kept=False))


if __name__ == "__main__":
    unittest.main()
