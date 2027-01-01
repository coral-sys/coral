"""What is read of the sums over the chips, of a text and of a compiled program: also where one all-reduce adds several arrays. No compile."""
import unittest

from jax._src.interpreters import mlir
from jax._src.lib.mlir import ir

from tpubuild import compiler
from tpubuild.folder import Refused
from tpubuild.targets import TARGETS

ROWS = "[512,4096]"
CHIPS = "replica_groups={{0,1,2,3,4,5,6,7}}"


def reduction(name: str, kinds: list[str], by: list[str]) -> str:
    """A reduction with a result for each of `kinds`; of one alone, as libtpu writes it, no tuple."""
    lines = []
    for n, kind in enumerate(kinds):
        lines += [f"  %a{n} = {kind}[] parameter({n})", f"  %b{n} = {kind}[] parameter({len(kinds) + n})", f"  %r{n} = {kind}[] {by[n]}(%a{n}, %b{n})"]
    if len(kinds) == 1:
        lines[-1] = lines[-1].replace("  %r0", "  ROOT %r0")
    else:
        lines.append(f"  ROOT %all = ({', '.join(k + '[]' for k in kinds)}) tuple({', '.join(f'%r{n}' for n in range(len(kinds)))})")
    return "\n".join([f"%{name} (p: f32[]) -> f32[] {{", *lines, "}"])


def program(line: str, *reductions: str) -> str:
    """A compiled program of one line that adds, in libtpu's words."""
    return "\n".join(["HloModule step", *reductions, "ENTRY %main (x: f32[]) -> f32[] {", f"  %x = bf16{ROWS} parameter(0)", f"  %y = bf16{ROWS} parameter(1)", f"  ROOT %all-reduce.1 = {line}", "}"])


def joined(kinds: list[str], *by: str) -> str:
    """One all-reduce of an array of each kind: with one reduction for all of them, or with one that has a result for each."""
    arrays, of = ", ".join(f"{k}{ROWS}{{1,0:T(8,128)(2,1)S(1)}}" for k in kinds), ", ".join(f"%x{n}" for n in range(len(kinds)))
    arrays = f"({arrays})" if len(kinds) > 1 else arrays
    return program(f"{arrays} all-reduce({of}), {CHIPS}, to_apply=%region_0.0", reduction("region_0.0", kinds if len(by) > 1 else kinds[:1], list(by)))


def apart(kind: str, n: int) -> str:
    """A program that takes `n` sums apart, as libtpu does it: their pieces are added in one computation, which scatters them, and another one gathers them."""
    pieces, given = ", ".join([f"{kind}[2048,8,128]{{2,1,0}}"] * n), ", ".join(f"%p{k}" for k in range(n))
    scatter = f"%all-reduce-scatter.2 (p: f32[]) -> f32[] {{\n  ROOT %all-reduce.7 = {f'({pieces})' if n > 1 else pieces} all-reduce({given}), {CHIPS}, to_apply=%region_0.0\n}}"
    gather = f"%all-gather.2 (p: f32[]) -> f32[] {{\n  ROOT %all-reduce.8 = f32[512,4096]{{1,0}} all-reduce(%q), {CHIPS}, to_apply=%region_0.0\n}}"
    lines = [f"  %x = {kind}{ROWS} parameter(0)", f"  %s = {kind}[2048,8,128] fusion(%x), kind=kCustom, calls=%all-reduce-scatter.2", f"  ROOT %g = f32{ROWS} fusion(%s), kind=kCustom, calls=%all-gather.2"]
    return "\n".join(["HloModule step", reduction("region_0.0", [kind], ["add"]), scatter, gather, "ENTRY %main (x: f32[]) -> f32[] {", *lines, "}"])


def text(kinds: list[str], by: str = "add"):
    """A text with one `all_reduce` of an array of each kind, all by one reduction."""
    types = ", ".join(f"tensor<512x4096x{k}>" for k in kinds)
    given = ", ".join(f"%x{n}: tensor<512x4096x{k}>" for n, k in enumerate(kinds))
    names, results = ", ".join(f"%x{n}" for n in range(len(kinds))), ", ".join(f"%r#{n}" for n in range(len(kinds)))
    of = kinds[-1]
    return f"""module @summed attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 8 : i32}} {{
  func.func public @main({given}) -> ({types}) {{
    %r:{len(kinds)} = "stablehlo.all_reduce"({names}) <{{replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>}}> ({{
    ^bb0(%a: tensor<{of}>, %b: tensor<{of}>):
      %s = stablehlo.{by} %a, %b : tensor<{of}>
      stablehlo.return %s : tensor<{of}>
    }}) : ({types}) -> ({types})
    return {results} : {types}
  }}
}}
"""


class Program(unittest.TestCase):
    """Of a compiled program."""

    def whole(self, hlo: str) -> dict[str, int]:
        whole, pieces, joins = compiler._sums_of_the_program(hlo)
        self.assertEqual((dict(pieces), joins), ({}, 0))
        return dict(whole)

    def test_a_sum_alone(self):
        self.assertEqual(self.whole(joined(["bf16"], "add")), {f"bf16{ROWS}": 1})

    def test_one_reduction_holds_for_every_array(self):
        for n in (2, 3):
            with self.subTest(n):
                self.assertEqual(self.whole(joined(["bf16"] * n, "add")), {f"bf16{ROWS}": n})

    def test_each_array_has_its_own_type(self):
        """A sum in f32 beside one in bf16 is told as what it is, in either place."""
        for kinds in (["bf16", "f32"], ["f32", "bf16"]):
            for by in (["add"], ["add", "add"]):
                with self.subTest(kinds, reductions=len(by)):
                    self.assertEqual(self.whole(joined(kinds, *by)), {f"bf16{ROWS}": 1, f"f32{ROWS}": 1})

    def test_of_several_reductions_each_has_its_own_array(self):
        self.assertEqual(self.whole(joined(["bf16", "f32"], "add", "maximum")), {f"bf16{ROWS}": 1})
        self.assertEqual(self.whole(joined(["bf16", "f32"], "maximum", "add")), {f"f32{ROWS}": 1})
        self.assertEqual(self.whole(joined(["bf16", "bf16"], "maximum")), {})

    def test_whole_numbers_are_no_sum_of_floats(self):
        self.assertEqual(self.whole(joined(["u32", "u32"], "add")), {})

    def test_a_line_that_cannot_be_read_is_refused(self):
        good = joined(["bf16", "bf16"], "add")
        for old, new in ((", %x1)", ")"), ("to_apply=%region_0.0", "to_apply=%another"), ("to_apply=%region_0.0", ""), ("ROOT %r0", "%r0")):
            with self.subTest(old), self.assertRaisesRegex(Refused, "a reduction over the chips that this check cannot read: .*all-reduce"):
                self.assertIn(old, good)
                self.whole(good.replace(old, new))


class Text(unittest.TestCase):
    """Of a text; then of the two together."""

    def module(self, *args):
        self.enterContext(mlir.make_ir_context())
        return ir.Module.parse(text(*args))

    def test_each_array_of_one_all_reduce_counts(self):
        for n in (1, 2, 3):
            with self.subTest(n):
                self.assertEqual(dict(compiler._sums_of_the_text(self.module(["bf16"] * n))[0]), {"tensor<512x4096xbf16>": n})
        self.assertEqual(dict(compiler._sums_of_the_text(self.module(["bf16", "bf16"], "maximum"))[0]), {})

    def test_two_sums_in_f32_behind_one_all_reduce_are_refused(self):
        with self.assertRaisesRegex(Refused, "in another type than bf16, which v6e is asked for: 2 x tensor<512x4096xf32>"):
            compiler._sums_in_bf16(self.module(["f32", "f32"]), TARGETS["v6e-8"])

    def test_a_sum_in_f32_that_the_compiler_hides_beside_one_in_bf16_is_refused(self):
        module = self.module(["bf16", "bf16"])
        self.assertEqual(compiler._sums_whole(module, joined(["bf16", "bf16"], "add"), TARGETS["v6e-8"]), compiler.Sums(2, {}, 0))
        for kinds in (["bf16", "f32"], ["f32", "bf16"], ["bf16", "bf16", "f32"], ["bf16"]):
            with self.subTest(kinds), self.assertRaisesRegex(Refused, "the text has 2 sums of float parts over the chips"):
                compiler._sums_whole(module, joined(kinds, "add"), TARGETS["v6e-8"])

    def test_sums_that_the_compiler_takes_apart(self):
        """Allowed ones in f32 are told as taken apart; one in bf16 is refused, whatever its pieces are."""
        for n in (1, 2):
            whole, pieces, joins = compiler._sums_of_the_program(apart("f32", n))
            self.assertEqual((dict(whole), dict(pieces), joins), ({}, {"f32[2048,8,128]": n}, 2))
            self.assertEqual(compiler._sums_whole(self.module(["f32"] * n), apart("f32", n), TARGETS["v6e-8"]), compiler.Sums(0, {"tensor<512x4096xf32>": n}, n))
            for pieces in ("bf16", "f32"):
                with self.subTest(n, pieces=pieces), self.assertRaisesRegex(Refused, f"the text has {n} sums of float parts over the chips .* whole sums: none; gathers or scatters: 2"):
                    compiler._sums_whole(self.module(["bf16"] * n), apart(pieces, n), TARGETS["v6e-8"])


if __name__ == "__main__":
    unittest.main()
