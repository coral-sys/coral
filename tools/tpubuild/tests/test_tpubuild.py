"""Compiles for every target without a chip, and plants each fault that has to be refused, by its reason."""
import json
import pathlib
import re
import tempfile
import unittest
from unittest import mock

from tpubuild import calls, compiler, folder, manifest
from tpubuild.folder import Refused, envelope
from tpubuild.targets import TARGETS

STEP = """module @step attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = {n} : i32}} {{
  func.func public @main(%w: tensor<8x128xbf16>, %kept: tensor<8x128xbf16> {{tf.aliasing_output = {alias} : i32}}, %at: tensor<i32>) -> (tensor<8x128xbf16>, tensor<8x128xbf16>) {{
    %sum = "stablehlo.all_reduce"(%w) <{{replica_groups = dense<[{group}]> : tensor<1x{n}xi64>}}> ({{
    ^bb0(%x: tensor<bf16>, %y: tensor<bf16>):
      %s = stablehlo.add %x, %y : tensor<bf16>
      stablehlo.return %s : tensor<bf16>
    }}) : (tensor<8x128xbf16>) -> tensor<8x128xbf16>
    %zero = stablehlo.constant dense<0> : tensor<i32>
    %row = stablehlo.slice %sum [0:1, 0:128] : (tensor<8x128xbf16>) -> tensor<1x128xbf16>
    %new = stablehlo.dynamic_update_slice %kept, %row, %at, %zero : (tensor<8x128xbf16>, tensor<1x128xbf16>, tensor<i32>, tensor<i32>) -> tensor<8x128xbf16>
    return %new, %sum : tensor<8x128xbf16>, tensor<8x128xbf16>
  }}
}}
"""


def step(n=1, alias=0):
    return STEP.format(n=n, alias=alias, group=list(range(n)))


FOREIGN = """module @foreign attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} {{
  func.func public @main(%a: tensor<128x256xf32>, %b: tensor<128x256xf32>) -> tensor<128x256xf32> {{
    %0 = stablehlo.add %a, %b : tensor<128x256xf32>
    %1 = func.call @{name}(%0, %b) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
    %2 = func.call @{name}(%1, %0) : (tensor<128x256xf32>, tensor<128x256xf32>) -> tensor<128x256xf32>
    return %2 : tensor<128x256xf32>
  }}
{body}}}
"""


class Constants(unittest.TestCase):
    """What a caller compares with its operator's words."""

    def test_each_kernel_says_its_numbers(self):
        rows = [row for _, row in calls.rows()]
        found = {}
        for row in rows:
            self.assertTrue(row["constants"], row["name"])
            found.setdefault(row["role"], set()).add(json.dumps(row["constants"]))
        said = {role: [json.loads(c) for c in sorted(some)] for role, some in found.items()}
        # Gemma's, whole and through its window, and then those with one key head: Llama's and Qwen's.
        gemma = [{"keys_before_values": [1, 1], "score_scale_squared": [1, 168], "window": [w, 1]} for w in (0, 1024)]
        self.assertEqual(said["attend_paged_read"], gemma + [{"score_scale_squared": [1, d]} for d in (128, 256)])

    def test_the_table_of_the_server_s_crate(self):
        """Each for the chips that its name says, each with its own bytes' digest; and none of them stands in both lists."""
        rows = json.loads((calls.SERVED / "calls.json").read_text())["calls"]
        self.assertEqual({row["generation"] for row in rows}, {"v5e", "v6e"})
        for row in rows:
            self.assertTrue(row["name"].endswith("_" + row["generation"]), row["name"])
        self.assertEqual({row["role"] for row in rows}, {"attend_latent_part", "attend_latent_read", "attend_paged", "attend_paged_read", "attend_runs_read", "experts_tiled"})
        table = (calls.CRATE / "src" / "calls" / "served.rs").read_text()
        self.assertEqual(table.count("include_str!"), len(rows))
        for row in rows:
            digest = manifest.sha256((calls.SERVED / row["file"]).read_bytes())
            self.assertIn(f'name: "{row["name"]}",\n        generation: Generation::{row["generation"].capitalize()},\n        sha256: [{", ".join(f"0x{b:02x}" for b in bytes.fromhex(digest))}],', table)
        self.assertEqual(len({row["name"] for _, row in calls.rows()}), len(calls.rows()))


class Case(unittest.TestCase):
    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.at = pathlib.Path(held.name)

    def text(self, text, name=None):
        path = self.at / f"{name or manifest.sha256(text.encode())}.mlir"
        path.write_text(text)
        return path

    def build(self, *texts, target="v5e-1"):
        return manifest.build(list(texts), target, self.at / "out")

    def refused(self, why, *texts, target="v5e-1"):
        with self.assertRaisesRegex(Refused, why):
            self.build(*texts, target=target)
        self.assertFalse((self.at / "out" / "manifest.json").exists())


class Builds(Case):
    def test_every_target(self):
        for name, target in TARGETS.items():
            with self.subTest(name):
                made, compiled = self.build(self.text(step(target.chips)), target=name)
                self.assertEqual(compiled, 1)
                self.assertEqual(manifest.verify(self.at / "out"), made)
                program = made["programs"][0]
                self.assertEqual(made["options"]["num_replicas"], target.chips)
                self.assertEqual([i["donated"] for i in program["inputs"]], [None, 0, None])
                self.assertEqual(program["inputs"][1], program["inputs"][1] | {"dtype": "bf16", "shape": [8, 128], "donated": 0})

    def test_a_pinned_kernel_without_a_region_of_fast_memory(self):
        """libtpu names none for the smallest kernel, which no server calls. test_regions builds pinned kernels in modules that JAX did not make."""
        kernels = calls.pinned()
        name = "scaled_sum_128x256_f32_v5e"
        text = FOREIGN.format(name=name, body=kernels[name])
        self.assertEqual(calls.check(text, kernels), [name])
        self.refused("names no region of fast memory", self.text(text))

    def test_a_pool_of_bits(self):
        """A kept array is one of integers: only they come back with the bits that nobody wrote."""
        text = step().replace("%kept: tensor<8x128xbf16>", "%kept: tensor<8x128xui16>").replace("-> (tensor<8x128xbf16>, tensor<8x128xbf16>) {", "-> (tensor<8x128xui16>, tensor<8x128xbf16>) {")
        text = text.replace("%new = stablehlo.dynamic_update_slice %kept, %row", "%bits = stablehlo.bitcast_convert %row : (tensor<1x128xbf16>) -> tensor<1x128xui16>\n    %new = stablehlo.dynamic_update_slice %kept, %bits")
        text = text.replace("(tensor<8x128xbf16>, tensor<1x128xbf16>, tensor<i32>, tensor<i32>) -> tensor<8x128xbf16>", "(tensor<8x128xui16>, tensor<1x128xui16>, tensor<i32>, tensor<i32>) -> tensor<8x128xui16>")
        text = text.replace("return %new, %sum : tensor<8x128xbf16>", "return %new, %sum : tensor<8x128xui16>")
        made, _ = self.build(self.text(text))
        self.assertEqual(made["programs"][0]["inputs"][1], made["programs"][0]["inputs"][1] | {"dtype": "ui16", "shape": [8, 128], "donated": 0})

    def test_a_second_copy_of_a_kept_array_shows(self):
        """One row is read out of 32 MB: as it lies, and sorted first, which needs the array again."""
        text = """module @m attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} {{
  func.func public @main(%kept: tensor<65536x256xf16>, %at: tensor<i32>) -> tensor<1x256xf16> {{
    {turn}
    %z = stablehlo.constant dense<0> : tensor<i32>
    %row = stablehlo.dynamic_slice %all, %at, %z, sizes = [1, 256] : (tensor<65536x256xf16>, tensor<i32>, tensor<i32>) -> tensor<1x256xf16>
    return %row : tensor<1x256xf16>
  }}
}}
"""
        plain = text.format(turn="%all = stablehlo.reshape %kept : (tensor<65536x256xf16>) -> tensor<65536x256xf16>")
        copied = text.format(turn="""%all = "stablehlo.sort"(%kept) <{dimension = 0 : i64, is_stable = true}> ({
    ^bb0(%x: tensor<f16>, %y: tensor<f16>):
      %less = stablehlo.compare LT, %x, %y : (tensor<f16>, tensor<f16>) -> tensor<i1>
      stablehlo.return %less : tensor<i1>
    }) : (tensor<65536x256xf16>) -> tensor<65536x256xf16>""")
        array = 65536 * 256 * 2
        a, b = (self.build(self.text(t))[0]["programs"][0] for t in (plain, copied))
        self.assertGreaterEqual(a["argument_bytes"], array)
        self.assertLess(a["temporary_bytes"], array // 8)
        self.assertGreaterEqual(b["temporary_bytes"], array)

    def test_many_texts_each_once(self):
        folder = self.at
        for rows in range(1, 9):
            self.text(step().replace("0:1,", f"0:{rows},").replace("1x128xbf16", f"{rows}x128xbf16"))
        extra = self.at / "again"
        extra.mkdir()
        first = sorted(folder.glob("*.mlir"))[0]
        (extra / first.name).write_bytes(first.read_bytes())
        made, compiled = self.build(folder, extra)
        self.assertEqual((len(made["programs"]), compiled), (8, 8))
        # A second build keeps them; into a folder whose program is gone none is built.
        self.assertEqual(self.build(folder), (made, 0))
        self.assertEqual(self.build(first)[1], 0)
        made, compiled = self.build(folder)
        self.assertEqual(compiled, 7)
        (self.at / "out" / made["programs"][3]["file"]).unlink()
        with self.assertRaisesRegex(Refused, r"\(8 such\): join, or build into a new folder"):
            self.build(folder)


    def test_by_name(self):
        one, two = self.text(step()), self.text(step().replace("0:1,", "1:2,"))
        names = self.at / "names"
        names.write_text(f"first {one.stem}\nother {two.stem}\nsame_as_first {one.stem}\n")
        out = self.at / "out"
        made, _ = manifest.build([one, two], "v5e-1", out, names=names)
        pins, _, entry = (out / "manifests" / "same_as_first.manifest").read_text().partition("\n")
        entry = json.loads(entry)
        self.assertEqual(pins, f"{one.stem} {entry['sha256']}")
        self.assertEqual((entry["text_sha256"], entry["mesh"], entry["format"]), (one.stem, "v5e-1", manifest.FORMAT))
        self.assertEqual((out / "objects" / "other.mlir").read_bytes(), two.read_bytes())
        lines = (out / "program-files").read_text().splitlines()
        self.assertEqual(lines, sorted(f"{p['file']} {p['sha256']}" for p in made["programs"]))
        for line in lines:
            file, digest = line.split(" ")
            self.assertEqual(manifest.sha256((out / file).read_bytes()), digest)
        self.assertRegex((out / "libtpu-files").read_text(), r"^libtpu\.so [0-9a-f]{64}\n$")


POOL = """module @pool attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%p: tensor<65536x256xui16> DONATED, %row: tensor<1x256xbf16>, %at: tensor<i32>, %to: tensor<i32>) -> RESULTS {
    %z = stablehlo.constant dense<0> : tensor<i32>
    %bits = stablehlo.bitcast_convert %row : (tensor<1x256xbf16>) -> tensor<1x256xui16>
BODY
  }
}
"""


def pool(body, results="(tensor<65536x256xui16>, tensor<1x256xui16>)", donated="{tf.aliasing_output = 0 : i32}"):
    text = POOL.replace("BODY", body).replace("RESULTS", results).replace("DONATED", donated)
    write = "stablehlo.dynamic_update_slice {}, {}, {}, %z : (tensor<65536x256x{t}>, tensor<1x256x{t}>, tensor<i32>, tensor<i32>) -> tensor<65536x256x{t}>"
    read = "stablehlo.dynamic_slice {}, {}, %z, sizes = [1, 256] : (tensor<65536x256x{t}>, tensor<i32>, tensor<i32>) -> tensor<1x256x{t}>"
    text = re.sub(r"write\((.*?), (.*?), (.*?), (\w+)\)", lambda m: write.format(m[1], m[2], m[3], t=m[4]), text)
    return re.sub(r"read\((.*?), (.*?), (\w+)\)", lambda m: read.format(m[1], m[2], t=m[3]), text)


class Pools(Case):
    """A pool of 32 MB, in place."""

    RETURN = "\n    return %new, %got : tensor<65536x256xui16>, tensor<1x256xui16>"

    def test_a_row_written_and_one_read(self):
        text = pool("    %new = write(%p, %bits, %at, ui16)\n    %got = read(%new, %to, ui16)" + self.RETURN)
        self.assertLess(self.build(self.text(text))[0]["programs"][0]["temporary_bytes"], 1 << 20)

    def test_a_cast_of_the_whole_pool(self):
        body = """    %n = stablehlo.bitcast_convert %p : (tensor<65536x256xui16>) -> tensor<65536x256xbf16>
    %w = write(%n, %row, %at, bf16)
    %new = stablehlo.bitcast_convert %w : (tensor<65536x256xbf16>) -> tensor<65536x256xui16>
    %got = read(%new, %to, ui16)"""
        self.refused("argument 0, a kept array, is cast as a whole", self.text(pool(body + self.RETURN)))

    def test_a_borrowed_array_is_not_judged(self):
        body = """    %flat = stablehlo.reshape %p : (tensor<65536x256xui16>) -> tensor<256x65536xui16>
    %n = stablehlo.bitcast_convert %flat : (tensor<256x65536xui16>) -> tensor<256x65536xbf16>
    %back = stablehlo.reshape %n : (tensor<256x65536xbf16>) -> tensor<65536x256xbf16>
    %got = read(%back, %to, bf16)
    return %got : tensor<1x256xbf16>"""
        # A weight or a step value stands so at a program's border: `ui16`, and cast as a whole.
        self.assertEqual(self.build(self.text(pool(body, "tensor<1x256xbf16>", "")))[1], 1)

    def test_a_pool_whose_old_value_is_used_again(self):
        body = """    %one = write(%p, %bits, %to, ui16)
    %far = stablehlo.dynamic_slice %one, %at, %z, sizes = [512, 256] : (tensor<65536x256xui16>, tensor<i32>, tensor<i32>) -> tensor<512x256xui16>
    %some = stablehlo.slice %far [511:512, 0:256] : (tensor<512x256xui16>) -> tensor<1x256xui16>
    %new = write(%p, %some, %at, ui16)
    %got = read(%new, %to, ui16)"""
        self.refused("argument 0, a kept array, is copied by the compiled program", self.text(pool(body + self.RETURN)))


    def test_no_program_is_taken_when_the_planted_copy_is_not_found(self):
        good = self.text(pool("    %new = write(%p, %bits, %at, ui16)\n    %got = read(%new, %to, ui16)" + self.RETURN))
        # A check that takes every operation for one in place.
        blind = compiler.IN_PLACE | compiler.COPIES | {"copy-done"}
        with mock.patch.object(compiler, "COPIES", frozenset()), mock.patch.object(compiler, "IN_PLACE", blind):
            with self.assertRaisesRegex(RuntimeError, "was not found"):
                self.build(good)

    def test_an_operation_that_the_check_does_not_know(self):
        body = """    %one = stablehlo.constant dense<1> : tensor<65536x256xui16>
    %new = stablehlo.xor %p, %one : tensor<65536x256xui16>
    %got = read(%new, %to, ui16)"""
        self.refused("which this check does not know", self.text(pool(body + self.RETURN)))

    def test_a_store_that_is_fetched_in_pieces(self):
        """An emitter's plain recurrent step for 512 rows: libtpu fetches the memory by four slices, joins them, and writes all back."""
        body = (pathlib.Path(__file__).parent / "planted" / "store_in_pieces.mlir").read_text()
        text = self.text(body)
        self.refused("argument 4, a kept array, is copied by the compiled program, 59244544 bytes in all", text)
        made = compiler.compile_text(body, TARGETS["v5e-1"], may_copy=True).copied
        self.assertEqual({i: (c.total, c.number, c.between) for i, c in made.items()}, {4: (2 * 113 * 4 * 128 * 128 * 4, 2, False)})

        # Told to leave its stores where they are, libtpu makes no copy of the same text.
        stays = compiler.compile_text(body, TARGETS["v5e-1"], stores_stay=True)
        self.assertEqual((stays.copied, stays.stay), ({}, (113 * 4 * 128 * 128 * 4,)))
        # Planted: another size is given than the store has. The check refuses the copies as before.
        real = compiler.laid_bytes
        with mock.patch.object(compiler, "laid_bytes", lambda *a: real(*a) + 1024):
            with self.assertRaisesRegex(Refused, "argument 4, a kept array, is copied by the compiled program"):
                compiler.compile_text(body, TARGETS["v5e-1"], stores_stay=True)

    def test_an_array_that_is_written_anew_as_a_whole(self):
        """Gemma 3's picture rows: every place gets a new number and the old ones are not read, so there is nothing to copy."""
        body = """    %new = stablehlo.broadcast_in_dim %bits, dims = [0, 1] : (tensor<1x256xui16>) -> tensor<65536x256xui16>
    %got = read(%new, %to, ui16)"""
        self.assertEqual(compiler.compile_text(pool(body + self.RETURN), TARGETS["v6e-1"]).copied, {})

    def test_a_pool_whose_rows_are_cut_in_two(self):
        """Rows of 64 numbers lie otherwise than rows of 256: the pool is laid anew for the store and laid back behind it, and no operation called a copy says so."""
        body = """    %flat = stablehlo.reshape %p : (tensor<65536x256xui16>) -> tensor<262144x64xui16>
    %piece = stablehlo.slice %bits [0:1, 0:64] : (tensor<1x256xui16>) -> tensor<1x64xui16>
    %w = stablehlo.dynamic_update_slice %flat, %piece, %at, %z : (tensor<262144x64xui16>, tensor<1x64xui16>, tensor<i32>, tensor<i32>) -> tensor<262144x64xui16>
    %new = stablehlo.reshape %w : (tensor<262144x64xui16>) -> tensor<65536x256xui16>
    %got = read(%new, %to, ui16)"""
        text = pool(body + self.RETURN)
        for stay in (False, True):
            with self.subTest(stores_stay=stay), self.assertRaisesRegex(Refused, "argument 0, a kept array, is copied by the compiled program"):
                compiler.compile_text(text, TARGETS["v6e-1"], stores_stay=stay)

    def test_the_bytes_that_an_array_takes(self):
        for dtype, shape, layout, wanted in (
            ("ui8", (5600, 1, 128), "{2,0,1:T(32,128)(4,1)}", 716_800),
            ("bf16", (155, 64, 128), "{2,1,0:T(8,128)(2,1)}", 2_539_520),
            ("f32", (3, 9, 100), "{2,1,0:T(8,128)}", 3 * 16 * 128 * 4),
            ("i32", (33,), "{0:T(128)}", 512),
            ("f32", (), "{:T(128)}", 4),
        ):
            with self.subTest(layout, shape=shape):
                self.assertEqual(compiler.laid_bytes(compiler.Value(dtype, shape), layout), wanted)
        with self.assertRaisesRegex(RuntimeError, "in another form"):
            compiler.laid_bytes(compiler.Value("f32", (8,)), "{0:X(128)}")

    def test_a_text_whose_stores_stay_has_to_be_there(self):
        good = self.text(pool("    %new = write(%p, %bits, %at, ui16)\n    %got = read(%new, %to, ui16)" + self.RETURN))
        with self.assertRaisesRegex(Refused, "not among the texts"):
            manifest.build([good], "v5e-1", self.at / "stay", stores_stay=["0" * 64])
        made, _ = manifest.build([good], "v5e-1", self.at / "stay", stores_stay=[good.stem])
        self.assertEqual([p["stores_stay"] for p in made["programs"]], [[65536 * 256 * 2]])
        self.assertEqual([p["stores_stay"] for p in self.build(good)[0]["programs"]], [None])

    def judged(self, dtype, shape, *lines):
        """What the check says of a kept array and these lines of a compiled program, as libtpu writes them. `T` stands for its type in the main memory, `F` in the fast one."""
        short, sides = {"ui16": "u16", "bf16": "bf16"}[dtype], ",".join(map(str, shape))
        main = f"{short}[{sides}]{{3,2,1,0:T(8,128)(2,1)}}"
        text = "\n".join([f"ENTRY %main (a: T) -> T {{", "  %a = T parameter(0)", *(f"  {x}" for x in lines), "}"])
        text = re.sub(r"\bF\b", main.replace("}", "S(1)}"), re.sub(r"\bT\b(?!\()", main, text))
        value = compiler.Value(dtype, shape)
        compiler._no_copy(text, compiler.Signature((value,), (value,), {0: 0}))
        return compiler.moved(text, compiler.Signature((value,), (value,), {0: 0}))[0]

    #: A store that is fetched whole into the fast memory, changed there, and written back.
    FETCHED = (
        "%in = (F, T, u32[]{:S(2)}) copy-start(%a)", "%there = F copy-done(%in)", "%new = F scatter(%there, %at, %rows)",
        "%out = (T, F, u32[]{:S(2)}) copy-start(%new)", "ROOT %back = T copy-done(%out)",
    )

    def test_a_small_store_through_the_fast_memory(self):
        """A store of kept inputs as small as a step with places for 256 requests has."""
        made = self.judged("ui16", (512, 3, 8, 128), *self.FETCHED)
        self.assertEqual((made.total, made.number, made.between), (2 * 3_145_728, 2, True))
        plain = [x.replace("(F, T, u32[]{:S(2)}) copy-start", "F copy").replace("(T, F, u32[]{:S(2)}) copy-start", "T copy") for x in self.FETCHED]
        plain = [plain[0], plain[2].replace("%there", "%in"), plain[3].replace("%out", "ROOT %out")]
        self.assertEqual(self.judged("ui16", (512, 3, 8, 128), *plain).number, 2)

    def test_the_copies_that_stay_refused(self):
        largest = (compiler.FEW // 2 // (3 * 8 * 128) + 1, 3, 8, 128)
        self.assertEqual(self.judged("ui16", (8192, 1, 8, 128), *self.FETCHED).total, 2 * compiler.FEW)  # just the limit
        aside = "%second = T copy(%a)", "ROOT %new = T scatter(%second, %at, %rows)"
        aside_started = "%s = (T, T, u32[]{:S(2)}) copy-start(%a)", "%d = T copy-done(%s)", "ROOT %new = T scatter(%d, %at, %rows)"
        for why, dtype, shape, lines in (
            ("it has over 16777216 bytes", "ui16", largest, self.FETCHED),
            ("it has no whole numbers", "bf16", (512, 3, 8, 128), self.FETCHED),
            ("not each copy brings it whole", "ui16", (512, 3, 8, 128), aside),  # a second one in the main memory
            ("not each copy brings it whole", "ui16", (512, 3, 8, 128), aside_started),
            ("not each copy brings it whole", "ui16", (512, 3, 8, 128), (*self.FETCHED[:4], "%b = T copy-done(%out)", "ROOT %c = T copy(%b)")),  # one good pair, and one aside
        ):
            with self.subTest(why, lines=lines[0]), self.assertRaisesRegex(Refused, f"a kept array, is copied by the compiled program.*{why}"):
                self.judged(dtype, shape, *lines)

    def test_rows_that_are_read_in_the_background(self):
        """DeepSeek-V2-Lite's store of 2,048 rows: libtpu hands the pool to the gather where it begins, and the pool goes on as it is. One that gives an array as long as the pool makes a second one."""
        pool = "u16[65536,256]{1,0}"
        text = """HloModule m
%set (a: u16[], b: u16[]) -> u16[] {{
  %a = u16[] parameter(0)
  ROOT %b = u16[] parameter(1)
}}

ENTRY %main (p: u16[65536,256], at: s32[8]) -> (u16[65536,256]) {{
  %p = {pool} parameter(0)
  %at = s32[8]{{0}} parameter(1)
  %read.start = (({pool}, s32[8]{{0}}), {got}, (s32[4]{{0}})) custom-call-start(%p, %at), custom_call_target="GatherOffload"
  %read.update = (({pool}, s32[8]{{0}}), {got}, (s32[4]{{0}})) custom-call-update(%read.start)
  %read.done = {got} custom-call-done(%read.update)
  %rows = u16[8,256]{{1,0}} slice(%read.done)
  %new = {pool} scatter(%p, %at, %rows), to_apply=%set
  ROOT %all = ({pool}) tuple(%new)
}}
"""
        value = compiler.Value("ui16", (65536, 256))
        signature = compiler.Signature((value, compiler.Value("i32", (8,))), (value,), {0: 0})
        self.assertEqual(compiler.moved(text.format(pool=pool, got="u16[8,256]{1,0}"), signature), {})
        # planted: it gives as many numbers as the pool has
        self.assertEqual(compiler.moved(text.format(pool=pool, got=pool), signature)[0].number, 1)

    def test_rows_that_another_unit_of_the_chip_gathers(self):
        """V4's raw rows, 32 rows a step: libtpu starts the gather, feeds it the store, and takes the rows later. Lines as it writes them, the marks cut."""
        gather = lambda rows: (
            "%begun = ((), (), (s32[9]{0:T(1)S(11)}, s32[0]{0})) custom-call-start()",
            f"%fed = ((T, s32[40]{{0:T(128)}}), u16[{rows}]{{3,2,1,0:T(8,128)(2,1)}}, (s32[9]{{0:T(1)S(11)}}, s32[0]{{0}})) custom-call-update(%begun, %a, %at), output_to_operand_aliasing={{{{2,0}}: (0, {{2,0}})}}",
            f"%rows = u16[{rows}]{{3,2,1,0:T(8,128)(2,1)}} custom-call-done(%fed)",
        )
        store = "ROOT %new = T scatter(%a, %at, %rows)"
        text = lambda *lines: self.judged("ui16", (8192, 3, 8, 128), *lines)
        with self.assertRaises(KeyError):  # nothing of it is copied, so it is not named
            text(*gather("40,3,8,128"), store)
        copied = "a kept array, is copied by the compiled program"
        with self.assertRaisesRegex(Refused, copied):  # planted: it gives as many rows as the store has
            text(*gather("8192,3,8,128"), store)
        with self.assertRaisesRegex(Refused, copied):  # planted: its rows are joined to a second store, which is then given back
            text(*gather("4096,3,8,128"), "ROOT %new = T concatenate(%rows, %rows)")
        with self.assertRaisesRegex(RuntimeError, "in another form"):
            text(gather("40,3,8,128")[0], "%fed = (T, s32[9]{0:T(1)S(11)}) custom-call-update(%begun, %a, %at)", store)

    def test_an_array_that_is_lost_on_the_way(self):
        good = self.text(pool("    %new = write(%p, %bits, %at, ui16)\n    %got = read(%new, %to, ui16)" + self.RETURN))
        with mock.patch.object(compiler, "prove_no_copy"), mock.patch.object(manifest, "prove_no_copy"):
            real = compiler._entry
            strange = lambda hlo: real(hlo.replace(" dynamic-update-slice(", " made-anew(%nobody), of=("))
            with mock.patch.object(compiler, "_entry", strange):
                self.refused("is lost on its way to result 0", good)

    def test_an_array_whose_storage_alone_is_taken(self):
        """The picture encoder writes the whole store of the kept picture and reads nothing of it. One number read, and it is followed again."""
        new = """    %seen = stablehlo.reshape %p : (tensor<65536x256xui16>) -> tensor<16777216xui16>
    %new = stablehlo.broadcast_in_dim %bits, dims = [0, 1] : (tensor<1x256xui16>) -> tensor<65536x256xui16>
"""
        self.refused("is lost on its way to result 0", self.text(pool(new + "    %got = read(%p, %to, ui16)" + self.RETURN)))
        made, _ = self.build(self.text(pool(new + "    %got = read(%new, %to, ui16)" + self.RETURN)))
        self.assertEqual(made["programs"][0]["copied_bytes"], {})

    def test_the_copy_check_alone_finds_the_outer_cast(self):
        """libtpu counts no temporary memory for it, since the second pool lies in the chip's fast memory."""
        body = """    %n = stablehlo.bitcast_convert %p : (tensor<65536x256xui16>) -> tensor<65536x256xbf16>
    %w = write(%n, %row, %at, bf16)
    %new = stablehlo.bitcast_convert %w : (tensor<65536x256xbf16>) -> tensor<65536x256xui16>
    %got = read(%new, %to, ui16)"""
        with mock.patch.object(compiler, "_no_whole_cast", lambda *_: None):
            self.refused("argument 0, a kept array, is copied by the compiled program", self.text(pool(body + self.RETURN)))


LAYER = """  func.func private @{name}(%x: tensor<{rows}x1024xbf16>, %w: tensor<1024x4096xbf16>, %row: tensor<{rows}x4096xbf16>) -> tensor<{rows}x4096xbf16> {{
    %part = "stablehlo.dot_general"(%x, %w) <{{dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>}}> : (tensor<{rows}x1024xbf16>, tensor<1024x4096xbf16>) -> tensor<{rows}x4096x{kind}>
    %sum = "stablehlo.all_reduce"(%part) <{{replica_groups = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>}}> ({{
    ^bb0(%a: tensor<{kind}>, %b: tensor<{kind}>):
      %s = stablehlo.{by} %a, %b : tensor<{kind}>
      stablehlo.return %s : tensor<{kind}>
    }}) : (tensor<{rows}x4096x{kind}>) -> tensor<{rows}x4096x{kind}>
    {barrier}
    %wide = stablehlo.convert %{takes} : (tensor<{rows}x4096x{kind}>) -> tensor<{rows}x4096xf32>
    %r = stablehlo.convert %row : (tensor<{rows}x4096xbf16>) -> tensor<{rows}x4096xf32>
    %added = stablehlo.add %wide, %r : tensor<{rows}x4096xf32>
    %new = stablehlo.convert %added : (tensor<{rows}x4096xf32>) -> tensor<{rows}x4096xbf16>
    return %new : tensor<{rows}x4096xbf16>
  }}
"""
LAYERS = """module @summed attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 8 : i32}} {{
{functions}  func.func public @main(%x: tensor<{rows}x1024xbf16>, %w: tensor<1024x4096xbf16>, %v: tensor<1024x4096xbf16>, %row: tensor<{rows}x4096xbf16>) -> tensor<{rows}x4096xbf16> {{
    %0 = func.call @{first}(%x, %w, %row) : (tensor<{rows}x1024xbf16>, tensor<1024x4096xbf16>, tensor<{rows}x4096xbf16>) -> tensor<{rows}x4096xbf16>
    %1 = func.call @{second}(%x, %v, %0) : (tensor<{rows}x1024xbf16>, tensor<1024x4096xbf16>, tensor<{rows}x4096xbf16>) -> tensor<{rows}x4096xbf16>
    return %1 : tensor<{rows}x4096xbf16>
  }}
}}
"""


def summed(*layers, rows=512):
    """Two layers that each add the eight chips' parts of a product to a row. A layer is (type, whether a barrier stands on the sum) or (.., .., what
    the reduction does); one alone is a function that is called twice."""
    layers = layers or (("bf16", True),)
    functions = ""
    for n, (kind, whole, *by) in enumerate(layers):
        barrier = f"%whole = stablehlo.optimization_barrier %sum : tensor<{rows}x4096x{kind}>" if whole else ""
        functions += LAYER.format(name=f"layer{n}", kind=kind, rows=rows, by=(by or ["add"])[0], barrier=barrier, takes="whole" if whole else "sum")
    return LAYERS.format(functions=functions, rows=rows, first="layer0", second=f"layer{len(layers) - 1}")


class Sums(Case):
    """For v6e the chips' parts are added in bf16, all rows in one step."""

    IN_F32 = r"in another type than bf16, which v6e is asked for: {} x tensor<512x4096xf32>"

    def sums(self, *texts, target="v6e-8", wide=()):
        made, _ = manifest.build(list(texts), target, self.at / ("out" if target == "v6e-8" else target), wide_sums=[t.stem for t in wide])
        return {p["text_sha256"]: (p["whole_sums"], p["wide_sums"], p["wide_sums_apart"]) for p in made["programs"]}

    def test_whole_sums_are_counted(self):
        text = self.text(summed())
        for target, count in (("v6e-8", 2), ("v5e-8", None)):
            with self.subTest(target):
                self.assertEqual(self.sums(text, target=target), {text.stem: (count, {}, 0)})

    def test_a_sum_without_its_barrier(self):
        """At 512 rows libtpu takes it apart, and gathers the pieces in f32."""
        why = r"the text has 2 sums of float parts over the chips \(2 x tensor<512x4096xbf16>\) and 0 gathers or scatters; the compiled program has whole sums: none; gathers or scatters: [1-9]"
        self.refused(why, self.text(summed(("bf16", False))), target="v6e-8")

    def test_a_sum_in_f32(self):
        for whole in (True, False):
            with self.subTest(whole):
                self.refused(self.IN_F32.format(2), self.text(summed(("f32", whole))), target="v6e-8")

    def test_the_largest_of_the_chips_numbers_is_no_sum(self):
        for layer in (("f32", True, "maximum"), ("bf16", True, "maximum")):
            with self.subTest(layer):
                text = self.text(summed(layer, ("bf16", True)))
                self.assertEqual(self.sums(text)[text.stem], (1, {}, 0))

    def test_of_v5e_nothing_is_asked(self):
        texts = [self.text(summed(("f32", False))), self.text(summed(("bf16", False)))]
        self.assertEqual(set(map(str, self.sums(*texts, target="v5e-8").values())), {"(None, {}, 0)"})

    def test_an_allowance_is_for_one_text(self):
        """Two texts with the same sum in f32: the one that is named is built, the other one is refused, alone and beside it."""
        named, other = self.text(summed(("f32", True))), self.text(summed(("f32", True), ("f32", True)))
        for texts in ([other], [named, other]):
            with self.subTest(len(texts)), self.assertRaisesRegex(Refused, f"{other.stem}: .*{self.IN_F32.format(2)}"):
                self.sums(*texts, wide=[named] if named in texts else [])
        self.assertEqual(self.sums(named, wide=[named]), {named.stem: (0, {"tensor<512x4096xf32>": 2}, 0)})
        # The allowance is this build's: without it the program is neither kept nor made anew.
        with self.assertRaisesRegex(Refused, f"^{named.stem}: .* has a program for this text"):
            self.sums(named)
        with self.assertRaisesRegex(Refused, "in another type than bf16, but not among the texts"):
            manifest.build([named], "v6e-8", self.at / "out", wide_sums=["0" * 64])

    def test_an_allowed_sum_without_its_barrier_is_told(self):
        """libtpu joins the two in f32 into one all-reduce and leaves them whole. Sums that it takes apart are asked in `test_sums`."""
        text = self.text(summed(("f32", False)))
        self.assertEqual(self.sums(text, wide=[text]), {text.stem: (0, {"tensor<512x4096xf32>": 2}, 0)})

    def test_the_sums_in_bf16_of_a_named_text_have_to_be_whole(self):
        good, bad = (self.text(summed(("f32", True), ("bf16", whole))) for whole in (True, False))
        self.assertEqual(self.sums(good, wide=[good])[good.stem], (1, {"tensor<512x4096xf32>": 1}, 0))
        with self.assertRaisesRegex(Refused, "the text has 2 sums of float parts over the chips"):
            self.sums(bad, wide=[bad])

    def test_no_build_replaces_a_program(self):
        text, at = self.text(summed()), self.at / "out" / "manifest.json"
        self.assertEqual([self.build(text, target="v6e-8")[1] for _ in range(2)], [1, 0])
        for question in ("whole_sums", "clear_calls", "copied_bytes"):
            made = json.loads(at.read_text())
            del made["programs"][0][question]
            at.write_text(json.dumps(made))
            with self.subTest(question):
                before = {f: f.read_bytes() for f in (self.at / "out").rglob("*") if f.is_file()}
                with self.assertRaisesRegex(Refused, f"^{text.stem}: .* has a program for this text.*: join, or build into a new folder"):
                    self.build(text, target="v6e-8")
                self.assertEqual({f: f.read_bytes() for f in (self.at / "out").rglob("*") if f.is_file()}, before)
                # Planted: without the refusal the file is replaced, by one with other bytes.
                with mock.patch.object(manifest, "_never_replaced", lambda *_: None):
                    self.assertEqual(self.build(text, target="v6e-8")[1], 1)
                self.assertNotEqual(json.loads(at.read_text())["programs"][0]["sha256"], made["programs"][0]["sha256"])
        at.write_text("{")
        with self.assertRaisesRegex(Refused, "cannot be read: build into a new folder"):
            self.build(text, target="v6e-8")

    def test_an_older_program_that_copies_nothing_keeps_its_file(self):
        text, at = self.text(summed()), self.at / "out" / "manifest.json"
        before = self.build(text, target="v6e-8")[0]["programs"][0]["sha256"]
        made = json.loads(at.read_text())
        del made["programs"][0]["copies"]
        at.write_text(json.dumps(made))
        now, compiled = self.build(text, target="v6e-8")
        self.assertEqual((compiled, now["programs"][0]["sha256"]), (0, before))
        made["programs"][0]["copied_bytes"] = {"1": 9_437_184}  # an exception of an older build is not taken over
        at.write_text(json.dumps(made))
        with self.assertRaisesRegex(Refused, "has a program for this text"):
            self.build(text, target="v6e-8")


class Joins(Case):
    """A new folder that keeps the compiled files of an older one wherever the text is the same."""

    def test_only_a_changed_text_gets_new_bytes(self):
        one, two, three = (self.text(step().replace("0:1,", f"{r}:{r + 1},")) for r in range(3))
        old, new = self.at / "old", self.at / "new"
        for made, texts in ((old, (one, two)), (new, (two, three))):
            names = self.at / f"{made.name}-names"
            names.write_text("".join(f"n{i} {t.stem}\n" for i, t in enumerate(texts)))
            manifest.build(list(texts), "v5e-1", made, names=names)
        texts, names = self.at / "wanted", self.at / "names"
        texts.mkdir()
        for t in (two, three):
            (texts / t.name).write_bytes(t.read_bytes())
        names.write_text(f"a {two.stem}\nb {three.stem}\n")
        joined, kept = folder.join(old, new, names, texts, self.at / "joined")
        self.assertEqual((len(joined["programs"]), kept), (2, 1))
        files = {n: {p["text_sha256"]: p["sha256"] for p in folder.verify(self.at / n)["programs"]} for n in ("old", "new", "joined")}
        self.assertEqual(files["joined"], {two.stem: files["old"][two.stem], three.stem: files["new"][three.stem]})
        self.assertNotEqual(files["old"][two.stem], files["new"][two.stem])
        self.assertEqual((self.at / "joined" / "manifests" / "a.manifest").read_text().split()[:2], [two.stem, files["old"][two.stem]])
        with self.assertRaisesRegex(Refused, "there already"):
            folder.join(old, new, names, texts, self.at / "joined")
        (new / "libtpu-files").write_text(f"libtpu.so {'0' * 64}\n")
        with self.assertRaisesRegex(Refused, "two files libtpu.so"):
            folder.join(old, new, names, texts, self.at / "again")


class Refuses(Case):
    def test_names_and_texts_that_do_not_match(self):
        text = self.text(step())
        for lines, why in (
            (f"a {'0' * 64}\n", "not among the texts"),
            (f"a {text.stem}\na {text.stem}\n", "no new name"),
            (f"../a {text.stem}\n", "no new name"),
            ("", "1 texts have no name"),
        ):
            names = self.at / "names"
            names.write_text(lines)
            with self.subTest(why), self.assertRaisesRegex(Refused, why):
                manifest.build([text], "v5e-1", self.at / "out", names=names)

    def test_a_text_changed_after_it_was_named(self):
        path = self.text(step())
        path.write_text(path.read_text().replace("[0:1, 0:128]", "[1:2, 0:128]"))
        self.refused("not the one that its name pins", path)

    def test_a_program_or_text_changed_after_the_build(self):
        made = self.build(self.text(step()))[0]["programs"][0]
        for file, why in ((made["file"], "program is not the pinned"), (f"texts/{made['text_sha256']}.mlir", "text is not the pinned")):
            path = self.at / "out" / file
            whole = path.read_bytes()
            path.write_bytes(whole[:-9] + bytes([whole[-9] ^ 1]) + whole[-8:])
            with self.subTest(file), self.assertRaisesRegex(Refused, why):
                manifest.verify(self.at / "out")
            path.write_bytes(whole)
        manifest.verify(self.at / "out")

    def test_a_program_in_jax_s_envelope(self):
        made = self.build(self.text(step()))[0]
        out, entry = self.at / "out", made["programs"][0]
        raw = (out / entry["file"]).read_bytes()
        self.assertEqual(envelope(raw), 0)
        header = b"\x0a\x09pjrt_ifrt" + bytes(200)
        wrapped = bytes([len(header) & 0x7F | 0x80, len(header) >> 7]) + header + raw
        self.assertEqual(wrapped[envelope(wrapped):], raw)
        # Its pins are right, so that only the envelope is wrong.
        entry["sha256"] = manifest.sha256(wrapped)
        entry["file"] = f"programs/{entry['sha256']}.pjrt"
        (out / entry["file"]).write_bytes(wrapped)
        (out / "manifest.json").write_text(json.dumps(made))
        with self.assertRaisesRegex(Refused, "envelope is still around"):
            manifest.verify(out)

    def test_an_argument_that_lies_otherwise_than_the_host_s_arrays(self):
        """One text with a layout of its own for the weight. libtpu takes it, and would take the host's array for it without a word."""
        text = step().replace("%w: tensor<8x128xbf16>", '%w: tensor<8x128xbf16> {mhlo.layout_mode = "{0,1}"}')
        self.refused("attribute mhlo.layout_mode", self.text(text))
        with mock.patch.object(compiler, "ATTRIBUTES", compiler.ATTRIBUTES | {"mhlo.layout_mode"}):
            self.refused(r"argument 0, bf16\[8, 128\], lies as \{0,1.* and an array from the host as \{1,0", self.text(text))

    def test_one_shape_that_lies_in_two_ways(self):
        made = self.build(self.text(step()), self.text(step().replace("0:1,", "1:2,")))[0]
        self.assertTrue(all("T(" in row["layout"] for row in made["programs"][0]["inputs"][:2]))
        made["programs"][1]["inputs"][0]["layout"] = "{0,1:T(8,128)(2,1)}"
        with self.assertRaisesRegex(Refused, r"bf16\[8, 128\] lies as"):
            folder.one_layout_a_shape(made["programs"])
        # In a folder the program's own file already says that the manifest is wrong.
        (self.at / "out" / "manifest.json").write_text(json.dumps(made))
        with self.assertRaisesRegex(Refused, r"argument 0 is bf16\[8, 128\] lying as \{1,0.* in the program's file, and by the manifest .* lying as \{0,1"):
            manifest.verify(self.at / "out")

    def test_another_number_of_chips(self):
        self.refused("mhlo.num_replicas is 1", self.text(step(1)), target="v5e-4")

    def test_a_sharding(self):
        text = step().replace("%w: tensor<8x128xbf16>", '%w: tensor<8x128xbf16> {mhlo.sharding = "{replicated}"}')
        self.refused("attribute mhlo.sharding", self.text(text))

    def test_storage_given_to_another_type(self):
        self.refused("gives its storage to result 1", self.text(step(alias=1).replace("%kept, %row", "%sum, %row").replace(
            "return %new, %sum : tensor<8x128xbf16>, tensor<8x128xbf16>", "return %new, %at : tensor<8x128xbf16>, tensor<i32>").replace(
            "(tensor<8x128xbf16>, tensor<8x128xbf16>) {", "(tensor<8x128xbf16>, tensor<i32>) {")))

    def test_no_text(self):
        self.refused("no text", self.at)

    def test_a_kernel_that_is_not_pinned(self):
        name = "scaled_sum_128x256_f32_v5e"
        body = calls.pinned()[name]
        text = FOREIGN.format(name=name, body=body.replace("TUz", "TUy", 1))
        self.refused("in no pinned kernel", self.text(text))

    def test_no_stablehlo(self):
        self.refused("no StableHLO", self.text("module {"))

    def test_a_pinned_text_that_changed(self):
        copied = self.at / "calls"
        copied.mkdir()
        for file in calls.FOLDER.iterdir():
            (copied / file.name).write_bytes(file.read_bytes())
        self.assertTrue(calls.pinned(copied))
        next(copied.glob("*.mlir")).write_text("func.func private @x()\n")
        with self.assertRaisesRegex(Refused, "not the pinned one"):
            calls.pinned(copied)


if __name__ == "__main__":
    unittest.main()
