"""Nothing else lies in a pinned kernel's fast memory while it runs, or the program is refused."""
import pathlib
import re
import tempfile
import unittest
from unittest import mock

from tpubuild import calls, compiler, regions
from tpubuild.folder import Refused
from tpubuild.targets import TARGETS

ORDER = """HloLiveRange (max 9):
  InstructionSequence:
    0:table
    1:both
    2:first
    3:kernel
    4:last
  BufferLiveRange:
    both{}:1-4
    both{0}:1-4
    both{1}:1-2
    turned{}:2-2
    kernel{}:3-4
  Live ranges at 3 (peak):
    both{1}: 512 bytes
"""
PLAN = """BufferAssignment:
allocation 0: size 9, page 0, parameter 0:
 value: <1 table @0> (size=512,offset=4096): f32[128]{0}
allocation 1: size 9, color 1, page 0, preallocated-temp:
 value: <2 both{0} @0> (size=512,offset=%d): f32[128]{0:T(128)S(1)}
 value: <3 both{1} @0> (size=512,offset=4096): f32[128]{0:T(128)S(1)}
 value: <4 turned @0> (size=512,offset=4096): f32[128]{0:T(128)S(1)}
"""
PROGRAM = """ENTRY %main () -> f32[128] {
  %table = f32[128]{0} parameter(0)
  %kernel = f32[128]{0} custom-call(%table), custom_call_target="tpu_custom_call", frontend_attributes={kernel_metadata={
}}, backend_config={"scoped_memory_configs":[{"memory_space":"1","offset":"4096","size":"8192"}]}
}
"""


def files(plan: str, program: str = PROGRAM, order: str = ORDER) -> tuple[str, str, str]:
    return program, plan, order


def module(name: str) -> str:
    text = calls.pinned()[name].replace(f"func.func private @{name}", "func.func public @main")
    return f"module @m attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} {{\n{text}}}\n"


class Regions(unittest.TestCase):
    def test_the_parts_of_a_result_have_their_own_lives(self):
        """`both{1}` and `turned` lie in the region and are dead by then, though `both{0}` lives on."""
        self.assertEqual(regions.check(*files(PLAN % 12288), 1), 1)
        with self.assertRaisesRegex(Refused, r"both\{0\} lies in the fast memory at 12287 to 12799 while kernel runs, which has 4096 to 12288"):
            regions.check(*files(PLAN % 12287), 1)
        with self.assertRaisesRegex(Refused, r"both\{0\}"):
            regions.check(*files(PLAN % 3585), 1)
        self.assertEqual(regions.check(*files(PLAN % 3584), 1), 1)

    def test_a_plan_in_another_form_is_no_yes(self):
        region = '{"memory_space":"1","offset":"4096","size":"8192"}'
        for plan, program, order in (
            (PLAN % 0, PROGRAM.replace("scoped_memory_configs", "regions"), ORDER),
            (PLAN % 0, PROGRAM.replace(region, region.replace('"offset"', '"at"')), ORDER),
            (PLAN % 0, PROGRAM.replace(region, f"{region},{region}"), ORDER),
            (PLAN % 0, PROGRAM, ORDER.replace("    both{0}:1-4\n", "")),
            (PLAN % 0, PROGRAM, ORDER.replace("3:kernel", "3:other")),
            (PLAN.replace(" value: <4", " value:  <4") % 0, PROGRAM, ORDER),  # an array that would be passed over
            (PLAN.replace(" value: <2", "  value: <2") % 0, PROGRAM, ORDER),
        ):
            with self.assertRaises(RuntimeError):
                regions.check(program, plan, order, 1)
        with tempfile.TemporaryDirectory() as empty, self.assertRaises(RuntimeError):
            regions.files(pathlib.Path(empty))
        with self.assertRaisesRegex(Refused, "kernel: libtpu names no region"):
            regions.check(*files(PLAN % 4096, PROGRAM.replace(region, "")), 1)

    def test_a_call_that_is_not_found_is_no_yes(self):
        """The compiled program has another number of calls than the text: one is gone, or libtpu names it otherwise."""
        renamed = PROGRAM.replace("tpu_custom_call", "another_call")
        for program, wanted, found in ((PROGRAM, 2, 1), (PROGRAM, 0, 1), (renamed, 1, 0)):
            with self.subTest(wanted), self.assertRaisesRegex(Refused, f"the text makes {wanted} calls of pinned kernels, and in the compiled program {found} are found"):
                regions.check(*files(PLAN % 12288, program), wanted)
        self.assertEqual(regions.check(*files(PLAN % 12288, renamed), 0), 0)

    def test_a_function_that_is_called_twice_counts_twice(self):
        name = next(n for n in sorted(calls.pinned()) if n.startswith("attend_paged_read") and "r32" in n and n.endswith("_v6e"))
        text = calls.pinned()[name]
        types = re.findall(r"tensor<[^>]*>", re.search(r"\((.*?)\) -> ", text)[1])
        given = ", ".join(f"%b{i}" for i in range(1, len(types)))
        call = lambda q: f"func.call @{name}({q}, {given}) : ({', '.join(types)}) -> {types[0]}"
        twice = "\n".join([
            "module @m attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {",
            f"func.func public @main({', '.join(f'%b{i}: {t}' for i, t in enumerate(types))}) -> {types[0]} {{",
            f"  %x = {call('%b0')}", f"  %y = {call('%x')}", f"  return %y : {types[0]}", "}", text + "}"])
        made = compiler.compile_text(twice, TARGETS["v6e-1"], casts=False, may_copy=True)
        self.assertEqual(made.clear, 4)
        for n in (1, 4):
            hidden = made.plan[0].replace("tpu_custom_call", "another_call", n)
            with self.subTest(n), self.assertRaisesRegex(Refused, f"the text makes 4 calls of pinned kernels, and in the compiled program {4 - n} are found"):
                regions.check(hidden, *made.plan[1:], 4)

    def test_each_pinned_kernel_compiled_alone_is_clear_and_a_planted_array_is_found(self):
        """The plant is in libtpu's own plan: an array that lives at the call and lies beside its region gets the region's address."""
        done, planted = 0, 0
        for name in (n for n in calls.pinned() if "r32" in n):
            made = compiler.compile_text(module(name), TARGETS[name.rsplit("_", 1)[1] + "-1"], casts=False, may_copy=True)
            holds = calls.pinned()[name].count("custom_call @tpu_custom_call")
            self.assertGreater(holds, 0, name)
            self.assertEqual(made.clear, holds, name)  # each Pallas call that the pinned text holds: two of most kernels, one of the experts'
            done += 1
            if fault := regions.planted(*made.plan):
                with self.assertRaisesRegex(Refused, re.escape(fault[1])):
                    regions.check(made.plan[0], fault[0], made.plan[2], holds)
                planted += 1
        print(f"regions: {done} kernels clear, {planted} planted arrays found")
        self.assertGreater(done, 1)
        self.assertGreater(planted, 1)

    def test_no_program_is_taken_if_the_plant_is_not_found(self):
        pinned = calls.pinned()
        for generation in ("v5e", "v6e"):
            compiler.prove_apart(TARGETS[f"{generation}-1"], pinned)
            with mock.patch.object(regions, "in_the_way", lambda call, of: []), self.assertRaisesRegex(RuntimeError, "was not found"):
                compiler.prove_apart(TARGETS[f"{generation}-1"], pinned)
            with mock.patch.object(regions, "planted", lambda *plan: None), self.assertRaisesRegex(RuntimeError, "nothing to plant"):
                compiler.prove_apart(TARGETS[f"{generation}-1"], pinned)
            with self.assertRaisesRegex(RuntimeError, "nothing to plant"):
                compiler.prove_apart(TARGETS[f"{generation}-1"], {})
