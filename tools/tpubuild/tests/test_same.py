"""Two builds of one text are told to be the same program, and any other difference is told."""
import json
import pathlib
import tempfile
import unittest

from tpubuild import manifest, same
from tpubuild.folder import Refused

TEXT = """module @m attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} {{
  func.func public @main(%a: tensor<256x128xf32>) -> tensor<256x128xf32> {{
    %c = stablehlo.constant dense<{number}> : tensor<256x128xf32>
    %r = stablehlo.add %a, %c : tensor<256x128xf32>
    return %r : tensor<256x128xf32>
  }}
}}
"""


def field(number: int, value: int | bytes) -> bytes:
    head = lambda n: bytes([n]) if n < 128 else bytes([n & 127 | 128, n >> 7])
    return head(number << 3) + head(value) if isinstance(value, int) else head(number << 3 | 2) + head(len(value)) + value


class Fields(unittest.TestCase):
    def test_only_the_module_s_number_and_the_dump_may_differ(self):
        kept = field(1, field(5, 7) + field(1, b"\x00code")) + field(2, field(5, 7) + field(9, 1))
        other = field(1, field(5, 8) + field(1, b"\x00code")) + field(2, field(5, 8) + field(9, 1))
        self.assertEqual(len(same.differences(kept, other)), 2)
        self.assertEqual(same.not_allowed(same.differences(kept, other)), [])
        dumped = other + field(109, b"/x") + field(112, 1)
        self.assertEqual(same.not_allowed(same.differences(kept, dumped)), [])
        for wrong in (
            other.replace(b"code", b"cody"),  # other code
            other.replace(field(9, 1), field(9, 2)),  # another number
            field(1, field(5, 8) + field(1, b"\x00code")) + field(2, field(5, 9) + field(9, 1)),  # two running numbers
            other + field(110, 1),  # a setting that is not the dump's
            other[: len(field(1, field(5, 8) + field(1, b"\x00code")))],  # one message less
        ):
            self.assertTrue(same.not_allowed(same.differences(kept, wrong)), wrong)
        self.assertTrue(same.not_allowed(same.differences(dumped, other)))  # the kept file is never one with the dump


class Builds(unittest.TestCase):
    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.at = pathlib.Path(held.name)

    def built(self, name: str, text: str) -> pathlib.Path:
        file = self.at / f"{manifest.sha256(text.encode())}.mlir"
        file.write_text(text)
        manifest.build([file], "v6e-1", self.at / name)
        return self.at / name

    def programs(self, folder: pathlib.Path) -> bytes:
        return (folder / json.loads((folder / "manifest.json").read_text())["programs"][0]["file"]).read_bytes()

    def test_two_builds_of_a_text_and_of_another(self):
        one, two = self.built("one", TEXT.format(number="1.5")), self.built("two", TEXT.format(number="1.5"))
        self.assertNotEqual(self.programs(one), self.programs(two))
        self.assertEqual(same.folders(one, two), (1, []))
        other = self.built("other", TEXT.format(number="2.5"))
        self.assertTrue(same.compare(self.programs(one), self.programs(other)))
        with self.assertRaisesRegex(Refused, "in one folder alone"):
            same.folders(one, other)

    def test_a_file_in_another_form_is_no_yes(self):
        program = self.programs(self.built("one", TEXT.format(number="1.5")))
        for wrong in (program[:-1], program[:100], b""):
            with self.assertRaisesRegex(Refused, "cannot be read"):
                same.records(wrong)


if __name__ == "__main__":
    unittest.main()
