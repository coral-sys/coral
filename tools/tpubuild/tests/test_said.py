"""What a program's own file says that it takes and gives: read out of real ones, held against the manifest and against the text, and each fault refused by its place."""
import contextlib
import dataclasses
import functools
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

from tpubuild import __main__, compiler, folder, manifest, said
from tpubuild.folder import Refused
from tpubuild.targets import TARGETS

#: Four arguments of four kinds, of which one gives its storage to the second result, and a number alone.
TEXT = """module @said attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%a: tensor<8x128xbf16>, %b: tensor<4x128xf32>, %kept: tensor<6x2x128xui16> {tf.aliasing_output = 1 : i32}, %at: tensor<i32>) -> (tensor<4x128xf32>, tensor<6x2x128xui16>, tensor<8x128xbf16>) {
    %zero = stablehlo.constant dense<0> : tensor<i32>
    %one = stablehlo.constant dense<1> : tensor<1x2x128xui16>
    %new = stablehlo.dynamic_update_slice %kept, %one, %at, %zero, %zero : (tensor<6x2x128xui16>, tensor<1x2x128xui16>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x2x128xui16>
    %twice = stablehlo.add %b, %b : tensor<4x128xf32>
    %more = stablehlo.add %a, %a : tensor<8x128xbf16>
    return %twice, %new, %more : tensor<4x128xf32>, tensor<6x2x128xui16>, tensor<8x128xbf16>
  }
}
"""
SINGLE = """module @single attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%a: tensor<4x128xf32> {tf.aliasing_output = 0 : i32}) -> tensor<4x128xf32> {
    %r = stablehlo.add %a, %a : tensor<4x128xf32>
    return %r : tensor<4x128xf32>
  }
}
"""


def varint(n: int) -> bytes:
    return bytes([n]) if n < 128 else bytes([n & 127 | 128]) + varint(n >> 7)


def field(number: int, value: int | bytes) -> bytes:
    return varint(number << 3) + varint(value) if isinstance(value, int) else varint(number << 3 | 2) + varint(len(value)) + value


def message(data: bytes) -> said._Message:
    """Bytes as a message that stands behind the head of a file's first block."""
    return said._Message(said._Part(io.BytesIO(bytes(said.HEAD) + data), 0, len(data)), 0, len(data))


class Folder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        held = tempfile.TemporaryDirectory()
        cls.addClassCleanup(held.cleanup)
        cls.at = pathlib.Path(held.name)
        names = []
        for name, text in (("first", TEXT), ("again", TEXT), ("single", SINGLE)):
            digest = manifest.sha256(text.encode())
            (cls.at / f"{digest}.mlir").write_text(text)
            names.append(f"{name} {digest}\n")
        (cls.at / "names").write_text("".join(names))
        cls.out = cls.at / "out"
        cls.made, _ = manifest.build(sorted(cls.at.glob("*.mlir")), "v6e-1", cls.out, names=cls.at / "names")
        cls.entry = next(p for p in cls.made["programs"] if len(p["inputs"]) == 4)
        cls.program = (cls.out / cls.entry["file"]).read_bytes()

    def verified(self, made: dict) -> dict:
        """The folder with another manifest."""
        before = (self.out / "manifest.json").read_bytes()
        try:
            (self.out / "manifest.json").write_text(json.dumps(made))
            return folder.verify(self.out)
        finally:
            (self.out / "manifest.json").write_bytes(before)


class Verifies(Folder):
    def test_the_files_say_what_the_manifest_says(self):
        self.assertEqual(folder.verify(self.out), self.made)
        have = said.read(io.BytesIO(self.program))
        self.assertEqual([(a.dtype, a.shape, a.donated) for a in have.inputs], [("bf16", (8, 128), None), ("f32", (4, 128), None), ("ui16", (6, 2, 128), 1), ("i32", (), None)])
        self.assertEqual([(a.dtype, a.shape) for a in have.outputs], [("f32", (4, 128)), ("ui16", (6, 2, 128)), ("bf16", (8, 128))])
        self.assertTrue(all("T(" in a.layout for a in (*have.inputs, *have.outputs)))

    def test_each_fault_of_a_manifest_by_its_place(self):
        """Two arguments of the same type, lengths, layout and storage are the one case that no file can tell: exchanged, they are the same signature."""
        def exchanged(p):
            p["inputs"][0], p["inputs"][1] = p["inputs"][1], p["inputs"][0]

        def too_few(p):
            del p["inputs"][3]

        faults = {
            "another type": (lambda p: p["inputs"][1].update(dtype="i32"), r"argument 1 is f32\[4, 128\] .* by the manifest i32\[4, 128\]"),
            "another length": (lambda p: p["inputs"][1].update(shape=[5, 128]), r"argument 1 is f32\[4, 128\] .* by the manifest f32\[5, 128\]"),
            "two exchanged": (exchanged, r"argument 0 is bf16\[8, 128\] .* by the manifest f32\[4, 128\]"),
            "another layout": (lambda p: p["inputs"][0].update(layout="{0,1:T(8,128)(2,1)}"), r"argument 0 is .* lying as \{1,0.* by the manifest .* lying as \{0,1"),
            "one too few": (too_few, "has 4 arguments, and the manifest 3"),
            "storage that stays": (lambda p: p["inputs"][2].update(donated=None), r"argument 2 is .* its storage given to result 1 in"),
            "storage for another result": (lambda p: p["inputs"][2].update(donated=0), r"argument 2 is .* its storage given to result 0$"),
            "a result of another type": (lambda p: p["outputs"][2].update(dtype="f16"), r"result 2 is bf16\[8, 128\]"),
        }
        for name, (plant, why) in faults.items():
            made = json.loads(json.dumps(self.made))
            (entry,) = [p for p in made["programs"] if p["text_sha256"] == self.entry["text_sha256"]]
            plant(entry)
            with self.subTest(name), self.assertRaisesRegex(Refused, f"^{entry['text_sha256']}: .*{why}"):
                self.verified(made)
        self.assertEqual(self.verified(self.made), self.made)

    def test_a_folder_with_a_manifest_for_each_name_alone(self):
        whole = self.out / "manifest.json"
        kept = whole.read_bytes()
        whole.unlink()
        self.addCleanup(whole.write_bytes, kept)
        self.assertEqual(folder.verify(self.out), self.made)
        one = self.out / "manifests" / "again.manifest"
        pins, before = one.read_text().split("\n")[0], one.read_text()
        self.addCleanup(one.write_text, before)
        for text, why in ((before.replace('"ui16"', '"i32"'), "it says otherwise than another name's"), (before.replace(pins, pins[::-1]), "its first line pins another"), (before.replace('"v6e-1"', '"v6e-8"'), "it says otherwise than another name's")):
            self.assertNotEqual(text, before)
            one.write_text(text)
            with self.subTest(why), self.assertRaisesRegex(Refused, f"again.manifest: {why}|first.manifest: {why}"):
                folder.verify(self.out)
        with self.assertRaisesRegex(Refused, "neither manifest.json nor a manifest"):
            folder.verify(self.at)

    def test_a_file_that_is_not_there_and_one_that_nobody_names(self):
        made = json.loads(json.dumps(self.made))
        made["programs"][0]["sha256"] = "0" * 64
        made["programs"][0]["file"] = f"programs/{'0' * 64}.pjrt"
        with self.assertRaisesRegex(Refused, "0.pjrt is not there"):
            self.verified(made)
        stray = self.out / "programs" / "stray.pjrt"
        stray.write_bytes(b"no program")
        self.addCleanup(stray.unlink)
        told = io.StringIO()
        with mock.patch("sys.argv", ["tpubuild", "verify", str(self.out)]), contextlib.redirect_stdout(told):
            self.assertEqual(__main__.main(), 0)
        self.assertIn("verify: 2 of 2 files take and give what the manifest says", told.getvalue())
        self.assertIn("NOT READ, the manifest does not name it: programs/stray.pjrt", told.getvalue())


class Files(Folder):
    def test_a_file_in_another_form(self):
        turned = lambda at, byte: self.program[:at] + bytes([byte]) + self.program[at + 1 :]
        name = self.program.index(said.MESSAGE)
        for file, why in (
            (b"", "another form"),
            (turned(0, 0), "another form, and begins with 00af70d1"),
            (turned(64 + 24, ord("t")), "of kind 't'"),
            (turned(64 + 40, ord("z")), "records are compressed"),
            (turned(64 + 32, 1), "not as long as it says"),
            (turned(name, ord("y")), "it is no xla.TpuExecutableProto"),
            (turned(name + len(said.MESSAGE), 0x18), "cannot be read"),
            (self.program[:-1], "cannot be read: it is cut off"),
            (self.program[:100], "cannot be read"),
        ):
            with self.subTest(why), self.assertRaisesRegex(Refused, why):
                said.read(io.BytesIO(file))

    def test_an_array_in_another_form(self):
        layout = lambda *more: field(5, b"".join((field(1, b"\x01\x00"), field(6, field(1, b"\x08\x80\x01")), field(6, field(1, b"\x02\x01")), *more)))
        array = lambda *more, kind=16: said._array(message(field(2, kind) + field(3, b"\x08\x80\x01") + b"".join(more)))
        right = said.Array("bf16", (8, 128), "{1,0:T(8,128)(2,1)}")
        self.assertEqual(array(layout()), right)
        self.assertEqual(array(layout(field(16, 1)), field(6, b"\0\0")), right)
        for wrong, why in (
            (lambda: array(layout(field(16, 8))), "how an array lies has field 16"),
            (lambda: array(layout(field(8, 1))), "how an array lies has field 8"),  # in another memory of the chip
            (lambda: array(layout(), field(6, b"\0\1")), "a length that is not fixed"),
            (lambda: array(layout(), kind=9), "the type with the number 9"),
            (lambda: array(), "0 times how an array lies"),
            (lambda: array(layout(), layout()), "2 times how an array lies"),
        ):
            with self.subTest(why), self.assertRaisesRegex(Refused, why):
                wrong()

    def test_bytes_over_the_borders_of_the_blocks(self):
        """The same bytes as with the heads of all blocks cut out, for each start and end near a border."""
        block = lambda n: b"\xff" * said.HEAD + bytes(n + i % 200 for i in range(said.BLOCK - said.HEAD))
        file = b"".join(block(n) for n in range(4))
        plain = b"".join(file[i + said.HEAD : i + said.BLOCK] for i in range(0, len(file), said.BLOCK))
        whole, own = said.BLOCK, said.BLOCK - said.HEAD
        asked = 0
        for start, cut in ((0, 0), (said.HEAD + 5, 5), (whole - 1, own - 1), (whole, own), (whole + said.HEAD + 3, own + 3)):
            part = said._Part(io.BytesIO(file), start, len(plain) - cut)
            for border in (own - cut, 2 * own - cut, 3 * own - cut):
                for at in (border - 2, border - 1, border, border + 1):
                    for size in (0, 1, 2, 3, own + 2):
                        if at >= 0 and at + size <= part.size:
                            self.assertEqual(part.read(at, size), plain[cut + at : cut + at + size], (start, at, size))
                            asked += 1
            self.assertEqual(part.place(part.size), len(file))
        self.assertGreater(asked, 200)

    def test_little_of_a_file_is_read(self):
        """A file of 443 MB is not to lie in memory: the code and the plan of a program are stepped over."""
        class Counted(io.BytesIO):
            count = 0

            def read(self, n=-1):
                got = super().read(n)
                self.count += len(got)
                return got

        file = Counted(self.program)
        said.read(file)
        self.assertLess(file.count, len(self.program) // 10)


class Builds(Folder):
    """A build asks the same of the program that it has just compiled, against its text."""

    def compiled(self, why, **instead):
        with contextlib.ExitStack() as held:
            for name, function in instead.items():
                real = getattr(compiler, name)
                held.enter_context(mock.patch.object(compiler, name, functools.partial(function, real)))
            with self.assertRaisesRegex(Refused, why):
                compiler.compile_text(TEXT, TARGETS["v6e-1"])

    def test_a_program_that_is_not_of_its_text(self):
        def other(change):
            def signature(real, module, target):
                true = real(module, target)
                return dataclasses.replace(true, inputs=tuple(change(list(true.inputs))))
            return signature

        value = compiler.Value
        for name, change, why in (
            ("another type", lambda i: [i[0], value("i32", (4, 128)), *i[2:]], r"argument 1 is f32\[4, 128\] .* by its text i32"),
            ("another length", lambda i: [i[0], value("f32", (5, 128)), *i[2:]], r"argument 1 is f32\[4, 128\] .* by its text f32\[5, 128\]"),
            ("two exchanged", lambda i: [i[1], i[0], *i[2:]], r"argument 0 is bf16\[8, 128\] .* by its text f32\[4, 128\]"),
        ):
            with self.subTest(name):
                self.compiled(why, _signature=other(change))

    def test_another_layout_than_the_library_names(self):
        def wanted(real, signature, layouts):
            return real(signature, [("{0,1:T(8,128)(2,1)}", *layouts[0][1:]), layouts[1]])

        self.compiled(r"argument 0 is .* lying as \{1,0.* by its text .* lying as \{0,1", _wanted=wanted)

    def test_a_program_in_another_form(self):
        self.compiled("the program's file cannot be read: it is in another form", _raw=lambda real, data: b"\0" + real(data)[1:])


if __name__ == "__main__":
    unittest.main()
