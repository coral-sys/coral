"""No pinned kernel is left out of the rule of `tpubuild/transfers.py`: each gives steps and is in just one part, whose module follows it (`pinned_parts.py`), or has no transfer in its body."""
import dataclasses
import pathlib
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

import jax

from tests.pinned_parts import KERNELS, PARTS, PINNED, STORE, of_part
from tpubuild import transfers
from tpubuild.calls import pinned
from tpubuild.lower import Transfer, _followed, text_of
from tpubuild.targets import TARGETS, seen_as


def not_in_one_part(kernels) -> list[str]:
    """The kernels that no part takes, or more than one."""
    taken = [name for part in PARTS for name in of_part(part, kernels)]
    return [k.name for k in kernels if taken.count(k.name) != 1]


HERE = pathlib.Path(__file__).resolve().parent


def unlike_the_parts(folder: pathlib.Path) -> set[str]:
    """The parts that have no module in `folder`, the modules that are no part, and what `run.sh` there neither runs nor names as not run."""
    said = [line.split(" tests.") for line in subprocess.run(["bash", folder / "run.sh", "names"], capture_output=True, text=True, check=True).stdout.splitlines()]
    of = lambda word: {name for how, name in said if how == word}
    there = {path.stem for path in folder.glob("test_*.py")}
    parts = {f"test_transfers_of_{part}" for part in PARTS}
    return (of("NOT RUN") ^ parts) | ((of("RUN") | of("NOT RUN")) ^ there) | (of("RUN") & of("NOT RUN"))


class Pinned(unittest.TestCase):
    def test_no_pinned_kernel_is_left_out(self):
        self.assertEqual(not_in_one_part(KERNELS.values()), [])
        without = 0
        for kernel in (k for k in PINNED if not k.steps):
            with self.subTest(kernel.name):
                _followed(kernel)
                without += 1
        parts = {part: len(of_part(part)) for part in PARTS}
        print(f"transfers: {len(PINNED)} pinned: {sum(parts.values())} followed by their parts ({', '.join(f'{part} {n}' for part, n in parts.items())}), {without} without a transfer in the body")
        self.assertEqual(sum(parts.values()) + without, len(PINNED))
        self.assertEqual({k.name for k in PINNED}, set(pinned()))
        self.assertEqual(len(PINNED), len({k.name for k in PINNED}))

    def test_every_part_has_its_module(self):
        """A part without a module would be asked by nobody, and one that `run.sh` left out without a word by nobody who reads it."""
        self.assertEqual(unlike_the_parts(HERE), set())
        there = {path.stem.removeprefix("test_transfers_of_"): path.read_text() for path in HERE.glob("test_transfers_of_*.py")}
        self.assertEqual(set(there), set(PARTS))
        for part, text in there.items():
            with self.subTest(part):
                self.assertEqual(text.count(f'    part = "{part}"\n'), 1)
                self.assertGreater(len(of_part(part)), 0)

    def test_one_part_more_without_a_mention_is_named(self):
        """Planted, in a copy of this folder: a module of a part that there is not, a part whose module is gone, and a `run.sh` that leaves a module out without a word."""
        with tempfile.TemporaryDirectory() as folder:
            copy = pathlib.Path(folder) / "tests"
            shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns("__pycache__"))
            self.assertEqual(unlike_the_parts(copy), set())
            (copy / "test_transfers_of_one_more.py").write_text("")
            self.assertEqual(unlike_the_parts(copy), {"test_transfers_of_one_more"})
            (copy / "test_transfers_of_one_more.py").unlink()
            (copy / "test_transfers_of_storings.py").unlink()
            self.assertEqual(unlike_the_parts(copy), {"test_transfers_of_storings"})
            shutil.copy(HERE / "test_transfers_of_storings.py", copy)
            script = (copy / "run.sh").read_text()
            self.assertEqual(script.count("-e \"$parts\")"), 1)
            (copy / "run.sh").write_text(script.replace("-e \"$parts\")", "-e \"$parts\" -e tests.test_lower)"))
            self.assertEqual(unlike_the_parts(copy), {"test_lower"})

    def test_a_kernel_that_no_part_takes_or_two_take_is_named(self):
        """Planted: a pinned kernel of a role that no part knows, a part too few and a part too many."""
        first, *others = KERNELS.values()
        self.assertEqual(not_in_one_part([dataclasses.replace(first, role="another"), *others]), [first.name])
        for part in PARTS:
            with self.subTest(part), mock.patch.dict(PARTS):
                left_out = of_part(part)
                del PARTS[part]
                self.assertEqual(not_in_one_part(KERNELS.values()), left_out)
        with mock.patch.dict(PARTS, again=lambda k: k is first):
            self.assertEqual(not_in_one_part(KERNELS.values()), [first.name])

    def test_a_pin_that_loses_its_steps_is_named(self):
        for role in STORE:
            kernel = next(k for k in KERNELS.values() if k.role == role)
            with self.subTest(role), self.assertRaisesRegex(Transfer, f"^{kernel.name}: it transfers, and gives no steps"):
                _followed(dataclasses.replace(kernel, steps=None))

    def test_another_body_is_told_from_the_texts(self):
        for role in STORE:
            kernel = next(k for k in KERNELS.values() if k.role == role)
            self.assertEqual(text_of(kernel), pinned()[kernel.name])
        # Planted: lists of half as many pages, whose body is another in such numbers alone, is told from ours
        name = "attend_paged_read_h4g1d128_c256r512q256m512p6400_bf16_v6e"
        half = list(KERNELS[name].arguments)
        half[2] = jax.ShapeDtypeStruct((half[2].shape[0], half[2].shape[1] // 2), half[2].dtype)
        chip = TARGETS[f"{KERNELS[name].generation}-1"]
        with seen_as(chip):
            ours = transfers.bodies(KERNELS[name].function, KERNELS[name].arguments)
            theirs = transfers.bodies(KERNELS[name].function, half)
        self.assertIn((512, 256), set().union(*map(transfers.apart, ours, theirs)))  # the pages of a list


if __name__ == "__main__":
    unittest.main()
