"""The pinned texts for v5e do not change by a byte: evidence from the chips stands on them, and the chips are gone."""
import hashlib
import pathlib
import shutil
import tempfile
import unittest

from tpubuild import calls

#: The one written list of them, a line a kernel: its name, the digest of its text, and what the emitter's own test holds besides. No program writes it.
LIST = calls.CRATE / "src" / "calls" / "frozen_v5e.txt"


def unlike(folder: pathlib.Path, listing: str) -> list[str]:
    """The files that are not the listed ones: changed, gone or new."""
    listed = {f"{name}.mlir": digest for name, digest, _ in (line.split(" ", 2) for line in listing.splitlines())}
    there = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*_v5e.mlir")}
    return sorted(name for name in listed.keys() | there.keys() if listed.get(name) != there.get(name))


class Frozen(unittest.TestCase):
    def test_the_texts_for_v5e_are_the_listed_ones(self):
        self.assertEqual(len(LIST.read_text().splitlines()), 8)
        self.assertEqual(unlike(calls.SERVED, LIST.read_text()), [], "a text for v5e changed: a kernel's change for another chip has to leave v5e's as it is")

    def test_a_changed_a_lost_and_a_new_text_are_told(self):
        with tempfile.TemporaryDirectory() as at:
            copied = pathlib.Path(at)
            changed, lost, *_ = sorted(calls.SERVED.glob("*_v5e.mlir"))
            for file in calls.SERVED.glob("*_v5e.mlir"):
                if file != lost:
                    shutil.copy(file, copied)
            (copied / changed.name).write_bytes(changed.read_bytes() + b"\n")
            (copied / "another_v5e.mlir").write_text("")
            self.assertEqual(unlike(copied, LIST.read_text()), sorted([changed.name, lost.name, "another_v5e.mlir"]))

    def test_a_changed_line_of_the_list_is_told(self):
        """One digit of each digest, and each line left out."""
        lines = LIST.read_text().splitlines()
        for n, line in enumerate(lines):
            name, digest, rest = line.split(" ", 2)
            other = digest[:-1] + ("0" if digest[-1] != "0" else "1")
            for listing in ([*lines[:n], f"{name} {other} {rest}", *lines[n + 1 :]], [*lines[:n], *lines[n + 1 :]]):
                with self.subTest(name, lines=len(listing)):
                    self.assertEqual(unlike(calls.SERVED, "\n".join(listing)), [f"{name}.mlir"])


if __name__ == "__main__":
    unittest.main()
