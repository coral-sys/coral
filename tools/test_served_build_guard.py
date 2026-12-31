#!/usr/bin/env python3
"""tools/served_build_guard.sh with planted cases: a binary with its record passes; one whose record is missing, stale or
changed, one changed since, and one that holds the fake driver's marker are each refused, and for that reason."""
# bar-reads: coral/tools/served_build_guard.sh coral/tools/served_rustc.sh
import hashlib
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
MARKER = b"coral-fake-driver-build" + b"!"
ELF = b"\x7fELF" + b"\0" * 64 + b"coral-server-command"
COMMIT, OTHER = "c" * 40, "d" * 40


class Guard(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tools = Path(t.name) / "tools"
        self.tools.mkdir()
        for f in ("served_build_guard.sh", "served_rustc.sh"):
            shutil.copy(TOOLS / f, self.tools / f)
        self.server = Path(t.name) / "coral"
        self.served = Path(t.name) / "coral.served"

    def run_guard(self, *args: str) -> tuple[int, str]:
        r = subprocess.run(["bash", str(self.tools / "served_build_guard.sh"), *args], capture_output=True, text=True)
        return r.returncode, r.stderr

    def recorded(self, content: bytes = ELF, commit: str = COMMIT) -> str:
        """A binary with its record; the record's text."""
        self.server.write_bytes(content)
        self.assertEqual(self.run_guard("record", str(self.server), commit), (0, ""))
        return self.served.read_text()

    def refused(self, why: str, commit: str = COMMIT) -> None:
        rc, err = self.run_guard("binary", str(self.server), commit)
        self.assertEqual(rc, 1, err)
        self.assertIn(why, err)

    def test_a_binary_with_its_record_passes(self):
        sums = [hashlib.sha256(b).hexdigest() for b in (ELF, (TOOLS / "served_rustc.sh").read_bytes())]
        self.assertEqual(self.recorded(), f"binary {sums[0]}\ncommit {COMMIT}\nwrapper {sums[1]}\n")
        self.assertEqual(self.run_guard("binary", str(self.server), COMMIT), (0, ""))
        kept = self.server.with_name("coral-server-cccccccccccc")  # a copy, with its record
        shutil.copy(self.server, kept)
        self.assertEqual(self.run_guard("binary", str(kept), COMMIT)[0], 1)
        shutil.copy(self.served, f"{kept}.served")
        self.assertEqual(self.run_guard("binary", str(kept), COMMIT), (0, ""))

    def test_no_record(self):
        self.server.write_bytes(ELF)
        self.refused("has no record")

    def test_a_stale_record(self):
        old = self.recorded(ELF + b"old")
        self.recorded()
        self.served.write_text(old)  # of the build before
        self.refused("< binary ")
        self.recorded(commit=OTHER)  # of another commit
        self.refused(f"< commit {COMMIT}")
        self.recorded()  # of another wrapper
        with (self.tools / "served_rustc.sh").open("a") as f:
            f.write("# newer\n")
        self.refused("< wrapper ")

    def test_a_changed_binary(self):
        self.recorded()
        self.server.write_bytes(ELF[:-1] + b"R")  # one byte
        self.refused("< binary ")

    def test_a_changed_record(self):
        text = self.recorded()
        lines = text.splitlines(keepends=True)
        flipped = ["".join([*lines[:i], ln[:-2] + ("0" if ln[-2] != "0" else "1") + "\n", *lines[i + 1:]]) for i, ln in enumerate(lines)]
        for changed in (*flipped, "", text[:-1], text + "\n", text + lines[0], "".join(lines[:2]), "".join(reversed(lines))):
            self.served.write_text(changed)
            self.refused("is not the record of this binary")

    def test_the_fake_drivers_marker(self):
        self.recorded(ELF + MARKER + b"\0")
        self.refused("fake-driver marker")

    def test_usage(self):
        self.recorded()
        for args in ((), ("flags",), ("binary", str(self.server)), ("binary", str(self.server) + "x", COMMIT), ("binary", str(self.server), "c" * 12)):
            self.assertEqual(self.run_guard(*args)[0], 2, args)


if __name__ == "__main__":
    unittest.main()
