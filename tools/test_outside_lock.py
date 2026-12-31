#!/usr/bin/env python3
"""tools/outside_lock.py: the tracked file coral/outside.lock is right for the manifests as they are, and what the served build asks of it is
refused by name. On real builds: tools/test_served_inputs.py."""
# bar-reads-from: coral/tools/outside_lock.py inputs

import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import outside_lock as ol

REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"
HEAD = "# made by cargo\nversion = 4\n\n"


def entry(name: str, version: str = "1.0.0", source: str | None = REGISTRY, checksum: str | None = "a" * 64, more: str = "") -> str:
    lines = [f'name = "{name}"', f'version = "{version}"', *([f'source = "{source}"'] if source else []), *([f'checksum = "{checksum}"'] if checksum else [])]
    return "[[package]]\n" + "\n".join(lines) + "\n" + more


def lock(*entries: str) -> str:
    return HEAD + "\n".join(entries)


GIT = "git+https://example.org/v.git?rev=ab#" + "ab" * 20
FILE = lock(entry("one"), entry("two"), entry("v", source=GIT, checksum=None))
OURS = entry("ours", source=None, checksum=None, more='dependencies = [\n "one",\n]\n')


class Judge(unittest.TestCase):
    def test_the_same_crates_pass_and_an_unused_one_is_told(self):
        self.assertEqual(ol.judge(FILE, lock(entry("one"), OURS, entry("two"), entry("v", source=GIT, checksum=None))), ([], []))
        self.assertEqual(ol.judge(FILE, lock(entry("one"), OURS)), ([], ["two 1.0.0", "v 1.0.0"]))

    def test_each_difference_is_refused_by_the_crate(self):
        for what, other, why in (
                ("a crate more", entry("three"), "three 1.0.0 is not in outside.lock"),
                ("another version", entry("one", "1.0.1"), "one 1.0.1 is not in outside.lock, which has 1.0.0"),
                ("another checksum", entry("one", checksum="b" * 64), "one 1.0.0 is another one than in outside.lock: checksum = "),
                ("another registry", entry("one", source="registry+https://example.org/index"), "one 1.0.0 is another one than in outside.lock: source = "),
                ("a git copy", entry("one", source=GIT, checksum=None), "one 1.0.0 is another one than in outside.lock: source = "),
                ("another commit", entry("v", source=GIT.replace("#ab", "#cd"), checksum=None), "v 1.0.0 is another one than in outside.lock: source = "),
                ("another dependency", entry("one", more='dependencies = [\n "two",\n]\n'), "one 1.0.0 is another one than in outside.lock: ")):
            with self.subTest(what):
                wrong, _ = ol.judge(FILE, lock(other, OURS))
                self.assertEqual(len(wrong), 1, wrong)
                self.assertTrue(wrong[0].startswith(why), wrong)

    def test_a_lock_that_fixes_nothing_or_does_not_read_is_refused(self):
        for text, why in ((lock(entry("one", checksum=None)), "neither a checksum nor a commit"),
                          (lock(entry("v", source="git+https://example.org/v.git", checksum=None)), "neither a checksum nor a commit"),
                          (lock(entry("one"), entry("one")), "there twice"),
                          (lock(entry("v", source=GIT[:-1], checksum=None)), "neither a checksum nor a commit")):
            for file, whole in ((FILE, text), (text, lock(OURS))):
                with self.subTest(why), self.assertRaisesRegex(ol.Refused, why):
                    ol.judge(file, whole)
        # An outside crate in a spelling that is not cargo's would pass for one of ours, so no other spelling is read.
        x = entry("x")
        for what, text in (("another quote", lock(x.replace(f'"{REGISTRY}"', f"'{REGISTRY}'"))), ("no spaces", lock(x.replace("source = ", "source="))),
                           ("a space before", lock(x.replace("source", " source"))), ("a comment after", lock(x.replace('index"', 'index" # x'))),
                           ("an escape", lock(x.replace("registry", "\\u0072egistry"))), ("a header with a space before", HEAD + "  " + x),
                           ("an inline array", HEAD + 'package = [{ name = "x" }]\n'), ("a header in the head", HEAD + "[[ package ]]\n" + x.split("\n", 1)[1]),
                           ("another table", lock(entry("one")) + '\n[[patch.unused]]\nname = "one"\n'), ("a key more", lock(x + 'replace = "y"\n')),
                           ("no name", lock('[[package]]\nversion = "1"\n')), ("nothing", "")):
            for file, whole in ((FILE, text), (text, lock(OURS))):
                with self.subTest(what), self.assertRaisesRegex(ol.Refused, "a lock (does not begin as cargo's do|has an entry that is not in cargo's form)"):
                    ol.judge(file, whole)
        with self.assertRaisesRegex(ol.Refused, "an entry with no source"):
            ol.judge(lock(OURS), lock(OURS))

    def test_the_command_says_it_by_its_exit_code(self):
        with tempfile.TemporaryDirectory() as d:
            f, k = Path(d, "f"), Path(d, "k")
            f.write_text(FILE)

            def run(text: str) -> tuple[int, str]:
                k.write_text(text)
                r = subprocess.run([sys.executable, ol.__file__, "judge", str(f), str(k)], capture_output=True, text=True)
                return r.returncode, r.stdout + r.stderr
            self.assertEqual(run(lock(entry("one"), OURS)), (0, "1 crates from outside, each as in outside.lock; not used: two 1.0.0, v 1.0.0\n"))
            self.assertEqual(run(lock(entry("x"))), (1, "outside_lock: refused: x 1.0.0 is not in outside.lock\n"))
            f.unlink()
            self.assertEqual(run(lock(OURS))[0], 1)


# What cargo says on a machine whose downloads are older than the file.
OLDER = """error: failed to select a version for the requirement `{} = "^2"` (locked to {})
candidate versions found which didn't match: 2.0.21, 2.0.20
note: offline mode (via `--offline`) can sometimes cause surprising resolution failures
"""


def machine(d: str, says: str) -> dict[str, str]:
    """The environment of a machine whose cargo refuses with these words."""
    Path(d, "cargo").write_text(f"#!/bin/sh\ncat >&2 <<'END'\n{says}END\nexit 101\n")
    Path(d, "cargo").chmod(0o755)
    return {"PATH": f"{d}:{os.environ['PATH']}"}


class TheFile(unittest.TestCase):
    def on_each_machine(self, ws: Path, right: bool, why: str = ""):
        """`renew --check` of `ws` on this machine, on one that never downloaded a crate, and on one whose crates are older than the file."""
        with tempfile.TemporaryDirectory() as d:
            older = OLDER.format(*next(k for k in ol.outside((ws / ol.FILE).read_text()) if k[0] == "thiserror"))
            for what, env, reads in (("this one", {}, None), ("no crate", {"CARGO_HOME": f"{d}/home"}, True), ("older crates", machine(d, older), True)):
                with self.subTest(what, why=why), mock.patch.dict(os.environ, env), mock.patch.object(ol, "WS", ws), \
                        contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(ol.main(["renew", "--check"]), 0 if right else 1, err.getvalue())
                    self.assertRegex(err.getvalue(), rf"(?m)^outside_lock: {why}" if why else r"\A\Z")
                    if reads and "refused: cargo" not in err.getvalue():  # the machine is as said
                        self.assertIn("judged by reading the manifests", out.getvalue())

    def test_it_is_right_for_the_manifests(self):
        self.on_each_machine(ol.WS, True)

    def test_a_file_that_is_wrong_for_the_manifests_is_refused(self):
        """Planted: the workspace with one line of its manifest or one entry of its file changed."""
        head, found = ol.entries((ol.WS / ol.FILE).read_text())

        def without(name: str) -> list[str]:
            cut = [e for e in found if not e.startswith(f'name = "{name}"\n')]
            self.assertEqual(len(cut), len(found) - 1)
            return cut
        asks, more = 'flate2 = { version = "1.1.11"', entry("spare").removeprefix(ol.MARK).strip()
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d) / "coral"
            ws.mkdir()
            for p in ol.WS.iterdir():
                if p.name not in ("Cargo.toml", "Cargo.lock", "target", ol.FILE):
                    (ws / p.name).symlink_to(p)
            text = (ol.WS / "Cargo.toml").read_text()
            self.assertEqual(text.count(asks), 1)
            here, flate2 = f'source = "{REGISTRY}"', next(e for e in found if e.startswith('name = "flate2"\n'))
            vstd = next(e for e in found if e.startswith('name = "vstd"\n'))

            def instead(old: str, *new: str) -> list[str]:
                return [x for e in found for x in (new if e == old else (e,))]
            for asked, file, why in ((asks, found, ""),
                                     (asks, instead(flate2, flate2.replace(here, 'source = "registry+https://example.org/index"')),
                                      r"(flate2 \S+ (comes from registry\+https://example\.org/index, which no|is another one than in|is not in outside\.lock, which has)"
                                      r"|refused: cargo cannot)"),  # the third: cargo looked again and took a newer one that this machine has
                                     (asks, instead(flate2, flate2.replace(here, f'source = "{GIT}"')),  # a source of another crate
                                      r"(flate2 \S+ (is not in outside\.lock, which has|is another one than in)|refused: cargo cannot)"),
                                     (asks, instead(vstd, vstd.replace(here, f'source = "{GIT}"')),
                                      r"(vstd \S+ (comes from git\+https://example\.org/\S+, which no|is another)|refused: cargo cannot)"),
                                     (asks, instead(flate2, flate2, flate2.replace("1.1.11", "1.1.12")),
                                      r"flate2 (1\.1\.11 and 1\.1\.12 are both in|1\.1\.1[12] is in)"),
                                     (asks.replace("1.1.11", "99"), found, r"(flate2 99 is not in outside\.lock, which has 1\.1\.11|refused: cargo cannot)"),
                                     (asks, without("flate2"), r"flate2 \S+ is not in outside\.lock"),
                                     (asks, without("crc32fast"), r"crc32fast( \S+)? is not in outside\.lock"),
                                     (asks, [*found, more], r"spare 1\.0\.0 is in outside\.lock, and no crate uses it"),
                                     (asks, found[::-1], r"outside\.lock is not in cargo's form")):
                (ws / "Cargo.toml").write_text(text.replace(asks, asked))
                (ws / ol.FILE).write_text(head + "\n".join(ol.MARK + e + "\n" for e in file))
                self.on_each_machine(ws, not why, why)

    def test_only_a_machine_that_lacks_a_crate_of_the_file_reads(self):
        """What cargo says offline with a manifest that is wrong for the file, on a machine that has every crate of the file (its words)."""
        offline = "note: offline mode (via `--offline`) can sometimes cause surprising resolution failures\n"
        git = "error: failed to get `vstd` as a dependency\n\nCaused by:\n  unable to update https://{}\n\nCaused by:\n" \
              "  can't checkout from 'x': you are in the offline mode (--offline)\n"
        listed = ol.outside((ol.WS / ol.FILE).read_text()) | ol.outside(FILE)  # and a crate from git: the file has none today
        [(rev, url)] = {(m[2], m[1]) for e in listed.values() if (m := re.search(r'git\+https://(\S+)#(\S+)"', e))}
        for what, says, reads in (
                ("a feature that needs a crate outside the file", f"error: no matching package named `libz-ng-sys` found\n{offline}", False),
                ("a requirement that nothing is locked to", f'error: failed to select a version for the requirement `flate2 = "^99"`\n{offline}', False),
                ("a lock that is not the file's", f'error: failed to select a version for the requirement `flate2 = "^1"` (locked to 1.0.1)\n{offline}', False),
                ("another git address with the same commit", git.format(url.replace("example", "other")), False),
                ("another reason", f"error: failed to load manifest\n{offline}", False),
                ("a crate of the file, never downloaded", f"error: no matching package named `flate2` found\n{offline}", True),
                ("a commit of the file, never downloaded", git.format(f"{url}#{rev[:8]}"), True)):
            with self.subTest(what), tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, machine(d, says)), \
                    contextlib.redirect_stderr(io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ol.lacking(says, listed), reads)
                if url.split("/")[0] in says or "/other.org/" in says:
                    continue  # of a crate that this file has not
                self.assertEqual(ol.main(["renew", "--check"]), 0 if reads else 1)
                self.assertEqual(err.getvalue() == "", reads)
                if not reads:
                    self.assertIn("refused: cargo cannot complete the lock: " + says.split("\n")[0], err.getvalue())

    def test_a_manifest_that_reading_cannot_judge_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            for dep in ('{ version = "1", registry = "other" }', '{ git = "https://example.org/x.git", branch = "main" }'):
                Path(d, "Cargo.toml").write_text(f"[workspace]\n[dependencies]\nx = {dep}\n")
                with self.subTest(dep), self.assertRaisesRegex(ol.Refused, "where x comes from cannot be judged without cargo"):
                    ol.asked_for(Path(d))

    def test_which_versions_a_requirement_takes(self):
        for asked, taken, refused in (("1.2.3", ("1.2.3", "1.10.0"), ("1.2.2", "2.0.0", "1.3.0-rc.1")), ("1.11", ("1.11.0", "1.12.4"), ("1.10.9", "2.0.0")),
                                      ("0.23.2", ("0.23.2", "0.23.9"), ("0.24.0", "0.23.1")), ("0.0.3", ("0.0.3",), ("0.0.4", "0.1.3")),
                                      ("=3.1.0", ("3.1.0",), ("3.1.1",)), ("=0.0.0-2026-07", ("0.0.0-2026-07",), ("0.0.0",))):
            for version in (*taken, *refused):
                with self.subTest(asked, version=version):
                    self.assertEqual(ol.satisfies(version, asked), version in taken)
        with self.assertRaisesRegex(ol.Refused, "cannot be judged without cargo"):
            ol.satisfies("1.0.0", ">=1, <2")

    def test_a_pull_request_that_edits_a_manifest_runs_this(self):
        r = subprocess.run([sys.executable, ol.__file__, "inputs"], capture_output=True, text=True, check=True)
        for f in ("coral/Cargo.toml", "coral/outside.lock", "coral/server/command/Cargo.toml"):
            self.assertIn(f, r.stdout.splitlines())


if __name__ == "__main__":
    unittest.main()
