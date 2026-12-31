#!/usr/bin/env python3
"""Negative controls for tools/export_release.py --scan-files (lint.sh's scan step): a file holding a planted host
name, private path, private IPv4 address or credential is refused for that reason; a clean file passes; only the named
files are scanned. Host names and paths come from llm-eq's ci/public_text_check.py; the fake host `buildbox7` is added
to its hash list here. Every address and path below is built from parts, so this file holds none (the step scans it).

Run: python3 coral/tools/test_export_release.py   (no network, no build)
"""
# bar-reads: ci/public_text_check.py

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_release  # noqa: E402

# A planted home path, built from pieces so this file itself names no private path.
PLANTED_HOME = "/".join(["", "home", "alice", "x"])
HAVE_REPO = (HERE.parents[1] / "ci" / "public_text_check.py").is_file()


@unittest.skipUnless((HERE.parents[1] / "ci" / "public_text_check.py").is_file(),
                     "exporting needs the llm-eq repository (its ci/public_text_check.py)")
class ScanFiles(unittest.TestCase):
    """`export_release.py --scan-files` (lint.sh's scan step): the release scan of the named files only. Every address
    here is built from parts, so this file holds none (the step scans it too)."""

    ADDR = ".".join(("10", "2", "3", "4"))

    def scan(self, files: dict[str, str], named: list[str]):
        with tempfile.TemporaryDirectory() as d:
            for rel, text in files.items():
                (Path(d) / rel).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / rel).write_text(text)
            r = subprocess.run([sys.executable, str(HERE / "export_release.py"), "--scan-files", "--root", d,
                                "--repo", str(HERE.parents[1])], input="\n".join(named) + "\n",
                               capture_output=True, text=True, timeout=120)
            return r.returncode, r.stdout + r.stderr

    def test_a_planted_private_address_is_refused(self):  # must-fail control
        rc, out = self.scan({"tests/t.py": f'server = "{self.ADDR}"\n'}, ["tests/t.py"])
        self.assertEqual(rc, 1, out)
        self.assertIn("tests/t.py:1: names a private IPv4 address", out)

    def test_a_clean_file_passes(self):  # pass control
        rc, out = self.scan({"tests/t.py": 'server = "127.0.0.1"\n'}, ["tests/t.py"])
        self.assertEqual(rc, 0, out)
        self.assertIn("1 file(s), 0 finding(s)", out)

    def test_a_pinned_version_is_no_address_but_an_assignment_is(self):  # a requirements pin such as name==10.4.0.35
        rc, out = self.scan({"req.txt": f"nvidia_curand=={self.ADDR}\n"}, ["req.txt"])
        self.assertEqual(rc, 0, out)
        rc, out = self.scan({"env.sh": f"HOST={self.ADDR}\n"}, ["env.sh"])
        self.assertEqual(rc, 1, out)

    def test_only_the_named_files_are_scanned(self):  # a change's files, not the tree
        rc, out = self.scan({"a.py": "x = 1\n", "b.py": f'ip = "{self.ADDR}"\n'}, ["a.py", "gone.py"])
        self.assertEqual(rc, 0, out)


@unittest.skipUnless(HAVE_REPO, "the scan needs the llm-eq repository (its ci/public_text_check.py)")
class ScanReasons(unittest.TestCase):
    """export_release.scan over a planted tree: each reason refuses for itself; the planted-test allowance covers the
    path rule only."""

    def setUp(self):
        self.ptext = export_release.public_text(HERE.parents[1])
        self.hashes = set(self.ptext.HOST_HASHES) | {self.ptext.word_hash("buildbox7")}

    def findings(self, rel: str, text: str, hashes=None) -> list[str]:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / rel).parent.mkdir(parents=True, exist_ok=True)
            (Path(d) / rel).write_text(text)
            return export_release.scan(Path(d), self.ptext, self.hashes if hashes is None else hashes)

    def refused(self, rel: str, text: str, kind: str, hashes=None) -> None:
        got = self.findings(rel, text, hashes)
        self.assertTrue(any(f.startswith(f"{rel}:") and kind in f for f in got), got)
        print(f"  [{self._testMethodName}] refused as expected: {got[0]}")

    def test_host_name(self):  # must-fail control
        self.refused("std/k/decl.json", '{"when": "on one H100 (buildbox7)"}\n', "private host")

    def test_private_path(self):  # must-fail control
        self.refused("core/x/src/w.rs", "// weights at " + "/".join(["", "mnt", "data", "someone", "model"]) + "\n",
                     "private path")

    def test_private_path_in_a_planted_test_is_allowed_but_hosts_are_not(self):
        got = self.findings("tools/test_hygiene.py", 'PLANTED = "' + PLANTED_HOME + '"\n')
        self.assertEqual(got, [])
        self.refused("tools/test_hygiene.py", 'PLANTED = "' + PLANTED_HOME + '"  # buildbox7\n', "private host")

    def test_private_address(self):  # must-fail control
        self.refused("tools/run.sh", "curl http://192.168." + "1.20:8000/v1\n", "private IPv4 address")

    def test_credential(self):  # must-fail control
        self.refused("tools/ci.env", "TOKEN=ghp_" + "a1B2" * 9 + "\n", "credential")

    def test_a_link_into_the_private_repository_and_a_mail_address(self):  # must-fail controls
        self.refused("docs/a.md", "[why](https://github.com/uw-syfi/" + "llm-eq/pull/1)\n", "links into the private repository")
        self.refused("docs/a.md", "ask ann.b@" + "corp.com\n", "names a mail address")
        self.assertEqual(self.findings("docs/a.md", "t@example.com, git@github.com:x/y, noreply@anthropic.com, 1+a@users.noreply.github.com\n"), [])
        self.assertEqual(self.findings("LICENSES/MIT.txt", "ann@" + "corp.com\n"), [])

    def test_a_compressed_text_is_read(self):  # must-fail control
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.json.gz").write_bytes(export_release.gzip.compress(b"on buildbox7\n"))
            (Path(d) / "b.gz").write_bytes(b"\x1f\x8b\0 no archive")
            got = export_release.search(Path(d), self.ptext, self.hashes)
            (Path(d) / "theirs").mkdir()
            (Path(d) / "theirs/UPSTREAM.toml").write_text("")
            (Path(d) / "theirs/words.gz").write_bytes(export_release.gzip.compress(b"buildbox7 " + b"gh" + b"p_" + b"a1B2" * 9))
            theirs = export_release.search(Path(d) / ".", self.ptext, self.hashes, ["theirs/words.gz"])
        self.assertEqual(theirs, {"theirs/words.gz": ["theirs/words.gz:1: holds a credential"]})
        self.assertEqual(got, {"a.json.gz": ["a.json.gz:1: names a private host"], "b.gz": None})

    def test_ssh_config_aliases_add_to_the_shared_list(self):  # an extra local source, never a replacement
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "ssh_config"
            cfg.write_text("Host gpuhost3 *.wild github.com\n  HostName gpuhost3.example.org\nHost localhost\n")
            aliases = export_release.ssh_alias_hashes(self.ptext, cfg)
        self.assertEqual(aliases, {self.ptext.word_hash("gpuhost3")})
        self.refused("std/k/notes.md", "measured on gpuhost3\n", "private host", self.hashes | aliases)

    def test_a_clean_tree_passes(self):  # pass control
        self.assertEqual(self.findings("std/k/notes.md", "measured on one H100\n"), [])

    def test_the_real_tree_scans_clean(self):  # one pattern list for PR text and the release tree
        self.assertTrue(self.ptext.HOST_HASHES)
        self.assertEqual(export_release.scan(HERE.parent, self.ptext), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
