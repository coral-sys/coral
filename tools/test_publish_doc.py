#!/usr/bin/env python3
"""Negative controls for tools/publish.py's runs that build (--doc, --doc-package; what --standalone leaves to an archive's own build): each builds std-only crates with
cargo doc, up to 25 s a test, so they are not in test_publish.py, which the bar runs on every manifest edit.

Run: python3 coral/tools/test_publish_doc.py   (needs cargo; no network)
"""
# bar-reads: coral/tools/publish.py coral/tools/test_publish.py

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import publish  # noqa: E402
from test_publish import Tree, WS  # noqa: E402


class PublishDoc(Tree):
    def test_doc_refuses_broken_and_private_links(self):  # --doc; builds one std-only crate (cargo-coral)
        # Its own target, never the caller's CARGO_TARGET_DIR: publish.doc deletes doc/'s cross-crate files outside
        # cargo's lock, so on a shared target it would race another lane's `cargo doc` (rmtree of doc/search.index while
        # rustdoc writes into it: "Directory not empty"). The directory outlives the per-subtest copies,
        # so cargo-coral (std only) builds once.
        target = tempfile.TemporaryDirectory()
        self.addCleanup(target.cleanup)
        env = dict(os.environ, CARGO_TARGET_DIR=target.name)
        quiet = {"capture_output": True, "text": True, "env": env}
        lib = "tools/cli/src/lib.rs"
        for planted, why in (("[`no_such_item`]", "unresolved link"), ("[`private_marker`]", "private item")):
            with self.subTest(planted=planted):
                self.tearDown()
                self.setUp()
                self.edit(lib, "//!\n", f"//! {planted}\n//!\n")
                (self.root / lib).write_text((self.root / lib).read_text() + "\nfn private_marker() {}\n")
                r = publish.doc(self.root, ["cargo-coral"], Path(env["CARGO_TARGET_DIR"]), **quiet)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn(why, r.stderr)
                self.assertIn(planted.strip("[]`"), r.stderr)
                print(f"  [{self._testMethodName}] rejected as expected: {why} `{planted.strip('[]`')}`")
        self.tearDown()
        self.setUp()
        r = publish.doc(self.root, ["cargo-coral"], Path(env["CARGO_TARGET_DIR"]), **quiet)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_doc_covers_unpublished_members(self):  # `publish.py --doc` end to end on a one-crate workspace
        # The member is `publish = false`, so it is outside the crates.io set: --doc must still document it, and a
        # broken link in it must fail the run.
        with tempfile.TemporaryDirectory() as t:
            ws = Path(t) / "ws"
            (ws / "inner/src").mkdir(parents=True)
            shutil.copy(WS / "rust-toolchain.toml", ws)  # coral's toolchain, so no other one is fetched
            (ws / "Cargo.toml").write_text('[workspace]\nmembers = ["inner"]\nresolver = "2"\n')
            (ws / "inner/Cargo.toml").write_text('[package]\nname = "inner"\nversion = "0.1.0"\nedition = "2021"\n'
                                                 'publish = false\n')
            lib = ws / "inner/src/lib.rs"
            env = dict(os.environ, CARGO_TARGET_DIR=str(Path(t) / "target"))

            def run() -> subprocess.CompletedProcess:
                return subprocess.run([sys.executable, str(HERE / "publish.py"), "--workspace", str(ws), "--standalone", "inner", "--doc"],
                                      capture_output=True, text=True, env=env)

            lib.write_text("//! A crate outside the crates.io set; see [`no_such_item`].\npub fn f() {}\n")
            r = run()
            self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("unresolved link to `no_such_item`", r.stderr)
            self.assertIn("could not document `inner`", r.stderr)
            print(f"  [{self._testMethodName}] rejected as expected: unresolved link in unpublished crate `inner`")
            lib.write_text("//! A crate outside the crates.io set; see [`f`].\npub fn f() {}\n")
            r = run()
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("cargo doc ok for all 1 workspace members", r.stdout)

    def test_doc_package_documents_only_the_named_members(self):  # --doc-package, bar.sh's crate-scoped doc run
        with tempfile.TemporaryDirectory() as t:
            ws = Path(t) / "ws"
            for name in ("good", "broken"):
                (ws / name / "src").mkdir(parents=True)
                (ws / name / "Cargo.toml").write_text(f'[package]\nname = "{name}"\nversion = "0.1.0"\n'
                                                      'edition = "2021"\npublish = false\n')
            shutil.copy(WS / "rust-toolchain.toml", ws)
            (ws / "Cargo.toml").write_text('[workspace]\nmembers = ["good", "broken"]\nresolver = "2"\n')
            (ws / "good/src/lib.rs").write_text("//! See [`f`].\npub fn f() {}\n")
            (ws / "broken/src/lib.rs").write_text("//! See [`no_such_item`].\npub fn f() {}\n")
            env = dict(os.environ, CARGO_TARGET_DIR=str(Path(t) / "target"))

            def run(*args: str, own: tuple[str, ...] = ("--standalone", "good")) -> subprocess.CompletedProcess:
                return subprocess.run([sys.executable, str(HERE / "publish.py"), "--workspace", str(ws), *own, *args],
                                      capture_output=True, text=True, env=env)

            r = run("--doc-package", "good")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("cargo doc ok for good", r.stdout)
            self.assertNotIn("broken", r.stderr)
            # negative control: a workspace that does not name its own is asked for Coral's two
            r = run("--doc-package", "good", own=())
            self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
            for gone in publish.STANDALONE:
                self.assertIn(f"{gone}: asked to stand alone", r.stdout)
            # negative controls: the named broken member fails; an unknown name is refused, never skipped
            r = run("--doc-package", "good", "--doc-package", "broken")
            self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("unresolved link to `no_such_item`", r.stderr)
            r = run("--doc-package", "nosuch")
            self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("--doc-package names no workspace member: nosuch", r.stdout)
            print(f"  [{self._testMethodName}] rejected as expected: broken named member, unknown member")

    def test_a_read_out_of_an_outside_crate_is_found_by_its_archives_build(self):  # what the help of --standalone says of a source
        """publish.py asks the manifests of another workspace, and verus-lint's archive-reads only Coral's crates. The build of the archive finds the read; a test's read is found only by the tests in it."""
        read = 'pub const WORDS: &str = include_str!("../../words.txt");\n'
        for name, lib, test, package, tests in (("a source", read, "", False, None), ("a test", "", read, True, False), ("neither", "", "", True, True)):
            with self.subTest(name), tempfile.TemporaryDirectory() as t:
                ws, target = Path(t) / "ws", Path(t) / "target"
                for d in ("inner/src", "inner/tests"):
                    (ws / d).mkdir(parents=True)
                shutil.copy(WS / "rust-toolchain.toml", ws)
                (ws / "words.txt").write_text("words\n")
                (ws / "Cargo.toml").write_text('[workspace]\nmembers = ["inner"]\nresolver = "2"\n')
                (ws / "inner/Cargo.toml").write_text('[package]\nname = "inner"\nversion = "0.1.0"\nedition = "2021"\npublish = false\n')
                (ws / "inner/src/lib.rs").write_text(lib)
                (ws / "inner/tests/one.rs").write_text(test + "#[test]\nfn one() {}\n")
                env = dict(os.environ, CARGO_TARGET_DIR=str(target))

                def run(*cmd: str, at: Path = ws) -> subprocess.CompletedProcess:
                    return subprocess.run(cmd, cwd=at, capture_output=True, text=True, env=env)

                def judge(r: subprocess.CompletedProcess, ok: bool) -> None:
                    self.assertEqual(r.returncode == 0, ok, r.stdout + r.stderr)
                    if not ok:
                        self.assertRegex(r.stderr, r"couldn't read `.*words\.txt`")

                judge(run("cargo", "test", "--offline"), True)  # in the checkout nothing is missing
                judge(run(sys.executable, str(HERE / "publish.py"), "--workspace", str(ws), "--standalone", "inner"), True)
                judge(run("cargo", "package", "--offline", "-p", "inner"), package)
                if tests is not None:
                    shutil.copy(WS / "rust-toolchain.toml", target / "package/inner-0.1.0")
                    judge(run("cargo", "test", "--offline", at=target / "package/inner-0.1.0"), tests)

    def test_doc_recovers_from_a_half_written_search_index(self):  # --doc; a cancelled doc job's leftovers
        target = tempfile.TemporaryDirectory()
        self.addCleanup(target.cleanup)
        tdir = Path(target.name)  # its own target: the plant corrupts doc/, never a shared one (cargo-coral is std-only)
        env = dict(os.environ, CARGO_TARGET_DIR=str(tdir))
        quiet = {"capture_output": True, "text": True, "env": env}
        lib, page = self.root / "tools/cli/src/lib.rs", tdir / "doc/cargo_coral/index.html"

        def touch(word: str) -> None:  # a changed doc comment, so rustdoc runs again and rewrites the search index
            lines = lib.read_text().split("\n", 1)
            lib.write_text(lines[0] + f" {word}\n" + lines[1])

        def cut_off() -> None:  # what a doc job killed while rustdoc writes the index leaves behind
            for f in (tdir / "doc/search.index/entry").iterdir():
                f.write_bytes(f.read_bytes()[:100])

        r = publish.doc(self.root, ["cargo-coral"], tdir, **quiet)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(page.is_file())
        # The plant is the real failure: plain cargo doc over the leftovers fails rustdoc as on the CI runner.
        cut_off()
        touch("planted1")
        r = subprocess.run(["cargo", "doc", "--manifest-path", str(self.root / "Cargo.toml"), "--no-deps", "-p",
                            "cargo-coral"], **quiet)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("failed to read column from disk", r.stderr)
        print(f"  [{self._testMethodName}] the planted half-written index fails plain cargo doc as on the CI runner")
        # publish.doc deletes the shared index first, so the same leftovers do not fail it.
        cut_off()
        touch("planted2")
        r = publish.doc(self.root, ["cargo-coral"], tdir, **quiet)
        self.assertEqual(r.returncode, 0, r.stderr)
        # With no source change cargo still regenerates deleted docs.
        page.unlink()
        r = publish.doc(self.root, ["cargo-coral"], tdir, **quiet)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(page.is_file(), "cargo treated the deleted docs as fresh")
        # On the same warm target, a planted rustdoc warning still fails the run (the warning is re-emitted).
        self.edit("tools/cli/src/lib.rs", "//!\n", "//! [`no_such_item`]\n//!\n")
        r = publish.doc(self.root, ["cargo-coral"], tdir, **quiet)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no_such_item", r.stderr)

    def test_doc_does_not_merge_into_earlier_runs(self):  # the CI runner's doc/ holds every crate of earlier runs
        with tempfile.TemporaryDirectory() as t:
            ws, tdir = Path(t) / "ws", Path(t) / "target"
            for name in ("alpha", "beta"):
                (ws / name / "src").mkdir(parents=True)
                (ws / name / "Cargo.toml").write_text(f'[package]\nname = "{name}"\nversion = "0.1.0"\n'
                                                      'edition = "2021"\npublish = false\n')
                (ws / name / "src/lib.rs").write_text(f"//! Crate {name}.\npub trait T{name} {{}}\n"
                                                      f"pub struct S{name};\nimpl Clone for S{name} {{\n"
                                                      f"    fn clone(&self) -> Self {{ S{name} }}\n}}\n")
            shutil.copy(WS / "rust-toolchain.toml", ws)
            (ws / "Cargo.toml").write_text('[workspace]\nmembers = ["alpha", "beta"]\nresolver = "2"\n')
            quiet = {"capture_output": True, "text": True, "env": dict(os.environ, CARGO_TARGET_DIR=str(tdir))}
            lib = ws / "beta/src/lib.rs"

            def change_beta(word: str) -> None:
                lib.write_text(lib.read_text().replace("Crate beta", f"Crate beta {word}"))

            def plain() -> subprocess.CompletedProcess:  # cargo doc without publish.doc's clear, with its flags
                return subprocess.run(["cargo", "doc", "--manifest-path", str(ws / "Cargo.toml"), "--no-deps",
                                       "--workspace"], capture_output=True, text=True,
                                      env=dict(quiet["env"], RUSTDOCFLAGS="-D warnings"))

            r = plain()
            self.assertEqual(r.returncode, 0, r.stderr)
            # Every top-level entry rustdoc writes is a crate's own, a fixed asset or a shared file publish.doc deletes:
            # a toolchain that adds a new merged file fails here, before CI pays for it.
            top = {p.name for p in (tdir / "doc").iterdir()}
            self.assertEqual(top - {"alpha", "beta"} - set(publish.DOC_ASSETS) - set(publish.DOC_SHARED), set(), top)
            self.assertTrue({"search.index", "crates.js", "trait.impl"} <= top, top)  # the list names real files
            # negative control: plain cargo doc of beta alone merges into the index alpha's earlier run wrote
            change_beta("one")
            r = plain()
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn("Documenting alpha", r.stderr)
            self.assertIn("alpha", (tdir / "doc/crates.js").read_text())
            # publish.doc: beta alone is documented, into an index that holds beta only; alpha stays fresh, pages kept
            change_beta("two")
            alpha_page = tdir / "doc/alpha/index.html"
            alpha_mtime = alpha_page.stat().st_mtime_ns
            r = publish.doc(ws, None, tdir, **quiet)  # cargo doc --quiet: the pages tell what was documented
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("beta two", (tdir / "doc/beta/index.html").read_text())
            self.assertEqual(alpha_page.stat().st_mtime_ns, alpha_mtime)
            crates = (tdir / "doc/crates.js").read_text()
            self.assertTrue("beta" in crates and "alpha" not in crates, crates)
            print(f"  [{self._testMethodName}] plain cargo doc merged into alpha's earlier index; publish.doc did not")


if __name__ == "__main__":
    unittest.main(verbosity=2)
