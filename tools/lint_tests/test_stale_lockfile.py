"""Lint controls: class StaleLockfile (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import lint_harness
from lint_harness import frozen_copy


class StaleLockfile(unittest.TestCase):
    """The pristine copy's Cargo.lock matches its manifests even when the checkout's (untracked) lock is stale, so
    cargo metadata in a test's hard-link copy never has to rewrite the read-only lock. The control: the same stale
    lock copied without the refresh is refused with "Permission denied"."""

    def fixture(self, root: Path) -> None:
        for crate in ("a", "b"):
            (root / crate / "src").mkdir(parents=True)
            (root / crate / "src" / "lib.rs").write_text("")
        (root / "Cargo.toml").write_text('[workspace]\nmembers = ["a", "b"]\nresolver = "2"\n')
        (root / "a" / "Cargo.toml").write_text('[package]\nname = "a"\nversion = "0.0.0"\nedition = "2021"\n')
        (root / "b" / "Cargo.toml").write_text('[package]\nname = "b"\nversion = "0.0.0"\nedition = "2021"\n')
        # Stale: written before crate b joined the workspace.
        (root / "Cargo.lock").write_text('version = 4\n\n[[package]]\nname = "a"\nversion = "0.0.0"\n')

    def metadata_on_link_copy(self, frozen: Path, link: Path) -> subprocess.CompletedProcess:
        subprocess.run(["cp", "-al", str(frozen), str(link)], check=True)
        return subprocess.run(["cargo", "metadata", "--format-version", "1", "--manifest-path", str(link / "Cargo.toml")],
                              capture_output=True, text=True)

    def test_stale_checkout_lock_is_refreshed_in_the_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            self.fixture(src)
            frozen_copy(src, Path(tmp) / "frozen")
            r = self.metadata_on_link_copy(Path(tmp) / "frozen", Path(tmp) / "link")
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_control_stale_read_only_lock_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, frozen = Path(tmp) / "src", Path(tmp) / "frozen"
            self.fixture(src)
            shutil.copytree(src, frozen)
            for p in frozen.rglob("*"):
                if p.is_file():
                    p.chmod(p.stat().st_mode & ~0o222)
            r = self.metadata_on_link_copy(frozen, Path(tmp) / "link")
            if os.geteuid() == 0:
                self.skipTest("root writes read-only files, so the control cannot fail here")
            self.assertNotEqual(r.returncode, 0, "a stale read-only lock should make cargo metadata fail")
            self.assertIn("Permission denied", r.stderr)
            print(f"  [{self._testMethodName}] rejected as expected")


class FrozenStore(unittest.TestCase):
    """frozen_copy's store: a second copy links the store again and copies only what changed, so it must still
    follow every source edit, never share a write with an earlier copy, reuse the cached lock, and resolve offline."""

    def fixture(self, root: Path, dep: str = "") -> None:
        (root / "a" / "src").mkdir(parents=True)
        (root / "a" / "src" / "lib.rs").write_text("pub fn one() {}\n")
        (root / "Cargo.toml").write_text('[workspace]\nmembers = ["a"]\nresolver = "2"\n')
        (root / "a" / "Cargo.toml").write_text('[package]\nname = "a"\nversion = "0.0.0"\nedition = "2021"\n\n'
                                               f"[dependencies]\n{dep}")

    def test_a_second_copy_follows_an_edit_that_keeps_size_and_mtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, store = Path(tmp) / "src", Path(tmp) / "store"
            self.fixture(src)
            self.assertEqual(frozen_copy(src, Path(tmp) / "c1", store=store), "resolved")
            lib = src / "a" / "src" / "lib.rs"
            st = lib.stat()
            lib.write_text("pub fn two() {}\n")  # same size; mtime put back: only the ctime tells
            os.utime(lib, ns=(st.st_atime_ns, st.st_mtime_ns))
            self.assertEqual(frozen_copy(src, Path(tmp) / "c2", store=store), "cached")
            self.assertEqual((Path(tmp) / "c2" / "a" / "src" / "lib.rs").read_text(), "pub fn two() {}\n")
            self.assertEqual((Path(tmp) / "c1" / "a" / "src" / "lib.rs").read_text(), "pub fn one() {}\n")
            (src / "a" / "src" / "lib.rs").unlink()
            frozen_copy(src, Path(tmp) / "c3", store=store)
            self.assertFalse((Path(tmp) / "c3" / "a" / "src" / "lib.rs").exists())
            self.assertTrue((Path(tmp) / "c2" / "a" / "src" / "lib.rs").exists())
            for p in (Path(tmp) / "c3").rglob("*"):
                if p.is_file():
                    self.assertEqual(p.stat().st_mode & 0o222, 0, p)

    def test_a_store_that_no_run_will_miss_goes(self):
        """Each case is a store of another checkout: (its file `checkout` or none, days since its last run, a run holds its lock)."""
        with tempfile.TemporaryDirectory() as tmp:
            root, here = Path(tmp), Path(tmp) / "here"
            here.mkdir()
            cases = {"gone": (root / "removed", 0, False), "idle": (here, 3, False), "used": (here, 1, False), "held": (root / "removed", 0, True), "unmarked": (None, 9, False)}
            locks = []
            for name, (of, days, held) in cases.items():
                d = root / f"coral-test-lint-store-{os.getuid()}-{name}"
                (d / "tree").mkdir(parents=True)
                locks.append(open(d / "sync.lock", "w"))
                if held:
                    fcntl.flock(locks[-1], fcntl.LOCK_EX)
                if of:
                    (d / "checkout").write_text(str(of))
                    os.utime(d / "checkout", (0, time.time() - days * 86400))
            with mock.patch("tempfile.gettempdir", return_value=tmp):
                mine = lint_harness.store()
                self.assertEqual(lint_harness.store(), mine)
            for f in locks:
                f.close()
            left = {p.name.rsplit("-", 1)[1] for p in root.glob("coral-test-lint-store-*") if p != mine}
            self.assertEqual(left, {"used", "held", "unmarked"})
            self.assertEqual((mine / "checkout").read_text(), str(lint_harness.WS))

    def test_a_manifest_edit_resolves_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, store = Path(tmp) / "src", Path(tmp) / "store"
            self.fixture(src)
            self.assertEqual(frozen_copy(src, Path(tmp) / "c1", store=store), "resolved")
            (src / "b" / "src").mkdir(parents=True)
            (src / "b" / "src" / "lib.rs").write_text("")
            (src / "b" / "Cargo.toml").write_text('[package]\nname = "b"\nversion = "0.0.0"\nedition = "2021"\n')
            (src / "Cargo.toml").write_text('[workspace]\nmembers = ["a", "b"]\nresolver = "2"\n')
            self.assertEqual(frozen_copy(src, Path(tmp) / "c2", store=store), "resolved")
            self.assertIn('name = "b"', (Path(tmp) / "c2" / "Cargo.lock").read_text())

    def test_a_dependency_missing_from_the_cache_drops_the_lock_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            self.fixture(src, 'coral-planted-missing-dependency = "1"\n')
            (src / "Cargo.lock").write_text('version = 4\n\n[[package]]\nname = "a"\nversion = "0.0.0"\n')
            # A proxy that refuses every connection: a network attempt fails at once instead of waiting.
            env = {"CARGO_HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9",
                   "CARGO_NET_RETRY": "0"}
            saved = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                self.assertEqual(frozen_copy(src, Path(tmp) / "c"), "dropped")
                # Control: the same resolve without --offline goes to the registry.
                shutil.copytree(src, Path(tmp) / "online")
                r = subprocess.run(["cargo", "metadata", "--format-version", "1", "--manifest-path",
                                    str(Path(tmp) / "online" / "Cargo.toml")], capture_output=True, text=True)
            finally:
                for k, v in saved.items():
                    os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
            self.assertFalse((Path(tmp) / "c" / "Cargo.lock").exists(), "a stale lock must not stay in the copy")
            self.assertNotEqual(r.returncode, 0)
            self.assertRegex(r.stderr, r"(?i)updating|registry|index", r.stderr)
            last = r.stderr.strip().splitlines()[-1]
            print(f"  [{self._testMethodName}] online resolve rejected as expected: {last}")
