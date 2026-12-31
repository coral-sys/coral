"""Lint controls: classes ToolInstall and ToolBuild (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from lint_harness import HERE


class ToolInstall(unittest.TestCase):
    """lint.sh installs its pinned tools in a $(...) substitution, where set -e does not apply: a failed install must
    still fail `lint.sh tools`, never print the path of a binary that is not there (a CI job's tests then all failed
    with FileNotFoundError on that path, the install's own error hidden)."""
    FAKE_CARGO = ("#!/bin/sh\n[ -n \"$FAKE_CARGO_FAIL\" ] && { echo 'fake cargo: install failed' >&2; exit 101; }\n"
                  "root=; for a; do [ \"$prev\" = --root ] && root=$a; prev=$a; pkg=$a; done\n"
                  "mkdir -p \"$root/bin\" && printf '#!/bin/sh\\n' > \"$root/bin/$pkg\" && chmod +x \"$root/bin/$pkg\"\n")

    def tools(self, *names: str, **env: str) -> tuple[subprocess.CompletedProcess, Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        (tmp / "bin").mkdir()
        (tmp / "bin" / "cargo").write_text(self.FAKE_CARGO)
        (tmp / "bin" / "cargo").chmod(0o755)
        full = {**os.environ, "PATH": f"{tmp / 'bin'}{os.pathsep}{os.environ['PATH']}", "CI_CACHE_DIR": str(tmp), **env}
        return subprocess.run(["bash", str(HERE / "lint.sh"), "tools", *names], capture_output=True, text=True,
                              env=full), tmp

    def test_installed_tools_are_printed(self):  # positive control: the fake cargo is a working install
        r, tmp = self.tools()
        self.assertEqual(r.returncode, 0, r.stderr)
        paths = dict(line.split("=", 1) for line in r.stdout.splitlines())
        self.assertEqual(sorted(paths), ["STRATA", "VERUS_LINT_AST", "VERUS_MUTANTS", "VLA_CACHE"])
        cache = paths.pop("VLA_CACHE")  # verus-lint-ast's result cache: a directory under CI_CACHE_DIR, not a tool
        self.assertTrue(cache.startswith(str(tmp / "vla-cache")), cache)
        for p in paths.values():
            self.assertTrue(os.access(p, os.X_OK), p)
            self.assertTrue(p.startswith(str(tmp / "tools")), p)

    def test_failed_install_fails_and_prints_no_path(self):  # negative control
        r, _ = self.tools(FAKE_CARGO_FAIL="1")
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertNotIn("=", r.stdout)
        self.assertIn("fake cargo: install failed", r.stderr)
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_no_tool_is_handed_out_where_none_may_run(self):  # test_bar.py's runs (lint_controls.sh)
        r, tmp = self.tools(NO_LINT_TOOLS="1")
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertNotIn("=", r.stdout)
        self.assertIn("no lint tool may run in this suite", r.stderr)
        # an installed tool is refused too, not only an install
        env = {**os.environ, "CI_CACHE_DIR": str(tmp), "PATH": f"{tmp / 'bin'}{os.pathsep}{os.environ['PATH']}"}
        cmd = ["bash", str(HERE / "lint.sh"), "tools", "cargo-strata"]
        self.assertEqual(subprocess.run(cmd, capture_output=True, env=env).returncode, 0)
        self.assertNotEqual(subprocess.run(cmd, capture_output=True, env={**env, "NO_LINT_TOOLS": "1"}).returncode, 0)

    def test_a_named_tool_is_the_only_one_installed(self):
        """A job that uses one tool never waits for a build of another: a newly pinned verus-lint-ast
        takes long enough to build that a job which only needs cargo-verus-mutants would run out of its limit."""
        r, tmp = self.tools("cargo-verus-mutants")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual([line.split("=")[0] for line in r.stdout.splitlines()], ["VERUS_MUTANTS"])
        installed = sorted(d.name.rsplit("-", 1)[0] for d in (tmp / "tools").iterdir() if d.is_dir())
        self.assertEqual(installed, ["cargo-verus-mutants"])

    def test_an_unknown_tool_name_fails(self):  # negative control
        r, tmp = self.tools("cargo-verus-mutant")
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertEqual(r.stdout, "")
        self.assertIn("no pinned tool named cargo-verus-mutant ", r.stderr)
        self.assertFalse((tmp / "tools").exists())
        print(f"  [{self._testMethodName}] rejected as expected")


class ToolBuild(unittest.TestCase):
    """Each pinned commit's own code is what gets installed, whatever the job's CARGO_TARGET_DIR holds."""
    # cargo's reuse, as measured: a target directory that already holds the package at this version gives its old
    # code again. The installed binary prints the commit it was compiled from.
    FAKE_CARGO = ("#!/bin/sh\ntarget=$CARGO_TARGET_DIR root= rev=\n"
                  "for a; do case $prev in --root) root=$a ;; --rev) rev=$a ;; --target-dir) target=$a ;; esac; prev=$a pkg=$a; done\n"
                  "mkdir -p \"$target\" \"$root/bin\"\n[ -e \"$target/$pkg\" ] || echo \"$rev\" > \"$target/$pkg\"\n"
                  "[ -n \"$FAKE_CARGO_CUT\" ] && exit 1\n"
                  "printf '#!/bin/sh\\necho %s\\n' \"$(cat \"$target/$pkg\")\" > \"$root/bin/$pkg\" && chmod +x \"$root/bin/$pkg\"\n")
    OLD, NEW = "a" * 40, "b" * 40

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        (self.tmp / "bin").mkdir()
        (self.tmp / "ws/tools").mkdir(parents=True)
        (self.tmp / "bin/cargo").write_text(self.FAKE_CARGO)
        (self.tmp / "bin/cargo").chmod(0o755)
        shutil.copy(HERE / "lint.sh", self.tmp / "ws/tools/lint.sh")

    def compiled_from(self, rev: str, **env: str) -> str | None:
        """The commit the verus-lint-ast that `lint.sh tools` gives for a pin of `rev` was compiled from; None: it failed."""
        pins = (HERE / "lint-tools.env").read_text()
        (self.tmp / "ws/tools/lint-tools.env").write_text(re.sub(r"(?m)^VERUS_LINT_REV=\w+", f"VERUS_LINT_REV={rev}", pins))
        full = {**os.environ, "PATH": f"{self.tmp / 'bin'}{os.pathsep}{os.environ['PATH']}", "CI_CACHE_DIR": str(self.tmp),
                "CARGO_TARGET_DIR": str(self.tmp / "job-target"), **env}
        r = subprocess.run(["bash", str(self.tmp / "ws/tools/lint.sh"), "tools", "verus-lint-ast"], capture_output=True,
                           text=True, env=full)
        if r.returncode:
            return None
        path = dict(ln.split("=", 1) for ln in r.stdout.splitlines())["VERUS_LINT_AST"]
        return subprocess.run([path], capture_output=True, text=True).stdout.strip()

    def test_rustc_s_libraries_are_the_pinned_ones(self):
        """verus-lint-impls links rustc's own libraries, which lint.sh fetches: only the pinned archive is built with, and it is gone after."""
        (self.tmp / "component/lib").mkdir(parents=True)
        subprocess.run(["tar", "-cJf", str(self.tmp / "dev.tar.xz"), "-C", str(self.tmp), "--transform", "s,^,a/,", "component"], check=True)
        (self.tmp / "bin/curl").write_text('#!/bin/sh\nfor a; do [ "$prev" = -o ] && cp "$FAKE_ARCHIVE" "$a"; prev=$a; done\n')
        (self.tmp / "bin/rustc").write_text("#!/bin/sh\necho /sys\n")
        (self.tmp / "bin/cargo").write_text(self.FAKE_CARGO + '[ -d "$target/rustc-dev/lib" ] && echo "$RUSTFLAGS" > "$root/flags"\n')
        for name in ("curl", "rustc"):
            (self.tmp / "bin" / name).chmod(0o755)
        sha = subprocess.run(["sha256sum", str(self.tmp / "dev.tar.xz")], capture_output=True, text=True, check=True).stdout.split()[0]
        pins = re.sub(r"(?m)^RUSTC_DEV_SHA256=\w+", f"RUSTC_DEV_SHA256={sha}", (HERE / "lint-tools.env").read_text())
        (self.tmp / "ws/tools/lint-tools.env").write_text(pins)
        env = {**os.environ, "PATH": f"{self.tmp / 'bin'}{os.pathsep}{os.environ['PATH']}", "CI_CACHE_DIR": str(self.tmp)}
        cmd = ["bash", str(self.tmp / "ws/tools/lint.sh"), "tools", "verus-lint-impls"]
        r = subprocess.run(cmd, capture_output=True, text=True, env={**env, "FAKE_ARCHIVE": str(self.tmp / "bin/curl")})  # planted: another file
        self.assertNotEqual(r.returncode, 0, r.stdout)
        self.assertEqual((r.stdout, [p.name for p in (self.tmp / "tools").glob("*/bin")]), ("", []), r.stderr)
        r = subprocess.run(cmd, capture_output=True, text=True, env={**env, "FAKE_ARCHIVE": str(self.tmp / "dev.tar.xz")})
        self.assertRegex(r.stdout, r"^VERUS_LINT_IMPLS=\S+/bin/verus-lint-impls\n$", r.stderr)
        (flags,) = (self.tmp / "tools").glob("verus-lint-impls-*/flags")
        self.assertRegex(flags.read_text(), r"-L \S+/rustc-dev/lib/rustlib/\S+/lib -L native=/sys/lib -C link-arg=-Wl,-rpath,/sys/lib")
        self.assertEqual([p.name for p in (self.tmp / "tools").glob("*.target")], [])

    def test_a_pin_bump_never_runs_the_old_code(self):
        self.assertEqual([self.compiled_from(r) for r in (self.OLD, self.NEW, self.OLD)], [self.OLD, self.NEW, self.OLD])
        self.assertEqual([p.name for p in (self.tmp / "tools").glob("*.target")], [])  # nothing left behind

    def test_a_copy_built_in_a_shared_target_directory_is_built_again(self):
        """A runner may hold the new commit's directory with the old commit's code, and no mark."""
        d = self.tmp / "tools" / f"verus-lint-ast-{self.NEW}/bin"
        d.mkdir(parents=True)
        (d / "verus-lint-ast").write_text(f"#!/bin/sh\necho {self.OLD}\n")
        (d / "verus-lint-ast").chmod(0o755)
        self.assertEqual(self.compiled_from(self.NEW), self.NEW)
        self.assertEqual(self.compiled_from(self.NEW, PATH="/usr/bin:/bin"), self.NEW)  # kept: no second build

    def test_a_cut_build_goes_on_from_its_own_directory(self):
        self.assertIsNone(self.compiled_from(self.NEW, FAKE_CARGO_CUT="1"))
        self.assertTrue((self.tmp / "tools" / f"verus-lint-ast-{self.NEW}.target/verus-lint-ast").exists())
        self.assertEqual(self.compiled_from(self.NEW), self.NEW)
