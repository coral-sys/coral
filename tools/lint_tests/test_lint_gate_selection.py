"""Lint controls: class LintGateSelection (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lint_harness import HERE, WS, real_cargo

# tools/kbuild, built from parts: a whole-string literal naming it would make the control selector pick this file for
# any kbuild data change, though the kbuild gate is stubbed here and no kbuild file can change these verdicts.
KB = "k" + "build"

# The parked gate's one command, the gate these tests select alone.
ONE = "parked"
ONE_CHECK = r"^python3 \S+/parked\.py "


def absolute(args) -> tuple[str, ...]:
    """ARGS for a lint.sh run in the absolute mode unless they name a base: these tests judge lint.sh's own logic, and
    its default base (the merge base with origin/main) depends on the checkout they run in."""
    return tuple(args) if args and args[0] in ("--base", "--no-base") else ("--no-base", *args)

class LintGateSelection(unittest.TestCase):
    """lint.sh --only/--skip: a bad list is a tool error, an unselected gate is named in the log, and CI's split of the
    gates across jobs (one --only job, one --skip job with the same list) leaves no gate out."""

    # The selection tests check lint.sh's own logic, never a gate's verdict on this tree: each selected gate's
    # commands are stubs on PATH that log their arguments and exit 0, so a gate's verdict on this tree (or a concurrent
    # build) never decides a selection test.
    # The kbuild gate's `python3 -I tools/kbuild/test_*.py` is stubbed too: run for real, its test files take
    # seconds alone and many minutes under the full suite's load, nearly all of test_skip_runs_every_other_gate.
    def stubbed(self, tmp: str, *args: str) -> tuple[subprocess.CompletedProcess, list[str]]:
        """Run lint.sh ARGS with `cargo` and the python3 tools under tools/ stubbed (any other python3 run uses the
        real interpreter); returns the run and the stub log, one line per stubbed command."""
        log = Path(tmp) / "stub.log"
        log.touch()
        # `cargo install` stays real: lint.sh installs its pinned tools before it reads its arguments (a no-op once
        # they are in the cache, which tools() fills before any test runs).
        real = real_cargo()
        (Path(tmp) / "cargo").write_text(f'#!/bin/sh\n[ "$1" = install ] && exec {real} "$@"\n'
                                         'printf "%s\\n" "cargo $*" >> "$STUB_LOG"\n'
                                         f'[ "$1 $2" = "metadata --no-deps" ] && exec {sys.executable} {tmp}/members.py\nexit 0\n')
        # tests/external: its script reads which folders cargo has as crates. The answer here is by the manifests alone: the copy of Coral that they name is not made, since its tool is a stub too.
        (Path(tmp) / "members.py").write_text('import json\nfrom pathlib import Path\n'
                                              'at = [str(f) for f in Path.cwd().rglob("Cargo.toml") if f.parent != Path.cwd()]\n'
                                              'print(json.dumps({"packages": [{"id": f, "manifest_path": f} for f in at], "workspace_members": at}))\n')
        (Path(tmp) / "python3").write_text('#!/bin/sh\ncase "$1" in\n'
                                           f'  {HERE}/*) printf "%s\\n" "python3 $*" >> "$STUB_LOG"; exit 0 ;;\n'
                                           # `python3 -I tools/kbuild/test_*.py`: the kbuild gate's test files
                                           f'  -I) case "$2" in {HERE}/*) printf "%s\\n" "python3 $*" >> "$STUB_LOG"; exit 0 ;; esac ;;\n'
                                           f'esac\nexec {sys.executable} "$@"\n')
        for f in ("cargo", "python3"):
            (Path(tmp) / f).chmod(0o755)
        # A build folder of its own, and no store of built crates: with either of the real ones the external gate's script waits for the lock of a real build.
        env = dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}", STUB_LOG=str(log), CARGO_TARGET_DIR=f"{tmp}/target", TYPES_STORE="")
        r = subprocess.run(["bash", str(HERE / "lint.sh"), *absolute(args)], capture_output=True, text=True, env=env)
        return r, log.read_text().splitlines()

    def lint(self, *args: str) -> subprocess.CompletedProcess:
        with tempfile.TemporaryDirectory() as tmp:
            return self.stubbed(tmp, *args)[0]

    def test_bad_lists_are_tool_errors(self):
        for args in (["--only", "nosuch"], ["--skip", "parked,nosuch"], ["--only", ","], ["--only"],
                     ["--only", ONE, "extra"]):
            r = self.lint(*args)
            self.assertEqual(r.returncode, 2, (args, r.stdout, r.stderr))

    def test_only_runs_the_named_gate_and_names_the_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            r, ran = self.stubbed(tmp, "--only", ONE)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for name in ("strata", "ast", "meta", "ceilings", "doc", "hygiene", "stoplist", "rights", "claimhome", "complete",
                     "sites", "mutate", "manual"):
            self.assertIn(f"(not selected in this run: {name})", r.stdout)
        self.assertNotIn(f"(not selected in this run: {ONE})", r.stdout)
        # It ran (its one command) and nothing else did: an unselected gate's stubbed command would be logged.
        self.assertEqual(len(ran), 1, ran)
        self.assertRegex(ran[0], ONE_CHECK)

    def test_the_skills_gate_fails_with_either_lint(self):
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "python3"
            for red, want in (("skill_lint.py", 1), ("skill_scope_lint.py", 1), ("neither", 0)):
                stub.write_text(f'#!/bin/sh\ncase "$1" in\n  */{red}) exit 1 ;;\n  */skill_*) exit 0 ;;\nesac\n'
                                f'exec {sys.executable} "$@"\n')
                stub.chmod(0o755)
                with self.subTest(red):
                    r = subprocess.run(["bash", str(HERE / "lint.sh"), "--no-base", "--only", "skills"], capture_output=True,
                                       text=True, env=dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}"))
                    self.assertEqual(r.returncode, want, r.stdout + r.stderr)

    def test_skip_runs_every_other_gate(self):  # the converse: --skip leaves out only the named gates
        with tempfile.TemporaryDirectory() as tmp:
            r, ran = self.stubbed(tmp, "--skip", "strata,ast,sites,mutate,manual")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        for name in ("strata", "ast", "sites", "mutate", "manual"):
            self.assertIn(f"(not selected in this run: {name})", r.stdout)
        for name in ("prsize", "meta", "ceilings", KB, "doc", "hygiene", "skills", "scan", "parked", "stoplist",
                     "rights", "claimhome", "complete"):
            self.assertNotIn(f"(not selected in this run: {name})", r.stdout)
        # claim_home runs only where core/ or std/ changed, so it is not counted.
        tools_run = [m.group(1) for ln in ran if (m := re.search(r"(\w+)\.py", ln)) and f"/{KB}/" not in ln and m.group(1) != "claim_home"]
        # kbuild: each of its test files once, as a stub (the list is lint.sh's own).
        kbuild = re.search(r"local files=\(([^)]*)\)", (HERE / "lint.sh").read_text()).group(1).split()
        self.assertEqual(sorted(ln.rsplit("/", 1)[1] for ln in ran if f"/{KB}/" in ln), sorted(kbuild), ran)
        # publish twice: meta's metadata check, then doc's rustdoc alone (--no-metadata). Sorted: lint.sh runs its
        # gates concurrently (CORAL_LINT_JOBS), so the order the tools start in is not the step order.
        self.assertEqual(sorted(tools_run), sorted(["pr_size", "publish_freeze", "publish", "ceilings_check", "publish",
                                                    "hygiene", "export_release", "parked", "stop_list", "move_rights",
                                                    "affected", "sync_tree"]), ran)
        self.assertEqual(len([ln for ln in ran if re.search(r"publish\.py .*--no-metadata --doc$", ln)]), 1, ran)

    def test_failed_steps_are_named_where_they_fail_and_in_a_summary(self):
        # Negative control: an early step's tool error (rc 2) with no error line of its own, and a
        # later step's finding (rc 1). The exit is the largest code; the log names each failed step and its code at
        # once and in a summary before the exit, so the failure is not read as the last step's.
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "python3"
            stub.write_text('#!/bin/sh\ncase "$*" in\n'
                            '  *tools/hygiene.py*) echo "NOTE: planted tool error"; exit 2 ;;\n'
                            '  *tools/affected.py*) echo "error: planted finding"; exit 1 ;;\n'
                            f'esac\nexec {sys.executable} "$@"\n')
            stub.chmod(0o755)
            env = dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}")
            r = subprocess.run(["bash", str(HERE / "lint.sh"), "--no-base", "--only", "hygiene,complete"],
                               capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("FAIL: hygiene rc=2", r.stdout)
        self.assertIn("FAIL: complete rc=1", r.stdout)
        self.assertEqual(r.stdout.strip().splitlines()[-1], "lint.sh: FAILED steps: hygiene rc=2, complete rc=1 (exit 2)")
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_a_steps_reason_stands_right_before_its_step_line(self):
        # Negative control: a gate prints its reason to stdout. A run on the pool carries stdout and
        # stderr apart and joins them in any order, so the reason and the `step ..: rc=1` line must be one stream: here
        # the two are read from separate pipes, and all of it is on stdout. A gate's stderr keeps its place too.
        with tempfile.TemporaryDirectory() as tmp:
            stub, gate = Path(tmp) / "python3", Path(tmp) / "gate.py"
            gate.write_text("import sys\nprint('warning: noise')\nprint('hygiene: a count', file=sys.stderr)\n"
                            "print('error: planted reason')\nsys.exit(1)\n")
            stub.write_text(f'#!/bin/sh\ncase "$*" in\n  *tools/hygiene.py*) exec {sys.executable} {gate} ;;\nesac\n'
                            f'exec {sys.executable} "$@"\n')
            stub.chmod(0o755)
            for jobs in ("1", "4"):
                with self.subTest(jobs=jobs):
                    r = subprocess.run(["bash", str(HERE / "lint.sh"), "--no-base", "--only", "hygiene"],
                                       capture_output=True, text=True,
                                       env=dict(os.environ, PATH=f"{tmp}:{os.environ['PATH']}", CORAL_LINT_JOBS=jobs))
                    self.assertEqual((r.returncode, r.stderr), (1, ""), r.stdout)
                    self.assertRegex(r.stdout, r"(?m)^warning: noise\nhygiene: a count\nerror: planted reason\n"
                                               r"   step hygiene: rc=1 in \d+ s\nFAIL: hygiene rc=1$")

    def test_passing_steps_print_no_verdict(self):  # control: no FAIL line and no summary when every step passes
        r = self.lint("--only", "hygiene")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("FAIL:", r.stdout + r.stderr)
        self.assertNotIn("FAILED steps", r.stdout + r.stderr)

    def doc_planned(self, tmp: str, printed: str, *args: str, plan_rc: int = 0, only: str = "doc",
                    publish_stub: str = "# stub: accepts --doc-package --findings-for --no-metadata\n",
                    **env: str) -> tuple[str, list[str]]:
        """lint.sh ARGS --only ONLY (default doc) from a copy of tools/ whose affected.py prints `printed` (exit
        `plan_rc`), whose publish.py is `publish_stub` and whose other python3 tools are stubs; returns stdout and the log
        of the stubbed affected.py and python3 runs."""
        # (Locals avoid the names of functions here, `tools` and `plan`: plan() follows a name to its callers.)
        tdir = Path(tmp) / "coral" / "tools"
        tdir.mkdir(parents=True)
        shutil.copy(HERE / "lint.sh", tdir / "lint.sh")
        shutil.copy(HERE / "lint-tools.env", tdir / "lint-tools.env")
        (tdir / "publish.py").write_text(publish_stub)
        log = Path(tmp) / "stub.log"
        log.touch()
        bin_ = Path(tmp) / "bin"
        bin_.mkdir()
        (bin_ / "python3").write_text('#!/bin/sh\ncase "$1" in\n'
                                      f'  {tdir}/affected.py) shift; echo "affected.py $*" >> "$STUB_LOG"; '
                                      f'printf "%s" "$STUB_PLAN"; exit {plan_rc} ;;\n'
                                      f'  {tdir}/*) printf "%s\\n" "python3 $*" >> "$STUB_LOG"; exit 0 ;;\n'
                                      f'esac\nexec {sys.executable} "$@"\n')
        (bin_ / "python3").chmod(0o755)
        e = {k: v for k, v in os.environ.items() if not k.startswith("CORAL_LINT")}
        e.update(PATH=f"{bin_}:{os.environ['PATH']}", STUB_LOG=str(log), STUB_PLAN=printed, **env)
        r = subprocess.run(["bash", str(tdir / "lint.sh"), *absolute(args), "--only", only], capture_output=True,
                           text=True, env=e)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout, [ln.replace(str(tdir) + "/", "") for ln in log.read_text().splitlines()]

    def test_doc_with_a_base_documents_the_edited_crates(self):
        # A local pre-merge run (lint.sh --base REF, CORAL_LINT_DOC_PACKAGES unset): rustdoc of the edited crates only
        with tempfile.TemporaryDirectory() as tmp:
            err, ran = self.doc_planned(tmp, "full=false\npackages=alpha beta\n", "--base", "origin/main")
        self.assertRegex(ran[0], r"^affected\.py --workspace \S+ --base origin/main --edited --lanes$")
        self.assertRegex(ran[1], r"^python3 publish\.py --workspace \S+ --doc-package alpha --doc-package beta$")
        with tempfile.TemporaryDirectory() as tmp:  # no crate edited: the metadata check alone
            err, ran = self.doc_planned(tmp, "packages=\n", "--base", "origin/main")
        self.assertRegex(ran[1], r"^python3 publish\.py --workspace \S+$")
        self.assertIn("this change edits no crate", err)

    def test_doc_documents_every_member_without_a_usable_selection(self):  # negative control: fail closed
        with tempfile.TemporaryDirectory() as tmp:
            err, ran = self.doc_planned(tmp, "packages=alpha\n", "--base", "origin/main", plan_rc=2)
        self.assertRegex(ran[-1], r"^python3 publish\.py --workspace \S+ --doc$")
        self.assertIn("documenting every member", err)
        # No base (main, the watcher), or a caller that sets the list (coral-next): no selection is read.
        for args, env in (((), {}), (("--base", "origin/main"), {"CORAL_LINT_DOC_PACKAGES": ""})):
            with self.subTest(args=args, env=env), tempfile.TemporaryDirectory() as tmp:
                err, ran = self.doc_planned(tmp, "packages=alpha\n", *args, **env)
                self.assertEqual(len(ran), 1, ran)
                self.assertRegex(ran[0], r"^python3 publish\.py --workspace \S+ --doc$")

    def test_meta_gate_runs_the_metadata_check_before_doc_with_the_callers_scope(self):
        # The metadata check (about 1 s) runs before the slow gates, so its finding shows in seconds.
        steps = re.search(r'^steps="([^"]+)"', (HERE / "lint.sh").read_text(), re.M).group(1).split()
        self.assertLess(steps.index("meta"), steps.index("doc"), steps)
        # CORAL_LINT_META_CRATES set (tools/bar.sh pre-merge, the edited crates; empty: none): only those crates'
        # findings fail; unset (main, coral-main-quick): every crate.
        for env, want in (({"CORAL_LINT_META_CRATES": "alpha beta"}, r" --findings-for alpha beta$"),
                          ({"CORAL_LINT_META_CRATES": ""}, r" --findings-for $"), ({}, r"/coral$")):
            with self.subTest(env=env), tempfile.TemporaryDirectory() as tmp:
                err, ran = self.doc_planned(tmp, "", only="meta", **env)
                self.assertEqual(len(ran), 1, ran)
                self.assertRegex(ran[0], r"^python3 publish\.py --workspace \S+" + want)
                self.assertIn("step meta: rc=0", err)

    def test_doc_skips_or_scopes_the_metadata_check_by_the_meta_gate(self):
        # meta and doc in one run (coral-main-quick's --skip job, a plain lint.sh): doc runs rustdoc alone
        with tempfile.TemporaryDirectory() as tmp:
            err, ran = self.doc_planned(tmp, "", only="meta,doc")
        self.assertEqual(len(ran), 2, ran)  # in either order: the two gates may run at once (CORAL_LINT_JOBS)
        self.assertEqual(len([ln for ln in ran if re.search(r"^python3 publish\.py --workspace \S+ --no-metadata --doc$", ln)]),
                         1, ran)
        # doc alone (coral-next and coral-main-quick lint-doc: every crate; tools/bar.sh's lint-rest after its lint step
        # ran meta: the same scope)
        for env, want in (({}, r" --doc$"), ({"CORAL_LINT_META_CRATES": "alpha"}, r" --findings-for alpha --doc$"),
                          ({"CORAL_LINT_META_CRATES": "alpha", "CORAL_LINT_DOC_PACKAGES": "alpha"},
                           r" --findings-for alpha --doc-package alpha$")):
            with self.subTest(env=env), tempfile.TemporaryDirectory() as tmp:
                err, ran = self.doc_planned(tmp, "", **env)
                self.assertRegex(ran[-1], r"^python3 publish\.py --workspace \S+" + want)

    def test_meta_on_an_older_publish_py_leaves_the_check_to_doc(self):
        # The pool runs main's lint.sh over an older tree whose publish.py has no --findings-for: meta passes with a
        # note and doc runs the whole check as before (fail closed: never no check at all).
        old = "# stub: accepts --doc-package\n"
        with tempfile.TemporaryDirectory() as tmp:
            err, ran = self.doc_planned(tmp, "", only="meta,doc", publish_stub=old, CORAL_LINT_META_CRATES="alpha")
        self.assertIn("this tree's publish.py has no --findings-for; the doc gate runs the metadata check", err)
        self.assertEqual(len(ran), 1, ran)
        self.assertRegex(ran[0], r"^python3 publish\.py --workspace \S+ --doc$")

    def manual_run(self, tmp: str, fail: str = "", args: tuple[str, ...] = ("--no-base",), dealer: str = "",
                   **env: str) -> tuple[int, str, list[str]]:
        """lint.sh ARGS --only manual from a copy of tools/ whose cargo-verus-mutants (and the other installed
        tools) are stubs: `list --manual-only --json` prints two mutants of coral-driver-ffi and one of
        coral-simulated-backend, `run -p PKG` logs PKG and fails (exit 1) for the packages in `fail`; how each was run (incremental or not, its
        --worker-root) goes to runs.log.how. `dealer`: a stand-in for tools/mutate_shard.py. Returns the exit code, stdout and the runs."""
        tdir = Path(tmp) / "coral" / "tools"
        tdir.mkdir(parents=True, exist_ok=True)
        for f in ("lint.sh", "lint-tools.env", "mutate_shard.py"):
            shutil.copy(HERE / f, tdir / f)
        if dealer:
            # It reads the list first, as the real one does: one that ends before lint.sh has written the list breaks the pipe, and the step ends with 2 having run nothing.
            (tdir / "mutate_shard.py").write_text("import sys; sys.stdin.read()\n" + dealer + "\n")
        revs = dict(re.findall(r"(?m)^([A-Z_]+_REV)=(\S+)", (HERE / "lint-tools.env").read_text()))
        log = Path(tmp) / "runs.log"
        log.touch()
        listed = '[{"package":"coral-driver-ffi"},{"package":"coral-driver-ffi"},{"package":"coral-simulated-backend"}]'
        vm = ('#!/bin/sh\nshift\ncase "$1" in\n'
              f"  list) echo '{listed}' ;;\n"
              '  run) p=$4 keep=none; while [ $# -gt 0 ]; do [ "$1" != --worker-root ] || keep=$2; shift; done\n'
              '    echo "$p" >> "$STUB_LOG"; echo "$p incremental=$CARGO_INCREMENTAL keep=$keep" >> "$STUB_LOG.how"\n'
              '    case " $STUB_FAIL " in *" $p "*) exit 1 ;; esac ;;\n'
              "esac\n")
        for name, rev, binary in (("cargo-strata", revs["CARGO_STRATA_REV"], "cargo-strata"),
                                  ("verus-lint-ast", revs["VERUS_LINT_REV"], "verus-lint-ast"),
                                  ("cargo-verus-mutants", revs["VERUS_MUTANTS_REV"], "cargo-verus-mutants")):
            b = Path(tmp) / "cache" / "tools" / f"{name}-{rev}" / "bin" / binary
            b.parent.mkdir(parents=True)
            b.write_text(vm if name == "cargo-verus-mutants" else "#!/bin/sh\nexit 0\n")
            b.chmod(0o755)
            (b.parent.parent / ".own-target").touch()  # lint.sh's mark of a tool it built; without it, it builds again
        e = {k: v for k, v in os.environ.items() if not k.startswith("CORAL_LINT")}
        e.update(CI_CACHE_DIR=str(Path(tmp) / "cache"), CORAL_VLA_CACHE="off", STUB_LOG=str(log), STUB_FAIL=fail,
                 **env)
        r = subprocess.run(["bash", str(tdir / "lint.sh"), *args, "--only", "manual"], capture_output=True, text=True,
                           env=e, timeout=120)
        return r.returncode, r.stdout, log.read_text().split()

    def test_manual_shards_run_each_package_once_and_every_failure_counts(self):
        rows = re.findall(r'(?m)^  "(\S+) \S+"$', (HERE / "lint.sh").read_text().split("manual_rows=(", 1)[1]
                          .split(")", 1)[0])
        self.assertIn("coral-driver-ffi", rows)
        with tempfile.TemporaryDirectory() as tmp:  # unsharded: every package of manual_rows, in order
            rc, err, ran = self.manual_run(tmp)
        self.assertEqual((rc, ran), (0, rows), err)
        for n in (2, len(rows) + 1):  # the shards together run each package exactly once (one shard empty at N+1)
            ran_all = []
            for k in range(1, n + 1):
                with self.subTest(shard=f"{k}/{n}"), tempfile.TemporaryDirectory() as tmp:
                    rc, err, ran = self.manual_run(tmp, CORAL_LINT_MANUAL_SHARD=f"{k}/{n}")
                    self.assertEqual(rc, 0, err)
                    self.assertIn(f"manual: shard {k}/{n}", err)
                    ran_all += ran
            self.assertEqual(sorted(ran_all), sorted(rows), n)
        # Negative controls: a failing package fails the step, and the packages after it still run; a bad shard is a
        # tool error.
        with tempfile.TemporaryDirectory() as tmp:
            rc, err, ran = self.manual_run(tmp, fail=rows[0])
        self.assertEqual((rc, ran), (1, rows), err)
        # The failed package is named last, below the output of those after it.
        self.assertRegex(err, rf"(?m)^manual: FAILED {rows[0]} rc=1 .*\n   step manual: rc=1 in \d+ s\nFAIL: manual rc=1$")
        with tempfile.TemporaryDirectory() as tmp:
            rc, err, ran = self.manual_run(tmp, CORAL_LINT_MANUAL_SHARD="3/2")
        self.assertEqual((rc, ran), (2, []), err)
        # what is dealt and not run is an error, never a green part: here a dealer that names a package of no row
        with tempfile.TemporaryDirectory() as tmp:
            rc, err, ran = self.manual_run(tmp, dealer="print('coral-driver-ffi'); print('coral-gone')", CORAL_LINT_MANUAL_SHARD="1/2")
        self.assertEqual((rc, ran), (2, ["coral-driver-ffi"]), err)
        self.assertIn("manual: FAILED coral-gone was dealt and not run", err)

    def test_manual_mutants_build_incrementally_and_in_a_kept_directory_when_asked(self):
        """Also where the job has CARGO_INCREMENTAL=0 (coral-main-quick): these builds are under one large test crate, one small edit after another."""
        for keep in ("", "/kept/here"):
            with self.subTest(keep=keep), tempfile.TemporaryDirectory() as tmp:
                rc, err, ran = self.manual_run(tmp, CARGO_INCREMENTAL="0", CORAL_LINT_MANUAL_KEEP=keep)
                self.assertEqual(rc, 0, err)
                self.assertGreater(len(ran), 3)
                self.assertEqual((Path(tmp) / "runs.log.how").read_text().splitlines(),
                                 [f"{p} incremental=1 keep={keep or 'none'}" for p in ran])

    def test_an_edit_of_a_manual_mutant_alone_runs_its_package(self):
        # With a base, a change of the mutant list alone runs the package whose code the edited mutant changes, also when
        # its row names one file and its oracle tests another crate. Control: a mutant of no row's code runs nothing.
        rows = re.findall(r'(?m)^  "(\S+) (\S+)"$', (HERE / "lint.sh").read_text().split("manual_rows=(", 1)[1]
                          .split(")", 1)[0])
        self.assertTrue(any(path.endswith(".rs") for _, path in rows), rows)
        for pkg, path in [*rows, (None, "std/none")]:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp:
                # Built from parts: the tree's own list is not read here, so its edits need not select this test.
                listed = Path(tmp) / "coral" / (".verus-mutants" + ".toml")
                listed.parent.mkdir()
                file = path if path.endswith(".rs") else f"{path}/src/lib.rs"
                entry = f'[[manual_mutant]]\nfile = "{file}"\nwith = "%s"\ncommand = ["cargo", "test", "-p", "other"]\n'
                git = ["git", "-C", tmp, "-c", "user.name=t", "-c", "user.email=t@t"]
                subprocess.run([*git, "init", "-q"], check=True)
                for text in ("a", "b"):
                    listed.write_text(entry % text)
                    subprocess.run([*git, "add", str(listed)], check=True)
                    subprocess.run([*git, "commit", "-qm", text], check=True)
                rc, err, ran = self.manual_run(tmp, args=("--base", "HEAD~1"))
                self.assertEqual((rc, ran), (0, [pkg] if pkg else []), err)

    def test_ci_split_covers_every_gate(self):
        # The workflow that runs lint.sh's gates as parallel jobs: the fast main watcher (coral-next runs no lint gate).
        for name in ("coral-main-quick.yml",):
            with self.subTest(workflow=name):
                wf = (WS.parent / ".github" / "workflows" / name).read_text()
                only = re.findall(r"coral/tools/lint\.sh (?:--no-base )?--only (\S+)", wf)
                skip = re.findall(r"coral/tools/lint\.sh (?:--no-base )?--skip (\S+)", wf)
                # The main watcher runs main in the absolute mode: every run says --no-base (lint.sh's default is the
                # merge base with origin/main, which a shallow CI checkout may lack).
                runs = re.findall(r"coral/tools/lint\.sh(?!\s+tools\b)[^\n]*", wf)
                self.assertTrue(runs and all("--no-base" in r for r in runs), runs)
                self.assertEqual(len(skip), 1, skip)
                named = [g for o in only for g in o.split(",")]
                self.assertEqual(len(named), len(set(named)), f"a gate in two --only jobs runs twice: {only}")
                self.assertEqual(sorted(named), sorted(skip[0].split(",")),
                                 "the --only jobs together and the --skip job must name the same gates")
                self.assertNotRegex(wf, r"(?m)coral/tools/lint\.sh\s*$",
                                    "a full lint.sh run beside the split runs gates twice")
