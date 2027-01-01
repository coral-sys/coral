#!/usr/bin/env python3
"""Tests for affected.py's selection (pure: no cargo). Run: python3 coral/tools/test_affected.py"""

from __future__ import annotations

import concurrent.futures
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import affected  # noqa: E402


def _model_images() -> str:
    """The tree of the models' own kernel images, as config/consumers names it: `coral/std/kernels/h100/images`, or, in a tree
    from before those images moved into the H100 kernel tree, `coral/std/models/live/kernels`."""
    ws = Path(__file__).resolve().parent.parent
    for rel in ("std/kernels/h100/images", "std/models/live/kernels"):
        if (ws / rel).is_dir():
            return "coral/" + rel
    raise AssertionError("no model images tree")


IMAGES = _model_images()


def crate(name: str, rel: str, deps: list[str], src: str = "", verify: bool = False, reads: list[str] = ()) -> dict:
    d = Path(tempfile.mkdtemp())
    (d / "src").mkdir()
    (d / "src" / "lib.rs").write_text(src)
    return {"name": name, "rel": rel, "dir": d, "deps": deps, "verify": verify, "reads": list(reads)}


CS = [
    crate("core-contracts", "core/runtime/core", []),
    crate("stream-core", "core/runtime/device", ["core-contracts", "vstd"], verify=True),
    crate("lib-plan", "core/runtime/plan", ["core-contracts"], "// verus! in a comment only\n"),
    crate("plan-reader", "core/runtime/plan/reader", [], "verus! { }\n", verify=True),
    crate("engine", "engines/x", ["lib-plan", "stream-core"]),
    crate("other", "core/runtime/state", []),
    crate("tool", "tools/offline/compile", ["core-contracts"]),
]


class Select(unittest.TestCase):
    def names(self, changed: list[str]) -> tuple[bool, list[str]]:
        full, sel = affected.select(CS, "coral", changed)
        return full, sorted(c["name"] for c in sel)

    def test_owner_and_reverse_dependencies(self):
        self.assertEqual(self.names(["coral/core/runtime/core/src/lib.rs", "paper/x.tex"]),
                         (False, ["core-contracts", "engine", "lib-plan", "stream-core", "tool"]))

    def test_dependency_change_selects_transitive_dependents_after_it(self):  # planted: dep -> dependent
        full, sel = affected.select(CS, "coral", ["coral/core/runtime/core/src/lib.rs"])
        order = [c["name"] for c in affected.dep_order(sel)]
        self.assertIn("engine", order)  # engine depends on core-contracts only through lib-plan and stream-core
        for dep, user in [("core-contracts", "lib-plan"), ("core-contracts", "stream-core"), ("lib-plan", "engine"),
                          ("stream-core", "engine")]:
            self.assertLess(order.index(dep), order.index(user), (dep, user))

    def test_nested_crate_owns_its_files(self):
        self.assertEqual(self.names(["coral/core/runtime/plan/reader/src/lib.rs"]), (False, ["plan-reader"]))

    def test_workspace_wide_input_selects_all(self):
        full, sel = self.names(["coral/Cargo.toml"])
        self.assertTrue(full)
        self.assertEqual(len(sel), len(CS))
        self.assertTrue(self.names(["coral/tools/lint.sh"])[0])
        self.assertTrue(self.names(["coral/tools/offline/compile.sh"])[0])  # a tools/ file outside every crate

    def test_docs_and_tool_tests_select_nothing(self):
        # a trust-table edit in the root crate, a README and a lint test select no crate; the code next to them does
        self.assertEqual(self.names(["coral/core/runtime/core/TRUSTED.md", "coral/engines/x/README.md",
                                     "coral/tools/test_lint.py", "coral/tools/lint_tests/lint_harness.py"]),
                         (False, []))
        self.assertEqual(self.names(["coral/engines/x/README.md", "coral/engines/x/src/lib.rs"]), (False, ["engine"]))
        self.assertTrue(self.names(["coral/tools/affected.py"])[0])  # planted: a tools/ script that is not a test
        self.assertTrue(self.names(["coral/tools/lint.sh"])[0])

    def test_included_file_selects_the_including_crate(self):
        # a test crate compiling in another crate's data file (a kernel manifest) has no Cargo edge to it: the
        # include itself selects it, in both forms, with and without dependents
        kern = crate("kern", "std/kernels/k", [])
        (kern["dir"] / "m").mkdir()
        probe = crate("probe", "tests/verify/probes", [],
                      'const A: &str = include_str!(\n    "../../../../std/kernels/k/m/a.manifest"\n);\n'
                      'const B: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../std/kernels/k/b.bin"));\n'
                      '// include_str!("../../../../std/kernels/k/c.manifest") in a comment does not count\n')
        user = crate("probe-user", "tests/x", ["probe"])
        cs = [kern, probe, user]
        names = lambda ch, dep=True: sorted(c["name"] for c in affected.select(cs, "coral", ch, dependents=dep)[1])
        self.assertEqual(names(["coral/std/kernels/k/m/a.manifest"]), ["kern", "probe", "probe-user"])
        self.assertEqual(names(["coral/std/kernels/k/m/a.manifest"], False), ["kern", "probe"])
        self.assertEqual(names(["coral/std/kernels/k/b.bin"], False), ["kern", "probe"])
        self.assertEqual(names(["coral/std/kernels/k/c.manifest"], False), ["kern"])  # planted: commented out
        self.assertEqual(names(["coral/std/kernels/k/src/lib.rs"], False), ["kern"])  # only the included files

    def test_declared_read_directory_selects_the_reading_crate(self):
        # a test crate reading another crate's data directory at run time (read_dir) declares it as `reads` (already
        # workspace-relative here, as crates() resolves it): a file under it selects the reader, in both modes
        kern = crate("kern", "std/kernels/k", [])
        probe = crate("probe", "tests/verify/probes", [], reads=["std/kernels/k/manifests"])
        user = crate("probe-user", "tests/x", ["probe"])
        cs = [kern, probe, user]
        names = lambda ch, dep=True: sorted(c["name"] for c in affected.select(cs, "coral", ch, dependents=dep)[1])
        self.assertEqual(names(["coral/std/kernels/k/manifests/a.manifest"], False), ["kern", "probe"])
        self.assertEqual(names(["coral/std/kernels/k/manifests/a.manifest"]), ["kern", "probe", "probe-user"])
        # planted: a file outside the declared directory, and one in a directory merely sharing its prefix
        self.assertEqual(names(["coral/std/kernels/k/other/b.manifest"], False), ["kern"])
        self.assertEqual(names(["coral/std/kernels/k/manifests2/c.manifest"], False), ["kern"])
        # a crate declaring the workspace root (`../..` from tools/cli normalizes to `.`) is selected by any file
        cli = crate("cli", "tools/cli", [], reads=["."])
        self.assertEqual(sorted(c["name"] for c in affected.select([kern, cli], "coral", ["coral/std/kernels/k/x.rs"],
                                                                   dependents=False)[1]), ["cli", "kern"])

    def test_crate_under_tools_selects_only_it_and_its_dependents(self):
        self.assertEqual(self.names(["coral/tools/offline/compile/src/dag.rs"]), (False, ["tool"]))
        # planted: a tools/ crate edit next to a shared tools/ script still selects everything
        self.assertTrue(self.names(["coral/tools/offline/compile/src/dag.rs", "coral/tools/affected.py"])[0])

    def test_a_moved_file_counts_at_both_paths(self):  # negative control: git lists a rename at its new path only
        with tempfile.TemporaryDirectory() as d:
            git = ["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
            subprocess.run(["git", "init", "-q", d], check=True)
            os.makedirs(f"{d}/coral/a/src")
            with open(f"{d}/coral/a/src/m.rs", "w") as fh:
                fh.write("".join(f"pub fn f{i}() {{}}\n" for i in range(40)))
            subprocess.run(git + ["add", "-A"], check=True)
            subprocess.run(git + ["commit", "-qm", "base"], check=True)
            os.makedirs(f"{d}/coral/b/src")
            subprocess.run(git + ["mv", "coral/a/src/m.rs", "coral/b/src/m.rs"], check=True)
            subprocess.run(git + ["commit", "-qm", "move"], check=True)
            cwd = os.getcwd()
            os.chdir(d)
            try:
                changed = affected.changed_files("HEAD~1", "HEAD")
            finally:
                os.chdir(cwd)
        self.assertEqual(sorted(changed), ["coral/a/src/m.rs", "coral/b/src/m.rs"])
        a = crate("a", "a", [])
        b = crate("b", "b", [])
        self.assertEqual(sorted(c["name"] for c in affected.select([a, b], "coral", changed, dependents=False)[1]),
                         ["a", "b"])

    def test_deleted_crate_selects_only_its_former_dependents_edits(self):
        gone = affected.deleted_crates("coral", ["coral/tools/offline/schema/Cargo.toml",
                                                 "coral/tools/offline/schema/src/lib.rs", "coral/core/runtime/state/src/old.rs"])
        self.assertEqual(gone, ["tools/offline/schema"])
        changed = ["coral/tools/offline/schema/Cargo.toml", "coral/tools/offline/schema/src/lib.rs",
                   "coral/tools/offline/schema/README.md", "coral/core/runtime/plan/Cargo.toml"]
        full, sel = affected.select(CS, "coral", changed, gone)
        self.assertEqual((full, sorted(c["name"] for c in sel)), (False, ["engine", "lib-plan"]))
        # negative control: without the deleted-crate list, the same change is a tools/ path no crate owns
        self.assertTrue(affected.select(CS, "coral", changed)[0])
        # planted: a deleted file of a crate that still exists, or a deleted tools/ script, is not a deleted crate
        self.assertTrue(affected.select(CS, "coral", ["coral/tools/offline/compile.sh"], gone)[0])
        self.assertEqual(affected.select(CS, "coral", ["coral/tools/offline/compile/src/old.rs"], gone)[1][0]["name"],
                         "tool")

    def test_shared_build_inputs_outside_the_workspace_select_all(self):
        for path in ["rust-toolchain.toml", "ci/verus-oracle/Dockerfile", "ci/in-image.sh",
                     ".github/workflows/coral-next.yml", ".github/workflows/coral-mutants.yml"]:
            full, sel = self.names([path])
            self.assertTrue(full, path)
            self.assertEqual(len(sel), len(CS), path)
        self.assertEqual(self.names(["ci/disk_guard.py", ".github/workflows/rust-clippy.yml"]), (False, []))

    def test_workflow_path_filter_covers_the_shared_build_inputs(self):
        """coral-next.yml's path filter asks for the bar on every input that selects all crates here, and on every workflow:
        ci/ suites and hygiene.py read them, so a change of one workflow alone needs the bar too."""
        wf = (Path(__file__).resolve().parents[2] / ".github" / "workflows" / "coral-next.yml").read_text()
        start = wf.index('git diff --name-only "$base" HEAD --')
        line = wf[start:wf.index(")\n", start)] + " "  # to the end of `names=$(git diff ...)`
        listed = line.replace("\\\n", " ").split(" -- ", 1)[1].split()
        for path in affected.REPO_WIDE + ["coral", "ci", ".github/workflows"]:
            self.assertTrue(any(path == p or path.startswith(p + "/") for p in listed), f"{path} is not under {listed}")

    def test_edited_selects_only_the_owners(self):  # the pre-merge bar: no dependents, no select-all
        changed = ["coral/core/runtime/core/src/lib.rs", "coral/tools/offline/compile/src/main.rs"]
        full, sel = affected.select(CS, "coral", changed, dependents=False)
        self.assertEqual((full, sorted(c["name"] for c in sel)), (False, ["core-contracts", "tool"]))
        for wide in ("coral/Cargo.toml", "coral/tools/lint.sh", "ci/image.sh"):
            self.assertEqual(affected.select(CS, "coral", [wide], dependents=False), (False, []), wide)

    def test_build_scope_skips_workflows_and_tool_scripts(self):  # --compile-dependents: no build reads them
        build = lambda ch: affected.select(CS, "coral", ch, build=True)
        for path in [".github/workflows/coral-next.yml", ".github/workflows/coral-mutants.yml",
                     "coral/tools/affected.py", "coral/tools/lint.sh", "coral/tools/parked.py", "coral/parked.list",
                     "ci/gate_scope.py", "coral/tools/bar_tests/bar_harness.py"]:
            self.assertEqual(build([path]), (False, []), path)
            if path.startswith((".github/", "coral/tools/affected", "coral/tools/lint.sh", "coral/tools/parked.py")):
                self.assertTrue(affected.select(CS, "coral", [path])[0], path)  # the Verus selection keeps them wide
        # negative controls: a build-wide input still reaches every crate, a tools/ script a crate owns its crate
        for path in ["coral/Cargo.toml", "coral/Cargo.lock", "coral/.cargo/config.toml", "rust-toolchain.toml",
                     "ci/verus-oracle/Dockerfile", "ci/image.sh", "ci/in-image.sh", "coral/tools/lint-tools.env"]:
            self.assertTrue(build([path])[0], path)
        # a tools/ data file only a test reads at run time (litmus-isa's declared read) changes no build
        self.assertEqual(build(["coral/tools/pdl_wait_first_evidence.toml"]), (False, []))
        self.assertEqual(sorted(c["name"] for c in build(["coral/tools/offline/compile/gen.py"])[1]), ["tool"])
        # lint data files change no build (read as one, lint_baseline.tsv makes the compile dependents "every
        # crate", which judges nothing); the Verus selection keeps them wide
        for path in ["coral/tools/lint_baseline.tsv", "coral/tools/control_shards.tsv", "coral/tools/main_red.toml",
                     "coral/tools/old-name-rules/x.toml", "coral/config/consumers/y.toml"]:
            self.assertEqual(build([path]), (False, []), path)
            self.assertEqual(affected.compile_dependents(CS, "coral", [path]), (False, []), path)
            if "config/consumers" not in path:  # config/consumers only steers test selection: never wide
                self.assertTrue(affected.select(CS, "coral", [path])[0], path)
        # any other tools/ data file no build reads changes no build either (read as one, legacy_refs.tsv makes every
        # train of the lander compile every crate); test_tools_data_is_a_build_input_only_if_a_build_reads_it holds the negative controls (an include, a
        # build script naming the file or its directory)
        for path in ["coral/tools/lint_baseline.tsv.bak", "coral/tools/other.tsv", "coral/tools/old-name-rules.toml"]:
            self.assertEqual(build([path]), (False, []), path)
        self.assertEqual(sorted(c["name"] for c in build(["coral/tools/lint_baseline.tsv",
                                                          "coral/tools/offline/compile/gen.rs"])[1]), ["tool"])
        # a crate declaring a read of a tools/ script is still selected by it
        rd = crate("rd", "tools/offline/rd", [], reads=["tools/lint.sh"])
        self.assertEqual([c["name"] for c in affected.select(CS + [rd], "coral", ["coral/tools/lint.sh"],
                                                             build=True)[1]], ["rd"])

    def test_compile_dependents(self):  # the set that ci/fresh_main_check.py asks for
        names = lambda ch: (lambda r: (r[0], sorted(c["name"] for c in r[1])))(
            affected.compile_dependents(CS, "coral", ch))
        # an edited crate with dependents: its reverse dependencies, less itself
        self.assertEqual(names(["coral/core/runtime/core/src/lib.rs"]), (False, ["engine", "lib-plan", "stream-core",
                                                                                 "tool"]))
        self.assertEqual(names(["coral/core/runtime/plan/src/lib.rs", "coral/core/runtime/core/src/lib.rs"]),
                         (False, ["engine", "stream-core", "tool"]))
        self.assertEqual(names(["coral/engines/x/src/lib.rs"]), (False, []))  # a leaf: nothing to compile
        # negative controls: a diff editing no crate selects nothing
        for ch in (["coral/tools/lint.sh", "coral/tools/affected.py", ".github/workflows/coral-next.yml",
                    "ci/fresh_main_check.py"], ["coral/docs/x.md", "paper/x.tex"]):
            self.assertEqual(names(ch), (False, []), ch)
        # a build-wide input: every crate, and compile_full_by= names the path that made it so
        self.assertEqual(names(["coral/Cargo.lock"]), (True, sorted(c["name"] for c in CS)))
        self.assertEqual(affected.compile_full_cause(CS, "coral", ["coral/core/runtime/core/src/lib.rs",
                                                                   "coral/docs/x.md", "coral/Cargo.lock"]),
                         "coral/Cargo.lock")
        # negative control: a diff that selects only some crates names no cause
        self.assertEqual(affected.compile_full_cause(CS, "coral", ["coral/core/runtime/core/src/lib.rs"]), "")
        # a run-time reader is neither edited nor a seed: its dependents' build is unchanged
        rd = crate("rd", "tools/offline/rd", [], reads=["core/runtime/state"])
        user = crate("rd-user", "tools/offline/rd-user", ["rd"])
        r = affected.compile_dependents(CS + [rd, user], "coral", ["coral/core/runtime/state/data.json"])
        self.assertEqual(r, (False, []))
        self.assertIn("rd-user", [c["name"] for c in affected.select(CS + [rd, user], "coral",
                                                                    ["coral/core/runtime/state/data.json"])[1]])

    def test_tools_data_is_a_build_input_only_if_a_build_reads_it(self):  # else a table such as legacy_refs.tsv is build-wide
        inc = crate("inc", "engines/inc", [], 'const T: &str = include_str!("../../../tools/inc.tsv");\n')
        bs = crate("bs", "engines/bs", [])
        (bs["dir"] / "build.rs").write_text('fn main() { let _ = std::fs::read("../../tools/costs/bs.tsv"); }\n')
        rd = crate("rd", "engines/rd", [])
        (rd["dir"] / "build.rs").write_text('fn main() { for e in std::fs::read_dir("../../tools/gen").unwrap() {} }\n')
        cs = CS + [inc, bs, rd]
        full = lambda p: affected.compile_dependents(cs, "coral", [p])[0]
        for p in ("coral/tools/legacy_refs.tsv", "coral/tools/costs/verus_secs.tsv", "coral/tools/costs/other.tsv",
                  "coral/tools/lint_baseline.tsv", "coral/config/consumers/x.toml"):
            self.assertFalse(full(p), p)  # lint and cost tables: no build reads them
        self.assertEqual(affected.compile_full_cause(cs, "coral", ["coral/tools/legacy_refs.tsv"]), "")
        # negative controls: a build that reads the file keeps it build-wide
        for p in ("coral/tools/costs/bs.tsv",   # a build script names it
                  "coral/tools/gen/any.json",   # a build script reads its directory
                  "coral/tools/x.rs", "coral/Cargo.lock"):
            self.assertTrue(full(p), p)

    def test_tools_data_a_source_includes_selects_its_crates_only(self):  # else an edit of such a table, modes.tsv say, rechecks all
        inc = crate("inc", "engines/inc", [], 'const T: &str = include_str!("../../../tools/kit/modes.tsv");\n')
        run = crate("run", "engines/run", [])
        run["reads"] = ["tools/kit"]  # reads it at run time: no build changes
        dep = crate("dep", "engines/dep", ["inc"])
        cs, table = CS + [inc, run, dep], ["coral/tools/kit/modes.tsv"]
        names = lambda got: (got[0], sorted(c["name"] for c in got[1]))
        # the crate that compiles it in is selected as an edited one, its dependents as what must still build
        self.assertEqual(names(affected.select(cs, "coral", table, dependents=False)), (False, ["inc", "run"]))
        self.assertEqual(names(affected.compile_dependents(cs, "coral", table)), (False, ["dep"]))
        self.assertEqual(names(affected.select([dict(c, reads=()) for c in cs], "coral", table, build=True)),
                         (False, ["dep", "inc"]))
        self.assertEqual(affected.compile_full_cause(cs, "coral", table), "")
        # negative controls: a build script that also names the file, or a table beside a build-wide input, is build-wide
        (run["dir"] / "build.rs").write_text('fn main() { let _ = std::fs::read("../../tools/kit/modes.tsv"); }\n')
        affected._BUILD_READ.clear()
        self.assertTrue(affected.compile_dependents(cs, "coral", table)[0])
        self.assertEqual(affected.compile_full_cause(cs, "coral", table), table[0])
        (run["dir"] / "build.rs").unlink()
        affected._BUILD_READ.clear()
        self.assertTrue(affected.compile_dependents(cs, "coral", table + ["coral/Cargo.lock"])[0])

    def test_build_rs_path_from_manifest_dir_is_a_build_read(self):  # control: a build script that reads a directory
        ev = crate("ev", "engines/ev", [])
        (ev["dir"] / "build.rs").write_text(
            'fn main() { let d = concat!(env!("CARGO_MANIFEST_DIR"), "/../tools/gen"); let _ = std::fs::read_dir(d); }\n')
        full = lambda cs: affected.compile_dependents(cs, "coral", ["coral/tools/gen/x.tsv"])[0]
        self.assertFalse(full(CS))       # no build reads tools/gen
        self.assertTrue(full(CS + [ev]))  # "/../tools/gen" names the directory: still build-wide

    def test_outside_the_workspace(self):
        self.assertEqual(self.names(["sea_lion/src/main.rs"]), (False, []))

    def test_verus_detection(self):
        by = {c["name"]: c for c in CS}
        self.assertTrue(affected.has_verus(by["stream-core"]))   # vstd dependency
        self.assertTrue(affected.has_verus(by["plan-reader"]))   # verus! macro
        self.assertFalse(affected.has_verus(by["lib-plan"]))     # only in a comment
        self.assertFalse(affected.has_verus(by["core-contracts"]))



class PackageScope(unittest.TestCase):
    """B5 of the coral-std fold: a crate listing its package in `include` (coral-std at coral/std/) owns only what it
    packages and what a build or test of it can read; the kernel data trees beside its modules select nothing."""
    STD_TOML = ('[package]\nname = "coral-std"\nversion.workspace = true\n'
                '# the kernel trees beside the modules are data, not part of the package\n'
                'include = [\n  "/Cargo.toml", "/README.md", "/lib.rs", # the root\n'
                '  "/models/rwkv7/src/**/*.rs",\n]\n\n[lib]\npath = "lib.rs"\n'
                '[package.metadata.coral]\ninclude = ["ignored: not [package]"]\n')

    def std(self, lib: str = "") -> dict:
        d = Path(tempfile.mkdtemp())
        (d / "Cargo.toml").write_text(self.STD_TOML)
        (d / "lib.rs").write_text(lib)
        return {"name": "coral-std", "rel": "std", "dir": d, "deps": ["vstd"], "verify": True, "reads": [],
                "include": affected.manifest_include(d / "Cargo.toml")}

    def names(self, cs: list[dict], changed: list[str], dep: bool = True) -> list[str]:
        full, sel = affected.select(cs, "coral", [f"coral/{p}" for p in changed], dependents=dep)
        self.assertFalse(full)
        return sorted(c["name"] for c in sel)

    def test_manifest_include_reads_package_table_only(self):
        d = Path(tempfile.mkdtemp())
        self.assertEqual(self.std()["include"], ["/Cargo.toml", "/README.md", "/lib.rs", "/models/rwkv7/src/**/*.rs"])
        for bad in ('[package]\nname = "x"\ninclude = ["a", NOT_A_STRING]\n',  # a form it cannot read
                    '[package]\nname = "x"\ninclude = ["a", "!b"]\n',  # negation
                    '[package]\nname = "x"\n[package.metadata.coral]\ninclude = ["a"]\n',  # not [package]'s
                    '[package]\nname = "x"\n'):  # none: every file is the crate's
            (d / "Cargo.toml").write_text(bad)
            self.assertIsNone(affected.manifest_include(d / "Cargo.toml"), bad)
        self.assertIsNone(affected.manifest_include(d / "missing.toml"))

    def test_packaged_patterns(self):
        inc = ["/lib.rs", "/models/*/src/**/*.rs", "LICENSE", "data/"]
        for sub, want in [("lib.rs", True), ("x/lib.rs", False), ("models/rwkv7/src/a/b.rs", True),
                          ("models/rwkv7/src/b.rs", True), ("models/rwkv7/data.bin", False), ("LICENSE", True),
                          ("kernels/h100/LICENSE", True), ("data/x/y", True), ("kernels/h100/a.cu", False),
                          ("Cargo.toml", True)]:
            self.assertEqual(affected.packaged(inc, sub), want, sub)
        self.assertTrue(affected.packaged(["/[unclosed"], "anything"))  # unreadable: fail closed

    def test_kernel_data_beside_the_package_selects_nothing(self):
        std = self.std()
        user = crate("serve", "std/engine/serve", ["coral-std"])
        cs = [std, user]
        for dep in (True, False):
            self.assertEqual(self.names(cs, ["std/kernels/h100/vllm/csrc/a.cu", "std/models/rwkv7/notes.txt"], dep), [])
        self.assertEqual(self.names(cs, ["std/lib.rs"]), ["coral-std", "serve"])
        self.assertEqual(self.names(cs, ["std/models/rwkv7/src/spec.rs"]), ["coral-std", "serve"])
        self.assertEqual(affected.compile_dependents(cs, "coral", ["coral/std/kernels/h100/a.cu"]), (False, []))

    def test_what_a_build_or_test_reads_still_selects(self):  # negative controls: each must select coral-std
        std = self.std('const C: &str = include_str!("kernels/mi210/rocm/closure-files");\n'
                       'fn t() { let _ = std::fs::read(format!("{}/models/live/{}", env!("CARGO_MANIFEST_DIR"), n)); }\n')
        for p in ("std/kernels/h100/x.rs",  # Rust source: a test, bench or #[path] module builds unpackaged
                  "std/build.rs", "std/Cargo.toml",
                  "std/kernels/mi210/rocm/closure-files",  # compiled in from the crate's own sources
                  "std/models/live/qwen.json"):  # a path literal of its sources names it (a run-time read)
            self.assertEqual(self.names([std], [p], False), ["coral-std"], p)
        # a crate declaring a read of the data tree is selected by it; coral-std is not
        probe = crate("probe", "tests/verify/probes", [], reads=["std/kernels/h100"])
        self.assertEqual(self.names([std, probe], ["std/kernels/h100/a.manifest"], False), ["probe"])

    def test_nested_crate_and_crate_without_include_unchanged(self):  # controls
        std = self.std()
        sm90 = crate("coral-kernels-sm90", "std/kernels/sm90", [])
        self.assertEqual(self.names([std, sm90], ["std/kernels/sm90/data.toml"], False), ["coral-kernels-sm90"])
        plain = crate("plain", "std/plain", [])
        self.assertEqual(self.names([plain], ["std/plain/data/x.bin"], False), ["plain"])
        self.assertTrue(affected.unpackaged(std, "kernels/h100/a.cu"))
        self.assertFalse(affected.unpackaged(plain, "data/x.bin"))

class Derived(unittest.TestCase):
    """affected.derived_consumers and table_errors on a scratch repository (coral/ inside a git repository, as in
    llm-eq). The live tree is checked by every affected.py run."""

    TABLE = ('[consumers]\n"coral/b/**" = ["coral-b"]\n'
             '[derived]\n"coral/lay/src/launch/**" = ["kernels_launch::"]\n'
             '[derived_skip]\n"layers" = ["coral-lay"]\n')
    LAUNCH = ["coral/lay/src/launch/mod.rs"]

    def setUp(self):
        self.repo = Path(tempfile.mkdtemp())
        self.ws = self.repo / "coral"
        self.write("Cargo.toml", "[workspace]\nmembers = []\n")
        for name, rel, src in [("coral-lay", "lay", "pub use self::kernels_launch::x;\n"),
                               ("coral-a", "a", "use coral_lay::kernels_launch::x;\n"),
                               ("coral-b", "b", "fn f() {}\n")]:
            self.write(f"{rel}/Cargo.toml", f'[package]\nname = "{name}"\n')
            self.write(f"{rel}/src/lib.rs", src)
        self.write("a/tests/deep/t.rs", "")
        self.write("lay/src/launch/mod.rs", "")
        self.commit()

    def write(self, rel: str, text: str) -> None:
        (self.ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (self.ws / rel).write_text(text)

    def commit(self) -> None:
        g = ["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        subprocess.run(g + ["add", "-A"], check=True)
        subprocess.run(g + ["commit", "-qm", "x", "--allow-empty"], check=True)

    def table(self, text: str = TABLE) -> dict:
        return affected.parse_consumer_table(text)

    def derived(self, changed: list[str] = LAUNCH, text: str = TABLE) -> list:
        return affected.derived_consumers(self.ws, self.table(text), changed)

    def test_users_are_derived_less_the_skipped_layers(self):
        self.assertEqual(self.derived(), [("coral/lay/src/launch/**", ["coral-a"])])

    def test_new_user_is_selected_with_no_table_edit(self):  # a crate that starts naming kernels_launch::
        self.write("b/src/pinned.rs", "use coral_runtime::kernels_launch::launch::BufArg;\n")
        self.commit()
        self.assertEqual(self.derived(), [("coral/lay/src/launch/**", ["coral-a", "coral-b"])])

    def test_user_in_a_nested_test_file_is_its_crate(self):
        self.write("b/src/lib.rs", "")
        self.write("b/tests/deep/x.rs", "kernels_launch::y\n")
        self.commit()
        self.assertEqual(self.derived(), [("coral/lay/src/launch/**", ["coral-a", "coral-b"])])

    def test_untracked_file_is_not_read(self):  # a scratch file outside git selects nothing
        self.write("b/src/scratch.rs", "kernels_launch::\n")
        self.assertEqual(self.derived(), [("coral/lay/src/launch/**", ["coral-a"])])

    def test_skip_list_drops_the_defining_layer(self):  # control: without the skip entry the layer is a user
        got = self.derived(text=self.TABLE.replace('"layers" = ["coral-lay"]', '"layers" = ["coral-x"]'))
        self.assertEqual(got, [("coral/lay/src/launch/**", ["coral-a", "coral-lay"])])

    def test_unrelated_change_derives_nothing(self):  # negative control: no glob matched, no scan
        self.assertEqual(self.derived(["coral/b/src/lib.rs"]), [])

    def test_consistent_tree_has_no_table_errors(self):
        self.assertEqual(affected.table_errors(self.ws, self.table()), [])

    def test_stale_glob_is_named(self):  # negative control: a glob left behind by a move, in either section
        for old, new in [('"coral/b/**"', '"coral/gone/**"'), ('"coral/lay/src/launch/**"', '"coral/lay/src/gone/**"')]:
            with self.subTest(new=new):
                errs = affected.table_errors(self.ws, self.table(self.TABLE.replace(old, new)))
                self.assertEqual(len(errs), 1, errs)
                self.assertIn(f"the glob {new.strip(chr(34))} matches no tracked file", errs[0])

    def test_build_input_reading_markdown_or_python_is_named(self):  # negative control: inert() would be unsound
        self.write("a/build.rs", 'fn main() { std::fs::read("notes.md").unwrap(); }\n')
        self.write("b/src/x.rs", 'const S: &str = include_str!("../gen.py");\n')
        self.write("b/src/build.rs", "// a module named build.rs, not a build script: notes.md\n")
        self.write("b/src/y.rs", 'const T: &str = include_str!("../../tools/gen.sh");\n')  # build_inert() premise
        self.commit()
        errs = affected.table_errors(self.ws, self.table())
        self.assertEqual(len(errs), 3, errs)
        self.assertTrue(errs[0].startswith("a/build.rs reads a .md, .py or .sh file") and errs[1].startswith("b/src/x.rs"))
        self.assertTrue(errs[2].startswith("b/src/y.rs"), errs)

    def test_reader_takes_the_three_sections(self):
        t = self.table()
        self.assertEqual((t["[derived]"], t["[derived_skip]"]),
                         ([("coral/lay/src/launch/**", ["kernels_launch::"])], [("layers", ["coral-lay"])]))


# The cli's layout test: it lists its sibling crates' sources from its own manifest directory's parent.
LAYOUT_TEST = ('let root = std::env::var("CARGO_MANIFEST_DIR").unwrap();\n'
               'let parent = Path::new(&root).parent().unwrap().to_path_buf();\n'
               'for e in std::fs::read_dir(&parent).unwrap() {}\n')


def files_crate(name: str, rel: str, deps: list[str], files: dict[str, str]) -> dict:
    c = crate(name, rel, deps)
    for f, text in files.items():
        (c["dir"] / f).parent.mkdir(parents=True, exist_ok=True)
        (c["dir"] / f).write_text(text)
    return c


class DependentTests(unittest.TestCase):
    """reader_dependents: the pre-merge test step (--edited) also runs the reverse dependencies whose tests read files
    out of their own crate at run time. Without this, a change to coral-litmus-hw-qwen36's support modules does not run
    coral-litmus-hw-cli's every_source_file test (a layout test over its family crates' sources)."""

    HW = "tests/hardware"

    def cs(self, cli_test: str = LAYOUT_TEST) -> list[dict]:
        return [
            crate("coral-litmus-hw", f"{self.HW}/kernel-litmus", []),
            crate("coral-litmus-hw-qwen36", f"{self.HW}/kernel-litmus-qwen36", ["coral-litmus-hw"]),
            files_crate("coral-litmus-hw-cli", f"{self.HW}/kernel-litmus-cli",
                        ["coral-litmus-hw", "coral-litmus-hw-qwen36"], {"src/tests.rs": cli_test}),
            crate("plain-user", "engines/plain", ["coral-litmus-hw-qwen36"], "fn f() {}\n"),  # no file reads
            files_crate("unrelated-reader", "engines/other", [], {"tests/t.rs": LAYOUT_TEST}),
        ]

    # The scratch crates live in temporary directories, so whether a placed path exists is said here: everything does
    # but paths under `nowhere/`.
    @staticmethod
    def exists(p: str) -> bool:
        return not p.startswith("nowhere")

    def picked(self, changed: list[str], cs: list[dict] | None = None) -> list[str]:
        cs = cs or self.cs()
        full, edited = affected.select(cs, "coral", changed, dependents=False)
        self.assertFalse(full)
        return sorted(c["name"] for c in affected.reader_dependents(cs, edited, self.exists))

    def test_a_file_of_a_support_folder_selects_the_cli_tests(self):
        self.assertEqual(self.picked([f"coral/{self.HW}/kernel-litmus-qwen36/src/support/q36_m4.rs"]),
                         ["coral-litmus-hw-cli"])

    def test_transitive_dependent_reader_is_selected(self):  # cli reaches the harness directly and through qwen36
        self.assertEqual(self.picked([f"coral/{self.HW}/kernel-litmus/src/lib.rs"]), ["coral-litmus-hw-cli"])

    def test_unrelated_change_selects_no_dependent_tests(self):  # negative control: a reader that depends on nothing
        self.assertEqual(self.picked(["coral/engines/plain/src/lib.rs", "coral/engines/other/src/lib.rs"]), [])

    def test_other_ways_out_of_the_crate_count(self):
        for test in ['concat!(env!("CARGO_MANIFEST_DIR"), "/../kernel-litmus-qwen36/src")',
                     'Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(1)']:
            with self.subTest(test=test):
                self.assertEqual(self.picked([f"coral/{self.HW}/kernel-litmus-qwen36/src/lib.rs"], self.cs(test)),
                                 ["coral-litmus-hw-cli"])

    def test_reads_inside_its_own_crate_select_nothing(self):  # negative control: own fixtures only
        own = 'std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixture.json"))'
        self.assertEqual(self.picked([f"coral/{self.HW}/kernel-litmus-qwen36/src/lib.rs"], self.cs(own)), [])

    # A server-gpu edit must not run the kernel-litmus family crates' tests: they read kernel manifests
    # under std/kernels, never the server's sources.
    GPU = "engines/coralserve/engine/gpu"

    def litmus_cs(self, files: dict[str, str]) -> list[dict]:
        return [crate("server-gpu", self.GPU, []),
                crate("kernels-x", "std/kernels/x", []),
                files_crate("litmus-q", f"{self.HW}/kernel-litmus-q", ["server-gpu", "kernels-x"], files)]

    MANIFESTS = ('let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../std/kernels/x/manifests");\n'
                 'let q = format!("{}/../../../std/kernels/x/specs/{entry}.json", env!("CARGO_MANIFEST_DIR"));\n')

    def test_reader_placed_elsewhere_is_not_selected(self):  # else many such crates cost minutes of the test step
        self.assertEqual(self.picked([f"coral/{self.GPU}/src/lib.rs"], self.litmus_cs({"src/t.rs": self.MANIFESTS})),
                         [])

    def test_reader_of_the_edited_crate_is_still_selected(self):  # negative control: it reads the edited files
        self.assertEqual(self.picked(["coral/std/kernels/x/src/lib.rs"], self.litmus_cs({"src/t.rs": self.MANIFESTS})),
                         ["litmus-q"])
        reads_gpu = 'Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../engines/coralserve/engine/gpu/src")'
        self.assertEqual(self.picked([f"coral/{self.GPU}/src/lib.rs"], self.litmus_cs({"src/t.rs": reads_gpu})),
                         ["litmus-q"])

    def test_reader_of_an_ancestor_is_selected(self):  # a read_dir walk over a directory holding the edited crate
        for up in ['"../../.."', '"../../../engines"', '"{}/../../../engines/coralserve/{name}"']:
            with self.subTest(up=up):
                t = f'let r = Path::new(env!("CARGO_MANIFEST_DIR")).join({up});\n'
                self.assertEqual(self.picked([f"coral/{self.GPU}/src/lib.rs"], self.litmus_cs({"src/t.rs": t})),
                                 ["litmus-q"])

    def test_path_assembled_across_files_is_placed(self):  # std/models/live's shape: the `..` const in another file
        files = {"src/io.rs": 'fn file(dir: &str) -> PathBuf { Path::new(env!("CARGO_MANIFEST_DIR")).join(dir) }\n',
                 "src/m.rs": 'const DIR: &str = "../../../engines/coralserve/engine/gpu";\n'}
        self.assertEqual(self.picked([f"coral/{self.GPU}/src/lib.rs"], self.litmus_cs(files)), ["litmus-q"])
        files["src/m.rs"] = 'const DIR: &str = "../../../std/kernels/x";\n'
        self.assertEqual(self.picked([f"coral/{self.GPU}/src/lib.rs"], self.litmus_cs(files)), [])

    def test_unplaced_reads_fail_closed(self):  # each selects the reader whatever the edit
        for t in ['env!("CARGO_MANIFEST_DIR"); let p = "std/../engines";',  # `..` not leading
                  'env!("CARGO_MANIFEST_DIR"); let p = "{a}{b}/../x";',  # more than one leading placeholder
                  'Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../nowhere/x")',  # no such path: another base
                  'Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../../../outside")',  # out of the workspace
                  'Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../std").join("x/../..")',  # `..` after the lead
                  'let m = env!("CARGO_MANIFEST_DIR"); Path::new(m).parent()']:
            with self.subTest(t=t):
                self.assertEqual(self.picked([f"coral/{self.GPU}/src/lib.rs"], self.litmus_cs({"src/t.rs": t})),
                                 ["litmus-q"])

    def test_non_path_dots_and_includes_select_nothing(self):  # ranges, slices, ellipses; compile-time includes
        t = ('let r = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/x"); let m = "0..n"; let e = "...";\n'
             'let s = "pool[slot..]"; const K: &str = include_str!("../../../../nowhere/k.manifest");\n')
        self.assertEqual(self.picked([f"coral/{self.GPU}/src/lib.rs"], self.litmus_cs({"src/t.rs": t})), [])

    def test_string_literals_lexer(self):
        t = (r'let a = "x\"y"; // "../c"' "\n" r'/* "../d" /* "../e" */ */ let b = r#"q"z"#; let c = b"bb";'
             r""" let ch = '"'; let l: &'a str = "../k"; br"w"; f(&e[k..], r#"..."#)""")
        self.assertEqual(affected.string_literals(t), ['x\\"y', 'q"z', "bb", "../k", "w", "..."])

    def test_affected_folds_them_into_extra_tests(self):  # negative control: main's affected.py printed none
        repo = Path(tempfile.mkdtemp())
        ws = repo / "coral"
        crates = [("hw", "kernel-litmus", [], "pub fn f() {}\n"),
                  ("hw-qwen36", "kernel-litmus-qwen36", ["hw"], "pub fn g() {}\n"),
                  ("hw-cli", "kernel-litmus-cli", ["hw", "hw-qwen36"], "use std::path::Path;\n#[test]\nfn t() {\n"
                   + LAYOUT_TEST + "}\n")]
        members = ", ".join(f'"{d}"' for _, d, _, _ in crates)
        (ws).mkdir(parents=True)
        (ws / "Cargo.toml").write_text(f'[workspace]\nmembers = [{members}]\nresolver = "2"\n')
        for name, d, deps, src in crates:
            (ws / d / "src").mkdir(parents=True)
            dep_lines = "".join(f'{x} = {{ path = "../{dict((n, dd) for n, dd, _, _ in crates)[x]}" }}\n' for x in deps)
            (ws / d / "Cargo.toml").write_text(f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n\n'
                                               f'[dependencies]\n{dep_lines}')
            (ws / d / "src" / "lib.rs").write_text(src)
        g = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(g + ["add", "-A"], check=True)
        subprocess.run(g + ["commit", "-qm", "base"], check=True)
        (ws / "kernel-litmus-qwen36" / "src" / "lib.rs").write_text("pub fn g() { let _ = 1; }\n")
        subprocess.run(g + ["commit", "-qam", "edit"], check=True)
        # The exit code is not read: this scratch tree is checked against the real config/consumers (whose globs match
        # nothing here). The selection lines are printed before that check.
        out = subprocess.run([sys.executable, str(Path(affected.__file__)), "--workspace", str(ws), "--base", "HEAD~1",
                              "--edited"], capture_output=True, text=True, cwd=ws).stdout
        lines = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        self.assertEqual((lines["packages"], lines["extra_tests"]), ("hw-qwen36", "hw-cli"), out)


class DeclaredReadsList(unittest.TestCase):
    def test_missing_file_and_no_main_copy_reads_as_none(self):  # negative control: no list anywhere fails closed
        p = Path(tempfile.mkdtemp()) / "declared-reads.toml"
        self.assertIsNone(affected._workspace_inputs(p, from_main=lambda _: None))

    def test_missing_file_uses_main_copy(self):  # an older tree in the build pool: main's list, not every crate
        p = Path(tempfile.mkdtemp()) / "declared-reads.toml"
        got = affected._workspace_inputs(p, from_main=lambda _: 'workspace_inputs = ["Cargo.toml", "tools"]\n')
        self.assertEqual(got, ["Cargo.toml", "tools"])

    def test_malformed_main_copy_fails_closed(self):  # negative control
        p = Path(tempfile.mkdtemp()) / "declared-reads.toml"
        with self.assertRaises(SystemExit):
            affected._workspace_inputs(p, from_main=lambda _: "workspace_inputs = [Cargo.toml]\n")

    def test_malformed_list_fails_closed(self):  # negative control
        p = Path(tempfile.mkdtemp()) / "declared-reads.toml"
        p.write_text("workspace_inputs = [Cargo.toml]\n")
        with self.assertRaises(SystemExit):
            affected._workspace_inputs(p)

    def test_the_real_list_parses(self):
        self.assertIn("Cargo.toml", affected._workspace_inputs())

    def test_missing_file_selects_every_crate_even_edited(self):  # negative control: no narrowing without the list
        old = affected.DECLARED_READS_MISSING
        affected.DECLARED_READS_MISSING = True
        try:
            full, sel = affected.select(CS, "coral", ["coral/core/runtime/state/src/lib.rs"], dependents=False)
        finally:
            affected.DECLARED_READS_MISSING = old
        self.assertTrue(full)
        self.assertEqual(sorted(c["name"] for c in sel), sorted(c["name"] for c in CS))


class Parked(unittest.TestCase):
    """Parked crates (parked.list, tools/parked.py) leave the universe and reverse-dependency selection unless the diff
    edits their own files; CORAL_PARKED=1 keeps them."""

    # A parked feature crate with a parked dependent, and a crate nested in the parked one's directory (not parked).
    PCS = CS + [crate("tiered", "std/memory/tiered", ["core-contracts"], verify=True),
                crate("tiered-user", "engines/dllm", ["tiered"]),
                crate("tiered-nested", "std/memory/tiered/nested", ["core-contracts"])]
    DIRS = ["engines/dllm", "std/memory/tiered"]

    def kept(self, edits: list[str], cs: list[dict] = PCS) -> tuple[list[str], list[str]]:
        keep, skipped = affected.without_parked(cs, self.DIRS, edits)
        return sorted(c["name"] for c in keep), skipped

    def test_universe_leaves_parked_crates_out(self):  # planted: `--all` with nothing edited
        keep, skipped = self.kept([])
        self.assertEqual(skipped, ["tiered", "tiered-user"])
        self.assertEqual(keep, sorted([c["name"] for c in CS] + ["tiered-nested"]))

    def test_reverse_dependencies_of_an_unparked_edit_skip_parked_dependents(self):
        cs, _ = affected.without_parked(self.PCS, self.DIRS, ["core/runtime/core/src/lib.rs"])
        full, sel = affected.select(cs, "coral", ["coral/core/runtime/core/src/lib.rs"])
        names = sorted(c["name"] for c in sel)
        self.assertNotIn("tiered", names)  # it depends on core-contracts, but is parked and unedited
        self.assertEqual(names, ["core-contracts", "engine", "lib-plan", "stream-core", "tiered-nested", "tool"])

    def test_an_edit_in_a_parked_crate_runs_its_own_checks_only(self):
        keep, skipped = self.kept(["std/memory/tiered/src/lib.rs"])
        self.assertIn("tiered", keep)
        self.assertEqual(skipped, ["tiered-user"])  # its parked dependent stays out
        cs, _ = affected.without_parked(self.PCS, self.DIRS, ["std/memory/tiered/src/lib.rs"])
        full, sel = affected.select(cs, "coral", ["coral/std/memory/tiered/src/lib.rs"])
        self.assertEqual(sorted(c["name"] for c in sel), ["tiered"])

    def test_compile_dependents_and_build_scope_skip_parked_crates(self):  # the same cs every selection reads
        cs, _ = affected.without_parked(self.PCS, self.DIRS, ["core/runtime/core/src/lib.rs"])
        full, deps = affected.compile_dependents(cs, "coral", ["coral/core/runtime/core/src/lib.rs"])
        self.assertEqual((full, sorted(c["name"] for c in deps)),
                         (False, ["engine", "lib-plan", "stream-core", "tiered-nested", "tool"]))
        full, deps = affected.compile_dependents(cs, "coral", ["coral/Cargo.lock"])  # every crate: the unparked ones
        self.assertTrue(full)
        self.assertNotIn("tiered", [c["name"] for c in deps])
        full, sel = affected.select(cs, "coral", ["coral/core/runtime/core/src/lib.rs"], build=True)
        self.assertNotIn("tiered", [c["name"] for c in sel])
        # negative control: unparked (CORAL_PARKED=1), the parked dependent is compiled
        full, deps = affected.compile_dependents(self.PCS, "coral", ["coral/core/runtime/core/src/lib.rs"])
        self.assertIn("tiered", [c["name"] for c in deps])
        # an edit in a parked crate: its own checks only, so its parked dependent is not compiled either
        cs, _ = affected.without_parked(self.PCS, self.DIRS, ["std/memory/tiered/src/lib.rs"])
        self.assertEqual(affected.compile_dependents(cs, "coral", ["coral/std/memory/tiered/src/lib.rs"]), (False, []))

    def test_consumer_tests_leave_unedited_parked_crates_out(self):
        # config/consumers can map an edited path to a parked crate. Selected, it is a crate outside `--all`'s
        # universe, and coral-main-tests' planner then fails every shard.
        rows = [("coral/core/runtime/kernels/src/**", ["tiered", "engine"])]
        changed = ["coral/core/runtime/kernels/src/family.rs"]
        extra, dropped = affected.consumer_extra(rows, changed, selected=set(), parked_out={"tiered", "tiered-user"})
        self.assertEqual((sorted(extra), dropped), (["engine"], ["tiered"]))
        # negative control: nothing parked, the parked crate's consumer test runs
        extra, dropped = affected.consumer_extra(rows, changed, selected=set(), parked_out=set())
        self.assertEqual((sorted(extra), dropped), (["engine", "tiered"], []))
        # a selected crate is not an extra
        self.assertEqual(sorted(affected.consumer_extra(rows, changed, {"engine"}, set())[0]), ["tiered"])

    def test_a_nested_crate_edit_does_not_unpark_its_parent(self):  # a nested crate owns its own files
        self.assertNotIn("tiered", self.kept(["std/memory/tiered/nested/src/lib.rs"])[0])

    def test_parked_dirs_reads_the_list_and_honors_coral_parked(self):
        ws = Path(tempfile.mkdtemp())
        self.assertEqual(affected.parked_dirs(ws, {}), [])  # a tree that predates parked.list: nothing parked
        (ws / "parked.list").write_text("# comment\nengines/dllm  # trailing\n\nstd/memory/tiered/\n")
        self.assertEqual(affected.parked_dirs(ws, {}), ["engines/dllm", "std/memory/tiered"])
        self.assertEqual(affected.parked_dirs(ws, {"CORAL_PARKED": "1"}), [])  # the old selection
        self.assertEqual(affected.parked_dirs(ws, {}, tool=ws / "no-parked.py"), [])  # a tree without parked.py

    def test_the_real_tree_parks_what_its_list_names(self):
        ws = Path(affected.__file__).resolve().parent.parent
        listed = [ln.split("#", 1)[0].strip().rstrip("/") for ln in (ws / "parked.list").read_text().splitlines()]
        self.assertEqual(affected.parked_dirs(ws, {}), [d for d in listed if d])


class MainOnAFixture(unittest.TestCase):
    """main() end to end (cargo metadata stubbed) on a fixture repo whose diff edits one crate, with and without
    coral/parked.list."""

    def run_main(self, parked_list: str | None, args: tuple[str, ...] = ("--edited",),
                 other_deps: tuple[str, ...] = (), other: dict | None = None) -> tuple[int, dict[str, str], str]:
        import contextlib
        import io
        from unittest import mock
        repo = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, repo)
        ws = repo / "coral"
        files = {"lit/src/lib.rs": "pub mod cases;\n", "lit/src/cases/a.rs": "fn a() {}\n", "lit/src/cases/b.rs": "fn b() {}\n",
                 "lit/build.rs": "fn main() {}\n", "lit/Cargo.toml": '[package]\nname = "lit"\n',
                 "other/src/lib.rs": "", "other/Cargo.toml": '[package]\nname = "other"\n',
                 "Cargo.toml": '[workspace]\nmembers = ["lit", "other"]\n'}
        if parked_list is not None:
            files["parked.list"] = parked_list
        for f, text in files.items():
            (ws / f).parent.mkdir(parents=True, exist_ok=True)
            (ws / f).write_text(text)
        g = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(g + ["add", "-A"], check=True)
        subprocess.run(g + ["commit", "-qm", "base"], check=True)
        (ws / "lit/src/cases/a.rs").write_text("fn a() {} // edit\n")
        subprocess.run(g + ["commit", "-qam", "edit"], check=True)
        cs = [{"name": n, "rel": n, "dir": ws / n, "deps": list(other_deps) if n == "other" else [], "verify": False,
               "reads": [], **((other or {}) if n == "other" else {})} for n in ("lit", "other")]
        out, err = io.StringIO(), io.StringIO()
        cwd = os.getcwd()
        os.chdir(ws)  # changed_files runs git in the current directory
        # Parking on, whatever the caller's environment: coral-main-tests sets CORAL_PARKED=1 for the whole run.
        env = {k: v for k, v in os.environ.items() if k != "CORAL_PARKED"}
        try:
            with mock.patch.object(affected, "crates", lambda _ws, _meta=None: cs), contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(err), mock.patch.dict(os.environ, env, clear=True):
                rc = affected.main(["--workspace", str(ws), "--base", "HEAD~1", *args])
        finally:
            os.chdir(cwd)
        return rc, dict(ln.split("=", 1) for ln in out.getvalue().splitlines() if "=" in ln), err.getvalue()

    def test_without_parked_list(self):  # a tree that predates parked.list: nothing parked, no crash
        rc, lines, err = self.run_main(None)
        self.assertNotIn("Traceback", err)
        self.assertEqual(lines["packages"], "lit")
        self.assertNotIn("parked crates left out", err)

    def test_with_parked_list(self):  # an unedited parked crate is left out of the selection; no crash
        rc, lines, err = self.run_main("other\n")
        self.assertEqual(lines["packages"], "lit")
        self.assertIn("parked crates left out (parked.list; CORAL_PARKED=1 keeps them): other", err)


    BUILD_SCOPE = ("packages", "package_dirs", "contract_items", "contract_dependents", "compile_full",
                   "compile_dependents", "compile_full_by")

    def test_build_scope_prints_the_full_selections_lines_alone(self):  # the lander's train reads these lines only
        full = self.run_main(None, ("--edited", "--compile-dependents"), other_deps=("lit",))[1]
        with unittest.mock.patch.object(affected, "removed_names", side_effect=AssertionError("not needed")):
            rc, lines, _ = self.run_main(None, ("--edited", "--build-scope"), other_deps=("lit",))
        self.assertEqual(rc, 0)
        self.assertEqual(lines, {k: full[k] for k in self.BUILD_SCOPE if k != "contract_dependents"})
        self.assertEqual((lines["packages"], lines["compile_dependents"]), ("lit", "other"))

    def test_build_scope_looks_for_contract_dependents_only_of_an_unjudged_change(self):
        """On a large diff nearly all the time goes into dependents that the lander's train does not read."""
        for item, asked in (("lit:f", [True]), ("lit:*", [True, None])):
            calls = []

            def fake(cs, *_a, items_only=None, **_k):
                calls.append(items_only)
                return [item], [] if items_only else [c for c in cs if c["name"] == "other"]
            with unittest.mock.patch.object(affected, "contract_dependents", fake):
                _, lines, _ = self.run_main(None, ("--edited", "--build-scope"), other_deps=("lit",))
            self.assertEqual((lines["contract_items"], calls), (item, asked))
            # absent, not empty, when it was not computed: nobody can read it as "no dependents"
            self.assertEqual(lines.get("contract_dependents"), "other=other" if item == "lit:*" else None)

    def test_a_crate_that_reads_a_changed_file_is_still_a_dependent_of_a_changed_contract(self):
        """A crate can read an edited file and stand on a crate whose contracts the change edits. Left out as a reader, the
        job that verifies the users of a change does not name it, and nobody proves it before main."""
        for reads, readers in ((("lit/src/cases",), "other"), ((), "")):
            seen = []

            def fake(cs, _ws, _changed, edited, *_a, **_k):
                seen.append([c["name"] for c in edited])
                return ["lit:f"], [c for c in cs if c["name"] not in seen[-1]]
            with unittest.mock.patch.object(affected, "contract_dependents", fake):
                rc, lines, _ = self.run_main(None, other_deps=("lit",), other={"reads": reads})
            with self.subTest(reads=reads):
                self.assertEqual((lines["readers"], "other" in lines["packages"].split()), (readers, bool(readers)))
                self.assertEqual((seen, lines["contract_dependents"]), ([["lit"]], "other=other"))
            # The landing test's shorter answer names it too, there for a change that cannot be judged.
            seen, item = [], "lit:*"

            def unjudged(*a, **k):
                return [item], fake(*a, **k)[1]
            with unittest.mock.patch.object(affected, "contract_dependents", unjudged):
                rc, lines, _ = self.run_main(None, ("--edited", "--build-scope"), other_deps=("lit",), other={"reads": reads})
            with self.subTest(reads=reads, scope="build"):
                self.assertEqual((rc, seen, lines["contract_dependents"]), (0, [["lit"], ["lit"]], "other=other"))

    def test_build_scope_refuses_a_selection_it_would_not_print(self):  # it must never look like "nothing selected"
        for args in (("--build-scope",), ("--edited", "--build-scope", "--lanes"), ("--edited", "--build-scope", "--all")):
            rc, lines, err = self.run_main(None, args)
            self.assertEqual((rc, lines), (2, {}), args)
            self.assertIn("--build-scope needs", err)

    def test_compile_dependents_in_main_include_parked_dependents(self):  # other depends on the edited lit
        args = ("--edited", "--compile-dependents")
        rc, lines, err = self.run_main(None, args, other_deps=("lit",))
        self.assertEqual((lines["compile_full"], lines["compile_dependents"]), ("false", "other"))
        # parked, it is still compiled: main compiles every crate (CORAL_PARKED=1), and a change can break a parked
        # crate (a dev-dependency of an unparked one, say) with nothing else compiling it before merge
        rc, lines, err = self.run_main("other\n", args, other_deps=("lit",))
        self.assertEqual((lines["compile_full"], lines["compile_dependents"]), ("false", "other"))
        self.assertEqual(lines["packages"], "lit")  # its tests stay parked: not a selected package
        self.assertIn("parked crates left out (parked.list; CORAL_PARKED=1 keeps them): other", err)
        rc, lines, err = self.run_main("other\n", args)  # control: a parked crate that does not depend on lit
        self.assertEqual((lines["compile_full"], lines["compile_dependents"]), ("false", ""))


class FeatureGated(unittest.TestCase):
    """module_scope's reading of verus! code under a cfg(feature) the verus step's default build leaves off."""

    def test_default_features_follow_default_transitively(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "Cargo.toml"
            p.write_text('[package]\nname = "x"\n\n[features]\n# a comment\ndefault = ["a"]\na = ["b", "dep:z", "y/f"]\n'
                         'b = []\nhw = []\n\n[dependencies]\nz = { version = "1", optional = true }\n')
            self.assertEqual(affected.default_features(p), {"a", "b"})

    def test_code_under_an_off_feature_is_gated(self) -> None:
        text = ('pub fn f() { let s = "}"; }\n#[cfg(feature = "hw")]\n#[allow(dead_code)]\nmod pages {\n'
                '    verus! { proof fn p() { } }\n}\n#[cfg(feature = "hw")]\npub mod far;\n')
        code, mods = affected.ungated(text, set())
        self.assertIsNone(affected.VERUS_MACRO.search(code))
        self.assertEqual(mods, {"far"})
        self.assertIn("pub fn f()", code)
        code, mods = affected.ungated(text, {"hw"})  # control: the feature on keeps the code
        self.assertIsNotNone(affected.VERUS_MACRO.search(code))
        self.assertEqual(mods, set())

    def test_an_inner_cfg_gates_the_file_and_other_cfgs_keep_code(self) -> None:
        self.assertEqual(affected.ungated('#![cfg(all(feature = "mutant", coral_mut = "mut-x"))]\nverus! { }\n', set())[0], "")
        # A cfg false whatever the unknowns are gates its item (hw off: all(hw, test) is false with test either way);
        # one that depends on an unknown keeps its code (fail closed: Verus judges the module).
        text = '#[cfg(all(feature = "hw", test))]\nmod m { verus! { } }\n'
        self.assertIsNone(affected.VERUS_MACRO.search(affected.ungated(text, set())[0]))
        for keep in ('#[cfg(any(feature = "hw", test))]', '#[cfg(target_os = "linux")]', '#[cfg(not(verus_keep_ghost))]',
                     '#[cfg(any(feature = "hw", unix))]', '#[cfg(feature = )]'):
            self.assertIsNotNone(affected.VERUS_MACRO.search(affected.ungated(f"{keep}\nmod m {{ verus! {{ }} }}\n",
                                                                             set())[0]), keep)

    def test_cfg_value_reads_any_all_not_over_features_and_test(self) -> None:
        v = affected.cfg_value
        self.assertIs(v('any(test, feature = "test-support")', set(), False), False)
        self.assertIs(v('any(test, feature = "test-support")', {"test-support"}, False), True)
        self.assertIsNone(v('any(test, feature = "test-support")', set(), None))
        self.assertIs(v('not(feature = "mutant")', set(), False), True)
        # a planted control: off in every build without `mutant`, though `coral_mut` is a cfg cfg_value does not know
        control = 'all(feature = "mutant", coral_mut = "mut-x")'
        self.assertIs(v(control, set(), None), False)
        self.assertIs(v(f"not({control})", set(), None), True)
        self.assertIsNone(v(control, {"mutant"}, None))
        self.assertIs(v('all(feature = "a", not(test))', {"a"}, False), True)
        self.assertIsNone(v('all(feature = "a", unix)', {"a"}, False))
        self.assertIsNone(v('any(', set(), False))

    def test_a_gated_mod_file_does_not_count(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            (d / "gpu").mkdir()
            (d / "gpu.rs").write_text('#[cfg(feature = "hw")]\nmod far;\nmod near;\n')
            (d / "gpu" / "far.rs").write_text("verus! { }\n")
            (d / "gpu" / "near.rs").write_text("pub fn n() {}\n")
            files = [d / "gpu.rs", d / "gpu" / "far.rs", d / "gpu" / "near.rs"]
            self.assertFalse(affected.verus_code_ungated(files, set()))
            (d / "gpu" / "near.rs").write_text("verus! { }\n")  # control: an ungated file with verus! code counts
            self.assertTrue(affected.verus_code_ungated(files, set()))


class RootVerus(unittest.TestCase):
    """module_scope's root_verus (module_roots=): the crate root is verified only when its own file holds verus! code
    the default build compiles. Verus panics on --verify-root for a root with no Verus item ("Some modules were not
    found in the krate modules"), so an itemless root's edit verifies the edited modules and runs every test."""

    def crate(self, root: str) -> dict:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        for f, text in {"Cargo.toml": '[package]\nname = "eng"\n', "src/lib.rs": root,
                        "src/store.rs": "verus! { proof fn s() {} }\n"}.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(text)
        return {"name": "eng", "rel": "eng", "dir": d, "lib_root": "src/lib.rs", "deps": ["vstd"], "verify": True,
                "verify_scope": "modules", "include": None}

    def scope(self, root: str, changed: list[str]) -> dict:
        sc, why = affected.module_scope(self.crate(root), "coral", changed, lambda p: (None, None))
        self.assertIsNotNone(sc, why)
        return sc

    def test_an_itemless_root_edit_asks_no_root(self) -> None:  # a `pub mod x;` line deleted
        sc = self.scope("pub mod store;\n// a comment naming verus! code\n", ["coral/eng/src/lib.rs"])
        self.assertTrue(sc["root"])
        self.assertFalse(sc["root_verus"])
        self.assertIsNone(sc["tests"], "a root edit still runs every test")

    def test_a_root_holding_verus_code_is_verified(self) -> None:  # control
        sc = self.scope("pub mod store;\nverus! { proof fn r() {} }\n", ["coral/eng/src/lib.rs"])
        self.assertTrue(sc["root_verus"])

    def test_root_verus_code_under_an_off_feature_does_not_count(self) -> None:
        sc = self.scope('pub mod store;\n#[cfg(feature = "hw")]\nmod hw { verus! { proof fn r() {} } }\n',
                        ["coral/eng/src/lib.rs"])
        self.assertFalse(sc["root_verus"])

    def test_an_unchanged_root_is_not_asked(self) -> None:
        sc = self.scope("pub mod store;\nverus! { proof fn r() {} }\n", ["coral/eng/src/store.rs"])
        self.assertFalse(sc["root_verus"])
        self.assertEqual(sc["modules"], ["store"])


class CfgTestModules(unittest.TestCase):
    """module_scope on a module the root declares only under `#[cfg(test)]`: the verus step builds the library alone
    (`cargo verus focus -p <crate> --lib`), which never compiles it, so it is never passed to --verify-module (Verus
    refuses it) even when its file holds verus! blocks; its unit tests still run."""

    def crate(self, root: str, cargo: str = "") -> dict:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        for f, text in {"Cargo.toml": '[package]\nname = "eng"\n' + cargo, "src/lib.rs": root,
                        "src/tests.rs": "verus! { proof fn t() {} }\n#[test]\nfn t() {}\n",
                        "src/foo.rs": "verus! { proof fn f() {} }\n", "src/hw.rs": "verus! { proof fn h() {} }\n"}.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(text)
        return {"name": "eng", "rel": "eng", "dir": d, "lib_root": "src/lib.rs", "deps": ["vstd"], "verify": True,
                "verify_scope": "modules", "include": None}

    def scope(self, c: dict, files: list[str]) -> dict:
        sc, why = affected.module_scope(c, "coral", [f"coral/eng/src/{f}" for f in files], lambda p: (None, None))
        self.assertIsNotNone(sc, why)
        return sc

    def test_a_cfg_test_module_with_verus_code_is_tested_not_verified(self) -> None:  # runner's src/tests.rs
        sc = self.scope(self.crate("pub mod foo;\n#[cfg(test)]\nmod tests;\n"), ["tests.rs"])
        self.assertEqual(sc["modules"], [])
        self.assertEqual(sc["plain"], ["tests"])
        self.assertEqual(sc["gated"], [])
        self.assertIn("tests", sc["filters"], "its unit tests still run")
        self.assertFalse(sc["root"] or sc["root_verus"])

    def test_a_plain_mod_with_verus_code_is_still_verified(self) -> None:  # control: the same file, no cfg(test)
        sc = self.scope(self.crate("pub mod foo;\nmod tests;\n"), ["tests.rs", "foo.rs"])
        self.assertEqual(sc["modules"], ["foo", "tests"])
        self.assertEqual(sc["plain"], [])

    def test_a_test_support_mod_is_verified_with_the_feature_on(self) -> None:  # runner's ready_harness
        # Its mod line is under cfg(any(test, feature = "test-support")): the default library build does not compile
        # it, coral-main-verus never verifies it, so the bar verifies it with test-support on (features=), never drops it
        # (its impls can lack spec fns that their trait has got, and dropping it would hide that).
        root = ('pub mod foo;\n#[cfg(any(test, feature = "test-support"))]\n#[cfg(not(feature = "mutant"))]\n'
                'pub mod hw;\n')
        cargo = '\n[features]\ndefault = []\ntest-support = []\nmutant = []\n'
        sc = self.scope(self.crate(root, cargo), ["hw.rs"])
        self.assertEqual((sc["modules"], sc["features"], sc["plain"]), (["hw"], ["test-support"], []))
        self.assertIn("hw", sc["filters"], "its unit tests still run")
        # controls: an edit of a default-build module turns no feature on; a crate without the feature cannot turn it
        # on (tested only); with test-support on by default the plain build compiles it (no extra feature)
        self.assertEqual(self.scope(self.crate(root, cargo), ["foo.rs"])["features"], [])
        none = self.scope(self.crate(root, '\n[features]\ndefault = []\nmutant = []\n'), ["hw.rs"])
        self.assertEqual((none["modules"], none["features"], none["plain"]), ([], [], ["hw"]))
        on = self.scope(self.crate(root, cargo.replace("default = []", 'default = ["test-support"]')), ["hw.rs"])
        self.assertEqual((on["modules"], on["features"]), (["hw"], []))

    def test_control_a_cfg_test_mod_stays_tested_only(self) -> None:  # test-support does not compile a cfg(test) module
        cargo = '\n[features]\ndefault = []\ntest-support = []\n'
        sc = self.scope(self.crate("pub mod foo;\n#[cfg(test)]\nmod tests;\n", cargo), ["tests.rs"])
        self.assertEqual((sc["modules"], sc["features"], sc["plain"]), ([], [], ["tests"]))

    def test_a_mod_declared_under_an_off_feature_is_gated(self) -> None:
        cargo = '\n[features]\ndefault = []\nhw = []\n'
        sc = self.scope(self.crate('pub mod foo;\n#[cfg(feature = "hw")]\npub mod hw;\n', cargo), ["hw.rs"])
        self.assertEqual(sc["modules"], [])
        self.assertEqual(sc["gated"], ["hw"])
        on = self.crate('pub mod foo;\n#[cfg(feature = "hw")]\npub mod hw;\n', cargo.replace("default = []",
                                                                                         'default = ["hw"]'))
        self.assertEqual(self.scope(on, ["hw.rs"])["modules"], ["hw"], "control: the feature on selects it")


class NestedScope(unittest.TestCase):
    """module_scope picks modules Verus accepts below the top level: a file under a `#[cfg(test)]` submodule at any
    depth selects nothing (the library build never compiles it), and an itemless mod.rs (only `mod` lines) is never
    passed to --verify-module: its edited verus submodule is (runner's mesh)."""

    def crate(self) -> dict:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        for f, text in {"Cargo.toml": '[package]\nname = "eng"\n', "src/lib.rs": "pub mod mesh;\npub mod store;\n",
                        "src/mesh/mod.rs": "pub mod a;\npub mod b;\n#[cfg(test)]\nmod tests;\n",
                        "src/mesh/a.rs": "verus! { proof fn a() {} }\n",
                        "src/mesh/b.rs": "pub mod deep;\npub fn plain() {}\n",
                        "src/mesh/b/deep.rs": "verus! { proof fn d() {} }\n",
                        "src/mesh/tests.rs": "verus! { proof fn t() {} }\n#[test]\nfn t() {}\n",
                        "src/store.rs": "verus! { proof fn s() {} }\n#[cfg(test)]\nmod tests;\n",
                        "src/store/tests.rs": "verus! { proof fn st() {} }\n"}.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(text)
        return {"name": "eng", "rel": "eng", "dir": d, "lib_root": "src/lib.rs", "deps": ["vstd"], "verify": True,
                "verify_scope": "modules", "include": None}

    def scope(self, *files: str) -> dict:
        sc, why = affected.module_scope(self.crate(), "coral", [f"coral/eng/src/{f}" for f in files],
                                        lambda p: (None, None))
        self.assertIsNotNone(sc, why)
        return sc

    def test_a_nested_cfg_test_file_selects_no_module(self) -> None:  # as runner's mesh/tests.rs
        sc = self.scope("mesh/tests.rs")
        self.assertEqual(sc["modules"], [])
        self.assertEqual((sc["plain"], sc["gated"]), (["mesh"], []))
        self.assertIn("mesh", sc["filters"], "its tests still run")

    def test_an_edited_verus_submodule_of_an_itemless_mod_rs_is_selected(self) -> None:  # control
        self.assertEqual(self.scope("mesh/a.rs")["modules"], ["mesh::a"])
        self.assertEqual(self.scope("mesh/a.rs", "mesh/tests.rs")["modules"], ["mesh::a"])

    def test_an_itemless_file_selects_its_verus_descendants(self) -> None:
        self.assertEqual(self.scope("mesh/b.rs")["modules"], ["mesh::b::deep"])
        self.assertEqual(self.scope("mesh/mod.rs")["modules"], ["mesh::a", "mesh::b::deep"])

    def test_a_module_with_verus_code_of_its_own_is_selected_whole(self) -> None:  # control: a module with code of its own
        self.assertEqual(self.scope("store.rs")["modules"], ["store"])
        self.assertEqual(self.scope("store/tests.rs")["modules"], [], "its cfg(test) file still selects nothing")


class VerusFns(unittest.TestCase):
    """verus_fns: a module is verified only when its verus! code holds a fn (spec, proof or exec): Verus gives a module
    of types, associated types and consts no query, no "verifying module" note and 0 verified (serve::plugins)."""

    def test_types_associated_types_and_consts_hold_no_fn(self) -> None:
        code = ("pub fn outside() {}\nverus! {\npub struct Deployed<S> { s: S }\npub trait P { type Store; }\n"
                "impl<S> P for Deployed<S> { type Store = S; }\npub const N: u64 = 4;\nuse vstd::prelude::*;\n}\n")
        self.assertFalse(affected.verus_fns(code), "a plain fn outside verus! does not count")

    def test_a_fn_of_any_mode_counts(self) -> None:  # controls
        for f in ("spec fn s() -> int { 0 }", "proof fn p() {}", "fn e() {}", "impl Deployed { fn m(&self) {} }",
                  "pub trait P { fn t(&self); }", "mod inner { proof fn q() {} }"):
            self.assertTrue(affected.verus_fns(f"verus! {{\npub struct Deployed;\n{f}\n}}\n"), f)

    def test_a_group_that_does_not_parse_counts(self) -> None:  # fail closed
        self.assertTrue(affected.verus_fns("verus! { struct ) }\n"))

    def test_a_types_only_module_selects_nothing(self) -> None:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        for f, text in {"Cargo.toml": '[package]\nname = "eng"\n', "src/lib.rs": "pub mod plugins;\npub mod policy;\n",
                        "src/plugins.rs": "verus! {\npub struct D;\npub trait P { type S; }\nimpl P for D { type S = u8; }\n}\n",
                        "src/policy.rs": "verus! { proof fn p() {} }\n"}.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(text)
        c = {"name": "eng", "rel": "eng", "dir": d, "lib_root": "src/lib.rs", "deps": ["vstd"], "verify": True,
             "verify_scope": "modules", "include": None}
        sc, why = affected.module_scope(c, "coral", ["coral/eng/src/plugins.rs", "coral/eng/src/policy.rs"],
                                        lambda p: (None, None))
        self.assertEqual(sc["modules"], ["policy"], why)
        self.assertEqual((sc["plain"], sc["gated"]), (["plugins"], []))


class RemovedNames(unittest.TestCase):
    """removed_names / removed_data: the Rust code a diff removes (a deleted .rs file, a dropped `mod`, a removed
    feature, a mutant name no source spells any more) and the tool data files still naming it."""

    def repo(self) -> tuple[Path, str]:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        files = {"coral/alpha/Cargo.toml": '[package]\nname = "alpha"\n\n[features]\nmut-gone-feat = []\nkeep = []\n',
                 "coral/alpha/src/lib.rs": "pub mod matrix_tests;\n",
                 "coral/alpha/src/matrix_tests/mod.rs": "mod gdn_check8;\nmod kept_tests;\nmod inline_gone { }\n",
                 "coral/alpha/src/matrix_tests/gdn_check8.rs": "#[test] fn t() {}\n",
                 "coral/alpha/src/matrix_tests/kept_tests.rs": "#[test] fn k() {}\n",
                 "coral/alpha/tests/all9.rs": 'const M: &[&str] = &[\n    "mut-all9-gone",\n    "mut-all9-moved",\n];\n',
                 "coral/alpha/tests/other.rs": "const N: &str = \"mut-all9-unrelated\";\n",
                 "coral/config/consumers/premise.x.toml": 'mutant = "mut-all9-gone"\n',
                 "coral/config/consumers/premise.y.toml": 'mutant = "mut-all9-moved"\n',
                 "coral/tools/test_affected.py": "ITEM = 'alpha=matrix_tests::gdn_check8::'\n",
                 "coral/alpha/tests/names.rs": "#[test]\n#[ignore]\nfn every_family_runs_a_case() {}\n#[test]\nfn a_test_that_moves() {}\n",
                 "coral/tools/test_other.py": "WANT = 'alpha/names=every_family_runs_a_case'  # also gdn_check8\n",
                 "coral/tools/lint_tests/test_moves.py": "WANT = 'alpha/names=a_test_that_moves'\n",
                 "coral/config/consumers/10-x.toml": 'items = ["alpha=matrix_tests::kept_tests::"]\n'}
        for f, t in files.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(t)
        git = ["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q", str(d)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-qm", "base"], check=True)
        base = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        (d / "coral/alpha/src/matrix_tests/gdn_check8.rs").unlink()
        (d / "coral/alpha/src/matrix_tests/mod.rs").write_text("mod kept_tests;\n")
        (d / "coral/alpha/Cargo.toml").write_text('[package]\nname = "alpha"\n\n[features]\nkeep = []\n')
        (d / "coral/alpha/tests/all9.rs").write_text("const M: &[&str] = &[];\n")
        (d / "coral/alpha/tests/other.rs").write_text("const N: &str = \"mut-all9-unrelated\";\nconst O: &str = \"mut-all9-moved\";\n")
        # one test becomes a helper a macro calls, one moves to another file
        (d / "coral/alpha/tests/names.rs").write_text("fn every_family_runs_a_case(_: &str) {}\nmacro_rules! m { () => { #[test] fn $f() {} } }\n")
        (d / "coral/alpha/tests/moved.rs").write_text("#[test]\nfn a_test_that_moves() {}\n")
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-qam", "delete"], check=True)
        cwd = os.getcwd()
        os.chdir(d)
        self.addCleanup(os.chdir, cwd)
        affected.root_manifest_texts.cache_clear()
        affected._merge_base_or.cache_clear()
        return d, base

    def test_what_a_diff_removes(self) -> None:
        d, base = self.repo()
        names = affected.removed_names(base, "HEAD", "coral", [{"rel": "alpha"}])
        self.assertLessEqual({"coral/alpha/src/matrix_tests/gdn_check8.rs", "alpha/src/matrix_tests/gdn_check8.rs",
                              "matrix_tests::gdn_check8", "gdn_check8", "matrix_tests::inline_gone", "mut-gone-feat",
                              "mut-all9-gone"}, set(names))
        self.assertNotIn("mut-all9-moved", names, "a mutant name another file still spells is not removed")
        self.assertNotIn("matrix_tests::kept_tests", names)
        self.assertNotIn("keep", names)
        self.assertIn("every_family_runs_a_case", names)
        self.assertNotIn("a_test_that_moves", names, "a test another file has now is not removed")

    def test_the_tool_data_naming_it(self) -> None:
        d, base = self.repo()
        data = affected.removed_data(d, affected.removed_names(base, "HEAD", "coral", [{"rel": "alpha"}]))
        self.assertEqual(sorted(data), ["coral/config/consumers/premise.x.toml", "coral/tools/test_affected.py",
                                        "coral/tools/test_other.py"])
        # a tool suite is asked about removed tests only: gdn_check8, a deleted file's stem, is any fixture's word
        self.assertEqual(data["coral/tools/test_other.py"], ["every_family_runs_a_case"])
        self.assertEqual(data["coral/config/consumers/premise.x.toml"], ["mut-all9-gone"])

    def test_nothing_removed_names_no_data(self) -> None:  # control
        self.assertEqual(affected.removed_data(Path("."), {}), {})


class InertOwnManifest(unittest.TestCase):
    """module_scope on a module-scoped crate whose own Cargo.toml gains the planted controls' switch (manifest_edit_inert):
    the scope stays per module (else coral-clean-boot is verified whole for one); a real build edit (a
    dependency) still checks the crate whole."""

    BASE = '[package]\nname = "eng"\n\n[features]\ndefault = []\n\n[dependencies]\nvstd = "1"\n'

    def scope(self, new_manifest: str):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        for f, t in {"Cargo.toml": new_manifest, "src/lib.rs": "pub mod store;\npub mod other;\n",
                     "src/store.rs": 'verus! { proof fn s() {} }\n#[cfg(all(feature = "mutant", coral_mut = "mut-x"))]\nfn planted() {}\n',
                     "src/other.rs": "verus! { proof fn o() {} }\n"}.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(t)
        c = {"name": "eng", "rel": "eng", "dir": d, "lib_root": "src/lib.rs", "deps": ["vstd"], "verify": True,
             "verify_scope": "modules", "include": None}

        def texts(p):
            return (self.BASE, new_manifest) if p == "coral/eng/Cargo.toml" else (None, None)
        return affected.module_scope(c, "coral", ["coral/eng/Cargo.toml", "coral/eng/src/store.rs"], texts)

    def test_a_planted_feature_keeps_the_module_scope(self) -> None:
        sc, why = self.scope(self.BASE.replace("default = []\n", "default = []\n# the planted controls' switch\nmutant = []\n"))
        self.assertIsNotNone(sc, why)
        self.assertEqual(sc["modules"], ["store"])
        self.assertIn("Cargo.toml edit no plain build sees", why)

    def test_a_dependency_edit_checks_the_crate_whole(self) -> None:  # control: fail closed
        sc, why = self.scope(self.BASE + 'serde = "1"\n')
        self.assertIsNone(sc)
        self.assertIn("Cargo.toml is not a module's file", why)


class ScopeDepsReads(unittest.TestCase):
    """module_scope keeps a module-scoped verified crate per module when (a) its own Cargo.toml only adds a dependency on
    a crate it does not already reach (feature unification aside), and (b) a file its tests read at run time changes
    (every test runs); an existing entry's edit, a reached crate, a [features] edit, an include!d file or one its build.rs
    reads still check it whole."""

    BASE = '[package]\nname = "eng"\n\n[features]\ndefault = []\n\n[dependencies]\nvstd = "1"\nlow = { path = "../low" }\n'

    def crate(self, extra: dict[str, str] | None = None) -> dict:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        d = root / "coral" / "eng"
        for f, t in {"Cargo.toml": self.BASE, "src/lib.rs": "pub mod store;\npub mod other;\n",
                     "src/store.rs": "verus! { proof fn s() {} }\n", "src/other.rs": "verus! { proof fn o() {} }\n",
                     **(extra or {})}.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(t)
        (root / "coral" / "data").mkdir(parents=True)
        (root / "coral" / "data" / "x.json").write_text("{}\n")
        return {"name": "eng", "rel": "eng", "dir": d, "lib_root": "src/lib.rs", "deps": ["vstd", "low", "newdep"],
                "verify": True, "verify_scope": "modules", "include": None, "reads": ["data"]}

    CRATES = [{"name": "low", "deps": ["shared"]}, {"name": "shared", "deps": []}, {"name": "newdep", "deps": []}]

    @staticmethod
    def crates_kw(crates: list[dict]) -> dict:
        """`crates=` when module_scope takes it (an older affected.py answers without it, so its answers compare)."""
        import inspect
        return {"crates": crates} if "crates" in inspect.signature(affected.module_scope).parameters else {}

    def manifest(self, new: str, c: dict | None = None):
        c = c or self.crate()
        texts = lambda p: (self.BASE, new) if p == "coral/eng/Cargo.toml" else (None, None)  # noqa: E731
        return affected.module_scope(c, "coral", ["coral/eng/Cargo.toml", "coral/eng/src/store.rs"], texts,
                                     **self.crates_kw(self.CRATES + [dict(name="eng", deps=c["deps"])]))

    def test_a_added_dependency_keeps_the_module_scope(self) -> None:
        sc, why = self.manifest(self.BASE + 'newdep = { path = "../newdep" }\n')
        self.assertIsNotNone(sc, why)
        self.assertEqual(sc["modules"], ["store"])
        self.assertIn("adds dependencies newdep", why)

    def test_a_dependency_the_crate_already_reaches_checks_it_whole(self) -> None:  # feature unification
        sc, why = self.manifest(self.BASE + 'shared = { path = "../shared", features = ["x"] }\n')
        self.assertIsNone(sc, why)

    def test_a_edited_existing_entry_checks_it_whole(self) -> None:
        sc, why = self.manifest(self.BASE.replace('low = { path = "../low" }', 'low = { path = "../low2" }'))
        self.assertIsNone(sc, why)

    def test_a_features_edit_beside_an_added_dependency_checks_it_whole(self) -> None:
        sc, why = self.manifest(self.BASE.replace("default = []", 'default = ["fast"]\nfast = []') +
                                'newdep = { path = "../newdep" }\n')
        self.assertIsNone(sc, why)

    def reads(self, c: dict):
        return affected.module_scope(c, "coral", ["coral/data/x.json"], lambda p: (None, None),
                                     **self.crates_kw(self.CRATES))

    def test_b_a_run_time_read_keeps_verus_per_module_and_runs_every_test(self) -> None:
        sc, why = self.reads(self.crate())
        self.assertIsNotNone(sc, why)
        self.assertEqual(sc["modules"], [])
        self.assertTrue(sc["all_tests"])
        self.assertIsNone(sc["tests"], "every integration target")

    def test_b_an_included_file_checks_it_whole(self) -> None:  # compiled in: Verus sees it
        c = self.crate({"src/store.rs": 'verus! { proof fn s() {} }\nconst X: &str = include_str!("../../data/x.json");\n'})
        sc, why = self.reads(c)
        self.assertIsNone(sc, why)

    def test_b_a_file_build_rs_reads_checks_it_whole(self) -> None:
        sc, why = self.reads(self.crate({"build.rs": 'fn main() { let _ = std::fs::read("../data/x.json"); }\n'}))
        self.assertIsNone(sc, why)


class TestCrateScope(unittest.TestCase):
    """module_scope on a plain test crate (not verified): a dependency's source edit does not check it whole (its
    manifest or build script does), and a Rust source under a declared read runs only the units that read Rust
    sources (rust_source_readers)."""

    def tc(self, extra: dict[str, str] | None = None) -> dict:
        d = Path(tempfile.mkdtemp())
        files = {"src/lib.rs": "#[cfg(test)]\nmod a_tests;\n#[cfg(test)]\nmod rs_tests;\n",
                 "src/a_tests.rs": "#[test]\nfn a() {}\n",
                 "src/rs_tests.rs": '#[test]\nfn r() { let _ = std::path::Path::new("x").extension() == '
                                    'Some(std::ffi::OsStr::new("rs")); }\n'} | (extra or {})
        for f, text in files.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(text)
        self.addCleanup(shutil.rmtree, d)
        return {"name": "tc", "rel": "eng/tc", "dir": d, "lib_root": "src/lib.rs", "deps": ["dep"], "verify": False,
                "reads": ["eng", "data"], "verify_scope": "modules", "include": None}

    def scope(self, c: dict, changed: list[str]):
        return affected.module_scope(c, "coral", changed, verified=False, dep_dirs=["eng/dep"])

    def test_a_dependency_source_edit_runs_only_the_edited_units(self) -> None:
        sc, why = self.scope(self.tc(), ["coral/eng/dep/src/lib.rs", "coral/eng/tc/src/a_tests.rs"])
        self.assertIsNotNone(sc, why)
        # eng/dep/src/lib.rs lies under the declared read "eng": a Rust source, read only by rs_tests
        self.assertEqual(sorted(sc["filters"]), ["a_tests", "rs_tests"])

    def test_a_dependency_manifest_edit_runs_the_whole_crate(self) -> None:  # negative control: Cargo.toml rule
        for f in ("Cargo.toml", "build.rs"):
            sc, why = self.scope(self.tc(), [f"coral/eng/dep/{f}", "coral/eng/tc/src/a_tests.rs"])
            self.assertIsNone(sc)
            self.assertIn("a dependency's manifest or build script", why)

    def test_a_dependency_edit_with_a_declared_data_read_runs_the_whole_crate(self) -> None:  # negative control
        sc, why = self.scope(self.tc(), ["coral/data/x.json", "coral/eng/dep/src/lib.rs",
                                         "coral/eng/tc/src/a_tests.rs"])
        self.assertIsNone(sc)
        self.assertIn("data/x.json is read by the crate's tests (declared reads)", why)

    def test_a_unit_that_may_build_a_rust_file_name_reads_rust_sources(self) -> None:
        c = self.tc({"src/a_tests.rs": '#[test]\nfn a() { let _ = format!("{}.rs", "m"); }\n'})
        sc, why = self.scope(c, ["coral/eng/dep/src/lib.rs"])
        self.assertEqual(sorted(sc["filters"]), ["a_tests", "rs_tests"], why)

    def test_a_root_reading_rust_sources_runs_the_whole_crate(self) -> None:  # negative control: unattributable
        c = self.tc({"src/lib.rs": '#[cfg(test)]\nmod a_tests;\n#[cfg(test)]\nmod rs_tests;\n'
                                   'pub const EXT: &str = "rs";\n'})
        sc, why = self.scope(c, ["coral/eng/dep/src/lib.rs"])
        self.assertIsNone(sc)
        self.assertIn("eng/dep/src/lib.rs is read by the crate's tests (declared reads)", why)

    def test_rust_source_readers(self) -> None:
        self.assertEqual(affected.rust_source_readers(self.tc()), {"rs_tests"})
        c = self.tc({"src/rs_tests.rs": "#[test]\nfn r() {}\n"})  # control: no unit reads Rust sources
        self.assertEqual(affected.rust_source_readers(c), set())
        sc, why = self.scope(c, ["coral/eng/dep/src/lib.rs", "coral/eng/tc/src/a_tests.rs"])
        self.assertEqual(sorted(sc["filters"]), ["a_tests"], why)


class TestCrateManifestsAndDocs(unittest.TestCase):
    """module_scope on a plain test crate: a manifest edit no build sees (the planted controls' switch) and a doc under a
    declared read do not check it whole; an edit that
    can change a build, or a doc no unit names, still does."""

    BASE = '[package]\nname = "dep"\n\n[features]\ndefault = ["a"]\na = []\n\n[dependencies]\nx = "1"\n'

    def tc(self) -> dict:
        d = Path(tempfile.mkdtemp())
        files = {"src/lib.rs": "#[cfg(test)]\nmod a_tests;\n#[cfg(test)]\nmod doc_tests;\n",
                 "src/a_tests.rs": "#[test]\nfn a() {}\n",
                 "src/doc_tests.rs": '#[test]\nfn d() { let _ = std::fs::read_dir("../../docs/open.d"); }\n'}
        for f, text in files.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(text)
        self.addCleanup(shutil.rmtree, d)
        return {"name": "tc", "rel": "eng/tc", "dir": d, "lib_root": "src/lib.rs", "deps": ["dep"], "verify": False,
                "reads": ["eng", "docs", "manual"], "verify_scope": "modules", "include": None}

    def scope(self, changed: list[str], new_manifest: str | None = None):
        texts = lambda p: (self.BASE, new_manifest) if p.endswith("Cargo.toml") else (None, None)
        return affected.module_scope(self.tc(), "coral", changed, texts, verified=False, dep_dirs=["eng/dep"])

    def test_inert_manifest_edits(self) -> None:
        planted = self.BASE.replace("a = []\n", "a = []\nmutant = []\n")
        self.assertTrue(affected.manifest_edit_inert(self.BASE, planted))
        self.assertTrue(affected.manifest_edit_inert(self.BASE, self.BASE + "\n[package.metadata.coral]\nk = 1\n"))
        # negative controls: a default feature, `default` itself, a dependency, a feature a dependent names
        self.assertFalse(affected.manifest_edit_inert(self.BASE, self.BASE.replace("a = []", 'a = ["x"]')))
        self.assertFalse(affected.manifest_edit_inert(self.BASE, self.BASE.replace('default = ["a"]', "default = []")))
        self.assertFalse(affected.manifest_edit_inert(self.BASE, self.BASE.replace('x = "1"', 'x = "2"')))
        self.assertFalse(affected.manifest_edit_inert(self.BASE, planted, ['dep = { path = "../dep", features = ["mutant"] }']))
        self.assertFalse(affected.manifest_edit_inert(None, planted))

    def test_a_planted_feature_in_a_dependency_runs_only_the_edited_units(self) -> None:
        planted = self.BASE.replace("a = []\n", "a = []\nmutant = []\n")
        sc, why = self.scope(["coral/eng/dep/Cargo.toml", "coral/eng/tc/src/a_tests.rs"], planted)
        self.assertIsNotNone(sc, why)
        self.assertEqual(sorted(sc["filters"]), ["a_tests"])
        # negative control: a dependency version change can change every test's build: the crate runs whole
        sc, why = self.scope(["coral/eng/dep/Cargo.toml", "coral/eng/tc/src/a_tests.rs"],
                             self.BASE.replace('x = "1"', 'x = "2"'))
        self.assertIsNone(sc)
        self.assertIn("a dependency's manifest", why)

    def test_a_doc_runs_the_units_naming_it(self) -> None:
        sc, why = self.scope(["coral/docs/open.d/item-1.md", "coral/eng/tc/src/a_tests.rs"])
        self.assertIsNotNone(sc, why)
        self.assertEqual(sorted(sc["filters"]), ["a_tests", "doc_tests"])
        # a unit naming the read's root (it may walk the tree) runs for any doc under it
        sc, why = self.scope(["coral/docs/other/x.md", "coral/eng/tc/src/a_tests.rs"])
        self.assertEqual(sorted(sc["filters"]), ["a_tests", "doc_tests"], why)
        # negative control: a doc no unit names, nor its directories (a dependency's code may read it): whole
        sc, why = self.scope(["coral/manual/x.md", "coral/eng/tc/src/a_tests.rs"])
        self.assertIsNone(sc)
        self.assertIn("manual/x.md is read by the crate's tests", why)


class DirDataReaders(unittest.TestCase):
    """data_readers: a file of a directory below src/ (one file per record, read by listing the directory, such as
    boot-tests' src/matrix_gaps.d/) is read by the units naming that directory, not the crate whole."""

    def crate(self, gaps_src: str) -> dict:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        for f, text in {"Cargo.toml": '[package]\nname = "t"\n', "src/lib.rs": "mod gaps;\nmod other;\n",
                        "src/gaps.rs": gaps_src, "src/other.rs": 'const O: &str = "other.txt";\n',
                        "src/g.d/a-b.txt": "a b | o | r\n"}.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(text)
        return {"name": "t", "rel": "t", "dir": d, "lib_root": "src/lib.rs", "deps": [], "verify": False,
                "verify_scope": "modules", "include": None}

    def test_a_record_file_selects_the_unit_naming_its_directory(self) -> None:
        c = self.crate('fn d() -> std::path::PathBuf { std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/g.d") }\n')
        self.assertEqual(affected.data_readers(c, "src/g.d/a-b.txt"), {"gaps"})
        # negative controls: no unit names the directory, and a file directly in src/ is matched by its own name only
        self.assertIsNone(affected.data_readers(self.crate("fn d() {}\n"), "src/g.d/a-b.txt"))
        self.assertEqual(affected.data_readers(c, "src/other.txt"), {"other"})


class DataReaders(unittest.TestCase):
    """A reader too costly for reader_suites still runs whole when it reads changed data and names its kind (a changed
    decl JSON or receipt key can break such a reader's tests on main)."""

    def reader(self, src: str, reads: list[str]) -> dict:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        (d / "src").mkdir()
        (d / "src" / "lib.rs").write_text(src)
        return {"name": "r", "rel": "eng/r", "dir": d, "reads": reads, "include": None}

    def test_data_under_a_declared_read_is_read(self) -> None:
        r = self.reader("", ["std"])
        changed = ["std/k/decl/a.json", "std/k/src/lib.rs", "std/k/README.md", "std/k/Cargo.toml", "plans/x.txt"]
        # negative controls: code, a doc, a manifest and a file outside the reads are not its data
        self.assertEqual(affected.data_reads(r, changed), ["std/k/decl/a.json"])

    def test_a_reader_naming_the_datas_kind_runs(self) -> None:
        by = {"r": self.reader('fn f() { let _ = "{}/decl/{}.json"; }\n', ["std"]),
              "m": self.reader('fn f() { let _ = "manifests"; }\n', ["std"]),
              "c": self.reader('fn f() { let _ = "decl"; }\n', ["std"])}
        self.assertEqual(affected.data_reader_suites(["r", "m", "c"], by, ["std/k/decl/a.json"]), ["r", "c"])
        # negative control: a code edit under the same read runs none (a dependency's effect is judged after merge)
        self.assertEqual(affected.data_reader_suites(["r", "m", "c"], by, ["std/k/decl/lib.rs"]), [])


class UnverifiedCrates(unittest.TestCase):
    """tools/unverified_crates.tsv, the plain-Rust exemptions verify_errors reads."""

    def read(self, text: str | None, main: str | None = None):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "unverified_crates.tsv"
            if text is not None:
                p.write_text(text)
            return affected._unverified(p, from_main=lambda _: main)

    def test_the_committed_rows_are_read_in_name_order(self):
        self.assertEqual(affected.UNVERIFIED, affected._unverified())
        self.assertEqual(list(affected.UNVERIFIED), sorted(affected.UNVERIFIED))

    def test_a_row_is_a_crate_and_its_reason(self):
        self.assertEqual(self.read("# note\n\na-b\tplain Rust; vstd only in tests\n"), {"a-b": "plain Rust; vstd only in tests"})

    def test_a_malformed_or_doubled_row_stops(self):  # negative controls: a typo never drops an exemption silently
        for text in ("a-b plain Rust\n", "a-b\t\n", "\tplain\n", "A b\tplain\n", "a\tx\na\ty\n"):
            with self.subTest(text=text), self.assertRaises(SystemExit) as e:
                self.read(text)
            self.assertIn("tools/unverified_crates.tsv:", str(e.exception))

    def test_a_tree_without_the_file_uses_mains_copy_else_exempts_nothing(self):
        self.assertEqual(self.read(None, main="m\tmain's row\n"), {"m": "main's row"})
        self.assertEqual(self.read("t\tthe tree's row\n", main="m\tmain's row\n"), {"t": "the tree's row"})
        self.assertEqual(self.read(None), {})


class Verify(unittest.TestCase):
    """verify_errors: a crate with Verus code that does not verify fails, unless allowlisted as plain Rust."""

    def test_clean_set_passes(self):
        self.assertEqual(affected.verify_errors(CS, {}), [])

    def test_vstd_dependency_without_verify_fails(self):  # negative control
        cs = CS + [crate("forgot", "core/runtime/forgot", ["vstd"])]
        errs = affected.verify_errors(cs, {})
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("forgot (core/runtime/forgot) has Verus code", errs[0])
        self.assertIn("verify = true", errs[0])

    def test_verus_block_without_verify_fails(self):  # negative control: no vstd dependency, only the macro
        errs = affected.verify_errors(CS + [crate("forgot", "core/runtime/forgot", [], "verus! { proof fn p() {} }\n")], {})
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("forgot (core/runtime/forgot) has Verus code", errs[0])

    def test_allowlisted_plain_rust_passes(self):
        cs = CS + [crate("harness", "tests/harness", ["vstd"], "fn main() {}\n")]
        self.assertEqual(affected.verify_errors(cs, {"harness": "plain Rust test"}), [])

    def test_allowlisted_crate_with_a_verus_block_fails(self):  # negative control: proofs hidden in an exempt crate
        cs = CS + [crate("harness", "tests/harness", ["vstd"], "verus! { }\n")]
        errs = affected.verify_errors(cs, {"harness": "plain Rust test"})
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("UNVERIFIED as plain Rust but has a verus! block", errs[0])

    def test_stale_allowlist_entries_fail(self):
        errs = affected.verify_errors(CS, {"stream-core": "x", "other": "y", "gone": "z"})
        self.assertEqual(len(errs), 3, errs)
        self.assertIn("stream-core (core/runtime/device) sets verify = true", errs[0])
        self.assertIn("other (core/runtime/state) has no Verus code", errs[1])
        self.assertIn("UNVERIFIED lists gone", errs[2])

    def test_nested_crate_files_are_not_the_parent_s(self):
        parent = crate("parent", "core/runtime/p", [])
        (parent["dir"] / "inner").mkdir()
        (parent["dir"] / "inner" / "Cargo.toml").write_text("")
        (parent["dir"] / "inner" / "lib.rs").write_text("verus! { }\n")
        self.assertFalse(affected.has_verus(parent))


ROOT = """[workspace]
resolver = "2"
members = [
    "core/runtime/core",
    "core/runtime/device",
    "engines/*",
]
exclude = ["tests/bench"]

[workspace.package]
version = "0.1.0"

[workspace.dependencies]
core-contracts = { path = "core/runtime/core", version = "0.1.0" }
stream-core = { path = "core/runtime/device", version = "0.1.0" }
engine = { path = "engines/x" }
serde = { version = "1.0.200", features = ["derive"] }

[profile.release]
debug = 1
"""


class RootManifest(unittest.TestCase):
    """root_manifest_scope: a crate move or split edits the root Cargo.toml without reaching every crate."""

    def scope(self, new: str, old: str = ROOT):
        s = affected.root_manifest_scope(old, new, CS)
        return None if s is None else sorted(s)

    def test_added_member_and_dependency_select_the_new_crate(self):
        new = ROOT.replace('    "engines/*",\n', '    "engines/*",\n    "core/runtime/state",\n').replace(
            'engine = { path = "engines/x" }\n', 'engine = { path = "engines/x" }\nother = { path = "core/runtime/state" }\n')
        self.assertEqual(self.scope(new), ["other"])

    def test_glob_member_selects_the_crates_under_it(self):
        self.assertEqual(self.scope(ROOT.replace('    "engines/*",\n', "")), ["engine"])

    def test_repathed_dependency_selects_it_and_its_dependents(self):
        new = ROOT.replace('stream-core = { path = "core/runtime/device"', 'stream-core = { path = "core/runtime/dev2"')
        self.assertEqual(self.scope(new), ["engine", "stream-core"])

    def test_removed_dependency_selects_its_dependents(self):  # a removed crate's dependents must still build
        cs = [c for c in CS if c["name"] != "lib-plan"]
        old = ROOT.replace("[profile", 'lib-plan = { path = "core/runtime/plan" }\n\n[profile')
        self.assertEqual(sorted(affected.root_manifest_scope(old, ROOT, cs)), ["engine"])

    def test_comments_and_blank_lines_are_scoped(self):
        self.assertEqual(self.scope(ROOT.replace("[workspace.package]", "# shared metadata\n\n[workspace.package]")), [])

    def test_external_dependency_version_stays_workspace_wide(self):  # negative control
        self.assertIsNone(self.scope(ROOT.replace('version = "1.0.200"', 'version = "1.0.201"')))

    def test_profile_change_stays_workspace_wide(self):  # negative control
        self.assertIsNone(self.scope(ROOT.replace("debug = 1", "debug = 2")))

    ONE = "\n[profile.test.package.stream-core]\nopt-level = 1\n"

    def test_a_crates_own_profile_table_selects_that_crate(self):
        self.assertEqual(self.scope(ROOT + self.ONE), ["stream-core"])
        self.assertEqual(self.scope(ROOT, ROOT + self.ONE), ["stream-core"])
        self.assertEqual(self.scope(ROOT + self.ONE.replace("1", "3"), ROOT + self.ONE), ["stream-core"])
        new = (ROOT + self.ONE).replace('    "engines/*",\n', "")  # beside a member line: both
        self.assertEqual(self.scope(new), ["engine", "stream-core"])

    def test_profile_tables_that_are_not_one_crates_stay_workspace_wide(self):  # negative controls
        for name in ('package."*"', "package.serde", "build-override", "package.stream-core.x"):
            self.assertIsNone(self.scope(ROOT + self.ONE.replace("package.stream-core", name)), name)
        self.assertIsNone(self.scope(ROOT.replace("debug = 1", "debug = 2") + self.ONE))
        # inserted above an unchanged line: [profile.release] loses `debug = 1` to the crate's table
        self.assertIsNone(self.scope(ROOT.replace("debug = 1", "[profile.release.package.stream-core]\ndebug = 1")))

    def test_other_workspace_tables_stay_workspace_wide(self):  # negative controls
        for a, b in [('version = "0.1.0"\n\n[workspace.dep', 'version = "0.2.0"\n\n[workspace.dep'),
                     ('resolver = "2"', 'resolver = "3"'),
                     ('exclude = ["tests/bench"]', 'exclude = ["tests/bench", "tests/x"]'),
                     ("[profile.release]", '[patch.crates-io]\nserde = { path = "vendor/serde" }\n\n[profile.release]'),
                     ("[profile.release]", '[workspace.lints.rust]\nunsafe_code = "deny"\n\n[profile.release]')]:
            self.assertIn(a, ROOT)
            self.assertIsNone(self.scope(ROOT.replace(a, b)), b)

    def test_path_dependency_field_change_stays_workspace_wide(self):  # negative control: only the path may change
        new = ROOT.replace('core-contracts = { path = "core/runtime/core", version = "0.1.0" }',
                           'core-contracts = { path = "core/runtime/core", version = "0.2.0" }')
        self.assertIsNone(self.scope(new))

    def test_dependency_outside_the_workspace_stays_workspace_wide(self):  # negative control
        new = ROOT.replace("[profile", 'ext = { path = "../vendor/ext" }\n\n[profile')
        self.assertIsNone(self.scope(new))

    def test_header_inserted_above_unchanged_lines_stays_workspace_wide(self):  # negative control
        # the dependency lines below the new header now sit in [patch.crates-io], each unchanged in text
        new = ROOT.replace("[workspace.dependencies]\n", "[workspace.dependencies]\n[patch.crates-io]\n")
        self.assertIsNone(self.scope(new))
        new = ROOT.replace('    "engines/*",\n]\n', '    "engines/*",\n]\ndefault-members = [\n')
        self.assertIsNone(self.scope(new + "]\n"))

    def test_multiline_string_stays_workspace_wide(self):  # negative control
        self.assertIsNone(self.scope(ROOT + 'x = """\n[workspace.dependencies]\n"""\n'))

    def test_missing_side_stays_workspace_wide(self):  # negative control: an added or deleted root manifest
        self.assertIsNone(affected.root_manifest_scope(None, ROOT, CS))
        self.assertIsNone(affected.root_manifest_scope(ROOT, None, CS))

    def test_select_uses_the_scope(self):
        full, sel = affected.select(CS, "coral", ["coral/Cargo.toml"], root={"stream-core"})
        self.assertEqual((full, sorted(c["name"] for c in sel)), (False, ["engine", "stream-core"]))
        full, sel = affected.select(CS, "coral", ["coral/Cargo.toml"], dependents=False, root={"stream-core"})
        self.assertEqual((full, [c["name"] for c in sel]), (False, ["stream-core"]))
        self.assertTrue(affected.select(CS, "coral", ["coral/Cargo.toml"], root=None)[0])  # negative control


class MutantsConfig(unittest.TestCase):
    """mutants_config_change: a .verus-mutants.toml edit read entry by entry, every control on anything else."""
    BASE = ('include = ["config/planted-faults"]\n\n[planted_features]\nprefix = "mut-"\n\n'
            '[planted_features.expect]\n"PF-a.mut-x" = "a/src/lib.rs::f"\n"PF-b.mut-y" = "b/src/lib.rs::g"\n\n'
            '[verification]\ntimeout_seconds = 300\n\n'
            '[[manual_mutant]]\nid = "M-a"\nfile = "a/src/lib.rs"\nreplace = "x"\nwith = "y"\n')
    MANUAL_B = '\n[[manual_mutant]]\nid = "M-b"\nfile = "b/src/lib.rs"\nreplace = "x"\nwith = "y"\n'

    def change(self, new: str, old: str = BASE):
        return affected.mutants_config_change(old, new)

    def test_one_entry_edit_names_exactly_that_entry(self):
        self.assertEqual(self.change(self.BASE + self.MANUAL_B), ({"manual:M-b"}, set()))  # added
        self.assertEqual(self.change(self.BASE.replace('g"', 'h"')), ({"expect:PF-b.mut-y"}, set()))  # changed
        self.assertEqual(self.change(self.BASE.replace('with = "y"', 'with = "z"')), ({"manual:M-a"}, set()))
        self.assertEqual(self.change(self.BASE.replace('"PF-a.mut-x" = "a/src/lib.rs::f"\n', "")),
                         (set(), {"expect:PF-a.mut-x"}))  # removed: listed apart, nothing to run for it
        self.assertEqual(self.change(self.BASE + self.MANUAL_B, old=self.BASE + "\n# comment\n"), ({"manual:M-b"}, set()))

    def test_layout_only_edit_changes_nothing(self):
        moved = self.BASE.replace('\n[verification]\ntimeout_seconds = 300\n', "") + '\n[verification]\ntimeout_seconds = 300\n'
        self.assertEqual(self.change(moved + "# a comment\n"), (set(), set()))
        self.assertEqual(self.change(self.BASE.replace("[planted_features.expect]\n", "[planted_features.expect]\n\n")),
                         (set(), set()))

    def test_shared_setting_reaches_every_control(self):  # negative controls: fail closed
        for what, new in {"timeout": self.BASE.replace("300", "301"),
                          "include": self.BASE.replace('["config/planted-faults"]', '["config/planted-faults", "x.d"]'),
                          "prefix": self.BASE.replace('prefix = "mut-"', 'prefix = "m-"'),
                          "a new table": self.BASE + "\n[other]\nx = 1\n",
                          "an entry plus a setting": self.BASE.replace("300", "301") + self.MANUAL_B}.items():
            with self.subTest(what=what):
                r = self.change(new)
                self.assertIsInstance(r, str)
                self.assertIn("a shared setting changed", r)

    def test_unreadable_side_reaches_every_control(self):  # negative controls: fail closed
        for what, (old, new) in {"unparsable head": (self.BASE, self.BASE + "x = [\n"),
                                 "unparsable base": ("[[x\n", self.BASE),
                                 "missing base": (None, self.BASE),
                                 "missing head": (self.BASE, None),
                                 "manual mutant without an id": (self.BASE, self.BASE + "\n[[manual_mutant]]\nfile = \"x\"\n"),
                                 "manual mutant id twice": (self.BASE, self.BASE + self.MANUAL_B + self.MANUAL_B),
                                 "manual_mutant not an array": (self.BASE, self.BASE.replace("[[manual_mutant]]", "[manual_mutant]"))
                                 }.items():
            with self.subTest(what=what):
                self.assertIsInstance(affected.mutants_config_change(old, new), str)

    def test_the_real_config_reads_as_entries(self):  # the live file splits; an edit of it is not wide by accident
        live = (Path(__file__).resolve().parent.parent / affected.MUTANTS_CONFIG).read_text()
        self.assertEqual(affected.mutants_config_change(live, live), (set(), set()))



class ByRunSh(unittest.TestCase):
    """The programs that tests/fake-driver/run.sh alone builds with their code in them: with their feature and no more they hold no test."""

    def test_they_are_no_feature_targets(self) -> None:
        d = Path(tempfile.mkdtemp(prefix="affected-by-run-sh-"))
        self.addCleanup(shutil.rmtree, d, True)
        targets = [{"kind": ["test"], "name": n, "src_path": f"{d}/a/tests/{n}.rs", **({"required-features": f} if f else {})}
                   for n, f in (("plain", None), ("card", [affected.BY_RUN_SH]), ("both", ["x", affected.BY_RUN_SH]), ("gated", ["x"]))]
        (d / "meta.json").write_text(json.dumps({"workspace_root": str(d), "workspace_members": ["a"], "packages": [
            {"id": "a", "name": "a", "manifest_path": f"{d}/a/Cargo.toml", "dependencies": [], "targets": targets}]}))
        (d / "a").mkdir()
        (d / "a/Cargo.toml").write_text('[package]\nname = "a"\n')
        self.assertEqual([(t["name"], t["features"]) for t in affected.gated_targets(affected.crates(d, d / "meta.json")[0])], [("gated", ["x"])])

    def test_the_feature_is_the_one_of_the_crate(self) -> None:
        text = (Path(affected.__file__).resolve().parents[1] / "tests/fake-driver/Cargo.toml").read_text()
        self.assertRegex(text, rf"(?m)^{affected.BY_RUN_SH} = \[\]$")
        self.assertGreater(text.count(f'required-features = ["{affected.BY_RUN_SH}"]'), 100)


class ManyTexts(unittest.TestCase):
    """many_texts: what root_manifest_texts says of each file, read by one git process."""

    def test_it_says_what_one_read_a_file_says(self) -> None:
        d = Path(tempfile.mkdtemp(prefix="affected-texts-"))
        self.addCleanup(shutil.rmtree, d, True)
        git = ["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false"]
        subprocess.run(["git", "init", "-q", str(d)], check=True)
        was = {"same": b"a\n", "changed": b"1\n", "goes": b"x: missing\n", "empty": b"", "lines": b"a\r\nb\rc", "words \u00e9": "\u00e9\n\n".encode(),
               "to_a_folder": b"1\n", "from_a_folder/x": b"1\n", "a line\nend": b"1\n", "a return\r": b"1\n"}
        now = {**{k: v for k, v in was.items() if k not in ("goes", "to_a_folder", "from_a_folder/x")}, "changed": b"2\nno end", "comes": b"new blob 7\n",
               "empty": b"\n", "to_a_folder/x": b"1\n", "from_a_folder": b"2\n"}
        for files in (was, now):
            subprocess.run(git + ["rm", "-rqf", "--ignore-unmatch", "."], check=True)
            for f, t in files.items():
                (d / f).parent.mkdir(exist_ok=True)
                (d / f).write_bytes(t)
            subprocess.run(git + ["add", "-A"], check=True)
            subprocess.run(git + ["commit", "-qm", "x"], check=True)
        cwd = os.getcwd()
        os.chdir(d)
        self.addCleanup(os.chdir, cwd)
        for memo in (affected.root_manifest_texts, affected._merge_base_or):
            memo.cache_clear()
            self.addCleanup(memo.cache_clear)
        odd = {"to_a_folder", "from_a_folder", "a line\nend", "a return\r"}  # these are asked one by one
        paths = sorted({*was, *now, "nowhere"})
        with unittest.mock.patch.object(affected.subprocess, "run", side_effect=subprocess.run) as ran:
            got = affected.many_texts([p for p in paths if p not in odd], "HEAD^", "HEAD")
            self.assertEqual(ran.call_count, 2)  # the merge base, and one read
            got.update(affected.many_texts(sorted(odd), "HEAD^", "HEAD"))
        self.assertEqual(got, {p: affected.root_manifest_texts(p, "HEAD^", "HEAD") for p in paths})
        self.assertEqual((got["goes"], got["comes"], got["nowhere"], got["lines"][1], got["a return\r"]),
                         (("x: missing\n", None), (None, "new blob 7\n"), (None, None), "a\nb\nc", ("1\n", "1\n")))
        self.assertEqual(affected.many_texts([], "HEAD^", "HEAD"), {})

    def test_the_files_that_are_read(self) -> None:
        d = f"coral/{affected.MUTANTS_DIR}"
        changed = [f"{d}/b.toml", f"{d}/x.bin", f"{d}/a.toml", f"other/{affected.MUTANTS_DIR}/c.toml", "coral/Cargo.toml"]
        self.assertEqual(affected.control_files("coral", changed), [f"{d}/a.toml", f"{d}/b.toml"])
        self.assertEqual(affected.control_files(".", [f"{affected.MUTANTS_DIR}/a.toml", f"{d}/b.toml"]), [f"{affected.MUTANTS_DIR}/a.toml"])


class MutantsFiles(unittest.TestCase):
    """mutants_file_change / mutants_files_change: an added, changed or deleted control file config/planted-faults/<id>.toml
    is read entry by entry, like an entry edit of .verus-mutants.toml (reading the root config alone would select no
    control for a new file with a wrong expected site)."""
    ID = "PF-a.mut-x"
    FILE = f'[planted_features.expect]\n"{ID}" = "a/src/lib.rs::Trait::f"\n'

    def test_added_changed_and_deleted_files(self):
        self.assertEqual(affected.mutants_file_change(f"{self.ID}.toml", None, self.FILE), ({f"expect:{self.ID}"}, set()))
        moved = self.FILE.replace("Trait::f", "Impl::f")
        self.assertEqual(affected.mutants_file_change(f"{self.ID}.toml", self.FILE, moved), ({f"expect:{self.ID}"}, set()))
        # deleted: listed as removed, nothing to run, no error
        self.assertEqual(affected.mutants_file_change(f"{self.ID}.toml", self.FILE, None), (set(), {f"expect:{self.ID}"}))
        # a comment edit changes no entry (negative control)
        self.assertEqual(affected.mutants_file_change(f"{self.ID}.toml", self.FILE, "# c\n" + self.FILE), (set(), set()))

    def test_unreadable_file_fails_closed(self):  # negative controls: no entry-level reading
        for what, text in {"unparsable": self.FILE + "x = [\n", "a shared setting": self.FILE + "[verification]\nx = 1\n",
                           "a planted_features setting": self.FILE + "[planted_features.other]\nx = 1\n"}.items():
            with self.subTest(what=what):
                self.assertIsInstance(affected.mutants_file_change(f"{self.ID}.toml", None, text), str)
        texts = {"coral/config/planted-faults/PF-a.mut-x.toml": (None, "x = [\n"),
                 "coral/config/planted-faults/odd.toml": (None, "x = [\n")}
        _, _, crates, wide = affected.mutants_files_change("coral", ["coral/config/planted-faults/PF-a.mut-x.toml"], texts.get)
        self.assertEqual((crates, wide), ({"a"}, None))  # every control of crate a
        _, _, crates, wide = affected.mutants_files_change("coral", ["coral/config/planted-faults/odd.toml"], texts.get)
        self.assertEqual(crates, set())
        self.assertIsInstance(wide, str)  # names no crate: every control

    def test_the_real_control_files_read_as_entries(self):  # every live file is one entry, so an edit is not wide
        d = Path(__file__).resolve().parent.parent / affected.MUTANTS_DIR
        for f in sorted(d.glob("*.toml")):
            r = affected.mutants_file_change(f.name, None, f.read_text())
            self.assertEqual(r, ({f"expect:{f.stem}"}, set()), f.name)

    def run_affected(self, edit) -> dict[str, str]:
        """affected.py's output lines for one commit `edit(ws)` on a one-crate scratch workspace with one control file."""
        repo = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, repo)
        ws = repo / "coral"
        (ws / "a" / "src").mkdir(parents=True)
        (ws / "Cargo.toml").write_text('[workspace]\nmembers = ["a"]\nresolver = "2"\n')
        (ws / "a" / "Cargo.toml").write_text('[package]\nname = "a"\nversion = "0.1.0"\nedition = "2021"\n')
        (ws / "a" / "src" / "lib.rs").write_text("pub fn f() {}\n")
        (ws / affected.MUTANTS_DIR).mkdir(parents=True)
        (ws / affected.MUTANTS_DIR / "PF-a.mut-y.toml").write_text(self.FILE.replace("mut-x", "mut-y"))
        g = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(g + ["add", "-A"], check=True)
        subprocess.run(g + ["commit", "-qm", "base"], check=True)
        edit(ws)
        subprocess.run(g + ["add", "-A"], check=True)
        subprocess.run(g + ["commit", "-qm", "edit"], check=True)
        # The exit code is not read: this scratch tree is checked against the real config/consumers. The selection lines
        # are printed before that check.
        out = subprocess.run([sys.executable, str(Path(affected.__file__)), "--workspace", str(ws), "--base", "HEAD~1",
                              "--edited"], capture_output=True, text=True, cwd=ws).stdout
        return dict(line.split("=", 1) for line in out.splitlines() if "=" in line)

    def test_affected_names_the_control_of_an_added_or_changed_file(self):
        mut = Path(affected.MUTANTS_DIR)
        added = self.run_affected(lambda ws: (ws / mut / f"{self.ID}.toml").write_text(self.FILE))
        self.assertEqual((added["mutants_config"], added["mutants_entries"]), ("entries", f"expect:{self.ID}"), added)
        changed = self.run_affected(lambda ws: (ws / mut / "PF-a.mut-y.toml").write_text(
            self.FILE.replace("mut-x", "mut-y").replace("Trait", "Impl")))
        self.assertEqual((changed["mutants_config"], changed["mutants_entries"]), ("entries", "expect:PF-a.mut-y"))
        gone = self.run_affected(lambda ws: (ws / mut / "PF-a.mut-y.toml").unlink())
        self.assertEqual((gone["mutants_entries"], gone["mutants_removed"]), ("", "expect:PF-a.mut-y"))
        bad = self.run_affected(lambda ws: (ws / mut / "PF-a.mut-y.toml").write_text("x = [\n"))
        self.assertEqual((bad["mutants_entries"], bad["mutants_crates"]), ("", "a"))

    def test_affected_names_no_control_for_an_unrelated_change(self):  # negative control
        out = self.run_affected(lambda ws: (ws / "a" / "src" / "lib.rs").write_text("pub fn f() { let _ = 1; }\n"))
        self.assertEqual((out["mutants_config"], out["mutants_entries"], out["mutants_crates"]), ("unchanged", "", ""))


class DocDependents(unittest.TestCase):
    """doc_dependents: which reverse dependencies of an edited crate rustdoc documents again."""

    CI = affected._contract_items()

    def names(self, old, new):
        return affected.doc_change_names(old, new, self.CI)

    def test_added_removed_and_changed_items_are_names(self):
        old = "pub struct S { pub a: u32 }\npub fn gone() {}\npub fn same() { 1; }\n"
        new = "pub struct S { a: u32 }\npub fn same() { 2; }\npub enum E { V }\n"
        self.assertEqual(self.names(old, new), {"S", "a", "gone", "E"})  # not `same`: only its body changed

    def test_ghost_items_and_exec_bodies_are_not_names(self):
        old = "verus! { pub open spec fn s() -> int { 1 } pub proof fn p() {} pub fn f() { g(); } }\n"
        new = "verus! { pub open spec fn s() -> int { 2 } pub fn f() { h(); } }\n"
        self.assertEqual(self.names(old, new), set())

    def test_a_module_declarations_attribute_names_the_module(self):
        self.assertEqual(self.names("pub mod m;\nmod n { }\n", '#[cfg(feature = "x")]\npub mod m;\npub mod n { }\n'),
                         {"m", "n"})

    def test_unjudgeable_changes_are_none(self):  # fail closed: every dependent
        self.assertIsNone(self.names("macro_rules! m { () => {} }\n", "macro_rules! m { () => { pub fn x() {} } }\n"))
        self.assertIsNone(self.names("pub fn f() {}\n", "pub fn f( {}\n"))  # does not parse
        self.assertIsNone(self.names("pub fn f() {}\n", '#![cfg(feature = "x")]\npub fn f() {}\n'))

    def test_a_large_table_const_is_read_in_linear_time(self):
        # A generated table (one `const` of 180k tokens) gaining rows in the middle: the token
        # diff alone takes 30 min; the cut prefix and suffix plus the large-middle fallback take well under a second.
        rows = [f'Row {{ name: "r{i}", key: K{i % 7} }},' for i in range(20000)]
        old = "pub const T: &[Row] = &[" + "".join(rows) + "];\n"
        new = "pub const T: &[Row] = &[" + "".join(rows[:5000] + ['Row { name: "n", key: Knew },'] + rows[5000:15000]
                                                + ['Row { name: "m", key: Kother },'] + rows[15000:]) + "];\n"
        t = time.process_time()
        got = self.names(old, new)
        self.assertLess(time.process_time() - t, 20)
        self.assertTrue({"T", "Knew", "Kother"} <= got)  # a superset: the changed middle's every word

    def test_header_diff_small_and_cut_spans_agree(self):  # the cut changes no small diff's names
        a = tuple("pub struct S { pub a : u32 , b : u8 }".split())
        b = tuple("pub struct S { a : u32 , b : u8 , pub c : i8 }".split())
        full = set()
        for tag, i1, i2, j1, j2 in affected.difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if tag != "equal":
                full |= affected._idents(a[max(0, i1 - 2):i2 + 2]) | affected._idents(b[max(0, j1 - 2):j2 + 2])
        self.assertEqual(affected._header_diff(a, b), full - affected.PRELUDE)
        self.assertEqual(affected._header_diff(a, a), set())

    def test_link_names_reads_links_only(self):
        src = ('/// See [`Foo::method`], [the docs](crate::m::Baz) and [`fn@qux`].\n/// A range [0, n) and [i].\n'
               '//! [ref]: other::Thing\n#[doc = "Also [`Lit`]."]\npub fn f(v: &[u8]) { let _ = v[0]; }\n')
        self.assertEqual(affected.link_names(src), {"Foo", "method", "m", "Baz", "qux", "i", "ref", "other", "Thing",
                                                    "Lit", "crate"} - affected.RUST_KEYWORDS)

    def test_link_names_of_unreadable_doc_text_is_none(self):  # fail closed: the dependent is kept
        self.assertIsNone(affected.link_names('#![doc = include_str!("../README.md")]\n'))
        self.assertIsNone(affected.link_names('#[cfg_attr(feature = "x", doc = "see [`A`]")]\npub fn f() {}\n'))
        self.assertIsNone(affected.link_names('#[doc = concat!("see [", stringify!($t), "]")]\n'))
        # a doc macro whose pieces are whole links reads its string literals
        self.assertEqual(affected.link_names('#[doc = concat!("a [`Runtime`] of ", $v)]\n'), {"Runtime"})

    def dependents(self, srcs: dict[str, str], seeds, wide=(), old: str = "", new: str = ""):
        cs = [crate("x", "core/x", []), crate("linker", "std/linker", ["x"], srcs.get("linker", "")),
              crate("silent", "std/silent", ["x"], srcs.get("silent", "")),
              crate("far", "std/far", ["silent"], srcs.get("far", ""))]
        keep, _ = affected.doc_dependents(cs, "coral", ["coral/core/x/src/lib.rs"], seeds, list(wide),
                                          lambda p: (old, new), loader=lambda: self.CI)
        return sorted(keep)

    LINKS = {"linker": "/// Wraps [`x::Thing`].\npub fn l() {}\n", "far": "/// Uses [`silent::Thing`].\npub fn f() {}\n"}

    def test_a_dependent_linking_a_changed_name_is_kept(self):
        got = self.dependents(self.LINKS, ["x"], old="pub fn other() {}\n", new="pub fn other() {}\npub fn Thing() {}\n")
        self.assertEqual(got, ["far", "linker", "x"])  # far links the name through silent: transitive, kept

    def test_a_body_only_change_documents_the_crate_alone(self):
        self.assertEqual(self.dependents(self.LINKS, ["x"], old="pub fn Thing() { 1; }\n", new="pub fn Thing() { 2; }\n"),
                         ["x"])

    def test_wide_seeds_and_unjudgeable_changes_keep_every_dependent(self):  # negative controls
        self.assertEqual(self.dependents({}, [], wide=["x"]), ["far", "linker", "silent", "x"])
        self.assertEqual(self.dependents({}, ["x"], old="pub fn f() {}\n", new="pub fn f( {}\n"),
                         ["far", "linker", "silent", "x"])
        self.assertEqual(self.dependents({"silent": '#![doc = include_str!("../README.md")]\n'}, ["x"],
                                         old="pub fn a() {}\n", new="pub fn b() {}\n"), ["silent", "x"])

    def test_an_unknown_seed_raises(self):  # the doc gate then documents every member
        with self.assertRaises(KeyError):
            self.dependents({}, ["nope"])

    def test_a_missing_parser_keeps_every_dependent(self):
        cs = [crate("x", "core/x", []), crate("d", "std/d", ["x"])]
        keep, _ = affected.doc_dependents(cs, "coral", [], ["x"], [], lambda p: ("", ""),
                                          loader=lambda: (_ for _ in ()).throw(ImportError("gone")))
        self.assertEqual(sorted(keep), ["d", "x"])


class DocEdited(unittest.TestCase):
    """doc_edited: in which edited crates rustdoc can refuse a doc text after this edit. Each edit is one of `x`, whose other file links `Gone` and `plugin::Library`."""

    OTHER = "//! Made by [`Gone`], held by [the library](crate::plugin::Library).\n"

    def asked(self, old, new, path="coral/core/x/src/lib.rs", other=OTHER):
        cs = [crate("x", "core/x", [], other), crate("far", "std/far", ["x"], self.OTHER)]
        return affected.doc_edited(cs, "coral", [path], ["x"], lambda p: (old, new), loader=affected._contract_items)

    def test_which_edits_ask_rustdoc(self):
        f = "pub fn f() {}\n"
        for what, old, new, asks in (
                ("a new link", f, "/// As [`f`].\n" + f, True), ("another link in an old line", "/// As [`f`].\n" + f, "/// As [`g`].\n" + f, True),
                ("a tag", f, "/// Of Vec<u8>.\n" + f, True), ("a bare address", f, "/// See https://a.b/c\n" + f, True), ("a doc text without any", f, "/// It is f.\n" + f, False),
                ("a link that goes", "/// As [`f`].\n" + f, f, False), ("a link that stands and other words changed", "/// As [`f`].\n/// Old.\n" + f, "/// As [`f`].\n/// New.\n" + f, False),
                ("a plain comment", f, "// As [`gone`].\n" + f, False), ("a body", "pub fn Gone() { 1; }\n", "pub fn Gone() { 2; }\n", False),
                ("an item that a link says goes", "pub struct Gone;\n" + f, f, True), ("one that none says goes", "pub struct Other;\n" + f, f, False),
                ("it is private now", "pub struct Gone;\n", "struct Gone;\n", True), ("a second thing of that name", "pub struct Gone;\n", "pub struct Gone;\npub fn Gone() {}\n", True),
                ("its import goes", "use a::Library;\n" + f, f, True), ("its module goes", "pub mod plugin;\n" + f, f, True), ("a spec fn of that name", f, f + "verus! { pub open spec fn Gone() -> int { 1 } }\n", False)):
            with self.subTest(what):
                self.assertEqual(self.asked(old, new), ["x"] if asks else [])

    def test_what_cannot_be_judged_asks(self):
        for old, new, more in (("pub fn f() {}\n", "pub fn f( {}\n", {}), ("pub fn f() {}\n", '#![doc = include_str!("../README.md")]\npub fn f() {}\n', {}), ("fn main() {}\n", "fn main() { 1; }\n", {"path": "coral/core/x/build.rs"}),
                               ("pub fn a() {}\n", "pub fn b() {}\n", {"other": '#![doc = include_str!("../README.md")]\n'})):
            with self.subTest(new=new, **more):
                self.assertEqual(self.asked(old, new, **more), ["x"])

    def test_other_files_ask_nothing(self):
        for path in ("coral/core/x/tests/t.rs", "coral/core/x/README.md", "coral/std/far/src/lib.rs", "ci/x.py"):
            self.assertEqual(self.asked("", "/// [`f`]\npub fn f() {}\n", path), [], path)

    def test_an_unknown_crate_raises(self):
        with self.assertRaises(KeyError):
            affected.doc_edited([crate("x", "core/x", [])], "coral", [], ["nope"], lambda p: ("", ""), loader=affected._contract_items)


class PlantedControls(unittest.TestCase):
    """control_index / select_controls / plan_controls: the planted controls a pre-merge controls step would run under Verus
    (tools/bar.sh has none). An
    unchanged control's refusal moves when its proof goes through an edited item (a codec edit moved three controls
    from impl fns to a trait's ensures, a kernels-lt edit two to a trait method in another crate), so the controls
    whose expected site's file changed run first, then the edited crates' and contract dependents' other controls,
    within a budget."""

    def index(self, files: dict[str, str]) -> dict:
        ws = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, ws)
        (ws / affected.MUTANTS_DIR).mkdir(parents=True)
        for name, text in files.items():
            (ws / affected.MUTANTS_DIR / name).write_text(text)
        return affected.control_index(ws)

    @staticmethod
    def entry(cid: str, site: str) -> str:
        return f'[planted_features.expect]\n"{cid}" = "{site}"\n'

    def test_index_reads_crate_and_site_files(self):
        ix = self.index({
            "PF-codec.mut-a.toml": self.entry("PF-codec.mut-a", "codec/src/layouts/sampled.rs::decode_row"),
            "PF-lt.mut-b.toml": '[planted_features.expect]\n"PF-lt.mut-b" = { site = "lt/src/lib.rs::check", '
                                'by = "compiler" }\n',
            "PF-lt.mut-c.toml": "x = [\n"})
        self.assertEqual(ix["PF-codec.mut-a"], ("codec", {"codec/src/layouts/sampled.rs"}))
        self.assertEqual(ix["PF-lt.mut-b"], ("lt", {"lt/src/lib.rs"}))
        self.assertEqual(ix["PF-lt.mut-c"], ("lt", None))  # unreadable: no site known, runs whatever the diff

    def test_changed_site_file_selects_an_unchanged_control(self):  # the codec shape, planted
        ix = self.index({"PF-codec.mut-a.toml": self.entry("PF-codec.mut-a", "codec/src/layouts/sampled.rs::f"),
                         "PF-codec.mut-b.toml": self.entry("PF-codec.mut-b", "codec/src/other.rs::g"),
                         "PF-store.mut-c.toml": self.entry("PF-store.mut-c", "store/src/lib.rs::h")})
        sites, reach = affected.select_controls(ix, "coral", ["coral/codec/src/layouts/sampled.rs"], {"codec"})
        self.assertEqual((sites, reach), (["PF-codec.mut-a"], ["PF-codec.mut-b"]))

    def test_site_in_another_crate_selects_the_control(self):  # a paged-lanes control refused in the store's trait
        ix = self.index({"PF-lanes.mut-a.toml": self.entry("PF-lanes.mut-a", "store/src/state_store.rs::kept")})
        sites, reach = affected.select_controls(ix, "coral", ["coral/store/src/state_store.rs"], {"store"})
        self.assertEqual((sites, reach), (["PF-lanes.mut-a"], []))

    def test_contract_dependent_crate_reaches_its_controls(self):
        ix = self.index({"PF-dep.mut-a.toml": self.entry("PF-dep.mut-a", "dep/src/lib.rs::f")})
        self.assertEqual(affected.select_controls(ix, "coral", ["coral/base/src/lib.rs"], {"base", "dep"}),
                         ([], ["PF-dep.mut-a"]))

    def test_unrelated_edit_selects_none(self):  # negative control
        ix = self.index({"PF-codec.mut-a.toml": self.entry("PF-codec.mut-a", "codec/src/lib.rs::f")})
        self.assertEqual(affected.select_controls(ix, "coral", ["coral/gamma/src/lib.rs"], {"gamma"}), ([], []))

    def test_unreadable_control_file_is_selected(self):  # negative control: fail closed
        ix = self.index({"PF-codec.mut-a.toml": "x = [\n"})
        self.assertEqual(affected.select_controls(ix, "coral", ["coral/gamma/src/lib.rs"], set()),
                         (["PF-codec.mut-a"], []))

    def test_budget_runs_sites_first_then_cheapest_and_names_the_rest(self):
        crate_of = {"PF-big.mut-s": "big", "PF-big.mut-r": "big", "PF-small.mut-r": "small", "PF-small.mut-q": "small"}
        costs = {"big": (100.0, 50.0, 10.0), "small": (5.0, 5.0, 5.0)}  # both with this slot's measured baselines
        run, left, used = affected.plan_controls([["PF-big.mut-s"], ["PF-big.mut-r", "PF-small.mut-r",
                                                                     "PF-small.mut-q"]],
                                                 crate_of, costs, budget=80)
        # big: 10 s measured baseline + 50 s; small: 5 s baseline + 5 s each; big's second control is left
        self.assertEqual(run, ["PF-big.mut-s", "PF-small.mut-q", "PF-small.mut-r"])
        self.assertEqual(left, [("PF-big.mut-r", 50.0)])
        self.assertEqual(used, 75.0)

    def test_unrecorded_baselines_cost_the_measured_constant_each(self):
        # A crate whose baseline runs and that this slot has no record of: CONTROL_BASELINE_S, or the table's baseline
        # when larger. A later crate's premerge-profile baseline is no cheaper than the first's (median
        # 55 s against 40 s), so each pays the same constant.
        crate_of = {f"PF-lit.mut-{k}": "lit" for k in "ab"} | {f"PF-probes.mut-{k}": "probes" for k in range(13)}
        costs = {"lit": (2.0, 4.0, None), "probes": (45.0, 12.0, None)}
        run, left, used = affected.plan_controls([sorted(crate_of)], crate_of, costs, None)
        self.assertEqual(len(run), 15)
        self.assertEqual(used, 2 * 4 + 13 * 12 + 2 * affected.CONTROL_BASELINE_S)

    def test_an_unrecorded_verified_crate_fills_the_budget_at_the_measured_rate(self):
        # coral-clean-serve verified (no baseline) and unrecorded in its slot: at the table's 7 s, 25 controls
        # fit 180 s and take over 600 s; at CONTROL_UNRECORDED_S 3 fit
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        (d / "costs.tsv").write_text("serve\t284\t7\n")
        crate_of = {f"PF-serve.mut-{k}": "serve" for k in range(25)}
        run, left, used = affected.plan_controls([sorted(crate_of)], crate_of,
                                                 affected.load_control_costs(d / "costs.tsv", None), 180,
                                                 verified={"serve"})
        self.assertEqual((len(run), len(left), used), (3, 22, 3 * affected.CONTROL_UNRECORDED_S))

    def test_a_crate_the_verus_step_verifies_pays_no_baseline(self):
        # two crates that the run's Verus step verified: each baseline would verify its crate again, well over a
        # minute each; the premerge-verified profile skips them
        crate_of = {"PF-iface.mut-a": "iface", "PF-iface.mut-b": "iface", "PF-runner.mut-c": "runner"}
        costs = {"iface": (33.0, 44.0, 48.8), "runner": (None, 48.0, 45.3)}
        run, left, used = affected.plan_controls([sorted(crate_of)], crate_of, costs, None,
                                                 verified={"iface", "runner"})
        self.assertEqual(used, 2 * 44 + 48)
        # negative control: a crate this run does not verify (only its control file changed) keeps its baseline
        _, _, used = affected.plan_controls([sorted(crate_of)], crate_of, costs, None, verified={"iface"})
        self.assertEqual(used, 2 * 44 + 48 + 45.3)

    def test_budget_charges_each_crates_baseline_once(self):  # negative control: no second crate is free
        crate_of = {"PF-lit.mut-a": "lit", "PF-probes.mut-x": "probes", "PF-probes.mut-y": "probes",
                    "PF-hw.mut-z": "hw"}
        costs = {"lit": (2.0, 4.0, None), "probes": (45.0, 12.0, None), "hw": (115.0, 5.0, None)}
        run, left, used = affected.plan_controls([["PF-lit.mut-a"], ["PF-probes.mut-x", "PF-probes.mut-y",
                                                                     "PF-hw.mut-z"]], crate_of, costs, budget=200)
        # lit 4 + 90, hw would add 5 + 115 (over), probes 12 + 90 then 12: 208 > 200 leaves y
        self.assertEqual(run, ["PF-lit.mut-a", "PF-probes.mut-x"])
        self.assertEqual(left, [("PF-hw.mut-z", 120.0), ("PF-probes.mut-y", 12.0)])
        self.assertEqual(used, 4 + 12 + 2 * affected.CONTROL_BASELINE_S)

    def test_large_table_baseline_beats_the_default(self):
        crate_of = {"PF-hw.mut-a": "hw"}
        run, _, used = affected.plan_controls([["PF-hw.mut-a"]], crate_of, {"hw": (300.0, 5.0, None)}, None)
        self.assertEqual(used, 305.0)

    def test_always_runs_over_the_budget_and_counts(self):
        crate_of = {"PF-a.mut-x": "a", "PF-a.mut-y": "a"}
        run, left, used = affected.plan_controls([["PF-a.mut-y"]], crate_of, {}, budget=10,
                                                 always=["PF-a.mut-x"])
        self.assertEqual((run, [i for i, _ in left]), (["PF-a.mut-x"], ["PF-a.mut-y"]))
        self.assertEqual(used, affected.CONTROL_BASELINE_S + affected.CONTROL_UNRECORDED_S)

    def test_no_budget_runs_all(self):
        crate_of = {"PF-a.mut-x": "a", "PF-b.mut-y": "b"}
        run, left, _ = affected.plan_controls([["PF-a.mut-x"], ["PF-b.mut-y"]], crate_of, {}, None)
        self.assertEqual((sorted(run), left), (["PF-a.mut-x", "PF-b.mut-y"], []))

    def test_slot_record_overrides_the_table(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        (d / "costs.tsv").write_text("# comment\na\t30\t9\nb\t0\t4\n")
        (d / "secs").mkdir()
        (d / "secs" / "a").write_text("12.5\n")  # the old record: seconds per control only
        (d / "secs" / "b").write_text("6 90 20 200 40\n")  # per control, then measured baselines: median 65
        (d / "secs" / "c").write_text("junk\n")
        # the largest slowest control of the last CONTROL_RUNS runs (newest last): 9, not the newest run's 5
        (d / "secs" / "e").write_text("30,9,7,5 50\n")
        (d / "costs.tsv").write_text("# comment\na\t30\t9\nb\t0\t4\nserve\t284\t7\nslow\t10\t70\n")
        # a crate with no slot record: the table's control, but at least CONTROL_UNRECORDED_S (the build-mode
        # shards' 7 s for coral-clean-serve ran 38 s median in the bar)
        self.assertEqual(affected.load_control_costs(d / "costs.tsv", d / "secs"),
                         {"a": (30.0, 12.5, None), "b": (0.0, 6.0, 65.0), "e": (None, 9.0, 50.0),
                          "serve": (284.0, affected.CONTROL_UNRECORDED_S, None), "slow": (10.0, 70.0, None)})
        self.assertEqual(affected.load_control_costs(d / "missing.tsv", None), {})

    def test_slot_baseline_replaces_the_default(self):
        crate_of = {"PF-a.mut-x": "a"}
        _, _, used = affected.plan_controls([["PF-a.mut-x"]], crate_of, {"a": (None, 6.0, 65.0)}, None)
        self.assertEqual(used, 71.0)

    def test_test_only_crates(self):
        sel = [{"name": "a", "rel": "a", "deps": ["vstd"], "verify": True, "dir": Path("/nonexistent/a")},
               {"name": "b", "rel": "b", "deps": ["vstd"], "verify": True, "dir": Path("/nonexistent/b")},
               {"name": "c", "rel": "c", "deps": ["vstd"], "verify": True, "dir": Path("/nonexistent/c")},
               {"name": "d", "rel": "d", "deps": ["vstd"], "verify": False, "dir": Path("/nonexistent/d")}]
        changed = ["coral/a/tests/t.rs", "coral/a/benches/b.rs", "coral/b/tests/t.rs", "coral/b/src/lib.rs",
                   "coral/c/tests/t.rs", "coral/d/tests/t.rs"]
        # a: tests and benches only; b: a library edit too (negative control); c: a reader; d: not verified
        self.assertEqual(affected.test_only_crates(sel, "coral", changed, skip={"c"}), ["a"])

    def test_plain_verus_crates(self):  # main builds these under Verus, so the bar must too
        ws = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, ws)
        impl = "impl<T: Eq> lib::Library<T> for Two {}\n"
        files = {"plain/Cargo.toml": '[package]\nname = "plain"\n', "plain/src/main.rs": '#[path = "../../a/tests/support/t.rs"]\nmod t;\n'
                 '#[cfg(test)]\n#[path = "../../a/tests/support/only_tests.rs"]\nmod o;\n// #[path = "../../a/no.rs"]\n',
                 "plain/src/own.rs": impl, "plain/src/std.rs": "impl fmt::Display for Two {}\nimpl From<X> for Two {}\nimpl Two {}\n",
                 "plain/src/mock.rs": "#[cfg(test)]\nmod tests {\n    " + impl + "}\n// " + impl, "plain/tests/t.rs": impl,
                 "a/tests/support/t.rs": "mod names;\n", "a/tests/support/names.rs": impl, "a/tests/support/only_tests.rs": impl,
                 "a/no.rs": impl, "a/src/lib.rs": impl}
        for f, text in files.items():
            (ws / f).parent.mkdir(parents=True, exist_ok=True)
            (ws / f).write_text(text)
        plain = {"name": "plain", "rel": "plain", "deps": ["vstd"], "verify": False, "dir": ws / "plain"}
        cs = [plain, {**plain, "name": "a", "rel": "a", "dir": ws / "a", "verify": True},
              {**plain, "name": "novstd", "rel": "a", "dir": ws / "a", "deps": []}]
        for path, want in (("plain/src/own.rs", True), ("plain/src/std.rs", False), ("plain/src/mock.rs", False),
                           ("plain/src/main.rs", True),  # the edit may be the line that compiles the impl in
                           ("a/tests/support/t.rs", True), ("a/tests/support/names.rs", True),
                           ("a/tests/support/only_tests.rs", False), ("a/no.rs", False), ("a/src/lib.rs", False),
                           ("plain/tests/t.rs", False), ("plain/Cargo.toml", False), ("plain/src/gone.rs", False)):
            with self.subTest(path):
                self.assertEqual(affected.plain_verus_crates(cs, "coral", ["coral/" + path]), ["plain"] if want else [])

    def test_the_live_config_skips_verified_baselines(self):  # the profiles that skip a baseline are both there
        ws = Path(__file__).resolve().parent.parent
        self.assertTrue(affected.skips_verified_baselines(ws))
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        (d / affected.MUTANTS_CONFIG).write_text("[planted_features.profiles.premerge]\n")
        self.assertFalse(affected.skips_verified_baselines(d))  # negative control: premerge alone
        self.assertFalse(affected.skips_verified_baselines(d / "missing"))

    def test_the_live_control_files_all_name_a_site(self):  # the real tree: no control falls back to fail closed
        ix = affected.control_index(Path(__file__).resolve().parent.parent)
        self.assertGreater(len(ix), 0)
        self.assertEqual([i for i, (_, s) in ix.items() if s is None], [])



class ReaderDependentsOfChangedFiles(unittest.TestCase):
    """reader_dependents with the changed paths: a placed reader runs only when a changed path lies under what it reads.
    Without them an edit of vendored kernel sources under std/kernels/h100 runs the Qwen3.6 and Gemma 3 litmus crates,
    whose reads lie in that crate's directory but hold none of the changed files."""

    MANIFESTS = 'let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../std/kernels/x/manifests");\n'

    def cs(self) -> list[dict]:
        return [crate("kernels-x", "std/kernels/x", []),
                files_crate("litmus-q", "tests/hardware/kernel-litmus-q", ["kernels-x"], {"src/t.rs": self.MANIFESTS})]

    def picked(self, changed: list[str]) -> list[str]:
        cs = self.cs()
        _, edited = affected.select(cs, "coral", [f"coral/{p}" for p in changed], dependents=False)
        return [c["name"] for c in affected.reader_dependents(cs, edited, lambda p: True, changed)]

    def test_an_edit_beside_the_reads_selects_no_reader(self):
        self.assertEqual(self.picked(["std/kernels/x/vendor/cache.cu"]), [])

    def test_an_edit_under_the_reads_selects_the_reader(self):  # negative control
        self.assertEqual(self.picked(["std/kernels/x/manifests/k.manifest"]), ["litmus-q"])


class PremergeTests(unittest.TestCase):
    """[premerge] rows: a consumer crate's named freshness test the pre-merge bar runs when a changed path matches."""

    TABLE = '[premerge]\n"coral/core/runtime/kernels/src/**" = ["coral-offline-kernel-idl=tests::fresh"]\n'

    def test_parsed_and_selected(self):
        rows = affected.parse_consumer_table(self.TABLE)["[premerge]"]
        got = affected.premerge_tests(rows, ["coral/core/runtime/kernels/src/family/moe.rs"], set(), set())
        self.assertEqual(got, ["coral-offline-kernel-idl=tests::fresh"])

    def test_not_selected(self):  # negative controls: no matching path; the crate edited (all its tests run); parked
        rows = affected.parse_consumer_table(self.TABLE)["[premerge]"]
        self.assertEqual(affected.premerge_tests(rows, ["coral/core/runtime/order/src/a.rs"], set(), set()), [])
        hit = ["coral/core/runtime/kernels/src/a.rs"]
        self.assertEqual(affected.premerge_tests(rows, hit, {"coral-offline-kernel-idl"}, set()), [])
        self.assertEqual(affected.premerge_tests(rows, hit, set(), {"coral-offline-kernel-idl"}), [])

    def test_item_form(self):
        form = f"is not {affected._PREMERGE_FORMS}"
        bad = ("b", "c=", "=t", "d=t x", "e/=t", "/t=x", "f[]=t", "g[a,]=t", "h[a b]=t", "i/t[a]=x", "[a]=t")
        self.assertEqual(affected.premerge_item_errors([("g", ["a=tests::x", "a/t=x", "a[f]=x", "a[f,g-h]/t=x",
                                                               *bad])]),
                         [f"config/consumers: [premerge] item {i} {form}" for i in bad])

    def test_feature_form(self):
        # `crate[f1,f2]=test`: the crate (selection, the crate-exists check) is the name before `[`; each feature must
        # be a key of the crate's Cargo.toml [features]
        self.assertEqual(affected.premerge_crate("serve[dev-serve,x]=mesh::t"), "serve")
        self.assertEqual(affected.premerge_crate("serve[dev-serve]/tgt=t"), "serve")
        self.assertEqual(affected.premerge_crate("serve/tgt=t"), "serve")
        self.assertEqual(affected.premerge_crate("serve=t"), "serve")
        with tempfile.TemporaryDirectory() as d:  # a heavy test is never a pre-merge item (negative control)
            costs = Path(d) / "main_test_costs.tsv"
            costs.write_text("# c\ntest\tboot\tm::matrix\t265.9\t1\ntest\tboot\tm::quick\t2.0\t1\n")
            rows = [("g", ["boot=m::matrix", "boot=m::quick", "other=m::matrix"]), ("h", ["boot=m::matrix"])]
            errs = affected.heavy_premerge_items(rows, costs)
            self.assertEqual(len(errs), 1)
            self.assertIn("boot=m::matrix is a heavy test (266 s", errs[0])
            self.assertEqual(affected.heavy_premerge_items([("g", ["boot=m::quick"])], costs), [])
            self.assertEqual(affected.heavy_premerge_items(rows, Path(d) / "missing.tsv"), [])
            # An accepted heavy item passes up to its stated ceiling and is refused over it (negative control); one
            # whose test is no longer heavy is named so its entry goes.
            self.assertEqual(affected.heavy_premerge_items(rows, costs, {"boot=m::matrix": 300.0}), [])
            over = affected.heavy_premerge_items(rows, costs, {"boot=m::matrix": 200.0})
            self.assertEqual(len(over), 1)
            self.assertIn("boot=m::matrix is a heavy test (266 s in ci/main_test_costs.tsv, over 200 s)", over[0])
            stale = affected.heavy_premerge_items([("g", ["boot=m::quick"])], costs, {"boot=m::quick": 100.0})
            self.assertEqual(len(stale), 1)
            self.assertIn("boot=m::quick is no longer a heavy test", stale[0])
            # The bar's own table refuses the same way, named by its file (a test under its main ceiling can run
            # twice as long in the bar)
            bar = Path(d) / "bar_test_costs.tsv"
            bar.write_text("# c\ntest\tboot\tm::quick\t143.5\t7\n")
            errs = affected.heavy_premerge_items([("g", ["boot=m::quick"])], bar, {})
            self.assertEqual(len(errs), 1)
            self.assertIn("boot=m::quick is a heavy test (144 s in ci/bar_test_costs.tsv", errs[0])
        rows = affected.parse_consumer_table('[premerge]\n"g" = ["serve[dev-serve,multi]=mesh::t", "serve=plain"]\n')[
            "[premerge]"]
        self.assertEqual(rows, [("g", ["serve[dev-serve,multi]=mesh::t", "serve=plain"])])
        for line in ('"g" = ["a=t"], ["b=t"]', '"g" = ["a=t" ]]', '"g" = [["a=t"]]'):  # negative control: fails closed
            with self.assertRaises(SystemExit):
                affected.parse_consumer_table(f"[premerge]\n{line}\n")
        self.assertEqual(affected.premerge_tests(rows, ["g"], set(), set()), ["serve[dev-serve,multi]=mesh::t",
                                                                               "serve=plain"])
        # an edited crate's suite runs with default features: its plain item is dropped, its feature item still runs
        self.assertEqual(affected.premerge_tests(rows, ["g"], {"serve"}, set()), ["serve[dev-serve,multi]=mesh::t"])
        self.assertEqual(affected.premerge_tests(rows, ["g"], set(), {"serve"}), [])  # parked: none
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "Cargo.toml").write_text(
                '[package]\nname = "serve"\n[features]\n"dev-serve" = [\n  "dep/x",\n]\nmulti = []  # c\n'
                '[dependencies]\nnotafeature = "1"\n')
            self.assertEqual(affected.cargo_features(Path(d) / "Cargo.toml"), {"dev-serve", "multi"})
            self.assertEqual(affected.premerge_item_errors(rows, {"serve": Path(d)}), [])
            # negative control: an unknown feature (a dependency name is not a feature) fails closed, by name
            bad = [("g", ["serve[dev-serve,notafeature]=mesh::t"])]
            self.assertEqual(affected.premerge_item_errors(bad, {"serve": Path(d)}),
                             ["config/consumers: [premerge] item serve[dev-serve,notafeature]=mesh::t names feature "
                              "notafeature, which serve's Cargo.toml [features] does not define"])
            # a crate with no [features] table refuses every feature
            (Path(d) / "Cargo.toml").write_text('[package]\nname = "serve"\n')
            self.assertEqual(len(affected.premerge_item_errors(rows, {"serve": Path(d)})), 2)

    def test_integration_target_form(self):
        # `crate/target=test` names the crate (selection, the crate-exists check) and a tests/<target>.rs it must have
        rows = affected.parse_consumer_table('[premerge]\n"coral/std/kernels/**.manifest" = ["boot/committed=every"]\n')
        self.assertEqual(affected.premerge_tests(rows["[premerge]"], ["coral/std/kernels/x/manifests/k.manifest"],
                                                 set(), set()), ["boot/committed=every"])
        self.assertEqual(affected.premerge_tests(rows["[premerge]"], ["coral/std/kernels/x/manifests/k.manifest"],
                                                 {"boot"}, set()), [])
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "tests").mkdir()
            self.assertEqual(affected.premerge_item_errors(rows["[premerge]"], {"boot": Path(d)}),
                             ["config/consumers: [premerge] item boot/committed=every names tests/committed.rs, which "
                              "boot does not have"])  # negative control: a renamed target fails closed
            (Path(d) / "tests" / "committed.rs").write_text("")
            self.assertEqual(affected.premerge_item_errors(rows["[premerge]"], {"boot": Path(d)}), [])


class PremergeNamedTests(unittest.TestCase):
    """premerge_item_errors given the crates: an item naming a test its target has no #[test] fn for runs 0 tests in
    the bar (a row that names a target for a test, or a test that has moved)."""

    def crate(self, files: dict[str, str]) -> dict:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        for f, t in files.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(t)
        return {"name": "c", "rel": "c", "dir": d, "lib_root": "src/lib.rs"}

    def errs(self, c: dict, items: list[str]) -> list[str]:
        return affected.premerge_item_errors([("g", items)], {"c": Path(c["dir"])}, {"c": c})

    FILES = {"src/lib.rs": '#[cfg(test)]\n#[path = "isa_tests.rs"]\nmod isa;\npub mod rows;\n'
                           "#[cfg(test)]\nmod tests {\n    #[test]\n    fn inline_one() {}\n}\n",
             "src/isa_tests.rs": "#[test]\nfn entries_are_unique() {}\n",
             "src/rows.rs": "#[cfg(test)]\nmod tests;\n",
             "src/rows/tests.rs": "#[test]\nfn agree() {}\n",
             "tests/served.rs": "mod common;\n#[test]\nfn deepseek_serves() {}\n",
             "tests/common/mod.rs": "#[test]\nfn helper_test() {}\n"}

    def test_existing_tests_pass(self) -> None:
        c = self.crate(self.FILES)
        self.assertEqual(self.errs(c, ["c=tests::inline_one", "c=isa::entries_are_unique", "c=rows::tests::agree",
                                       "c=rows::", "c/served=deepseek_serves", "c/served=common::helper_test"]), [])

    def test_a_missing_test_fails(self) -> None:  # negative control: the served_rows shape
        c = self.crate(self.FILES)
        # c=isa_tests:: names the file, but libtest names its tests isa:: (#[path]): its filter runs 0 tests
        e = self.errs(c, ["c/served=served", "c=tests::entries_are_unique", "c=isa_tests::"])
        self.assertEqual(len(e), 3, e)
        self.assertIn("tests/served.rs has no #[test] fn served (the filter runs 0 tests)", e[0])
        self.assertIn("did you mean isa::entries_are_unique?", e[1])
        self.assertIn("no #[test] in c's src/ is under isa_tests", e[2])

    def test_a_renamed_test_with_its_row_updated_passes(self) -> None:
        files = dict(self.FILES, **{"src/isa_tests.rs": "#[test]\nfn entries_are_distinct() {}\n"})
        c = self.crate(files)
        self.assertEqual(len(self.errs(c, ["c=isa::entries_are_unique"])), 1)  # the old row now fails
        self.assertEqual(self.errs(c, ["c=isa::entries_are_distinct"]), [])

    def test_a_root_whose_build_rs_declares_its_modules_reaches_them(self) -> None:  # coral-clean-boot-tests
        c = self.crate({"src/lib.rs": "pub mod scenarios;\n"
                                      'include!(concat!(env!("OUT_DIR"), "/test_modules.rs"));\nboot_test_modules!();\n',
                        "src/scenarios.rs": "pub fn s() {}\n",
                        "src/cuts_tests.rs": "#[test]\nfn cuts_agree() {}\n",
                        "src/matrix_tests.rs": "mod gdn;\n",
                        "src/matrix_tests/gdn.rs": "#[test]\nfn gdn_check() {}\n"})
        self.assertEqual(self.errs(c, ["c=cuts_tests::cuts_agree", "c=matrix_tests::gdn::", "c=matrix_tests::"]), [])
        # the control: without the include, no `mod` line reaches the files, and their items run 0 tests
        (Path(c["dir"]) / "src/lib.rs").write_text("pub mod scenarios;\n")
        self.assertEqual(len(self.errs(c, ["c=cuts_tests::cuts_agree", "c=matrix_tests::gdn::"])), 2)

    def test_the_committed_table_names_only_existing_tests(self) -> None:
        ws = Path(__file__).resolve().parent.parent
        table = affected.parse_consumer_file_tables([(f.name, f.read_text()) for f in sorted(
            (ws / "config/consumers").glob("*.toml"))])
        cs = {c["name"]: c for c in affected.crates(ws)}
        e = affected.premerge_item_errors(table["[premerge]"], {n: Path(c["dir"]) for n, c in cs.items()}, cs)
        self.assertEqual([x for x in e if "the filter runs 0 tests" in x], [])


class ScopedOutPremerge(unittest.TestCase):
    """scoped_out_premerge: a config/consumers release-claim item (receipts_tests) is left out of a bar whose only matching
    edit is coral-boot-tests' own and whose module scope does not reach receipts_tests; any other matching path
    (boot, the deployment's receipt data and evidence tables) or a scope reaching the module keeps it."""

    ROWS = [("coral/std/engine/boot/**", ["coral-boot-tests[release-claim]=receipts_tests::"]),
            ("coral/std/engine/boot-tests/**", ["coral-boot-tests[release-claim]=receipts_tests::"]),
            ("coral/std/engine/deploy/data/**", ["coral-boot-tests[release-claim]=receipts_tests::"]),
            ("coral/std/engine/deploy/src/evidence/**", ["coral-boot-tests[release-claim]=receipts_tests::"])]
    ITEM = ["coral-boot-tests[release-claim]=receipts_tests::"]
    REL = {"coral-boot-tests": "std/engine/boot-tests"}

    def out(self, changed: list[str], filters: list[str], **sc) -> list[str]:
        mscope = {"coral-boot-tests": {"filters": filters, "root": False, "all_tests": False, **sc}}
        return affected.scoped_out_premerge(self.ROWS, changed, self.ITEM, mscope, self.REL, "coral")

    def test_a_boot_tests_edit_not_reaching_receipts_tests_leaves_it_out(self) -> None:
        self.assertEqual(self.out(["coral/std/engine/boot-tests/src/layout_census_tests.rs"],
                                  ["layout_census_tests"]), self.ITEM)

    def test_a_receipts_path_keeps_it(self) -> None:  # negative controls: the control PRs still run it
        for p in ("coral/std/engine/boot/src/receipts.rs", "coral/std/engine/deploy/data/receipt_keys.d/k.txt",
                  "coral/std/engine/deploy/src/evidence/receipts.rs"):
            self.assertEqual(self.out([p, "coral/std/engine/boot-tests/src/layout_census_tests.rs"],
                                      ["layout_census_tests"]), [], p)
        # a scope reaching the module (edited, or a user of an edited unit), or a root or whole scope
        self.assertEqual(self.out(["coral/std/engine/boot-tests/src/receipts_tests.rs"], ["receipts_tests"]), [])
        self.assertEqual(self.out(["coral/std/engine/boot-tests/src/lib.rs"], ["a"], root=True), [])
        self.assertEqual(affected.scoped_out_premerge(self.ROWS, ["coral/std/engine/boot-tests/src/x.rs"],
                                                      self.ITEM, {}, self.REL, "coral"), [])  # checked whole


class PremergeVerusTests(unittest.TestCase):
    """[premerge_verus] rows: one module of an unedited verified crate the pre-merge bar verifies alone when a changed
    path matches (a serving crate's e2e skeleton on a boot, session, iface or served-ok edit)."""

    TABLE = ('[premerge_verus]\n"coral/std/engine/boot/src/**" = ["serve::e2e"]\n'
             '"coral/std/engine/session/src/**" = ["serve::e2e", "serve::a::b"]\n')

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.serve = Path(td.name) / "serve"
        (self.serve / "src").mkdir(parents=True)
        self.rows = affected.parse_consumer_table(self.TABLE)["[premerge_verus]"]

    def pick(self, changed, parked=frozenset()):
        return affected.premerge_verus(self.rows, changed, set(parked), {"serve": self.serve})

    def test_edited_crate_in_the_list_selects_the_module(self):
        (self.serve / "src" / "e2e.rs").write_text("")
        self.assertEqual(self.pick(["coral/std/engine/boot/src/certify.rs"]), (["serve::e2e"], []))
        # once each, in table order; a nested module path resolves to src/a/b.rs or src/a/b/mod.rs
        (self.serve / "src" / "a" / "b").mkdir(parents=True)
        (self.serve / "src" / "a" / "b" / "mod.rs").write_text("")
        self.assertEqual(self.pick(["coral/std/engine/boot/src/x.rs", "coral/std/engine/session/src/y.rs"]),
                         (["serve::e2e", "serve::a::b"], []))

    def test_edit_outside_the_list_selects_nothing(self):  # negative control
        (self.serve / "src" / "e2e.rs").write_text("")
        self.assertEqual(self.pick(["coral/std/engine/store/src/lib.rs"]), ([], []))
        self.assertEqual(self.pick(["coral/std/engine/boot/tests/t.rs"]), ([], []))  # tests are not src/
        self.assertEqual(self.pick(["coral/std/engine/boot/src/x.rs"], parked={"serve"}), ([], []))

    def test_absent_module_is_skipped(self):  # before the module lands: named, not run
        self.assertEqual(self.pick(["coral/std/engine/boot/src/x.rs"]), ([], ["serve::e2e"]))
        self.assertEqual(self.pick(["coral/std/engine/boot/src/x.rs"]), ([], ["serve::e2e"]))
        (self.serve / "src" / "e2e").mkdir()  # a directory without mod.rs is no module (negative control)
        self.assertEqual(self.pick(["coral/std/engine/boot/src/x.rs"]), ([], ["serve::e2e"]))
        (self.serve / "src" / "e2e" / "mod.rs").write_text("")
        self.assertEqual(self.pick(["coral/std/engine/boot/src/x.rs"]), (["serve::e2e"], []))

    def test_item_form_and_cost(self):
        bad = ("serve", "serve::", "::e2e", "serve:e2e", "serve::e2e x", "serve=e2e", "serve::a::")
        with tempfile.TemporaryDirectory() as d:
            secs = Path(d) / "main_verus_crate_secs.tsv"
            secs.write_text("# crate, seconds\nserve\t36.9\nheavy\t284.0\n")
            self.assertEqual(affected.premerge_verus_item_errors([("g", ["serve::e2e", "serve::a::b", *bad])], secs),
                             [f"config/consumers: [premerge_verus] item {i} is not `crate::module`" for i in bad])
            # negative control: a crate whose whole Verus run is over HEAVY_PREMERGE_S is refused, by name
            errs = affected.premerge_verus_item_errors([("g", ["heavy::m"]), ("h", ["heavy::m"])], secs)
            self.assertEqual(len(errs), 1)
            self.assertIn("heavy::m: heavy's whole Verus run takes 284 s", errs[0])
            self.assertEqual(affected.premerge_verus_item_errors([("g", ["heavy::m"])], Path(d) / "missing.tsv"), [])


class ImageManifestTests(unittest.TestCase):
    """The real table's reader edge for coral-backend-gpu's image manifest test: a model image manifest or a
    verified-parser diff runs it before the merge; a diff touching neither runs it never."""

    IMAGE = "coral-backend-gpu/image_manifests=verified_parser_reads_every_model_image_manifest"

    def picked(self, changed: list[str], selected: frozenset = frozenset()) -> list[str]:
        table = affected._consumer_table()
        return affected.premerge_tests(table["[premerge]"], changed, set(selected), set())

    def test_a_model_image_manifest_selects_the_image_test(self):
        self.assertIn(self.IMAGE, self.picked([f"{IMAGES}/manifests/qwen36.manifest"]))

    def test_the_verified_parser_selects_it(self):
        self.assertIn(self.IMAGE, self.picked(["coral/std/kernels/manifest/src/lib.rs"]))

    def test_no_image_manifest_selects_no_image_test(self):  # negative control
        for p in ("coral/std/kernels/cpu/src/lib.rs", "coral/core/runtime/order/src/a.rs",
                  "coral/std/kernels/h100/kernels/sm90-flashmla/manifests/new.manifest",
                  "coral/std/kernels/h100/README.md", "coral/std/kernels/manifest/Cargo.toml"):
            self.assertNotIn(self.IMAGE, self.picked([p]), p)

    def test_the_named_test_exists(self):  # a rename of the test fails here, not silently in the bar
        src = (Path(__file__).resolve().parent.parent
               / "std/backends/gpu/tests/image_manifests/main.rs").read_text()
        self.assertIn(f"fn {self.IMAGE.split('=', 1)[1]}()", src)


class ReaderSuites(unittest.TestCase):
    """reader_tests=: a crate reading a changed data file whose whole suite is cheap is named to run before the merge
    (else a change of std/kernels' decl/*.json breaks a parked reader of ../../std/kernels on main)."""

    def test_a_cheap_reader_runs_and_a_costly_one_keeps_its_items(self):
        secs = {"migrate": 0.0, "dispatch": 0.1, "boot": 27.3, "edge": 10.0}
        run, left = affected.reader_suites(["boot", "migrate", "dispatch", "edge", "migrate"], secs)
        self.assertEqual(run, ["migrate", "dispatch", "edge"])  # at the limit runs; once each, in order
        self.assertEqual(left, [("boot", 27.3)])

    def test_an_unrecorded_reader_runs_and_an_unreadable_table_runs_none(self):
        self.assertEqual(affected.reader_suites(["new"], {}), (["new"], []))
        self.assertEqual(affected.reader_suites(["new"], None), ([], [("new", None)]))

    def test_crate_test_secs_reads_the_crate_rows(self):
        with tempfile.TemporaryDirectory() as d:
            t = Path(d) / "c.tsv"
            t.write_text("# comment\ncrate\tcoral-contract-migrate\t0.0\t15\ntest\tx\tm::t\t90\t3\n"
                         "crate\tcoral-clean-boot\t27.3\t15\n")
            self.assertEqual(affected.crate_test_secs(t), {"coral-contract-migrate": 0.0, "coral-clean-boot": 27.3})
            self.assertIsNone(affected.crate_test_secs(Path(d) / "missing.tsv"))

    def test_a_parked_reader_of_a_changed_file_is_found(self):  # planted: a parked reader of a declaration
        migrate = crate("migrate", "tests/contract-migrate", ["kernel-contract"], reads=["std/kernels"])
        other = crate("falsify", "tests/spec-falsify/run", [], reads=["std/models"])
        decl = "coral/std/kernels/mi210/kernels/gfx90a/decl/uattn.json"
        self.assertEqual(affected.parked_readers([migrate, other], "coral", [decl]), ["migrate"])
        # negative control: a change to no file a parked crate reads adds nothing
        self.assertEqual(affected.parked_readers([migrate, other], "coral", ["coral/core/runtime/x/src/lib.rs"]), [])
        self.assertEqual(affected.parked_readers([], "coral", [decl]), [])

    def test_a_reader_naming_no_changed_kind_is_left_out(self):  # a manifest reader on a declaration edit
        decl = "std/kernels/mi210/kernels/gfx90a/decl/uattn.json"
        man = "std/kernels/mi210/kernels/hipblaslt/manifests/lt_o_m512.manifest"
        conv = crate("migrate", "tests/contract-migrate", [], 'fn p(k: &str) -> String { format!("{}/decl/{k}.json", D) }\n',
                     reads=["std/kernels"])
        disp = crate("dispatch", "std/backends/dispatch", [], 'const M: &str = "../../kernels/x/manifests";\n',
                     reads=["std/kernels"])
        self.assertTrue(affected.names_changed_kind(conv, [decl]))
        self.assertFalse(affected.names_changed_kind(disp, [decl]))
        self.assertTrue(affected.names_changed_kind(disp, [man]))
        self.assertFalse(affected.names_changed_kind(conv, [man]))
        # a crate reading none of the paths (an [exec_data] crate, say) is kept
        self.assertTrue(affected.names_changed_kind(disp, ["engines/x/data.txt"]))


class FeatureTargets(unittest.TestCase):
    """feature_targets=: the required-features targets of an edited crate's dependents that name a changed pub item
    (deleting Listener::accept breaks the serving crate's tests/cpu_toy.rs, required-features dev-serve and
    cpu-staged-device, which calls it through the coral-tcb facade: E0599 in main's features job)."""

    def ws(self):
        http = crate("tcb-http", "support/sha256/http", [], "pub struct Listener;\n")
        tcb = crate("tcb", "support/sha256", ["tcb-http"], "pub use tcb_http as http;\n")
        serve = crate("serve", "std/engine/serve", ["tcb"], "pub fn f() {}\n")
        (serve["dir"] / "tests").mkdir()
        toy = serve["dir"] / "tests" / "cpu_toy.rs"
        toy.write_text("use coral_tcb::http::Listener;\nmod common;\nfn t() { let l = Listener::bind(); "
                       "l.accept(1); }\n")
        e2e = serve["dir"] / "tests" / "e2e_http.rs"
        e2e.write_text("fn t() { session(); }\n")
        serve["feature_targets"] = [
            {"kind": "test", "name": "cpu_toy", "features": ["dev-serve", "cpu-staged-device"], "src": toy},
            {"kind": "test", "name": "e2e_http", "features": ["dev-e2e-session"], "src": e2e}]
        loner = crate("loner", "engines/loner", [])  # does not depend on tcb-http
        lt = loner["dir"] / "tests" / "x.rs"
        lt.parent.mkdir()
        lt.write_text("fn t() { l.accept(1); Listener; }\n")
        loner["feature_targets"] = [{"kind": "test", "name": "x", "features": ["f"], "src": lt}]
        return [http, tcb, serve, loner], http, serve

    def names(self, got):
        return [(r, t["name"], ",".join(t["features"])) for r, t, _ in got]

    def test_a_deleted_method_selects_the_target_naming_it_through_a_facade(self):  # planted: a method deleted that a gated target calls
        cs, http, _ = self.ws()
        got = affected.feature_targets(cs, [http], ["tcb-http:Listener.accept", "tcb-http:Listener.try_accept"])
        self.assertEqual(self.names(got), [("serve", "cpu_toy", "dev-serve,cpu-staged-device")])

    def test_no_shape_change_selects_nothing(self):  # negative control: a PR changing no pub item adds 0 s
        cs, http, _ = self.ws()
        self.assertEqual(affected.feature_targets(cs, [http], []), [])
        # a changed item no target names
        self.assertEqual(affected.feature_targets(cs, [http], ["tcb-http:Unused"]), [])

    def test_an_unjudged_change_keeps_every_dependent_target(self):
        cs, http, _ = self.ws()
        got = affected.feature_targets(cs, [http], ["tcb-http:*"])
        self.assertEqual([n for _, n, _ in self.names(got)], ["cpu_toy", "e2e_http"])

    def test_an_edited_dependents_targets_are_kept(self):  # its module-scoped test step skips cpu_toy too
        cs, http, serve = self.ws()
        got = affected.feature_targets(cs, [http, serve], ["tcb-http:Listener.accept"])
        self.assertEqual(self.names(got), [("serve", "cpu_toy", "dev-serve,cpu-staged-device")])

    def test_target_files_follow_its_modules(self):
        d = Path(tempfile.mkdtemp())
        (d / "tests" / "t").mkdir(parents=True)
        (d / "tests" / "common").mkdir()
        (d / "tests" / "t.rs").write_text('mod common;\n#[path = "far/x.rs"] mod x;\nmod helper;\n')
        (d / "tests" / "t" / "inner.rs").write_text("")
        (d / "tests" / "common" / "mod.rs").write_text("")
        (d / "tests" / "helper.rs").write_text("")
        (d / "tests" / "far").mkdir()
        (d / "tests" / "far" / "x.rs").write_text("")
        (d / "tests" / "other.rs").write_text("")
        got = {f.relative_to(d).as_posix() for f in affected.target_files({"src": d / "tests" / "t.rs"})}
        self.assertEqual(got, {"tests/t.rs", "tests/t/inner.rs", "tests/common/mod.rs", "tests/helper.rs",
                               "tests/far/x.rs"})


class WholeCrateRows(unittest.TestCase):
    """whole_crate_rows: a [premerge] item `crate/*=*` runs every integration test of the crate, so config/consumers/42's plan
    tests need no edit when a test file is added."""

    def test_the_item_is_read_from_the_tree(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "tests" / "tiny").mkdir(parents=True)
            (Path(d) / "tests" / "a.rs").write_text("#[test]\nfn one() {}\n#[test]\n#[ignore]\nfn slow() {}\n")
            (Path(d) / "tests" / "tiny" / "main.rs").write_text("#[test]\nfn two() {}\n")
            (Path(d) / "Cargo.toml").write_text('[package]\nname = "plans"\n')
            c = {"name": "plans", "dir": d, "rel": "tests/plans", "targets": [], "features": {}}
            rows = affected.whole_crate_rows([("x/**", ["plans/*=*", "other=m::t"]), ("y/**", ["gone/*=*"])], [c])
            self.assertEqual(rows, [("x/**", ["plans/a=one", "plans/tiny=two", "other=m::t"]), ("y/**", ["gone/*=*"])])
            # negative control: an item that names no test is refused, so a row cannot select nothing in silence
            self.assertEqual(len(affected.premerge_item_errors(rows)), 1)

    def test_one_target_of_a_crate_is_read_from_the_tree(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "tests" / "tiny").mkdir(parents=True)
            (Path(d) / "tests" / "a.rs").write_text("#[test]\nfn one() {}\n#[test]\n#[ignore]\nfn slow() {}\n#[test]\nfn heavy() {}\n")
            (Path(d) / "tests" / "tiny" / "main.rs").write_text("#[test]\nfn two() {}\n")
            (Path(d) / "Cargo.toml").write_text('[package]\nname = "plans"\n')
            c = {"name": "plans", "dir": d, "rel": "tests/plans", "targets": [], "features": {}}
            rows = affected.whole_crate_rows([("x/**", ["plans/a=*", "other=m::t"]), ("y/**", ["plans/gone=*"]), ("z/**", ["plans/a=heavy"])], [c], {("plans", "heavy")})
            self.assertEqual(rows, [("x/**", ["plans/a=one", "other=m::t"]), ("y/**", ["plans/gone=*"]), ("z/**", ["plans/a=heavy"])])
            self.assertEqual(len(affected.premerge_item_errors(rows)), 1)  # negative control: a target that is not there is refused

    def test_the_tests_that_go_over_the_targets_are_read_from_their_text(self):
        """`crate/*=targets`: by the list itself, by a helper of the program or by a function that it calls; `crate/*=quick`: by the row's crate and the recorded seconds."""
        with tempfile.TemporaryDirectory() as d:
            top, plans = Path(d), Path(d) / "coral/plans"
            for f, text in (("tests/direct.rs", "#[test]\nfn listed() {\n    for t in coral_cli::SERVED {}\n}\n#[test]\nfn other() {}\n"),
                            ("support/started.rs", "pub const TARGETS: &[u8] = &[\n    1,\n];\npub fn on_card() -> usize {\n    let n = 1;\n    TARGETS.len() + n\n}\n"),
                            ("tests/helped.rs", '#[path = "../support/started.rs"]\n#[allow(\n    dead_code\n)]\nmod started;\nfn all() -> usize {\n    started::on_card()\n}\n#[test]\nfn through_two() {\n    all();\n}\n#[test]\nfn slow() {\n    all();\n}\n// on_card\n#[test]\nfn alone() {}\n'),
                            ("tests/plain.rs", "// coral_cli::SERVED\n#[test]\nfn said_in_a_comment() {}\n"),
                            ("tests/uses.rs", "use lm::plan;\n#[test]\nfn planned() {}\n"), ("tests/uses_long.rs", "use lm::plan;\n#[test]\nfn long() {}\n")):
                (plans / f).parent.mkdir(parents=True, exist_ok=True)
                (plans / f).write_text(text)
            (top / "ci").mkdir()
            (top / "ci/test_alone_seconds.tsv").write_text("# s\nalone\tplans\tslow\t61.5\t2026-12-29\tabc\t9\nalone\tplans\tthrough_two\t12.0\t2026-12-29\tabc\t9\n")
            (top / "ci/main_test_costs.tsv").write_text("bin\tplans\tuses\t6.0\t3\nbin\tplans\tuses_long\t6.1\t3\n")
            cs = [{"name": n, "dir": str(top / "coral" / n), "rel": n, "targets": [], "features": {}} for n in ("plans", "lm")]
            rows = [("coral/cli.rs", ["plans/*=targets"]), ("coral/lm/src/**", ["plans/*=quick"])]
            read = lambda changed: [items for _, items in affected.whole_crate_rows(rows, cs, frozenset(), top, changed)]
            targets, quick = ["plans/direct=listed", "plans/helped=through_two"], ["plans/uses=planned"]
            self.assertEqual(read(None), [targets, quick])
            self.assertEqual(read(["coral/cli.rs"]), [targets, []])  # no other row's test files are read
            self.assertEqual(read(["coral/lm/src/a/b.rs"]), [[], quick])
            self.assertEqual(affected.whole_crate_rows([("x", ["lm/*=targets"])], cs, frozenset(), top)[0][1], ["lm/*=targets"])  # one that names no test stays as written, and is refused
            (top / "ci/test_alone_seconds.tsv").write_text("".join(f"alone\tplans\t{t}\t61.5\t2026-12-29\tabc\t9\n" for t in ("slow", "through_two", "listed")))
            self.assertEqual(read(["coral/cli.rs"]), [[], []])  # all of them too slow: none is asked, and the row stands

    def test_a_new_target_asks_every_test_that_goes_over_the_targets_before_the_merge(self):
        """Two requests that added a target were green, and main was red by four tests over all targets that none of them had edited (12-29)."""
        root = Path(affected.__file__).resolve().parent.parent
        cs = [{"name": n, "dir": str(root / d), "rel": d, "targets": [], "features": {}} for n, d in (("coral-test-plans", "tests/plans"), ("coral-fake-driver", "tests/fake-driver"))]
        for path in ("coral/cli/src/lib.rs", "coral/tests/plans/support/as_started.rs"):
            self.assertTrue((root.parent / path).is_file(), path)
            claim = affected.whole_crate_rows(affected._consumer_table()["[claim]"], cs, changed=[path])
            ran = {i for i, _ in affected.lane_tests([], [], [path], set(), {}, claim=affected.premerge_tests(claim, [path], set(), set()))[0]}
            self.assertLessEqual({"coral-test-plans/upload_budget=every_served_step_stays_in_the_upload_budget", "coral-fake-driver/qualify_covers=every_contract_of_a_served_plan_is_run_by_a_step_of_the_server"}, ran, path)
            self.assertFalse([i for i in ran if "=*" in i or i.endswith("=targets")], path)
        top = root.parent / "ci"
        alone = {(f[1], f[2]): float(f[3]) for f in (ln.split("\t") for ln in (top / "test_alone_seconds.tsv").read_text(encoding="utf-8").splitlines()) if f[0] == "alone"}
        gates = {f"{f[0]}/{f[1]}={f[2]}" for f in (ln.split("\t") for ln in (top / "bar_gate_tests.tsv").read_text(encoding="utf-8").splitlines()) if len(f) == 4}
        self.assertEqual([i for i in sorted(ran) if alone.get((i.split("/")[0], i.split("=")[1]), 0) > 15 and i not in gates], [])  # else the 30 s of a program leave it to main in silence

    def test_an_edit_of_the_planner_runs_the_quick_plan_tests_before_the_merge(self):  # else a quick test of a plan is left to main and turns it red
        root = Path(affected.__file__).resolve().parent.parent
        c = {"name": "coral-test-plans", "dir": str(root / "tests/plans"), "rel": "tests/plans", "targets": [], "features": {}}
        rows = affected.whole_crate_rows(affected._consumer_table()["[claim]"], [c, {"name": "coral-planner-lm", "dir": str(root / "std/planners/lm"), "rel": "std/planners/lm", "targets": [], "features": {}},
                                                                                  {"name": "coral-tpu-sim", "dir": str(root / "tests/tpu-sim"), "rel": "tests/tpu-sim", "targets": [], "features": {}}])
        before = lambda path: {i for i, _ in affected.lane_tests([], [], [path], set(), {}, claim=affected.premerge_tests(rows, [path], set(), set()))[0]}
        ran = before("coral/std/planners/lm/src/plan/halves.rs")
        self.assertTrue((root / "std/planners/lm/src/plan/halves.rs").is_file())
        self.assertTrue([i for i in ran if i.startswith("coral-test-plans/gemma3=target::")], sorted(ran)[:9])
        self.assertIn("coral-test-plans/two_gpu_recurrent=a_wrong_split_is_refused", ran)
        self.assertGreater(len(ran), 200)
        self.assertFalse([i for i in ran if i.startswith(("coral-test-plans/feed=", "coral-test-plans/served=served_rules::", "coral-test-plans/served=vendor_grids::each_launch_of_the_attention"))])  # control: the long ones stay behind the merge
        self.assertEqual(before("coral/std/planners/lm/README.md"), set())
        self.assertFalse(any(i.endswith("=*") for _, items in rows for i in items))

    def test_a_heavy_test_is_left_out_of_a_whole_crate_item_and_refused_by_name(self):  # a row's test can become heavy without an edit of the row
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "tests").mkdir()
            (Path(d) / "tests" / "a.rs").write_text("#[test]\nfn one() {}\n#[test]\nfn slow() {}\n")
            (Path(d) / "Cargo.toml").write_text('[package]\nname = "k"\n')
            c = {"name": "k", "dir": d, "rel": "k", "targets": [], "features": {}}
            costs = Path(d) / "costs.tsv"
            costs.write_text("# c\ntest\tk\tslow\t61.0\t29\ntest\tk\tone\t59.0\t2\ntest\tother\tone\t90.0\t2\n")
            heavy = affected.heavy_tests(costs)
            rows = affected.whole_crate_rows([("x/**", ["k/*=*"])], [c], heavy)
            self.assertEqual(rows, [("x/**", ["k/a=one"])])  # another crate's heavy `one` does not count
            self.assertEqual(affected.heavy_premerge_items(rows, costs, {}), [])
            # negative controls: an item that names the heavy test stays and is refused, and so is a crate of heavy tests only
            named = affected.whole_crate_rows([("x/**", ["k/a=slow"])], [c], heavy)
            self.assertEqual(len(affected.heavy_premerge_items(named, costs, {})), 1)
            only = affected.whole_crate_rows([("x/**", ["k/*=*"])], [c], heavy | {("k", "one")})
            self.assertEqual((only, len(affected.premerge_item_errors(only))), ([("x/**", ["k/*=*"])], 1))

    def test_the_real_plan_tests_are_selected_by_a_rule_edit_and_not_by_another(self):
        table = affected._consumer_table()
        cs = affected.crates(Path(affected.__file__).resolve().parents[1])
        rows = affected.whole_crate_rows(table["[premerge]"], cs)
        picked = lambda p: {i.split("=")[0] for i in affected.premerge_tests(rows, [p], set(), set())}
        verifier = next(c["rel"] for c in cs if c["name"] == "coral-plan-verifier")
        self.assertIn("coral-test-plans/llama_tp1", picked(f"coral/{verifier}/src/lens.rs"))
        self.assertIn("coral-test-plans/llama_tp2", picked("coral/core/spec/src/model/graph.rs"))
        self.assertEqual({i for i in picked("coral/std/policies/prefix-cache/src/lib.rs") if "plans" in i}, set())


class MeaningsTests(unittest.TestCase):
    """config/consumers/43: any source edit under core/ or std/ runs the two tests that run `cargo coral meanings` on the tree."""

    ITEMS = ["cargo-coral=meanings::tests::every_plugin_in_the_workspace_has_a_meaning",
             "coral-oracle=judge::ops::tests::the_pinned_meanings_are_cargo_coral_meanings"]

    def test_a_source_edit_picks_them_and_a_file_the_tool_does_not_read_picks_neither(self):
        rows = affected._consumer_table()["[premerge]"]
        picked = lambda p: [i for i in affected.premerge_tests(rows, [p], set(), set()) if i in self.ITEMS]
        for p in ("coral/runtime/execution/src/loader/model_weights/tests.rs",  # a codec in test code
                  "coral/std/ops/dense/src/lib.rs", "coral/core/spec/src/execution/kernel_contract.rs"):  # a plugin; a helper's crate
            self.assertEqual(picked(p), self.ITEMS, p)
        for p in ("coral/std/ops/dense/README.md", "coral/std/kernels/mi210/tests/norm.rs", "coral/tests/plans/src/lib.rs"):
            self.assertEqual(picked(p), [], p)


class KernelFilesTests(unittest.TestCase):
    """config/consumers/44: an edit of a kernel's files runs the tests that read them from another crate."""

    def test_a_kernel_edit_picks_what_is_made_from_its_files(self):
        cs = affected.crates(Path(affected.__file__).resolve().parents[1])
        rows = affected.whole_crate_rows(affected._consumer_table()["[premerge]"], cs)
        # what `contract-scaffold sync` writes is made from the manifests: a changed one alone asks whether it is current
        current = "coral-contract-scaffold=sync::tests::the_generated_files_are_current"
        for p in ("coral/std/kernels/h100/kernels/sm90/manifests/sample_bf16.manifest", "coral/std/devices/h100/kernels.txt"):
            self.assertIn(current, affected.premerge_tests(rows, [p], set(), set()), p)
        # and by the crates that the generator is built on, which nobody writes down (`uses:`)
        at = {c["name"]: "coral/" + Path(c["dir"]).relative_to(Path(affected.__file__).resolve().parents[1]).as_posix() for c in cs}
        for c in ("coral-kernel-manifest", "coral-backend-gpu", "coral-driver-ffi", "coral-plan-schema"):
            self.assertIn(current, affected.premerge_tests(rows, [at[c] + "/src/lib.rs"], set(), set()), c)
        self.assertNotIn(current, affected.premerge_tests(rows, ["coral/std/ops/dense/src/lib.rs"], set(), set()))  # control


class UsedCrateRows(unittest.TestCase):
    """A `uses:` key of config/consumers: the crates that a generator's files name."""

    def setUp(self):
        self.top = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.top)
        self.cs = [{"name": n, "dir": self.top / d} for n, d in (
            ("coral-backend-gpu", "coral/std/backends/gpu"), ("coral-backend-hip", "coral/std/backends/hip"),
            ("coral-plan-schema", "coral/plan/schema"), ("coral-other", "coral/std/other"))]

    def globs(self, *texts: str) -> list[str]:
        for i, t in enumerate(texts):
            (self.top / f"g{i}.rs").write_text(t)
        rows = [("data/**", ["t=x"]), ("uses:" + " ".join(f"g{i}.rs" for i in range(len(texts))), ["t=current"])]
        got = affected.used_crate_rows(rows, self.cs, self.top)
        self.assertEqual(got[0], rows[0])
        self.assertTrue(all(items == ["t=current"] for _, items in got[1:]))
        return [g for g, _ in got[1:]]

    def test_a_crate_that_the_generator_starts_to_use_gets_its_row(self):
        # the generator takes a type of coral-backend-hip, for which config/consumers has no written row
        before = "use coral_backend_gpu::table::KernelTable;\n"
        self.assertEqual(self.globs(before), ["coral/std/backends/gpu/src/**"])
        self.assertEqual(self.globs(before + "use coral_backend_hip::HipDriver;\n"), ["coral/std/backends/gpu/src/**", "coral/std/backends/hip/src/**"])

    def test_every_way_to_name_a_crate_counts_and_a_comment_does_not(self):
        for text in ("fn f(x: &coral_plan_schema::binary::Binary) {}", "    use coral_plan_schema::ids::X;", "pub use coral_plan_schema::ids;", "type T = Vec<coral_plan_schema::A>;",
                     "pub use coral_plan_schema as wire;", "extern crate coral_plan_schema as w;", "use {std::fs, coral_plan_schema as w};"):
            with self.subTest(text=text):
                self.assertEqual(self.globs("use coral_other::A;\n", text), ["coral/std/other/src/**", "coral/plan/schema/src/**"])
        self.assertEqual(self.globs("use coral_other::A;\n// coral_plan_schema::B\n    /// [`coral_backend_hip::C`]\nlet s = std::mem::take(&mut x);\n"), ["coral/std/other/src/**"])

    def test_a_file_that_moved_and_one_that_names_no_crate_stop_the_run(self):
        with self.assertRaisesRegex(SystemExit, "gone.rs is not there"):
            affected.used_crate_rows([("uses:gone.rs", ["t=x"])], self.cs, self.top)
        with self.assertRaisesRegex(SystemExit, "names no crate"):
            self.globs("fn main() {}\n")


class UsingTests(unittest.TestCase):
    """An item `crate/*=uses`: the tests of the files that use the row's crate."""

    def rows(self, **files: str) -> list[str]:
        top = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, top)
        tests = top / "coral/tests/plans/tests/t"
        tests.mkdir(parents=True)
        for n, text in files.items():
            (tests / f"{n}.rs").write_text(text)
        cs = [crate("plans", "tests/plans", []), crate("coral-app-x", "engines/app/x", [])]
        for c, d in zip(cs, ("coral/tests/plans", "coral/engines/app/x")):
            c["dir"] = top / d
        return affected.whole_crate_rows([("coral/engines/app/x/**", ["plans/*=uses"])], cs, frozenset(), top)[0][1]

    def test_only_the_files_that_use_it(self):
        main = "mod a;\nmod b;\n"
        a, b = "use coral_app_x::T;\n#[test]\nfn one() {}\n", "// coral_app_x::T is not used here\n#[test]\nfn two() {}\n"
        self.assertEqual(self.rows(main=main, a=a, b=b), ["plans/t=a::one"])
        # a helper: whoever calls it uses the crate, so the whole target counts
        helper = "pub fn open() -> coral_app_x::T { todo!() }\n"
        self.assertEqual(sorted(self.rows(main=main + "mod h;\n", a=b, b=b, h=helper)), ["plans/t=a::two", "plans/t=b::two"])

    def test_a_row_that_picks_nothing_is_refused(self):  # it stays as written, and the completeness gate names it
        got = self.rows(main="mod a;\n", a="#[test]\nfn one() {}\n")
        self.assertEqual(got, ["plans/*=uses"])
        self.assertTrue(affected.premerge_item_errors([("g", got)]))

    def test_the_plan_tests_rows(self):
        """config/consumers/42: the crates that a plan test uses and whose edit picks none otherwise."""
        cs = affected.crates(Path(affected.__file__).resolve().parents[1])
        rows = affected.whole_crate_rows(affected._consumer_table()["[premerge]"], cs)
        picked = lambda p: {i.rsplit("::", 1)[0] for i in affected.premerge_tests(rows, [p], set(), set()) if i.startswith("coral-test-plans/")}
        self.assertIn("coral-test-plans/block=opening", picked("coral/tests/block-diffusion-plugins/src/lib.rs"))
        self.assertNotIn("coral-test-plans/tiny=accepted", picked("coral/tests/block-diffusion-plugins/src/lib.rs"))
        self.assertIn("coral-test-plans/llama=mi210_target", picked("coral/engines/llama31/mi210/src/lib.rs"))
        self.assertNotIn("coral-test-plans/tiny=accepted", picked("coral/engines/llama31/mi210/src/lib.rs"))
        # The same tests open the target by the server's own command.
        self.assertIn("coral-test-plans/llama=mi210_target", picked("coral/server/command/src/command.rs"))
        self.assertGreater(len(picked("coral/std/models/gemma3/src/lib.rs")), len(picked("coral/engines/llama31/mi210/src/lib.rs")))


class CrateTargets(unittest.TestCase):
    """crate_target_tests: what `crate/*=*` of a [premerge] row stands for."""

    def census(self) -> dict:
        c = crate("census", "tests/census", [])
        (c["dir"] / "tests" / "common").mkdir(parents=True)
        for f, text in (("refusals.rs", "mod common;\n#[test]\nfn refused() {}\n#[test]\n#[ignore]\nfn by_hand() {}\n"),
                        ("common/mod.rs", "#[test]\nfn helper_checks_itself() {}\n"),
                        ("long.rs", "#[test]\nfn long() {}\n"), ("gated.rs", "#[test]\nfn gated() {}\n")):
            (c["dir"] / "tests" / f).write_text(text)
        c["feature_targets"] = [{"kind": "test", "name": "gated", "features": ["test-support"],
                                 "src": c["dir"] / "tests" / "gated.rs"}]
        return c

    def test_every_integration_file_that_needs_no_feature_is_named(self):
        self.assertEqual(affected.crate_target_tests(self.census()), ["census/long=long", "census/refusals=refused", "census/refusals=common::helper_checks_itself"])


def library_tests(c: dict) -> tuple[int, list[str]]:
    """How many tests a crate's library has, and those that affected.py gives a name that libtest does not know."""
    n, missing = 0, []
    real, lib = affected.target_test_names(c, None), affected.lib_modules(c)
    for f in affected.rust_files(c["dir"]):
        sub = f.relative_to(c["dir"]).as_posix()
        unit = affected._file_unit(c, sub, lib) if sub.startswith("src/") else None
        for t in affected.test_fns(f.read_text(encoding="utf-8", errors="replace")) if unit else []:
            n += 1
            name = f"{unit[1]}::{t}" if unit[1] else t
            if name not in real:
                missing.append(f"{c['name']} {sub}: {name}")
    return n, missing


class NamedFileTests(unittest.TestCase):
    """named_file_tests: the tests of a reader's source file that names a changed file run before the merge."""

    def test_the_gate_tests_list_is_read_or_refused(self):
        """ci/bar_gate_tests.tsv: a row that does not parse would else drop a gate unseen."""
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "g.tsv"
            self.assertEqual(affected.gate_tests(f), [])
            f.write_text("# crate, target, test, why\n\nc\tt\ta::b\twhy it is one\n")
            self.assertEqual(affected.gate_tests(f), [("c", "a::b")])
            for bad in ("c t a::b why\n", "c\tt\ta::b\n", "c\tt\t\twhy\n"):
                f.write_text(bad)
                with self.assertRaisesRegex(SystemExit, "bar_gate_tests.tsv: a row is not"):
                    affected.gate_tests(f)
        top = Path(affected.__file__).resolve().parents[2]
        rows = affected.gate_tests(top / "ci" / "bar_gate_tests.tsv")
        self.assertIn(("coral-fake-driver", "a_unit_with_one_thing_wrong_is_found_by_its_question"), rows)

    def test_a_gate_row_that_names_nothing_is_refused(self):
        """A bar passes over a row whose file it does not run, so a renamed target would take the gate away in silence."""
        tests = Path(affected.__file__).resolve().parents[1] / "tests"
        dirs = {"coral-test-plans": tests / "plans", "coral-fake-driver": tests / "fake-driver"}
        real = tests.parents[1] / "ci" / "bar_gate_tests.tsv"
        errors = lambda f: affected.gate_test_errors(f, dirs, {n: {"name": n, "dir": str(d)} for n, d in dirs.items()})
        self.assertEqual(errors(real), [])  # control: the list as it is
        row = "coral-fake-driver\tengine_memory\ta_unit_with_one_thing_wrong_is_found_by_its_question\twhy"
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "g.tsv"
            for old, new, why in (("\tengine_memory\t", "\tengine_x\t", "tests/engine_x.rs, which coral-fake-driver does not have"),
                                  ("by_its_question", "by_its_qestion", "has no #[test] fn"),
                                  ("coral-fake-driver", "coral-fake-drive", "no crate coral-fake-drive in the workspace")):
                f.write_text(row.replace(old, new, 1))
                errs = errors(f)
                self.assertTrue(errs and any(why in e and "ci/bar_gate_tests.tsv" in e for e in errs), errs)

    def test_test_fns_follow_inline_modules_and_skip_strings(self):
        text = ('#[test]\nfn top() {}\nmod tests {\n    use super::*;\n    #[test]\n    #[ignore]\n    fn inner() '
                '{ let s = "#[test] fn fake() {}"; }\n    fn helper() {}\n}\n// #[test] fn commented() {}\n'
                '#[test]\nfn after() {}\n')
        self.assertEqual(affected.test_fns(text), ["top", "tests::inner", "after"])
        # a macro names its tests: the next plain fn is none of them
        text = "macro_rules! each { ($f:ident) => { #[test] fn $f() { check(); } } }\nfn rows() {}\n#[test]\nfn real() {}\n"
        self.assertEqual(affected.test_fns(text), ["real"])

    MACRO = ("macro_rules! asked {\n    ($($test:ident;)*) => {\n        $(#[test]\n        fn $test() { check(); })*\n        #[test]\n        fn every_one_is_asked() { check(); }\n"
             "        #[test]\n        #[ignore]\n        fn slow() {}\n    };\n}\n#[test]\nfn own() {}\n")

    def test_a_test_that_a_macro_writes_is_one_of_the_module_that_calls_it(self):  # by the macro's own file it has a name that no test has, and each check that asks for it is red
        self.assertEqual(affected.test_fns(self.MACRO), ["own"])
        files = [("", "mod asks;\nmod inner {\n    asked! { b; }\n    #[test]\n    fn plain() {}\n}\nasked! {\n    a;\n}\n"), ("asks", self.MACRO), ("other", "fn f() { println!(\"asked!\"); }\n")]
        self.assertEqual(affected.module_tests(files, ignored=False), ["inner::plain", "inner::every_one_is_asked", "every_one_is_asked", "asks::own"])
        self.assertIn("slow", affected.module_tests(files))
        self.assertEqual(affected.module_tests(files, ignored=False, of=files[1:]), ["asks::own"])
        self.assertEqual(affected.module_tests(files[1:]), ["asks::own"])  # control: nobody calls it

    def test_the_programs_that_ask_a_targets_plans_have_no_test_in_the_macros_file(self):
        c = {"name": "coral-test-plans", "dir": str(Path(affected.__file__).resolve().parents[1] / "tests/plans"), "rel": "tests/plans", "targets": [], "features": {}}
        items = affected.crate_target_tests(c)
        self.assertEqual([i for i in items if "=asks::" in i], [])
        asked = {i.split("/")[1].split("=")[0] for i in items if i.endswith("=every_number_of_gpus_is_asked")}
        self.assertLessEqual({"written_llama", "written_gemma3", "written_deepseek", "written_qwen36", "written_qwen36_fp8"}, asked)
        self.assertIn("every_number_of_gpus_is_asked", affected.target_test_names(c, "written_llama"))

    def test_a_file_naming_a_changed_manifest_gives_its_tests(self):
        c = crate("simt", "std/engine/simt", [])
        (c["dir"] / "src" / "tests.rs").write_text(
            'const LT_DOWN1: &str = "std/kernels/mi210/kernels/hipblaslt/manifests/lt_l31_tp1_down_m1_8c4e3458.manifest";'
            '\n#[test]\nfn lt_workspace_is_read() {}\n#[test]\nfn slow() {}\n')
        (c["dir"] / "src" / "other.rs").write_text('#[test]\nfn unrelated() {}\n')
        changed = ["coral/std/kernels/mi210/kernels/hipblaslt/manifests/lt_l31_tp1_down_m1_8c4e3458.manifest"]
        got = affected.named_file_tests([c], "coral", changed, set(), {("simt", "tests::slow")})
        self.assertEqual(got, {"simt": ["simt=tests::lt_workspace_is_read"]})
        # a crate whose whole suite runs, or a change naming another file, adds nothing
        self.assertEqual(affected.named_file_tests([c], "coral", changed, {"simt"}), {})
        other = ["coral/std/kernels/mi210/kernels/hipblaslt/manifests/lt_l31_tp1_o_m512_8c4e3458.manifest"]
        self.assertEqual(affected.named_file_tests([c], "coral", other, set()), {})
        # the same name under another directory is not this file
        moved = ["coral/std/kernels/h100/manifests/lt_l31_tp1_down_m1_8c4e3458.manifest"]
        self.assertEqual(affected.named_file_tests([c], "coral", moved, set()), {})

    def test_a_test_file_under_another_module_name_gives_the_names_that_libtest_knows(self):
        """A test in sync.rs's `mod tests` under `#[path]` is not named scaffold::sync_tests::..: asked for so, --exact
        runs none and the bar passes."""
        c = crate("tester", "tools/tester", [])
        src = c["dir"] / "src"
        (src / "scaffold").mkdir()
        (src / "lib.rs").write_text("pub mod scaffold;\n")
        (src / "scaffold" / "mod.rs").write_text("pub mod sync;\n")
        (src / "scaffold" / "sync.rs").write_text('#[cfg(test)]\n#[path = "sync_tests.rs"]\nmod tests;\n')
        (src / "scaffold" / "sync_tests.rs").write_text(
            'const TABLE: &str = "kernels/h100/launch_digests.rs";\n#[test]\nfn current() {}\n')
        changed = ["coral/std/kernels/h100/launch_digests.rs"]
        got = affected.named_file_tests([c], "coral", changed, set())
        self.assertEqual(got, {"tester": ["tester=scaffold::sync::tests::current"]})
        self.assertIn("scaffold::sync::tests::current", affected.target_test_names(c, None))
        # a file that no `mod` line reaches keeps the name of its place
        (src / "scaffold" / "sync.rs").write_text("")
        self.assertEqual(affected.named_file_tests([c], "coral", changed, set()),
                         {"tester": ["tester=scaffold::sync_tests::current"]})

    def test_a_file_under_a_module_written_inside_its_parent_is_found(self):
        """`mod checks { mod tests; }` in vendor.rs has vendor/checks/tests.rs: a walk that looks for vendor/tests.rs finds
        none and leaves the file out."""
        c = crate("simt", "std/simt", [])
        src = c["dir"] / "src"
        for d in ("vendor/checks", "vendor/of"):
            (src / d).mkdir(parents=True)
        (src / "lib.rs").write_text("pub mod vendor;\n")
        (src / "vendor.rs").write_text(
            'const S: &str = "mod no {";\npub(crate) mod checks {\n    fn f() { if true { } }\n    #[cfg(test)]\n    mod tests;\n}\n'
            'mod of { #[path = "words.rs"] mod inner; }\nmod after;\n')
        for f in ("vendor/checks/tests.rs", "vendor/of/words.rs", "vendor/after.rs"):
            (src / f).write_text("#[test]\nfn t() {}\n")
        got = {f.relative_to(src.resolve()).as_posix(): m for f, m in affected.lib_modules(c).items()}
        self.assertEqual(got, {"lib.rs": "", "vendor.rs": "vendor", "vendor/checks/tests.rs": "vendor::checks::tests",
                               "vendor/of/words.rs": "vendor::of::inner", "vendor/after.rs": "vendor::after"})
        self.assertEqual(affected.target_test_names(c, None),
                         {"vendor::checks::tests::t", "vendor::of::inner::t", "vendor::after::t"})

    def test_a_test_file_behind_a_cfg_that_no_feature_turns_on_is_not_named(self):
        """The bar's build has none of its tests: named, each would be one that ran nothing, and a manifest's edit red for good."""
        c = crate("fake", "tests/fake", [])
        (c["dir"] / "tests").mkdir()
        body = 'mod words;\n#[test]\nfn t() { let p = "../std/kernels/h100/manifests/ind_3102b469.manifest"; }\n'
        changed = ["coral/std/kernels/h100/manifests/ind_3102b469.manifest"]
        for head, want in (("", {"fake": ["fake/packed=t"]}), ("#![cfg(coral_fake_driver)]\n", {}),
                           ("#![cfg(all(coral_fake_driver, unix))]\n", {}), ('#![cfg(feature = "gpu")]\n', {"fake": ["fake[gpu]/packed=t"]})):
            (c["dir"] / "tests" / "packed.rs").write_text("//! Words.\n" + head + body)
            self.assertEqual(affected.named_file_tests([c], "coral", changed, set()), want, head)
        # by a helper of such a file too
        (c["dir"] / "tests" / "packed.rs").write_text("#![cfg(coral_fake_driver)]\nmod words;\n#[test]\nfn t() {}\n")
        (c["dir"] / "tests" / "words.rs").write_text('pub const P: &str = "../std/kernels/h100/manifests/ind_3102b469.manifest";\n')
        self.assertEqual(affected.named_file_tests([c], "coral", changed, set()), {})

    def test_every_library_test_of_the_tree_gets_the_name_that_libtest_knows(self):
        """A name read from the file's place alone is wrong for many of the tree's tests."""
        cs = [c for c in affected.crates(Path(affected.__file__).resolve().parents[1]) if (Path(c["dir"]) / "src" / "lib.rs").is_file()]
        with concurrent.futures.ProcessPoolExecutor() as ex:  # a bar that changes a manifest runs it: 19 s on one core
            seen = list(ex.map(library_tests, cs))
        self.assertEqual([x for _, missing in seen for x in missing], [])
        self.assertGreater(sum(n for n, _ in seen), 1000)

    HELPER = 'pub fn floor() -> String { let p = "../../../engines/serve/tests/open_premises.rs"; p.into() }\n'

    def helper_crate(self, attr: str = '#[path = "gate/premises.rs"]\nmod premises;\n') -> dict:
        c = crate("falsify", "tests/falsify", [])
        (c["dir"] / "tests" / "gate").mkdir(parents=True)
        for f, text in (("gate/premises.rs", self.HELPER),
                        ("premises.rs", attr + "#[test]\nfn every_leaf_has_its_row() {}\n"),
                        ("gate.rs", '#[path = "gate/premises.rs"]\nmod premises;\n#[test]\n#[ignore = "a GPU"]\nfn on_gpu() {}\n'),
                        ("other.rs", "#[test]\nfn unrelated() {}\n")):
            (c["dir"] / "tests" / f).write_text(text)
        return c

    def test_a_helper_naming_a_changed_file_gives_the_tests_that_include_it(self):  # a helper's text names the file, the tests do not
        floor = ["coral/engines/serve/tests/open_premises.rs"]
        got = affected.named_file_tests([self.helper_crate()], "coral", floor, set())
        # not gate.rs's ignored test, nor the target that does not include the helper
        self.assertEqual(got, {"falsify": ["falsify/premises=every_leaf_has_its_row"]})
        # negative controls: a helper no test includes, and another changed file
        self.assertEqual(affected.named_file_tests([self.helper_crate(attr="")], "coral", floor, set()), {})
        self.assertEqual(affected.named_file_tests([self.helper_crate()], "coral",
                                                   ["coral/engines/serve/tests/other_premises.rs"], set()), {})

    def test_the_bar_leaves_the_named_items_of_other_crates_to_main(self):
        run, left = affected.lane_tests([("x=t::one", "golden")], [], ["coral/a/f.txt"], {"parked"},
                                        {("y", "slow"): 90.0}, named=["x=t::one", "y/t=fast", "y/t=slow", "parked/t=z"])
        self.assertEqual(run, [])  # a check takes 2 to 4 minutes, so tests of other crates run behind the merge
        self.assertEqual([i for i, _, _ in left], ["x=t::one", "y/t=fast", "y/t=slow", "parked/t=z"])  # each by its name; main runs a parked crate's too

    def test_an_integration_target_file_gives_target_items(self):
        c = crate("serve", "std/engine/serve", [])
        (c["dir"] / "tests").mkdir()
        (c["dir"] / "tests" / "cpu_toy.rs").write_text('const P: &str = "../../plans/llama_tp1_plan.json";\n'
                                                        '#[test]\nfn boots() {}\n')
        c["feature_targets"] = [{"kind": "test", "name": "cpu_toy", "features": ["dev-serve"],
                                 "src": c["dir"] / "tests" / "cpu_toy.rs"}]
        got = affected.named_file_tests([c], "coral", ["coral/plans/llama_tp1_plan.json"], set())
        self.assertEqual(got, {"serve": ["serve[dev-serve]/cpu_toy=boots"]})

    def test_a_diff_touching_no_registry_row_names_no_lane_test(self):  # real tree: a tools-only and a docs diff
        top = Path(affected.__file__).resolve().parent.parent.parent
        for changed in (["coral/tools/bar.sh", "ci/golden_guard.py"], ["coral/std/engine/boot/README.md"]):
            self.assertEqual(affected.lane_items(top, "HEAD", changed, [], set()), ([], []), changed)

    def test_lane_tests_joins_premerge_items_and_drops_parked(self):
        rows = [("coral/a/**", ["x=t::one", "parked=t::two", "y/tgt=three", "z[feat]=four", "w[feat]=five"])]
        run, left = affected.lane_tests([("x=t::one", "golden")], rows, ["coral/a/f.txt"], {"parked"},
                                        {("y", "three"): 90.0, ("w", "five"): 3.0})
        self.assertEqual(run, [])
        self.assertEqual([(i, s) for i, s, _ in left], [("x=t::one", None), ("y/tgt=three", 90.0), ("z[feat]=four", None), ("w[feat]=five", 3.0)])
        # a file that the request itself edits runs, by the same names, unless it is recorded over its line
        run, left = affected.lane_tests([], rows, ["coral/a/f.txt"], {"parked"}, {("w", "five"): 90.0}, gated=["z[feat]=four", "w[feat]=five"])
        self.assertEqual([i for i, _ in run], ["z[feat]=four"])

    def test_a_file_that_the_claim_rests_on_runs_its_guards_before_the_merge(self):  # on the real table
        root = Path(affected.__file__).resolve().parent
        rows = affected.parse_consumer_file_tables([(f.name, f.read_text()) for f in sorted(affected.CONSUMERS_DIR.glob("*.toml"))])
        def ran(path):
            claim = affected.premerge_tests(rows["[claim]"], [path], set(), set())
            return {i for i, _ in affected.lane_tests([], [(g, i) for g, i in rows["[premerge]"] if "*=*" not in "".join(i)], [path], set(), {}, claim=claim)[0]}
        for path, guard in (("coral/std/kernels/h100/src/launch_digests.rs", "coral-contract-scaffold=launch_table::tests::every_row_of_both_lists_is_the_openings_digest"),
                            ("coral/std/kernels/h100/builds.txt", "coral-contract-scaffold=sync::tests::the_generated_files_are_current")):
            with self.subTest(path=path):
                self.assertTrue((root.parent.parent / path).is_file())
                self.assertIn(guard, ran(path))
        # And the contracts that those files are written from. The written files themselves: ci/test_generated_refresh.py, by the bot's own list.
        current = "coral-contract-scaffold=sync::tests::the_generated_files_are_current"
        for path in ("coral/std/kernels/h100-experts/src/contracts/rows/a_contract_that_goes.rs", "coral/std/kernels/contract-parts/src/experts.rs", "coral/std/devices/h100/kernels.txt"):
            self.assertIn(current, ran(path), path)
        self.assertEqual(ran("coral/std/kernels/h100/README.md"), set())  # control: a page beside them
        self.assertEqual(ran("coral/std/devices/h100/src/lib.rs"), set())  # control: another file of the same crate
        slow = affected.lane_tests([], [], ["f"], set(), {("k", "t"): 90.0}, claim=["k=t"])  # control: one over the line is left, by name
        self.assertEqual((slow[0], [i for i, _, _ in slow[1]]), ([], ["k=t"]))

    def test_what_moves_a_served_target_asks_limit_8_of_it_before_the_merge(self):  # else the guarantee says too little until main's test finds it
        root = Path(affected.__file__).resolve().parent.parent
        claim, text = affected._consumer_table()["[claim]"], (root / "tests/plans/tests/served/left_in_scratch.rs").read_text(encoding="utf-8")
        tests = re.findall(r"(?m)^fn (limit_8_has_what_\w+)\(", text)
        self.assertGreater(len(tests), 9)
        self.assertEqual(sorted(re.findall(r'unnamed\("([\w-]+)"\)', text)), sorted(re.findall(r'(?m)^    "([\w-]+)",$', text.split("const ALONE")[1].split("];")[0])))
        gates = {tuple(ln.split("\t")[:3]) for ln in (root.parent / "ci/bar_gate_tests.tsv").read_text(encoding="utf-8").splitlines()}

        def before(path):
            self.assertTrue((root.parent / path).is_file(), path)
            mine = "coral-test-plans/served=left_in_scratch::"
            return {i.removeprefix(mine) for i, _ in affected.lane_tests([], [], [path], set(), {}, claim=affected.premerge_tests(claim, [path], set(), set()))[0] if i.startswith(mine)}
        whole = "limit_8_names_every_number_left_in_scratch"  # it alone sees a name too many: a request passed its check with one on three heads
        self.assertIn(f"\nfn {whole}(", text)
        for path in ("coral/std/planners/lm/src/lib.rs", "coral/trust/assumptions/kernel-contracts.md", "coral/docs/guarantee/50b-what-k-says.md", "coral/std/kernels/h100-rows/src/contracts/rows/mod.rs", "coral/std/kernels/mi210/src/contracts/mod.rs",
                     "coral/std/kernels/h100-builds/src/picks.rs", "coral/std/kernels/mi210/src/picks.rs", "coral/engines/shared/h100/src/lib.rs"):
            self.assertEqual(before(path), {whole}, path)
        self.assertEqual(before("coral/cli/src/lib.rs"), {whole, "each_listed_target_is_asked_alone"})
        self.assertEqual(before("coral/engines/llama31/mi210/src/lib.rs"), {"limit_8_has_what_mi210_leaves", "limit_8_has_what_mi210_drafter_leaves"})
        self.assertEqual(before("coral/std/ops/dense/src/lib.rs"), set())  # control: what moves no target's contracts
        for t in (*tests, whole, "each_listed_target_is_asked_alone"):  # else the 30 s cap leaves it to main in silence
            self.assertIn(("coral-test-plans", "served", f"left_in_scratch::{t}"), gates)

    def test_new_launch_digests_ask_the_pins_that_hold_them_before_the_merge(self):  # else main is red by them, as after a new tuner's file for two MI210s
        root, claim = Path(affected.__file__).resolve().parent.parent, affected._consumer_table()["[claim]"]

        def before(path):
            self.assertTrue((root.parent / path).is_file(), path)
            return {i for i, _ in affected.lane_tests([], [], [path], set(), {}, claim=affected.premerge_tests(claim, [path], set(), set()))[0] if i.startswith("coral-kernel-mi210/")}
        programs = {f.stem for f in (root / "std/kernels/mi210/tests").glob("*.rs") if "hold_all(&" in f.read_text(encoding="utf-8")}
        asked = before("coral/std/kernels/mi210/src/launch_digests.rs")
        self.assertEqual({i.split("/")[1].split("=")[0] for i in asked}, programs)  # each program that holds pins, a new one too
        self.assertIn("rows", programs)
        self.assertEqual(before("coral/std/drivers/hip/src/tuner.rs"), {i for i in asked if "/rows=" in i})
        self.assertEqual(before("coral/std/drivers/hip/src/lib.rs"), set())  # control

    def test_an_edit_of_an_engine_asks_what_every_target_is_asked_before_the_merge(self):
        """An engine's own crate has no test of its launches' blocks nor of the list of targets: main was the first to ask both, and red."""
        root = Path(affected.__file__).resolve().parent.parent
        claim, grids = affected._consumer_table()["[claim]"], "coral-test-plans/served=vendor_grids::each_launch_"
        gates = {tuple(ln.split("\t")[:3]) for ln in (root.parent / "ci/bar_gate_tests.tsv").read_text(encoding="utf-8").splitlines()}
        texts = {n: (root / f"tests/plans/tests/{f}.rs").read_text(encoding="utf-8") for n, f in (("served", "served/vendor_grids"), ("written_targets", "written_targets"))}

        def before(path):
            return {i for i, _ in affected.lane_tests([], [], [path], set(), {}, claim=affected.premerge_tests(claim, [path], set(), set()))[0] if i.startswith(("coral-test-plans/served=vendor_grids::", "coral-test-plans/written_targets="))}
        listed = {f"coral-test-plans/written_targets={n}" for n in re.findall(r"(?m)^#\[test\]\nfn (\w+)\(", texts["written_targets"])}
        policies, seen = {i for i in listed if "=every_policy_" in i}, set()
        self.assertGreaterEqual(len(policies), 2)
        for f in sorted((root / "engines").glob("**/*.rs")):
            path, asked = f"coral/{f.relative_to(root).as_posix()}", before(f"coral/{f.relative_to(root).as_posix()}")
            seen |= asked
            self.assertLessEqual(listed, asked, path)
            if "/tpu" in path:  # its programs are its own, and no formula of a vendor's library says their blocks
                self.assertFalse([i for i in asked if "vendor_grids" in i], path)
            elif ": Application" in f.read_text(encoding="utf-8") and "/src/" in path:  # it says a target: the launches of its card
                model = "" if "/mi210" not in path else "of_gemma_text_" if "/gemma3/" in path else "of_llama_"
                self.assertIn(f"{grids}{model}on_an_{'mi210' if model else 'h100'}_has_the_blocks_of_its_kernels_formula", asked, path)
        self.assertIn(f"{grids}of_deepseek_v4_has_the_blocks_of_its_kernels_formula", before("coral/engines/deepseek4/h100/src/lib.rs"))
        self.assertEqual(before("coral/engines/shared/README.md"), listed)  # control: what makes no plan
        # 29 December: main was the first to ask an edited policy, and red.
        says = [f for f in root.glob("[!t]*/**/src/**/*.rs") if "impl SchedulingPolicy for" in f.read_text(encoding="utf-8") and "test" not in f.stem and "tests" not in f.parts]
        self.assertGreater(len(says), 5)
        for f in says:
            self.assertLessEqual(policies, before(f"coral/{f.relative_to(root).as_posix()}"), f)
        self.assertEqual(before("coral/std/ops/dense/src/lib.rs"), set())  # control: no engine
        for item in seen:
            target, test = item.split("/")[1].split("=")
            self.assertRegex(texts[target], rf"(?m)^fn {test.removeprefix('vendor_grids::')}\(")
            self.assertIn(("coral-test-plans", target, test), gates)  # else the 30 s cap leaves it to main

    def test_an_edit_of_a_rule_on_contracts_asks_the_served_plans_before_the_merge(self):  # 29 December: for 16 minutes main could build no plan with the H100's attention, behind a green check
        root = Path(affected.__file__).resolve().parent.parent
        claim, gates = affected._consumer_table()["[claim]"], (root.parent / "ci/bar_gate_tests.tsv").read_text(encoding="utf-8")
        asked = {"coral-test-plans/served=h100_lists::a_server_opens_what_the_plans_launch": "tests/plans/tests/served/h100_lists.rs", "coral-deepseek4-h100=tests::the_model_has_plans_for_four_gpus": "engines/deepseek4/h100/src/tests.rs",
                 "coral-test-plans/served=declared_kernels::every_mi210_plan_runs_declared_kernels": "tests/plans/tests/served/declared_kernels.rs"}

        def before(path, rows=claim):
            return {i for i, _ in affected.lane_tests([], [], [path], set(), {}, claim=affected.premerge_tests(rows, [path], set(), set()))[0]}
        found = [f for d in ("plan/schema/src", "plan/devices/src/declared", "std/kernels/contract-parts/src", "std/kernels/contract-forms/src") for f in (root / d).rglob("*.rs")]
        found.append(root / "plan/devices/src/declared.rs")
        self.assertIn(root / "plan/devices/src/declared/shown.rs", found)
        for f in found:
            path = f"coral/{f.relative_to(root).as_posix()}"
            self.assertLessEqual(set(asked), before(path), path)
        self.assertFalse(set(asked) & before("coral/plan/devices/src/declared/shown.rs", [r for r in claim if "h100_lists::a_server" not in str(r)]))  # planted: without these rows nothing asks them
        self.assertFalse(set(asked) & before("coral/std/ops/dense/src/lib.rs"))  # control: no rule on contracts
        for item, source in asked.items():
            crate, test = item.split("=")
            self.assertRegex((root / source).read_text(encoding="utf-8"), rf"(?m)^#\[test\]\nfn {test.split('::')[-1]}\(")
            if "/" in crate:
                self.assertIn("\t".join([*crate.split("/"), test, ""]), gates)  # else a limit of the check leaves it to main

    def test_an_edit_of_an_operators_text_asks_for_its_meaning_before_the_merge(self):
        """Each operator and number format has a meaning, a digest of its text and of what that calls. Planted: the table without its rows; a file that has no meaning starts nothing."""
        root = Path(affected.__file__).resolve().parent
        ws, claim = root.parent, affected._consumer_table()["[claim]"]
        meaning, judge = "cargo-coral=meanings::tests::every_plugin_in_the_workspace_has_a_meaning", "cargo-coral/format_meanings=every_operator_of_the_judge_means_what_it_pinned"

        def before(path: str, rows=claim) -> set[str]:
            return {i for i, _ in affected.lane_tests([], [], [path], set(), {}, claim=affected.premerge_tests(rows, [path], set(), set()))[0]}

        found = [f for d in ("std/ops", "std/formats") for f in (ws / d).rglob("*.rs") if "/src/" in f.as_posix() and "fn meaning_exec" in f.read_text(encoding="utf-8")]
        self.assertGreater(len(found), 20)
        for f in found:
            path = f"coral/{f.relative_to(ws).as_posix()}"
            self.assertIn(meaning, before(path), path)
        choice = "coral/std/ops/dense/src/experts/choice.rs"
        self.assertEqual(before(choice, [r for r in claim if not r[0].startswith("coral/std/ops/")]), set())
        self.assertEqual(before("coral/std/ops/dense/README.md"), set())
        for called in ("support/math/src/vector.rs", "core/spec/src/model/value.rs", "graph/ir/src/plugin/op.rs", "support/real-axioms/src/lib.rs"):  # what the texts call
            self.assertTrue((ws / called).is_file(), called)
            self.assertEqual(before(f"coral/{called}"), {meaning, judge}, called)

    def test_edited_gated_test_files_run_with_their_features(self):
        """Only the edited files, unrecorded ones too, up to GATED_LINE_S."""
        with tempfile.TemporaryDirectory() as d:
            tests = Path(d, "tests")
            tests.mkdir()
            files = {"req": "#[test]\nfn a() {}\n#[test]\n#[ignore]\nfn i() {}\n",
                     "cfg": '//! x\n#![cfg(feature = "f")]\n#[test]\nfn b() {}\n',
                     "both": '#![cfg(all(feature = "g", feature = "h"))]\n#[test]\nfn c() {}\n',
                     "plain": '#[cfg(feature = "f")]\n#[test]\nfn d() {}\n',
                     "not": '#![cfg(not(feature = "f"))]\n#[test]\nfn e() {}\n'}
            for n, text in files.items():
                (tests / f"{n}.rs").write_text(text)
            c = {"name": "k", "rel": "x/k", "dir": Path(d), "lib_root": "src/lib.rs",
                 "feature_targets": [{"kind": "test", "name": "req", "features": ["r"], "src": tests / "req.rs"}]}
            every = [f"coral/x/k/tests/{n}.rs" for n in (*files, "deleted")]
            want = {"k[r]/req=a", "k[f]/cfg=b", "k[g,h]/both=c"}
            self.assertEqual(set(affected.gated_file_tests([c], "coral", every)), want)
            self.assertEqual(affected.gated_file_tests([c], "coral", ["coral/x/k/src/lib.rs"]), [])  # not edited

    def test_a_file_that_a_list_of_sources_declares_asks_the_lists_tests(self) -> None:
        """An edit of tools/operator-values/src/math.rs left two CPU kernels with the digests of their old sources, three times: the list is another crate's, and no check asked its test."""
        listed = 'macro_rules! code { ($n:literal, [$($h:literal),*]) => { &[$(include_str!(concat!($h, ".rs")),)* include_str!(concat!($n, ".rs"))] }; }\npub const A: &[&str] = code!("add", ["words", "../../far/src/math"]);\n'
        test = "use far_kernels::codes::A;\n#[test]\nfn each_digest() {}\n#[test]\n#[ignore]\nfn by_hand() {}\n"
        with tempfile.TemporaryDirectory() as d:
            for f, text in {"k/src/lib.rs": "pub mod codes;\n", "k/src/codes.rs": listed, "k/tests/digests.rs": test, "k/tests/other.rs": "// far_kernels::codes\n#[test]\nfn other() {}\n", "k/tests/list.rs": "use far_kernels::{A, codes};\n#[test]\nfn l() {}\n",
                            "far/src/lib.rs": "pub mod math;\n", "far/src/math.rs": ""}.items():
                (Path(d) / f).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / f).write_text(text)
            cs = [dict(name="far-kernels", rel="k", dir=Path(d) / "k", lib_root="src/lib.rs", feature_targets=[]), dict(name="far", rel="far", dir=Path(d) / "far", lib_root="src/lib.rs", feature_targets=[])]
            for path, asked in (("far/src/math.rs", True), ("k/src/words.rs", True), ("k/src/codes.rs", True), ("far/src/lib.rs", False), ("k/src/lib.rs", False), ("k/src/math.rs", False)):
                with self.subTest(path=path):
                    self.assertEqual(affected.declared_source_tests(cs, "coral", [f"coral/{path}"]), ["far-kernels/digests=each_digest", "far-kernels/list=l"] if asked else [])

    def test_a_quick_test_that_reads_another_crates_folder_is_asked(self) -> None:
        """An edit of the contract macro was red on main by a test of 17 s of another crate, whose whole suite takes 208: it went whole or not at all."""
        one = "#[test]\nfn %s() {}\n"
        files = {"far/src/lib.rs": "", "far/src/deep/x.rs": "", "far/build.rs": "", "far/notes/a.txt": "", "k/tests/reads.rs": '#[path = "../support/at.rs"]\nmod at;\n' + one % "quick" + one % "slow" + "#[test]\n#[ignore]\nfn by_hand() {}\n",
                 "k/support/at.rs": 'pub const AT: &str = "../far/src";\n', "k/tests/other.rs": '// "../far/src"\n#[path = "../../far/src/lib.rs"]\nmod far;\n' + one % "none", "k/tests/above.rs": 'const ALL: &str = "../";\n' + one % "none",
                 "k/tests/deep/main.rs": 'const F: &str = "{}/../far/src/deep/x.rs";\n' + one % "near", "k/tests/gated.rs": '#![cfg(feature = "f")]\nconst F: &str = "../far/src";\n' + one % "none"}
        with tempfile.TemporaryDirectory() as d:
            for f, text in files.items():
                (Path(d) / f).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / f).write_text(text)
            cs = [dict(name=n, rel=n, dir=Path(d) / n, lib_root="src/lib.rs", feature_targets=[]) for n in ("k", "far")]
            secs = {("k", "slow"): 20.5, ("k", "quick"): 20.0}
            ask = lambda *paths, secs=secs, edited=frozenset(): affected.folder_reader_tests(cs, "coral", [f"coral/{p}" for p in paths], secs, edited)  # noqa: E731
            self.assertEqual(ask("far/src/lib.rs"), (["k/reads=quick"], [("k/reads=slow", 20.5)]))  # by its helper; the slow one is main's, and is named
            self.assertEqual(ask("far/src/deep/x.rs")[0], ["k/deep=near", "k/reads=quick"])  # who names the place most closely comes first
            for path in ("far/build.rs", "far/notes/a.txt", "k/src/lib.rs", "docs/a.md"):  # controls: another folder of it, the crate's own, no crate
                self.assertEqual(ask(path), ([], []), path)
            self.assertEqual(ask("far/src/lib.rs", edited={"k"}), ([], []))
            self.assertEqual(ask("far/src/lib.rs", edited={"far"})[0], ["k/reads=quick"])  # it is edited, and still whose file it is
            with unittest.mock.patch.object(affected, "READER_ROOM_S", 19.0):
                self.assertEqual(ask("far/src/deep/x.rs"), (["k/deep=near"], [("k/reads=slow", 20.5), ("k/reads=quick", 20.0)]))
            with unittest.mock.patch.object(affected, "READER_PROGRAMS", 1):
                self.assertEqual(ask("far/src/deep/x.rs", secs={})[0], ["k/deep=near"])

    def test_a_quick_unit_test_that_reads_another_crates_file_is_asked(self) -> None:
        """An item put into a file of the plan data was red on main by a unit test of the contract macro, which holds that file's names against a list: only programs under tests/ were asked."""
        one = "#[test]\nfn %s() {}\n"
        files = {"far/src/called.rs": "", "far/src/other.rs": "", "k/src/lib.rs": '#[cfg(test)]\n#[path = "checked_tests.rs"]\nmod tests;\nmod plain;\nmod slow;\n', "k/src/checked_tests.rs": 'const F: &str = "../far/src/called.rs";\n' + one % "holds" + "#[test]\n#[ignore]\nfn by_hand() {}\n",
                 "k/src/plain.rs": '// "../far/src/called.rs"\n' + one % "none", "k/src/slow.rs": 'const F: &str = "../far/src/called.rs";\n' + one % "long", "k/tests/reads.rs": 'const F: &str = "../far/src";\n' + one % "quick"}
        with tempfile.TemporaryDirectory() as d:
            for f, text in files.items():
                (Path(d) / f).parent.mkdir(parents=True, exist_ok=True)
                (Path(d) / f).write_text(text)
            cs = [dict(name=n, rel=n, dir=Path(d) / n, lib_root="src/lib.rs", feature_targets=[]) for n in ("k", "far")]
            ask = lambda path, edited=frozenset(): affected.folder_reader_tests(cs, "coral", [f"coral/{path}"], {("k", "slow::long"): 21.0}, edited)  # noqa: E731
            self.assertEqual(ask("far/src/called.rs"), (["k=tests::holds", "k/reads=quick"], [("k=slow::long", 21.0)]))  # the slow one is main's, and is named
            self.assertEqual(ask("far/src/other.rs")[0], ["k/reads=quick"])  # control: another file of that folder
            self.assertEqual(ask("far/src/called.rs", edited={"k"}), ([], []))
            with unittest.mock.patch.object(affected, "READER_PROGRAMS", 0):  # a library takes no place of a program, and there is a number of its own for them
                self.assertEqual(ask("far/src/called.rs")[0], ["k=tests::holds"])
            with unittest.mock.patch.object(affected, "READER_LIBS", 0):
                self.assertEqual(ask("far/src/called.rs"), (["k/reads=quick"], [("k=slow::long", 21.0), ("k=tests::holds", 0.0)]))

    def test_the_cpu_kernels_digests_are_asked_for_each_declared_source(self) -> None:
        cs = [c for c in affected.crates(Path(affected.__file__).resolve().parent.parent) if c["name"] == "coral-cpu-kernels"]
        for path, asked in (("tools/operator-values/src/math.rs", True), ("tests/cpu-kernels/src/words.rs", True), ("tools/operator-values/Cargo.toml", False), ("tests/cpu-kernels/src/lib.rs", False)):
            with self.subTest(path=path):
                self.assertEqual("coral-cpu-kernels/kernel_code=every_digest_is_of_its_sources" in affected.declared_source_tests(cs, "coral", [f"coral/{path}"]), asked)
        for secs, runs in (({}, True), ({("k", "a"): 59.0}, True), ({("k", "a"): 61.0}, False)):
            run, left = affected.lane_tests([], [], [], set(), secs, gated=["k[r]/req=a"])
            self.assertEqual(([i for i, _ in run], [i for i, _, _ in left]),
                             (["k[r]/req=a"], []) if runs else ([], ["k[r]/req=a"]), secs)

def _tree(name: str, rel: str, deps: list[str], files: dict[str, str], verify: bool = False) -> dict:
    """A crate dict over a temporary directory holding `files` (crate-relative path -> text)."""
    d = Path(tempfile.mkdtemp())
    for f, text in files.items():
        (d / f).parent.mkdir(parents=True, exist_ok=True)
        (d / f).write_text(text)
    return {"name": name, "rel": rel, "dir": d, "deps": deps, "lib_deps": deps, "verify": verify, "reads": [],
            "lib_root": "src/lib.rs", "feature_targets": []}


class SymbolDependents(unittest.TestCase):
    """symbol_dependents: the dependent modules (module-scoped Verus) and tests that name a pub item the diff changes,
    or match on an enum whose new variant it produces, run before the merge. Fixtures cut down from changes that turned main
    red."""

    def select(self, cs, edited, changed, sides, **kw):
        texts = lambda p: sides[p]  # noqa: E731
        sitems, _ = affected.shape_dependents(cs, "coral", changed, edited, texts)
        return affected.symbol_dependents(cs, "coral", changed, edited, texts, sitems, **kw)

    def iface_18514(self):
        iface = _tree("iface", "std/engine/iface", ["vstd"], {
            "src/lib.rs": "pub mod codec;\n", "src/codec.rs": ""}, verify=True)
        old = ("verus! {\npub open spec fn args_of(p: Prog, l: Launch) -> Seq<Arg> { p.args }\n"
               "pub fn encode(x: u32) -> u32 { x }\nfn helper() -> u32 { 1 }\n}\n")
        items = _tree("items", "std/engine/items", ["iface", "vstd"], {
            "src/lib.rs": "pub mod pick_wired;\nmod other;\n",
            "src/pick_wired.rs": "use iface::codec::args_of;\nverus! {\nproof fn lemma_pick(p: Prog, l: Launch)\n"
                                 "    ensures produces(args_of(p, l)[0].role) {}\n}\n",
            "src/other.rs": "verus! {\nproof fn lemma_other() {}\n}\n"}, verify=True)
        runner = _tree("runner", "std/engine/runner", ["iface", "vstd"], {
            "src/lib.rs": "pub mod mesh;\npub mod rank;\n",
            "src/mesh/mod.rs": "pub mod peer_token;\n",
            "src/mesh/peer_token.rs": "verus! {\nproof fn lemma_token(p: Prog, l: Launch) "
                                      "ensures iface::codec::args_of(p, l).len() > 0 {}\n}\n",
            "src/rank.rs": "pub mod pool_cover;\npub mod frame;\n",
            "src/rank/pool_cover.rs": "use iface::codec::*;\nverus! {\nspec fn cover(p: Prog, l: Launch) -> bool "
                                      "{ args_of(p, l).len() > 0 }\n}\n",
            "src/rank/frame.rs": "verus! {\nspec fn frame() -> bool { true }\n}\n"}, verify=True)
        return [iface, items, runner], old

    def test_18514_arg_roles_select_pick_wired_peer_token_and_pool_cover(self):
        cs, old = self.iface_18514()
        new = old.replace("{ p.args }", "{ p.args.map(|a| a.whole_role()) }")
        path = "coral/std/engine/iface/src/codec.rs"
        got = self.select(cs, [cs[0]], [path], {path: (old, new)})
        self.assertEqual(got.verus, ["items::pick_wired", "runner::mesh::peer_token", "runner::rank::pool_cover"])
        self.assertEqual((got.tests, got.verus_left, got.tests_left), ([], [], []))

    def test_a_private_or_exec_body_edit_selects_nothing(self):
        cs, old = self.iface_18514()
        path = "coral/std/engine/iface/src/codec.rs"
        for new in (old.replace("{ 1 }", "{ 2 }"), old.replace("{ x }", "{ x + 1 }")):
            got = self.select(cs, [cs[0]], [path], {path: (old, new)})
            self.assertEqual((got.verus, got.tests), ([], []))

    def test_the_cap_keeps_the_cheapest_crates_and_names_the_rest(self):
        cs, old = self.iface_18514()
        new = old.replace("{ p.args }", "{ p.args.drop_first() }")
        path = "coral/std/engine/iface/src/codec.rs"
        got = self.select(cs, [cs[0]], [path], {path: (old, new)}, max_vcrates=1,
                          verus_secs={"items": 90.0, "runner": 20.0})
        self.assertEqual(got.verus, ["runner::mesh::peer_token", "runner::rank::pool_cover"])
        self.assertEqual(got.verus_left, ["items::pick_wired"])
        got = self.select(cs, [cs[0]], [path], {path: (old, new)}, max_modules=1)
        self.assertEqual((got.verus, len(got.verus_left)), (["items::pick_wired"], 2))

    def receipts_18576(self):
        lower = _tree("lower", "std/engine/lower", [], {"src/lib.rs": "pub mod ring;\n", "src/ring.rs": ""})
        receipts = _tree("receipts", "tools/offline/clean-receipts", ["lower"], {
            "src/lib.rs": "mod gdn;\nmod fa3;\nmod plain;\n",
            "src/gdn.rs": "fn slot(src: &ArgSource) -> Option<u32> {\n    match src {\n"
                          "        ArgSource::Scratch(i) => Some(*i),\n        ArgSource::ScratchAt { id, at } => Some(*id),\n"
                          "        _ => None,\n    }\n}\n#[cfg(test)]\n#[path = \"gdn_tests.rs\"]\nmod tests;\n",
            "src/gdn_tests.rs": "#[test]\nfn served_mixed_steps_plan() {}\n#[test]\nfn slow_census() {}\n",
            # handles the new variant already: not selected
            "src/fa3.rs": "fn slot(src: &ArgSource) -> u32 { match src { ArgSource::ScratchHead { id, .. } => *id, "
                          "_ => 0 } }\n#[test]\nfn fa3_rows() {}\n",
            # names the enum without matching on it: not selected
            "src/plain.rs": "fn keep(_: ArgSource) {}\n#[test]\nfn plain() {}\n"})
        return [lower, receipts]

    def test_18576_a_new_scratch_head_selects_the_receipts_gdn_tests(self):
        cs = self.receipts_18576()
        path = "coral/std/engine/lower/src/ring.rs"
        old = "pub fn update() -> Vec<ArgSource> {\n    vec![ArgSource::Scratch(buf::CORE)]\n}\n"
        new = ("pub fn update(lead: bool) -> Vec<ArgSource> {\n    let core = if lead { ArgSource::ScratchHead "
               "{ id: buf::CORE, bytes: rows() } } else { ArgSource::Scratch(buf::CORE) };\n    vec![core]\n}\n")
        got = self.select(cs, [cs[0]], [path], {path: (old, new)}, heavy={("receipts", "gdn::tests::slow_census")})
        self.assertEqual(got.tests, ["receipts=gdn::tests::served_mixed_steps_plan"])
        self.assertEqual(got.verus, [])
        # a crate whose whole suite runs gets no items; an edit producing no new variant selects nothing
        self.assertEqual(self.select(cs, [cs[0]], [path], {path: (old, new)}, whole={"receipts"}).tests, [])
        same = old.replace("vec![", "Vec::from([").replace(")]\n", ")])\n")
        self.assertEqual(self.select(cs, [cs[0]], [path], {path: (old, same)}).tests, [])

    def test_18539_a_changed_family_table_selects_catalog_op_bindings(self):
        contract = _tree("contract", "std/kernels/contract", [], {"src/lib.rs": "pub mod item;\n", "src/item.rs": ""})
        catalog = _tree("catalog", "std/kernels/catalog", ["contract"], {
            "src/lib.rs": "pub fn decls() {}\n#[test]\nfn decls_parse() {}\n",
            "tests/op_bindings.rs": "use contract::item::NodeRmsNormOp;\nmod check8;\n#[test]\n"
                                    "fn attention_core_controls() { let _ = NodeRmsNormOp { eps: 1 }; }\n",
            "tests/op_bindings/check8.rs": "use contract::item::FAMILIES;\n#[test]\n"
                                           "fn check8_accepts_every_rms_norm_op() {\n    assert!(FAMILIES.len() > 1);\n}\n"})
        cs = [contract, catalog]
        path = "coral/std/kernels/contract/src/item.rs"
        old = 'pub struct NodeRmsNormOp {\n    pub eps: u32,\n}\npub const FAMILIES: &[&str] = &["gemm"];\n'
        new = old.replace('&["gemm"]', '&["gemm", "rms_norm"]')
        got = self.select(cs, [contract], [path], {path: (old, new)})
        self.assertEqual(got.tests, ["catalog/op_bindings=check8::check8_accepts_every_rms_norm_op"])
        # a field added to the struct is a compile error at its literals (the dependents checks), not a test to run
        new = old.replace("pub eps: u32,", "pub eps: u32,\n    pub weight: u32,")
        self.assertEqual(self.select(cs, [contract], [path], {path: (old, new)}).tests, [])

    def test_verus_modules_come_from_contract_items_only(self):
        cs, old = self.iface_18514()
        new = old.replace("{ p.args }", "{ p.args.drop_first() }")
        path = "coral/std/engine/iface/src/codec.rs"
        self.assertEqual(self.select(cs, [cs[0]], [path], {path: (old, new)}, citems=[]).verus, [])
        self.assertEqual(self.select(cs, [cs[0]], [path], {path: (old, new)}, citems=["iface:args_of"]).verus,
                         ["items::pick_wired", "runner::mesh::peer_token", "runner::rank::pool_cover"])

    def test_an_added_variant_selects_the_modules_that_match_on_the_enum(self):
        spec = _tree("spec", "core/spec", ["vstd"], {"src/lib.rs": "pub mod role;\n", "src/role.rs": ""}, verify=True)
        user = _tree("user", "core/user", ["spec", "vstd"], {
            "src/lib.rs": "pub mod decode;\npub mod holds;\n",
            "src/decode.rs": "verus! {\nspec fn code(r: Role) -> nat { match r { Role::Read => 0, Role::Write => 1 } }"
                             "\n}\n",
            "src/holds.rs": "verus! {\nspec fn keep(r: Role) -> Role { r }\n}\n"}, verify=True)
        cs = [spec, user]
        path = "coral/core/spec/src/role.rs"
        old = "verus! {\npub enum Role {\n    Read,\n    Write,\n}\n}\n"
        new = "verus! {\npub enum Role {\n    Read,\n    Write,\n    Transient,\n}\n}\n"
        got = self.select(cs, [spec], [path], {path: (old, new)})
        self.assertEqual(got.verus, ["user::decode"])

    def test_module_map_follows_path_attributes_and_inline_modules(self):
        c = _tree("c", "x", [], {
            "src/lib.rs": "pub mod a;\nmod outer {\n    pub mod inner;\n}\n#[path = \"elsewhere/b_impl.rs\"]\nmod b;\n",
            "src/a.rs": "#[cfg(test)]\n#[path = \"a_tests.rs\"]\nmod tests;\nmod deep;\n",
            "src/a_tests.rs": "", "src/a/deep.rs": "", "src/outer/inner.rs": "", "src/elsewhere/b_impl.rs": "mod k;\n",
            "src/elsewhere/k.rs": "", "src/orphan.rs": "", "tests/t.rs": "mod helper;\n", "tests/t/helper.rs": ""})
        got = affected._module_map(c)
        self.assertEqual(got, {"src/lib.rs": ("c=", "", True), "src/a.rs": ("c=", "a", True),
                               "src/a_tests.rs": ("c=", "a::tests", False), "src/a/deep.rs": ("c=", "a::deep", True),
                               "src/outer/inner.rs": ("c=", "outer::inner", True),
                               "src/elsewhere/b_impl.rs": ("c=", "b", True), "src/elsewhere/k.rs": ("c=", "b::k", True),
                               "tests/t.rs": ("c/t=", "", False), "tests/t/helper.rs": ("c/t=", "helper", False)})

    def test_module_map_skips_a_mod_under_a_feature_the_build_leaves_off(self):
        c = _tree("c", "x", [], {"Cargo.toml": '[package]\nname = "c"\n[features]\ndefault = ["on"]\non = []\nhw = []\n',
                                 "src/lib.rs": '#[cfg(feature = "hw")]\nmod smoke;\n#[cfg(feature = "on")]\nmod kept;\n',
                                 "src/smoke.rs": "", "src/kept.rs": ""})
        self.assertEqual(sorted(affected._module_map(c)), ["src/kept.rs", "src/lib.rs"])

    def test_18588_a_verus_block_only_under_a_disabled_feature_selects_no_module(self):
        # The fixture's serve::gpu names the edited spec, but its only verus! block is an inline mod under a
        # non-default feature's #[cfg]: the bar's default build has no module gpu for Verus, so it is not selected.
        cs, old = self.iface_18514()
        gated = ('use iface::codec::args_of;\n#[cfg(feature = "hw-smoke")]\nmod smoke_pages {\n    verus! {\n'
                 '        proof fn smoke(p: Prog, l: Launch) ensures args_of(p, l).len() > 0 {}\n    }\n}\n'
                 'pub fn run() {}\n')
        tested = ('use iface::codec::args_of;\n#[cfg(test)]\nmod t {\n    verus! {\n'
                  '        proof fn t(p: Prog, l: Launch) ensures args_of(p, l).len() > 0 {}\n    }\n}\n')
        serve = _tree("serve", "std/engine/serve", ["iface", "vstd"], {
            "Cargo.toml": '[package]\nname = "serve"\n[features]\nhw-smoke = []\n',
            "src/lib.rs": "pub mod gpu;\npub mod unit;\n#[cfg(test)]\nmod only_tests;\n",
            "src/gpu.rs": gated, "src/unit.rs": tested,
            "src/only_tests.rs": "verus! {\nproof fn u(p: Prog, l: Launch) ensures args_of(p, l).len() > 0 {}\n}\n"},
            verify=True)
        new = old.replace("{ p.args }", "{ p.args.drop_first() }")
        path = "coral/std/engine/iface/src/codec.rs"
        got = self.select(cs + [serve], [cs[0]], [path], {path: (old, new)})
        self.assertFalse([m for m in got.verus + got.verus_left if m.startswith("serve::")], got.verus)
        # the control: with the feature on by default, gpu is a module of the build and is selected
        (serve["dir"] / "Cargo.toml").write_text('[package]\nname = "serve"\n[features]\ndefault = ["hw-smoke"]\n'
                                                 'hw-smoke = []\n')
        affected._MODULE_MAPS.clear()
        got = self.select(cs + [serve], [cs[0]], [path], {path: (old, new)})
        self.assertIn("serve::gpu", got.verus + got.verus_left)



def _asks(name: str, deps: str = "", verify: bool = True, more: str = "") -> str:
    """The manifest of an outside crate."""
    return (f'[package]\nname = "{name}"\n\n[dependencies]\nvstd = {{ workspace = true }}\n{deps}\n{more}\n'
            + "[package.metadata.verus]\nverify = true\n" * verify)


class OutsideCrates(unittest.TestCase):
    """external_verus_dirs=: the crates of tests/external that Verus has to prove again (outside_verus), by main() on a tree of its own.
    The workspace: `spec`, `session` on it, `sdk` on that, and `leaf`, on which `session` has tests alone."""

    WORKSPACE = {"core/spec": ("spec", [], []), "runtime/session": ("session", ["spec"], ["leaf"]),
                 "sdk": ("sdk", ["session"], []), "std/leaf": ("leaf", [], [])}
    OUTSIDE = {
        "claim": _asks("ext-claim", 'spec = { path = "CORAL_ROOT/core/spec" }'),
        # by another name, and through two crates
        "engine": _asks("ext-engine", 'coral = { package = "sdk", path = "CORAL_ROOT/sdk" }'),
        # on another outside crate alone, which has no proofs
        "mine/check": _asks("ext-check", 'ext-mine = { path = ".." }', more='[dev-dependencies]\nleaf = { path = "CORAL_ROOT/std/leaf" }'),
        "mine": _asks("ext-mine", 'spec = { path = "CORAL_ROOT/core/spec" }', verify=False),
        "run": _asks("ext-run", 'spec = { path = "CORAL_ROOT/core/spec" }', verify=False),
    }
    ALL = "ext-claim=tests/external/claim ext-engine=tests/external/engine ext-check=tests/external/mine/check"

    def ask(self, *edits: str, args: tuple[str, ...] = (), outside: dict[str, str] | None = None) -> dict[str, str]:
        """main()'s lines for a commit that edits these files of the workspace."""
        with tempfile.TemporaryDirectory() as t:
            repo, ws = Path(t).resolve(), Path(t).resolve() / "coral"
            files = {"Cargo.toml": "[workspace]\n", "tests/external/Cargo.toml": '[workspace]\nmembers = []\n[workspace.dependencies]\nvstd = "=1"\n',
                     "tests/external/planted-faults/PF-ext-claim.mut-x.toml": "", "tests/external/README.md": ""}
            files |= {f"{d}/src/lib.rs": "" for d in self.WORKSPACE}
            for d, m in {**self.OUTSIDE, **(outside or {})}.items():
                files |= {f"tests/external/{d}/Cargo.toml": m, f"tests/external/{d}/src/lib.rs": ""}
            for f, text in files.items():
                (ws / f).parent.mkdir(parents=True, exist_ok=True)
                (ws / f).write_text(text)
            g = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            for n in range(2):
                for f in edits if n else ():
                    self.assertIn(f, files)
                    (ws / f).write_text(files[f] + "\n# edited\n")
                subprocess.run([*g, "add", "-A"], check=True)
                subprocess.run([*g, "commit", "-qm", str(n), "--allow-empty"], check=True)
            cs = [{"name": n, "rel": d, "dir": ws / d, "deps": [*lib, *tests], "lib_deps": lib, "verify": True, "reads": ["tests/external"] if n == "leaf" else []}
                  for d, (n, lib, tests) in self.WORKSPACE.items()]
            out, cwd = io.StringIO(), os.getcwd()
            os.chdir(ws)
            try:
                with unittest.mock.patch.object(affected, "crates", lambda _ws, _meta=None: cs), contextlib.redirect_stdout(out), \
                        contextlib.redirect_stderr(io.StringIO()):
                    affected.main(["--workspace", str(ws), *(args or ("--base", "HEAD~1"))])
            finally:
                os.chdir(cwd)
            return dict(ln.split("=", 1) for ln in out.getvalue().splitlines() if "=" in ln)

    def named(self, *edits: str, **k) -> str:
        return self.ask(*edits, **k)["external_verus_dirs"]

    def test_a_change_of_the_spec_names_all_that_have_proofs(self):
        got = self.ask("core/spec/src/lib.rs")
        self.assertEqual(got["external_verus_dirs"], self.ALL)  # `ext-run` and `ext-mine` stand on it too and have no proofs
        self.assertNotIn("ext-", got["verus_dirs"] + got["packages"] + got["verus_packages"])  # no other line has them

    def test_a_change_names_those_alone_that_stand_on_it(self):
        self.assertEqual(self.named("runtime/session/src/lib.rs"), "ext-engine=tests/external/engine")
        self.assertEqual(self.named("std/leaf/src/lib.rs"), "")  # only tests build it: those of `session` and of `ext-check`

    def test_a_new_crate_is_found_without_a_list(self):
        new = {"new/deep": _asks("ext-new", "", more="[target.'cfg(unix)'.build-dependencies]\nleaf = { path = \"CORAL_ROOT/std/leaf\" }")}
        self.assertEqual(self.named("std/leaf/src/lib.rs", outside=new), "ext-new=tests/external/new/deep")
        new = {"new/deep": new["new/deep"].replace("verify = true", "verify = false")}
        self.assertEqual(self.named("std/leaf/src/lib.rs", outside=new), "")

    def test_a_change_of_an_outside_crate_names_it_and_what_stands_on_it(self):
        self.assertEqual(self.named("tests/external/mine/src/lib.rs"), "ext-check=tests/external/mine/check")
        self.assertEqual(self.named("tests/external/mine/check/src/lib.rs"), "ext-check=tests/external/mine/check")
        self.assertEqual(self.named("tests/external/Cargo.toml"), self.ALL)  # what all of them share
        self.assertEqual(self.named("tests/external/planted-faults/PF-ext-claim.mut-x.toml", "tests/external/README.md"), "")

    def test_one_that_leads_nowhere_or_cannot_be_read_is_always_named(self):
        for text in (_asks("lost", 'x = { path = "CORAL_ROOT/gone" }'), "[package\n"):
            self.assertEqual(self.named("std/leaf/src/lib.rs", outside={"lost": text}), "lost=tests/external/lost")

    def test_a_path_that_all_of_them_share_is_followed(self):
        shared = {".": '[workspace]\n[workspace.dependencies]\nvstd = "=1"\nleaf = { path = "CORAL_ROOT/std/leaf" }\n',
                  "by-name": _asks("ext-by-name", "leaf = { workspace = true }")}
        self.assertEqual(self.named("std/leaf/src/lib.rs", outside=shared), "ext-by-name=tests/external/by-name")

    def test_every_crate_asked_for_names_all(self):
        self.assertEqual(self.named(args=("--all",)), self.ALL)

    def test_the_line_is_absent_where_nobody_looked(self):
        """Absent and not empty: an empty one would read as "none"."""
        self.assertNotIn("external_verus_dirs", self.ask("core/spec/src/lib.rs", args=("--base", "HEAD~1", "--edited")))
        with unittest.mock.patch.dict(sys.modules, {"tomllib": None}):  # Python 3.10
            self.assertNotIn("external_verus_dirs", self.ask("core/spec/src/lib.rs"))

    def test_the_trees_own_outside_crates(self):
        """The manifests that this repository has: each path in them leads to a folder with a crate, and a good part has proofs."""
        ws = Path(__file__).resolve().parent.parent
        got = affected.outside_crates(ws)
        self.assertEqual([(c["name"], d) for c in got for d in c["stands"] if not (ws / d / "Cargo.toml").is_file()], [])
        asks = [f for f in (ws / "tests/external").rglob("Cargo.toml") if "verify = true" in f.read_text(encoding="utf-8")]
        self.assertEqual(sum(c["verify"] for c in got), len(asks))
        self.assertGreater(len(asks), 5)


class NewlyVerified(unittest.TestCase):
    def test_the_verified_users_of_a_crate_that_becomes_verified(self):
        """An impl of coral-driver-ffi outside `verus!` is refused only where a crate that asks its trait is judged in the same run."""
        with tempfile.TemporaryDirectory() as t:
            crate = lambda name, deps, verify=True: {"name": name, "rel": name, "dir": Path(t), "deps": ["vstd", *deps], "lib_deps": ["vstd", *deps], "verify": verify}  # noqa: E731
            ws = [crate("ffi", []), crate("simt", ["ffi"]), crate("plain", ["ffi"], False), crate("far", ["simt"]), {**crate("by_tests", ["ffi"]), "lib_deps": ["vstd"]}]
            plain, judged = '[package]\nname = "ffi"\n', '[package]\nname = "ffi"\n[package.metadata.verus]\nverify = true\n'
            ask = lambda before, changed=("coral/ffi/Cargo.toml",): affected.newly_verified_users(ws, "coral", list(changed), lambda p: (before, judged))  # noqa: E731
            self.assertEqual(ask(plain), ["simt"])
            self.assertEqual(ask(None), ["simt"])  # a new crate
            self.assertEqual((ask(judged), ask(plain, ["coral/ffi/src/lib.rs"])), ([], []))  # controls: it was one before; its manifest is not edited


class CardRows(unittest.TestCase):
    """A request that takes a row out of a card's lists runs the plan tests of that card before its merge."""
    AT = "coral/std/kernels/h100/"

    def gone(self, **files):
        return affected.gone_card_rows({self.AT + p.replace("__", "/").replace("_rs", ".rs").replace("_txt", ".txt"): v for p, v in files.items()})

    def test_what_left_is_named(self):
        old = 'entries_of!(\n    sorted_experts, [3, None, "sorted_experts_512"; 5, None, "sorted_experts_2048"]\n);\n'
        self.assertEqual(self.gone(src__catalog_rs=(old, old.replace('; 5, None, "sorted_experts_2048"', ""))), {"h100": ["sorted_experts_2048"]})
        self.assertEqual(self.gone(builds_txt=("nccl_all_gather_w2_vh9_f32 2\nact8_rm 1\n", "act8_rm 1\n")), {"h100": ["nccl_all_gather_w2_vh9_f32"]})
        self.assertEqual(self.gone(src__contracts__rows__experts_rs=("pub fn few_rows_experts() {}\n", None)), {"h100": ["few_rows_experts"]})  # the file goes

    def test_controls_nothing_left(self):
        row = 'const A: &str = "folded_experts";\n'
        digest = '    ("act8_rm", "%s"),\n'
        for files in (dict(src__catalog_rs=("", row)),  # one more
                      dict(src__catalog_rs=(row, ""), src__places_rs=("", row)),  # moved to another list of the card
                      dict(src__catalog_rs=("// folded_experts was\n// \"it_is_gone\"\n" + row, row)),
                      dict(src__launch_digests_rs=(digest % ("0a" * 32), digest % ("0b" * 32)))):  # the same build, made anew
            self.assertEqual(self.gone(**files), {}, files)
        moved = {"coral/std/kernels/h100/src/a.rs": (row, ""), "coral/std/kernels/mi210/src/a.rs": ("", row)}
        self.assertEqual(affected.gone_card_rows(moved), {"h100": ["folded_experts"]})  # another card's list is no place for it
        for path in ("coral/std/kernels/h100/tests/declared.rs", "coral/std/kernels/h100/README.md", "coral/std/kernels/host/src/a.rs", "coral/std/kernels/h100/kernels/nccl/build.txt"):
            self.assertEqual(affected.gone_card_rows({path: (row, "")}), {}, path)

    def test_the_programs_are_the_quick_ones_that_name_the_card(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "coral/tests/plans"
            (d / "tests/pieces").mkdir(parents=True)
            (d / "src").mkdir()
            (d / "src/lib.rs").write_text("")
            (d / "Cargo.toml").write_text('[package]\nname = "coral-test-plans"\n')
            case = "#[test]\nfn every_class() {}\n"
            for name, text in (("quick", "// H100\n"), ("slow", "// sm_90a\n"), ("no_time", "// h100\n"), ("other_card", "// gfx90a\n")):
                (d / f"tests/{name}.rs").write_text(text + case)
            (d / "tests/pieces/main.rs").write_text("mod part;\n" + case)
            (d / "tests/pieces/part.rs").write_text("// H100\n#[test]\nfn a_part() {}\n")
            costs = Path(t) / "costs.tsv"
            costs.write_text("".join(f"bin\tcoral-test-plans\t{n}\t{s}\t9\n" for n, s in (("quick", 2.0), ("pieces", 5.4), ("slow", 15.1), ("other_card", 1.0))))
            self.assertEqual(affected.card_programs(d, ["h100"], costs), (["quick", "pieces"], ["no_time", "slow"]))
            with unittest.mock.patch.object(affected, "CARD_PROGRAMS_S", 6.0):  # no room for both: the quickest
                self.assertEqual(affected.card_programs(d, ["h100"], costs), (["quick"], ["no_time", "pieces", "slow"]))
            path, crate = self.AT + "builds.txt", [{"name": "coral-test-plans", "dir": str(d)}]
            ask = lambda new, changed: affected.card_row_tests(crate, changed, lambda ps: {p: ("a_build 1\nanother 1\n", new) for p in ps}, costs)  # noqa: E731
            with contextlib.redirect_stderr(io.StringIO()) as said:
                self.assertEqual(sorted(ask("another 1\n", [path, "coral/x.rs"])), ["coral-test-plans/pieces=every_class", "coral-test-plans/pieces=part::a_part", "coral-test-plans/quick=every_class"])
                self.assertIn("(h100: a_build): 2 plan-test programs of that card run here, 2 are main's: no_time slow", said.getvalue())
                self.assertEqual((ask("a_build 1\nanother 1\nthird 1\n", [path]), ask("another 1\n", ["coral/x.rs"])), ([], []))  # controls: no row left, no list edited


if __name__ == "__main__":
    unittest.main(verbosity=2)
