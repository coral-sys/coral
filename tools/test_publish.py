#!/usr/bin/env python3
"""Negative controls for tools/publish.py's metadata check. The real coral must pass; a copy with one planted
defect must fail naming that crate and defect, and nothing else.

Run: python3 coral/tools/test_publish.py   (needs cargo; no network; test_publish_doc.py has the --doc controls)
"""
# The tree files the metadata check reads (tools/bar.sh runs this suite when a diff touches one):
# bar-reads-from: coral/tools/publish.py --inputs

from __future__ import annotations

import contextlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hygiene  # noqa: E402
import publish  # noqa: E402

WS = HERE.parent


def cargo_license(toml: Path) -> str:
    """The `license = "..."` value a Cargo manifest declares (the controls plant against it, not a copy of it)."""
    m = re.search(r'^license = "([^"]*)"$', toml.read_text(), re.M)
    assert m, toml
    return m.group(1)


def git(tree: Path, *args: str) -> None:
    """git in the copy's own repository, with no hook, identity or GIT_* setting of the caller's, and no automatic gc:
    the first commit writes about 12,000 loose objects, over gc.auto's default, and a gc it detaches would still be
    writing .git when tearDownClass removes the copy ("Directory not empty")."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "gc.auto=0", "-c", "user.name=t", "-c", "user.email=t@t",
                    "-c", "commit.gpgsign=false", *args], cwd=tree, env=env, check=True, capture_output=True)


class Tree(unittest.TestCase):
    # One copy of the tree for the whole class, put back before each test by its own git repository (reset and clean,
    # about 0.1 s) instead of a fresh copy per test (about 1 s each, of 165 MB and 12,000 files, which was most of the
    # suite's time on the build pool).
    @classmethod
    def setUpClass(cls):
        cls._tree = tempfile.TemporaryDirectory()
        tree = Path(cls._tree.name)
        # coral/, with the license texts the crates link to (copytree copies a link's content).
        shutil.copytree(WS, tree / "coral", ignore=shutil.ignore_patterns("target", ".git", "__pycache__", ".verus-lint"))
        # But for the links that the check looks for: a WHOLE crate has what it reads outside its folder through links.
        for link in sorted(x for d in cls.WHOLE for x in (WS / d).rglob("*") if x.is_symlink() and not x.name.startswith("LICENSE")):
            at = tree / "coral" / link.relative_to(WS)
            shutil.rmtree(at) if at.is_dir() else at.unlink()
            at.symlink_to(os.readlink(link))
        # The llm-eq CI image's Verus pin beside coral/, which must name coral's Verus release.
        (tree / "ci/verus-oracle").mkdir(parents=True)
        cls.plant_crates(tree / "coral")
        if hygiene.alone(WS):  # the public repository: the pins make up the image's file, and the readmes get their markers back, as llm-eq has them
            pin, dev = publish.pins(WS)[0], (WS / ".devcontainer/Dockerfile").read_text()
            (tree / "ci/verus-oracle/Dockerfile").write_text(f"ENV VERUS_RELEASE={pin['verus_release']}\nENV VERUS_X86_LINUX_SHA256={publish.VERUS_SHA256.search(dev)[1]}\n")
            publish.write_pins(publish.metadata(tree / "coral"))
        else:
            shutil.copy(WS.parent / "ci/verus-oracle/Dockerfile", tree / "ci/verus-oracle/Dockerfile")
        git(tree, "init", "-q")
        git(tree, "add", "-A", "-f", ".")  # -f: a file coral's .gitignore names (an untracked Cargo.lock) is put back too
        git(tree, "commit", "-q", "--no-verify", "-m", "pristine")

    # Two crates the controls edit, so no control depends on a real crate's manifest: a published library with a guarded
    # planted control and a path dependency, and an unpublished user of it.
    PLAN, SERVER, BOOT, OPENAI = "plan/schema", "server/command", "server/startup", "server/frontends/openai"
    WHOLE = (PLAN, SERVER, BOOT, OPENAI)  # those of publish.WHOLE that read a folder outside
    LIB, LIB_NAME = "std/planted/lib", "coral-planted-lib"
    USER, USER_NAME = "std/planted/user", "coral-planted-user"
    CONTAINERS = 'coral-collections = { path = "../../../support/collections", version = "0.1.0" }'  # the library's line on support/collections
    GUARD = ("#[cfg(not(coral_mutant_check))]\n#[cfg(all(feature = \"mutant\", not(verus_keep_ghost)))]\n"
             "::core::compile_error!(\"planted controls: build them only with `cargo verus`\");\n")

    @classmethod
    def plant_crates(cls, root: Path) -> None:
        lint = "[lints]\nworkspace = true\n\n[package.metadata.docs.rs]\nall-features = false\n"
        for d, name, publish_it, deps in (
                (cls.LIB, cls.LIB_NAME, True, f"vstd.workspace = true\n{cls.CONTAINERS}\n"),
                (cls.USER, cls.USER_NAME, False, f'{cls.LIB_NAME} = {{ path = "../lib", version = "0.1.0" }}\n')):
            (root / d / "src").mkdir(parents=True)
            (root / d / "src/lib.rs").write_text("//! Planted.\n#![forbid(unsafe_code)]\n" + cls.GUARD)
            (root / d / "Cargo.toml").write_text(
                f'[package]\nname = "{name}"\nversion.workspace = true\nedition.workspace = true\n'
                f'publish = {str(publish_it).lower()}\nlicense.workspace = true\nrepository.workspace = true\n'
                'homepage.workspace = true\nreadme = "README.md"\nkeywords.workspace = true\n'
                'categories = ["development-tools"]\n'
                f'description = "Planted."\n\n[lib]\npath = "src/lib.rs"\n\n[dependencies]\n{deps}\n[features]\nmutant = []\n\n{lint}')
            (root / d / "README.md").write_text(f"# {name}\n\n{publish.PINS_MARKER}\n")
            shutil.copy(root / "LICENSE", root / d / "LICENSE")

    @classmethod
    def tearDownClass(cls):
        cls._tree.cleanup()

    def setUp(self):
        tree = Path(self._tree.name)
        git(tree, "reset", "-q", "--hard")
        git(tree, "clean", "-q", "-ffdx")
        self._tmp = tempfile.TemporaryDirectory()  # this test's own scratch (target directories)
        self.root = tree / "coral"
        self.docker = tree / "ci/verus-oracle/Dockerfile"

    def tearDown(self):
        self._tmp.cleanup()

    # A publishable crate that vendors third-party files (no real one does): its UPSTREAM.toml names one file per SPDX
    # term below, and its Cargo.toml declares them all, so the license controls plant against a clean crate.
    VENDOR = "std/kernels/planted-vendor"
    VENDOR_NAME = "coral-planted-vendor"
    VENDOR_TERMS = ("Apache-2.0", "BSD-3-Clause", "Apache-2.0 WITH LLVM-exception")

    def plant_vendoring_crate(self) -> Path:
        d = self.root / self.VENDOR
        (d / "src").mkdir(parents=True)
        (d / "src/lib.rs").write_text("//! Planted.\n")
        lic = " AND ".join(("MIT",) + self.VENDOR_TERMS)
        (d / "Cargo.toml").write_text(
            f'[package]\nname = "{self.VENDOR_NAME}"\nversion.workspace = true\nedition.workspace = true\n'
            f'publish = true\nlicense = "{lic}"\nrepository.workspace = true\nhomepage.workspace = true\n'
            'readme = "README.md"\nkeywords.workspace = true\ncategories.workspace = true\n'
            'description = "Planted: vendors third-party files."\n\n[lib]\npath = "src/lib.rs"\n\n'
            "[package.metadata.docs.rs]\nall-features = false\n")
        (d / "README.md").write_text(f"# {self.VENDOR_NAME}\n\n{publish.PINS_MARKER}\n")
        (d / "vendor").mkdir()
        (d / "vendor/UPSTREAM.toml").write_text("".join(
            f'[[file]]\npath = "f{i}.h"\nlicense = "{t}"\n\n' for i, t in enumerate(self.VENDOR_TERMS)))
        shutil.copy(self.root / "LICENSE", d / "LICENSE")
        (d / "LICENSES").mkdir()
        for spdx in sorted(publish.third_party_licenses(d)):
            shutil.copy(self.root / "LICENSES" / f"{spdx}.txt", d / "LICENSES" / f"{spdx}.txt")
        self.edit("Cargo.toml", "members = [\n", f'members = [\n    "{self.VENDOR}",\n')
        return d

    def edit(self, rel: str, old: str, new: str) -> None:
        p = self.root / rel
        t = p.read_text()
        self.assertIn(old, t, rel)
        p.write_text(t.replace(old, new, 1))

    def findings(self) -> list[str]:
        return publish.check(publish.metadata(self.root))[0]

    def only(self, needle: str) -> None:
        errs = self.findings()
        self.assertEqual(len(errs), 1, "\n".join(errs))
        self.assertIn(needle, errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")


class Publish(Tree):
    def test_clean_tree_passes(self):
        errs, pub = publish.check(publish.metadata(self.root))
        self.assertEqual(errs, [])
        for n in ("coral-collections", "coral-kernel-manifest", "coral-tcb", "coral-planted-lib", "cargo-coral"):
            self.assertIn(n, pub)
        self.assertNotIn("coral-planted-user", pub)

    def test_inputs_name_what_the_check_reads(self):  # tools/bar.sh runs this suite on these paths (bar-reads-from)
        meta = publish.metadata(self.root)
        got = publish.inputs(meta)
        for rel in ("coral/Cargo.toml", "coral/LICENSES/", "coral/rust-toolchain.toml",
                    "coral/tools/lint-tools.env", "coral/.devcontainer/Dockerfile", "ci/verus-oracle/Dockerfile", "coral/tools/publish.py",
                    "coral/std/kernels/manifest/Cargo.toml", "coral/support/collections/README.md", "coral/support/collections/LICENSE",
                    "coral/std/planted/lib/src/lib.rs", "coral/std/planted/user/src/lib.rs"):
            self.assertIn(rel, got)
        members = set(meta["workspace_members"])
        for p in meta["packages"]:
            if p["id"] in members:
                self.assertIn(os.path.relpath(p["manifest_path"], self.root.parent), got)
        # The whole folder of each crate whose archive has to be whole, and what its links lead to.
        whole = sorted(os.path.relpath(Path(p["manifest_path"]).parent, self.root.parent) + "/" for p in meta["packages"] if p["name"] in publish.WHOLE)
        self.assertEqual(len(whole), len(publish.WHOLE))
        self.assertIn("coral/std/models/configs/llama31_8b.config.json", got)
        # negative control: no source tree beyond those and the library roots (any other directory entry is a LICENSES/ directory)
        self.assertEqual([g for g in got if g.endswith("/") and not g.endswith("/LICENSES/")], whole)
        self.assertNotIn("coral/support/collections/src/grid.rs", got)
        print(f"  [{self._testMethodName}] {len(got)} paths, {sum(g.endswith('Cargo.toml') for g in got)} manifests")

    def test_host_only_crate_reached_from_core(self):  # negative control for host_only_errors
        # Named by a Core crate itself, and reached through another crate.
        self.edit("std/planted/lib/Cargo.toml", self.CONTAINERS, self.CONTAINERS + "\nserde.workspace = true")
        self.edit("plan/ir/Cargo.toml", "[dependencies]\n", '[dependencies]\ncoral-planted-lib = { path = "../../std/planted/lib", version = "0.1.0" }\n')
        self.edit("support/collections/Cargo.toml", "[dependencies]\n", "[dependencies]\nserde_json.workspace = true\n")
        host = [e for e in self.findings() if "reaches host-only" in e]
        for chain in ("coral-collections (support/) reaches host-only serde_json (coral-collections -> serde_json)",
                      "coral-plan-ir (plan/) reaches host-only serde (coral-plan-ir -> coral-planted-lib -> serde)"):
            self.assertIn(f"{chain}: host-side tooling stays out of Core", host)
        print(f"  [{self._testMethodName}] rejected as expected: {host[0]}")

    def test_path_dependency_without_version(self):
        self.edit("std/planted/lib/Cargo.toml", self.CONTAINERS, 'coral-collections = { path = "../../../support/collections" }')
        errs = self.findings()
        self.assertTrue(errs and all("`coral-collections` has a path but no version" in e for e in errs), errs)
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_dependency_on_an_unpublishable_crate(self):
        self.edit("std/planted/lib/Cargo.toml", "vstd.workspace = true\n",
                  'vstd.workspace = true\ncoral-ffi-fakes = { path = "../../../tests/ffi-fakes", version = "0.1.0" }\n')
        errs = self.findings()
        self.assertTrue(errs and all(e.startswith("coral-planted-lib: normal dependency `coral-ffi-fakes`")
                                     for e in errs), errs)
        self.assertIn("coral-planted-lib: normal dependency `coral-ffi-fakes` is not publishable (no `publish = true`)",
                      errs)
        print(f"  [{self._testMethodName}] rejected as expected: {errs[-1]}")

    def test_a_crate_that_a_facade_needs_is_not_marked(self):  # negative control for facade_errors
        # Two unmarked crates on one way, the first behind a feature. Each is named, not only the one next to a published crate.
        self.edit("std/planted/lib/Cargo.toml", self.CONTAINERS, 'coral-op-hyper-connections = { path = "../../ops/hyper-connections", version = "0.1.0", optional = true }')
        with mock.patch.object(publish, "FACADES", (self.LIB_NAME,)):
            self.assertEqual(self.findings(), [])
            for d in ("hyper-connections", "shaped"):
                self.edit(f"std/ops/{d}/Cargo.toml", "publish = true", "publish = false")
            errs = [e for e in self.findings() if "the facade" in e]
            way = f"{self.LIB_NAME} -> coral-op-hyper-connections"
            self.assertEqual(errs, [f"{n}: the facade {self.LIB_NAME} needs it ({w}) and it is not publishable (no `publish = true`)"
                                    for n, w in (("coral-op-hyper-connections", way), ("coral-op-shaped", f"{way} -> coral-op-shaped"))])
            # The bar asks the edited crate alone: it is refused there by its own name.
            rc, said = self.run_main("--findings-for", "coral-op-shaped")
            self.assertEqual((rc, said.count("publish: coral-op-shaped: the facade")), (1, 1), said)
        print(f"  [{self._testMethodName}] rejected as expected: {errs[-1]}")

    def test_path_only_dev_dependency_on_an_unpublished_crate_passes(self):
        # cargo package drops a dev-dependency without a version (the FFI crates' tests/ffi-fakes is one).
        self.edit("std/planted/lib/Cargo.toml", self.CONTAINERS + "\n",
                  self.CONTAINERS + '\n\n[dev-dependencies]\ncoral-ffi-fakes = { path = "../../../tests/ffi-fakes" }\n')
        self.assertEqual(self.findings(), [])

    def test_versioned_dev_dependency_on_an_unpublished_crate(self):
        # With a version, cargo package keeps the dev-dependency and crates.io cannot resolve it.
        self.edit("std/planted/lib/Cargo.toml", self.CONTAINERS + "\n", self.CONTAINERS +
                  '\n\n[dev-dependencies]\ncoral-ffi-fakes = { path = "../../../tests/ffi-fakes", version = "0.1.0" }\n')
        self.only("coral-planted-lib: dev dependency `coral-ffi-fakes` is not publishable (no `publish = true`)")

    def test_vstd_without_version(self):
        self.edit("Cargo.toml", self.vstd(), 'vstd = "*"')
        errs = self.findings()
        self.assertTrue(errs and all("`vstd` has no version" in e or e.startswith("pins: ") for e in errs) and "`vstd` has no version" in " ".join(errs), errs)
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_missing_crates_io_metadata(self):
        self.edit("std/planted/lib/Cargo.toml", 'categories = ["development-tools"]\n', "")
        self.only("coral-planted-lib: no `categories`")

    def test_missing_readme_file(self):
        (self.root / "std/kernels/manifest/README.md").unlink()
        self.only("coral-kernel-manifest: readme `README.md` does not exist")

    def test_missing_license(self):
        (self.root / "std/kernels/manifest/LICENSE").unlink()
        self.only("coral-kernel-manifest: no `LICENSE`")

    def test_license_with_other_text(self):
        (self.root / "std/planted/lib/LICENSE").write_text("All rights reserved.\n")
        self.only("coral-planted-lib: `LICENSE` differs from coral/LICENSE")

    def test_planted_vendoring_crate_passes(self):  # the controls below plant against it
        self.plant_vendoring_crate()
        self.assertEqual(self.findings(), [])
        self.assertIn(self.VENDOR_NAME, publish.check(publish.metadata(self.root))[1])  # the check read it

    def test_missing_third_party_license_text(self):
        d = self.plant_vendoring_crate()
        (d / "LICENSES/Apache-2.0.txt").unlink()
        self.only(f"{self.VENDOR_NAME}: no `LICENSES/Apache-2.0.txt`")

    def test_new_vendored_license_needs_its_text(self):
        d = self.plant_vendoring_crate()
        up = d / "vendor/UPSTREAM.toml"
        up.write_text(up.read_text().replace('license = "Apache-2.0"', 'license = "Apache-2.0 AND Zlib"', 1))
        cur = cargo_license(d / "Cargo.toml")
        self.edit(f"{self.VENDOR}/Cargo.toml", f'license = "{cur}"', f'license = "{cur} AND Zlib"')
        self.only(f"{self.VENDOR_NAME}: needs `LICENSES/Zlib.txt`, but coral/LICENSES/Zlib.txt does not exist")

    def test_link_creates_missing_license_files(self):
        d = self.plant_vendoring_crate()
        (self.root / "std/kernels/manifest/LICENSE").unlink()
        shutil.rmtree(d / "LICENSES")
        meta = publish.metadata(self.root)
        self.assertEqual(publish.link(meta), 4)  # the manifest crate's LICENSE and the three texts the vendored files name
        self.assertTrue((self.root / "std/kernels/manifest/LICENSE").is_symlink())
        self.assertEqual(publish.check(meta)[0], [])

    def test_missing_docs_rs_table(self):
        self.edit("std/planted/lib/Cargo.toml", "\n[package.metadata.docs.rs]\nall-features = false\n", "")
        self.only("coral-planted-lib: no `[package.metadata.docs.rs]` table")

    def test_docs_rs_all_features(self):  # docs.rs would build the planted controls (or fail on their guard)
        self.edit("std/planted/lib/Cargo.toml", "[package.metadata.docs.rs]\nall-features = false",
                  "[package.metadata.docs.rs]\nall-features = true")
        self.only("coral-planted-lib: `[package.metadata.docs.rs]` must set `all-features = false`")

    def test_docs_rs_names_the_switch(self):
        self.edit("std/planted/lib/Cargo.toml", "[package.metadata.docs.rs]\nall-features = false",
                  '[package.metadata.docs.rs]\nall-features = false\nfeatures = ["mutant"]')
        self.only("coral-planted-lib: `[package.metadata.docs.rs]` enables `mutant`")

    def test_test_support_strips_to_nothing_and_keeps_the_rest(self):
        """without_test_support removes the definition (one line or several), a forwarding feature's item and every
        dependency's request, and nothing else."""
        text = ('[dependencies]\nx = { workspace = true, features = ["std", "test-support"] }\n\n'
                '[dev-dependencies]\ny = { workspace = true, features = ["test-support"] }\n\n'
                '[features]\n# Test only.\ntest-support = [\n  "x/test-support",\n  "y/test-support",\n]\n'
                'mutant = []\nfast = ["x/fast"]\n')
        got = publish.without_test_support(text)
        self.assertEqual(publish.test_support_left(publish.tomllib.loads(text)),
                         ["features.test-support", "dependencies.x", "dev-dependencies.y"])
        self.assertEqual(publish.test_support_left(publish.tomllib.loads(got)), [])
        self.assertIn('x = { workspace = true, features = ["std"] }', got)
        self.assertIn('y = { workspace = true, features = [] }', got)
        self.assertIn('mutant = []\nfast = ["x/fast"]\n', got)

    def test_test_support_the_strip_cannot_remove_is_refused(self):
        # A definition with a trailing comment is not the one-line shape the strip removes, so --package would
        # publish it: the metadata check refuses the crate before any packaging.
        self.edit("std/planted/lib/Cargo.toml", "\nmutant = []\n", "\nmutant = []\ntest-support = [] # planted\n")
        self.only("coral-planted-lib: its manifest without `test-support` still names it (features.test-support)")

    def test_archive_naming_test_support_is_refused(self):
        """archive_errors on hand-made .crate files: a packaged manifest that defines `test-support`, one whose
        dependency requests it, and a clean one."""
        meta = publish.metadata(self.root)
        target = Path(self._tmp.name) / "target"
        meta["target_directory"] = str(target)
        (target / "package").mkdir(parents=True)
        pkgs = {p["name"]: p for p in meta["packages"]}
        block = publish.pins_block(self.root, publish.pins(self.root)[0]).encode()

        def crate(name: str, rel: str, manifest: bytes) -> None:
            base = f"{name}-{pkgs[name]['version']}"
            files = {"LICENSE": (self.root / "LICENSE").read_bytes(), "README.md": block, rel: manifest}
            with tarfile.open(target / "package" / f"{base}.crate", "w:gz") as tar:
                for r, data in files.items():
                    info = tarfile.TarInfo(f"{base}/{r}")
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))

        crate("coral-planted-lib", "Cargo.toml", b'[features]\nmutant = []\n')
        crate("coral-collections", "Cargo.toml", b'[features]\ntest-support = []\n')
        crate("coral-driver-cuda", "Cargo.toml.orig",
              b'[dev-dependencies.coral-collections]\nversion = "0.1.0"\nfeatures = ["test-support"]\n')
        errs = publish.archive_errors(meta, ["coral-planted-lib", "coral-collections", "coral-driver-cuda"])
        self.assertEqual(len(errs), 2, errs)
        self.assertIn("coral-collections: the packaged coral-collections-0.1.0.crate's `Cargo.toml` names "
                      "`test-support` (features.test-support)", errs[0])
        self.assertIn("coral-driver-cuda: the packaged coral-driver-cuda-0.1.0.crate's `Cargo.toml.orig` names "
                      "`test-support` (dev-dependencies.coral-collections)", errs[1])

    def test_readme_without_toolchain_marker(self):
        self.edit("std/planted/lib/README.md", publish.PINS_MARKER + "\n", "")
        self.only("coral-planted-lib: readme std/planted/lib/README.md needs the toolchain marker on a line of its own, once")

    def test_crate_readme_shadowing_the_workspace_readme_is_the_one_checked(self):  # what cargo actually packages
        self.edit("std/drivers/cuda/README.md", publish.PINS_MARKER + "\n", "")
        self.only("coral-driver-cuda: readme std/drivers/cuda/README.md needs the toolchain marker")

    def test_workspace_readme_declared_beside_a_crate_readme_is_refused(self):  # the declaration must be what ships
        self.edit("std/drivers/cuda/Cargo.toml", 'readme = "README.md"', "readme.workspace = true")
        self.only("coral-driver-cuda: std/drivers/cuda/Cargo.toml says `readme.workspace = true` but the crate has its own "
                  "README.md")

    def test_readme_with_two_toolchain_markers(self):
        self.edit("std/planted/lib/README.md", publish.PINS_MARKER, publish.PINS_MARKER + "\n\n" + publish.PINS_MARKER)
        self.only("coral-planted-lib: readme std/planted/lib/README.md needs the toolchain marker on a line of its own, once")

    def test_marker_inside_a_line_does_not_count(self):
        self.edit("std/planted/lib/README.md", publish.PINS_MARKER, "See " + publish.PINS_MARKER)
        self.only("coral-planted-lib: readme std/planted/lib/README.md needs the toolchain marker on a line of its own, once")

    def test_committed_toolchain_block_is_refused(self):  # a generated table stands in the file where the marker belongs
        ws = self.root
        with self.assertRaisesRegex(SystemExit, "for a tree of coral/ alone"):
            publish.fill(ws)
        block = publish.pins_block(ws, publish.pins(ws)[0])
        self.edit("support/sha256/README.md", publish.PINS_MARKER, block)
        self.only("coral-tcb: readme support/sha256/README.md commits the toolchain block")
        meta = publish.metadata(self.root)  # --pins puts the marker back
        self.assertEqual(publish.write_pins(meta), 1)
        self.assertEqual(self.findings(), [])

    def test_who_packages_is_told_what_the_gpus_compared(self):
        import replay_sources  # noqa: PLC0415
        ws = self.root if hygiene.alone(WS) else WS  # the record is read of git with coral/ in it: the test's own tree has that everywhere
        with mock.patch.object(hygiene, "alone", lambda ws: True), mock.patch.object(replay_sources, "coverage", side_effect=AssertionError):
            self.assertEqual(publish.gpu_coverage(ws), (0, ["publish: GPU comparison, no check: not read in a tree of coral/ alone; release/replays holds its lists"]))
        rc, lines = publish.gpu_coverage(ws)  # as it is
        self.assertEqual((rc, len(lines)), (0, len(list((ws / "release/replays").glob("*/vendor.toml")))))
        for line in lines:
            self.assertRegex(line, r"^publish: GPU comparison, no check: \w+: ")
            self.assertRegex(line, r"not compared on this GPU$|no other part of this version was tried on this GPU by it$")
        with mock.patch.object(replay_sources, "coverage", side_effect=replay_sources.Unreadable("one-gpu.txt: a line of another form")):
            self.assertEqual(publish.gpu_coverage(ws), (1, ["publish: what the GPUs compared cannot be read:\none-gpu.txt: a line of another form"]))
        self.assertEqual(publish.gpu_coverage(ws / "tools"), (0, []))  # a workspace that is not Coral's

    def test_a_tree_of_coral_alone_holds_its_generated_tables(self):
        """Filled they pass and filling again changes nothing; one that another pin makes untrue is refused, and filling cures it."""
        shutil.rmtree(self.root.parent / "ci")
        front = (self.root / "README.md").read_bytes()
        filled = publish.fill(self.root)
        self.assertNotIn("README.md", filled)  # the front page is the same text here and in public
        self.assertEqual((self.root / "README.md").read_bytes(), front)
        self.assertIn("THIRD_PARTY.md", filled)
        self.assertIn("support/sha256/README.md", filled)
        texts = {p: (self.root / p).read_text() for p in filled}
        for p, text in texts.items():
            for marker in (publish.PINS_MARKER, hygiene.THIRD_PARTY_MARKER):
                self.assertNotIn(marker, text, p)
        self.assertEqual(self.findings(), [])
        self.assertEqual((publish.fill(self.root), {p: (self.root / p).read_text() for p in filled}), (filled, texts))
        self.edit("support/sha256/README.md", "| Rust | `", "| Rust | `9")
        self.only("coral-tcb: readme support/sha256/README.md has another toolchain block than the pin files give")
        publish.fill(self.root)
        self.assertEqual({p: (self.root / p).read_text() for p in filled}, texts)

    def test_pin_bump_needs_no_readme_change(self):  # the point of the marker: no committed readme goes stale
        self.edit("rust-toolchain.toml", 'channel = "', 'channel = "9')
        env = self.root / "tools/lint-tools.env"
        t, n = re.subn(r"^VERUS_LINT_REV=[0-9a-f]{40}\s*#.*$", "VERUS_LINT_REV=" + "1" * 40 + "  # v99.0.0",
                       env.read_text(), count=1, flags=re.M)
        self.assertEqual(n, 1)
        env.write_text(t)
        self.assertEqual(self.findings(), [])
        texts, errs = publish.injected_readmes(publish.metadata(self.root))
        self.assertEqual(errs, [])
        cli = texts[(self.root / "tools/cli/README.md").resolve()]
        self.assertIn("| verus-lint-ast | `99.0.0`, commit `" + "1" * 40 + "`", cli)
        self.assertIn("| Rust | `9", cli)
        self.assertNotIn(publish.PINS_MARKER, cli)

    def test_nothing_is_put_into_the_front_page(self):  # not even where its text has the marker
        (self.root / "README.md").write_text(f"# x\n\n{publish.PINS_MARKER}\n")
        texts, errs = publish.injected_readmes(publish.metadata(self.root))
        self.assertEqual(errs, [])
        self.assertIn((self.root / "tools/cli/README.md").resolve(), texts)
        self.assertNotIn((self.root / "README.md").resolve(), texts)

    def test_injection_refuses_a_readme_without_the_marker(self):  # what --package and the release export ship
        self.edit("std/planted/lib/README.md", publish.PINS_MARKER + "\n", "")
        texts, errs = publish.injected_readmes(publish.metadata(self.root))
        self.assertEqual(errs, ["coral-planted-lib: readme README.md has no toolchain marker line to put the toolchain block in"])
        print(f"  [{self._testMethodName}] refused as expected: {errs[0]}")

    def test_injection_refuses_a_pin_file_error(self):
        (self.root / "rust-toolchain.toml").unlink()
        texts, errs = publish.injected_readmes(publish.metadata(self.root))
        self.assertEqual((texts, errs), ({}, ["pins: no `[toolchain] channel` in coral/rust-toolchain.toml"]))
        print(f"  [{self._testMethodName}] refused as expected: {errs[0]}")

    def test_lint_tool_rev_without_its_version(self):  # a tool bump that drops the version comment
        env = self.root / "tools/lint-tools.env"
        t, n = re.subn(r"^(VERUS_LINT_REV=[0-9a-f]{40})\s*#.*$", r"\1", env.read_text(), count=1, flags=re.M)
        self.assertEqual(n, 1)
        env.write_text(t)
        self.only("pins: coral/tools/lint-tools.env `VERUS_LINT_REV` has no `# vX.Y.Z` version comment (verus-lint-ast)")

    def vstd(self) -> str:
        (line,) = re.findall(r"(?m)^vstd = .*$", (self.root / "Cargo.toml").read_text())
        return line

    def test_the_toolchain_block_tells_who_proves_the_solvers_path(self):
        """Verus's launcher tells cargo that a build depends on this variable, and sets it for its own child alone: unset, each call builds everything again."""
        self.assertIn("set `VERUS_Z3_PATH` to the full path of the `z3`", publish.pins_block(self.root, publish.pins(self.root)[0]))

    def test_vstd_is_one_version_of_crates_io(self):  # a git commit has a version number too, which can be another source's on crates.io
        line = self.vstd()
        version = line.split('"')[1].lstrip("=")
        for own in (f'{{ git = "https://github.com/verus-lang/verus.git", rev = "{"0" * 40}", version = "={version}" }}', f'{{ path = "vstd", version = "={version}" }}', f'"{version}"'):
            with self.subTest(own):
                (self.root / "Cargo.toml").write_text((self.root / "Cargo.toml").read_text().replace(self.vstd(), f"vstd = {own}"))
                self.assertEqual([e for e in publish.pins(self.root)[1] if "vstd" in e], ['pins: coral/Cargo.toml `[workspace.dependencies] vstd` is not one version of crates.io (`"=<version>"`, no git or path)'])
        (self.root / "Cargo.toml").write_text((self.root / "Cargo.toml").read_text().replace(self.vstd(), line))
        self.assertEqual(publish.pins(self.root)[1], [])  # control

    def test_ci_image_names_another_verus_release(self):  # a Verus bump in one place only
        t = self.docker.read_text()
        rel = publish.VERUS_RELEASE.search(t).group(1)
        self.docker.write_text(t.replace(rel, rel + "1"))
        self.only(f"pins: ci/verus-oracle/Dockerfile VERUS_RELEASE {rel}1 is not coral/Cargo.toml's Verus release")

    def test_the_two_images_check_another_verus_archive(self):  # a Verus bump that forgets one of the two checksums
        dev = self.root / ".devcontainer/Dockerfile"
        whole = {f: f.read_text() for f in (dev, self.docker)}
        sha = publish.VERUS_SHA256.search(whole[dev]).group(1)
        differ = "pins: coral/.devcontainer/Dockerfile and ci/verus-oracle/Dockerfile have different VERUS_X86_LINUX_SHA256"
        none = "pins: coral/.devcontainer/Dockerfile has 0 lines `ARG VERUS_X86_LINUX_SHA256=<64 hex>`, not one"
        for f, new, said in ((dev, "0" * 64, differ), (self.docker, "0" * 64, differ), (dev, "", none)):
            with self.subTest(f"{f.parent.name}: {new[:4]}"):
                f.write_text(whole[f].replace(sha, new))
                self.assertEqual(publish.pins(self.root)[1], [said])
                f.write_text(whole[f])
        self.assertEqual(publish.pins(self.root)[1], [])  # control

    def test_release_tree_needs_no_file_outside_coral(self):  # the export to the release repository is coral/ alone
        with contextlib.redirect_stdout(io.StringIO()) as beside:
            self.assertEqual(publish.main(["--workspace", str(self.root)]), 0)
        self.assertNotIn("NOT ASKED", beside.getvalue())  # control: with the CI image's file the pins are compared
        self.docker.unlink()
        self.assertEqual(self.findings(), [])
        with contextlib.redirect_stdout(io.StringIO()) as alone:
            self.assertEqual(publish.main(["--workspace", str(self.root)]), 0)
        self.assertIn("publish: NOT ASKED: whether the CI image of llm-eq has this Verus release and checksum", alone.getvalue())

    def test_missing_pin_file(self):
        (self.root / "rust-toolchain.toml").unlink()
        self.only("pins: no `[toolchain] channel` in coral/rust-toolchain.toml")

    def test_clear_doc_shared_removes_only_the_shared_files(self):
        with tempfile.TemporaryDirectory() as t:
            target = Path(t)
            keep = ("doc/alpha/index.html", "doc/src/alpha/lib.rs.html", "doc/static.files/x.js", "debug/deps/libx.rlib")
            gone = ("doc/search.index/root.js", "doc/crates.js", "doc/src-files.js", "doc/trait.impl/a/b.js",
                    "doc/type.impl/a/b.js")
            for rel in keep + gone:
                (target / rel).parent.mkdir(parents=True, exist_ok=True)
                (target / rel).write_text("x")
            publish.clear_doc_shared(target)
            for rel in keep:
                self.assertTrue((target / rel).is_file(), rel)
            for rel in gone:
                self.assertFalse((target / rel).exists(), rel)
            publish.clear_doc_shared(target)  # nothing left to delete is fine
            publish.clear_doc_shared(target / "nosuch")  # and no doc directory at all

    def test_a_fault_behind_a_feature_of_the_facade_is_seen(self):  # by what documents and lints the workspace, each with coral-std/full
        with tempfile.TemporaryDirectory() as t:
            ws = Path(t)
            (ws / "std/src").mkdir(parents=True)
            (ws / "Cargo.toml").write_text('[workspace]\nresolver = "2"\nmembers = ["st[d]"]\n')
            (ws / "std/Cargo.toml").write_text('[package]\nname = "coral-std"\nversion = "0.1.0"\nedition = "2021"\n[features]\ndefault = []\na = []\nfull = ["a"]\n')
            lib, sound = ws / "std/src/lib.rs", '//! Made up.\n#[cfg(feature = "a")]\n/// Stands on [`std::vec::Vec`].\npub mod a {}\n'
            for fault, red in (("", False), ("[`gone_from_here`]", True)):
                lib.write_text(sound.replace("Stands on", "Stands on " + fault))
                for pkgs in (None, ["coral-std"]):
                    with self.subTest(fault=fault, pkgs=pkgs), contextlib.redirect_stdout(io.StringIO()):
                        r = publish.doc(ws, pkgs, ws / "target", env={**os.environ, "CARGO_TARGET_DIR": str(ws / "target")}, capture_output=True, text=True)
                        self.assertEqual((r.returncode != 0, "gone_from_here" in r.stderr), (red, red), r.stderr)
            bare = [x for x in publish.doc_command(ws, ["coral-std"]) if x not in ("--features", "coral-std/full")]  # the same fault, asked without the feature
            r = subprocess.run(bare, env={**os.environ, "CARGO_TARGET_DIR": str(ws / "target"), "RUSTDOCFLAGS": "-D warnings"}, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("--features", publish.doc_command(WS, ["coral-spec"]))
        self.assertIn('dev_only_features = ["coral-std/full"]', (WS / "strata.toml").read_text())  # the bar's clippy turns on what stands there
        flow = WS.parent / ".github/workflows/coral-main-quick.yml"  # not in the release tree
        self.assertTrue(not flow.is_file() or re.search(r"cargo clippy .*--workspace --all-targets --features coral-std/full ", flow.read_text()))

    def test_unguarded_planted_feature(self):  # plain cargo could build a sabotaged crate
        self.edit("std/kernels/manifest/src/lib.rs", "feature = \"mutant\", not(verus_keep_ghost)", "feature = \"mutant\", not(any())")
        self.only("coral-kernel-manifest: plain cargo can build its planted controls")

    def test_a_test_crate_needs_its_guard_too(self):  # keyed on what a crate declares, not on where it lives
        rel = "tests/ffi-fakes"
        root = f"coral/{rel}/src/lib.rs"
        self.assertNotIn(root, publish.inputs(publish.metadata(self.root)))  # no `mutant`: its root is not read
        with (self.root / rel / "Cargo.toml").open("a") as f:
            f.write("\n[features]\nmutant = []\n")
        self.only("coral-ffi-fakes: plain cargo can build its planted controls")
        self.assertIn(root, publish.inputs(publish.metadata(self.root)))
        lib = self.root / rel / "src/lib.rs"
        lib.write_text(lib.read_text() + "\n" + self.GUARD)
        self.assertEqual(self.findings(), [])

    def test_guard_left_on_in_the_mutate_gate(self):  # rustc would hide a control's unresolved imports there
        self.edit("std/kernels/manifest/src/lib.rs", "#[cfg(not(coral_mutant_check))]\n", "")
        self.only("coral-kernel-manifest: its planted-control guard stays on in lint.sh's mutate gate")

    def test_guard_not_keyed_on_mutant(self):  # a guard on one control's name would let the others through
        self.edit("std/kernels/manifest/src/lib.rs", 'feature = "mutant", not(', 'coral_mut = "mut-manifest-no-header", not(')
        self.only("coral-kernel-manifest: plain cargo can build its planted controls")

    DENOTE = "std/planted/user/Cargo.toml"

    def forward(self, old: str, new: str, feature: str, enabled: str) -> None:
        self.edit(self.DENOTE, old, new)
        self.only(f"coral-planted-user: {self.DENOTE} feature `{feature}` forwards `{enabled}`, the switch of the "
                  "planted controls of dependency `coral-planted-lib`")

    def test_forwarded_switch(self):  # a dependency's guard stopped a control in the mutate gate
        self.forward("mutant = []", 'mutant = ["coral-planted-lib/mutant"]', "mutant", "coral-planted-lib/mutant")

    def test_plain_feature_forwarding_the_switch(self):  # not only `mutant` itself
        self.forward("[features]\n", '[features]\nextra = ["coral-planted-lib/mutant"]\n',
                     "extra", "coral-planted-lib/mutant")

    def test_a_plain_forward_passes(self):  # control: only the switch may not be forwarded
        self.edit("std/planted/lib/Cargo.toml", "[features]\n", '[features]\nextra = []\n')
        self.edit(self.DENOTE, "[features]\n", '[features]\nextra = ["coral-planted-lib/extra"]\n')
        self.assertEqual(self.findings(), [])

    def test_unpublished_engine_needs_its_guard_too(self):
        self.edit("std/planted/user/src/lib.rs", 'feature = "mutant"', 'feature = "mutant-x"')
        self.only("coral-planted-user: plain cargo can build its planted controls")

    def test_guard_in_a_comment_does_not_count(self):
        self.edit("std/planted/lib/src/lib.rs", "#[cfg(all(", "// #[cfg(all(")
        self.only("coral-planted-lib: plain cargo can build its planted controls")
        lib = self.root / "std/planted/lib/src/lib.rs"
        for pre, post, bad in (("/*\n", "*/\n", 1), ("/* /* */\n", "*/\n", 1), ("/*\n", "", 1),
                               ('const S: &str = r#"\n', '"#;\n', 1), ('const S: &str = "/*";\n', "", 0),
                               ("const C: char = '\"'; /* \" */\n", "", 0), ("/* */ /* */\n", "", 0)):
            with self.subTest(pre=pre):
                lib.write_text("//! Planted. /*\n#![forbid(unsafe_code)]\n" + pre + self.GUARD + post)
                errs = publish.guard_errors({"name": "x", "features": {"mutant": []},
                                             "targets": [{"kind": ["lib"], "src_path": str(lib)}]})
                self.assertEqual(len(errs), bad, errs)
                self.assertTrue(not bad or "plain cargo can build its planted controls" in errs[0], errs)

    def run_main(self, *args: str) -> tuple[int, str]:
        """publish.main on the copy with ARGS: (exit status, stdout)."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = publish.main(["--workspace", str(self.root), *args])
        return rc, out.getvalue()

    def test_findings_for_fails_on_an_edited_crate(self):  # negative control: the bar's scoped meta gate (lint.sh)
        self.edit("std/kernels/manifest/src/lib.rs", "feature = \"mutant\", not(verus_keep_ghost)", "feature = \"mutant\", not(any())")
        rc, out = self.run_main("--findings-for", "coral-planted-lib coral-kernel-manifest")
        self.assertEqual(rc, 1, out)
        self.assertIn("publish: coral-kernel-manifest: plain cargo can build its planted controls", out)
        self.assertIn("1 finding(s) in the checked crates (coral-kernel-manifest coral-planted-lib)", out)
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_findings_for_leaves_an_unedited_crate_to_main(self):  # main's own red does not fail an unrelated bar
        self.edit("std/kernels/manifest/src/lib.rs", "feature = \"mutant\", not(verus_keep_ghost)", "feature = \"mutant\", not(any())")
        self.edit("tools/lint-tools.env", "VERUS_LINT_REV=", "VERUS_LINT_REVX=")  # a workspace-wide `pins:` finding
        for scope in ("coral-planted-lib coral-tcb", ""):
            with self.subTest(scope=scope):
                rc, out = self.run_main("--findings-for", scope)
                self.assertEqual(rc, 0, out)
                self.assertNotIn("publish: coral-kernel-manifest:", out)
                self.assertRegex(out, r"finding\(s\) outside the checked crates, not judged here .*: "
                                      r"coral-kernel-manifest pins\n")
        rc, out = self.run_main()  # unscoped (coral-main-quick): every finding fails
        self.assertEqual(rc, 1, out)
        self.assertIn("publish: coral-kernel-manifest: plain cargo can build its planted controls", out)
        self.assertIn("publish: pins: ", out)

    def test_no_metadata_skips_the_check_and_needs_a_doc_run(self):
        self.edit("std/kernels/manifest/src/lib.rs", "feature = \"mutant\", not(verus_keep_ghost)", "feature = \"mutant\", not(any())")
        rc, out = self.run_main("--no-metadata", "--doc-package", "no-such-crate")  # stops before any cargo doc
        self.assertEqual(rc, 1, out)
        self.assertNotIn("coral-kernel-manifest", out)
        self.assertIn("--doc-package names no workspace member: no-such-crate", out)
        for args in ((), ("--findings-for", "coral-planted-lib", "--doc"), ("--package", "--doc")):
            with self.subTest(args=args), self.assertRaises(SystemExit) as e, \
                    contextlib.redirect_stderr(io.StringIO()):
                publish.main(["--workspace", str(self.root), "--no-metadata", *args])
            self.assertEqual(e.exception.code, 2)

    def test_archive_without_license_content(self):
        """archive_errors on hand-made .crate files: one good, one storing LICENSE as a link, one without it."""
        meta = publish.metadata(self.root)
        target = Path(self._tmp.name) / "target"
        meta["target_directory"] = str(target)
        (target / "package").mkdir(parents=True)
        pkgs = {p["name"]: p for p in meta["packages"]}
        mit = (self.root / "LICENSE").read_bytes()

        def crate(name: str, files: dict[str, bytes | None]) -> None:
            base = f"{name}-{pkgs[name]['version']}"
            with tarfile.open(target / "package" / f"{base}.crate", "w:gz") as tar:
                for rel, data in files.items():
                    info = tarfile.TarInfo(f"{base}/{rel}")
                    if data is None:
                        info.type, info.linkname = tarfile.SYMTYPE, "../../LICENSE"
                        tar.addfile(info)
                    else:
                        info.size = len(data)
                        tar.addfile(info, io.BytesIO(data))

        block = publish.pins_block(self.root, publish.pins(self.root)[0]).encode()
        crate("coral-planted-lib", {"LICENSE": mit, "Cargo.toml": b"", "README.md": block})
        crate("coral-tcb", {"LICENSE": None, "README.md": block})
        crate("coral-kernel-manifest", {"Cargo.toml": b"", "README.md": publish.PINS_MARKER.encode()})  # the marker, not the table
        errs = publish.archive_errors(meta, ["coral-planted-lib", "coral-tcb", "coral-kernel-manifest", "coral-collections"])
        self.assertEqual(len(errs), 4, errs)
        self.assertIn("coral-collections: ", errs[0])
        self.assertIn("was not packaged", errs[0])
        self.assertIn("coral-kernel-manifest: the packaged coral-kernel-manifest-0.1.0.crate has no `LICENSE`", errs[1])
        self.assertIn("coral-kernel-manifest: the packaged coral-kernel-manifest-0.1.0.crate has no readme with the toolchain block",
                      errs[2])
        self.assertIn("coral-tcb: the packaged coral-tcb-0.1.0.crate has a `LICENSE` that is not coral/LICENSE", errs[3])

    def test_archive_without_what_a_link_leads_to(self):
        """A file and a folder that the crate reads through links: cargo packages both, and an archive with one file less, or with another text in it, is
        refused by that file's name."""
        d = self.root / self.LIB
        (d / "src/config.json").symlink_to(os.path.relpath(self.root / "std/models/configs/llama31_8b.config.json", d / "src"))
        (d / "rows").symlink_to(os.path.relpath(self.root / "core/spec/premises", d))
        linked = publish.linked_files(d)
        self.assertTrue({"src/config.json", "rows/device_ok.toml"} <= set(linked), linked)
        git(self.root, "add", "-A")  # as in a checkout: cargo asks git for the files
        self.assertLessEqual(set(linked), set(publish.cargo_package_list(d)))
        meta = publish.metadata(self.root)
        meta["target_directory"] = str(Path(self._tmp.name))
        (Path(self._tmp.name) / "package").mkdir()
        block = publish.pins_block(self.root, publish.pins(self.root)[0]).encode()

        def errors(files: dict[str, bytes]) -> list[str]:
            with tarfile.open(Path(self._tmp.name) / f"package/{self.LIB_NAME}-0.1.0.crate", "w:gz") as tar:
                for rel, data in files.items():
                    info = tarfile.TarInfo(f"{self.LIB_NAME}-0.1.0/{rel}")
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            return publish.archive_errors(meta, [self.LIB_NAME])

        good = {"LICENSE": (self.root / "LICENSE").read_bytes(), "Cargo.toml": b"", "README.md": block,
                **{rel: f.read_bytes() for rel, f in linked.items()}}
        self.assertEqual(errors(good), [])
        for rel, src in (("src/config.json", "std/models/configs/llama31_8b.config.json"), ("rows/device_ok.toml", "core/spec/premises/device_ok.toml")):
            for files in ({k: v for k, v in good.items() if k != rel}, {**good, rel: b"another text"}):
                errs = errors(files)
                self.assertEqual(len(errs), 1, errs)
                self.assertIn(f"does not hold `{rel}` as {src} has it", errs[0])

    def test_standalone_crate_that_reads_outside_its_folder(self):
        """A crate that a user builds on alone: a folder outside it is in its archive only through a link."""
        for name, links, reads in (("coral-plan-schema", [f"{self.PLAN}/src/read_config/llama31_8b.config.json"], "../../std/models/configs"),
                                   ("coral-server-command", [f"{self.SERVER}/premises"], "../../core/spec/premises"),
                                   ("coral-server-startup", [f"{self.BOOT}/src/boot/{m}.config.json" for m in ("llama31_8b", "qwen36_35b_a3b")], "../../std/models/configs"),
                                   ("coral-frontend-openai", [f"{self.OPENAI}/src/text/deepseek_v4"], "../../../tests/fixtures/text")):
            with self.subTest(name):
                was = {x: os.readlink(self.root / x) for x in links}
                [(self.root / x).unlink() for x in links]
                self.only(f"{name}: reads `{reads}`, which its archive does not hold")
                [(self.root / x).symlink_to(to) for x, to in was.items()]
        self.assertEqual(self.findings(), [])

    def test_a_list_of_origins_behind_a_link_asks_for_the_licence(self):
        """The frontend's archive holds eight texts of DeepSeek's, by a link to their folder: a release needs the text of their licence. Its own list, of its source, asks for the same one."""
        (self.root / self.OPENAI / "src/text/UPSTREAM.toml").unlink()
        self.assertEqual(publish.third_party_licenses(self.root / self.OPENAI), {"MIT"})
        (self.root / "tests/fixtures/text/deepseek_v4/UPSTREAM.toml").unlink()
        self.assertEqual(publish.third_party_licenses(self.root / self.OPENAI), set())

    def test_standalone_crate_with_a_dependency_of_this_workspace(self):
        at = {p["name"]: os.path.dirname(p["manifest_path"]) for p in publish.metadata(self.root)["packages"]}  # wherever the two stand
        self.edit(f"{self.PLAN}/Cargo.toml", "[dependencies]\n", f'[dependencies]\ncoral-runtime-requests = {{ path = "{os.path.relpath(at["coral-runtime-requests"], at["coral-plan-schema"])}", version = "0.1.0" }}\n')
        self.only("coral-plan-schema: depends on `coral-runtime-requests` of this workspace")

    def test_a_standalone_crate_that_is_gone_is_refused(self):
        meta = publish.metadata(self.root)
        self.assertGreater(len(publish.WHOLE), len(publish.STANDALONE))
        for gone in publish.WHOLE:
            with self.subTest(gone):
                errs = publish.check({**meta, "packages": [p for p in meta["packages"] if p["name"] != gone]})[0]
                asked = "to stand alone (tools/publish.py, STANDALONE)" if gone in publish.STANDALONE else "for a whole archive (tools/publish.py, WHOLE)"
                want = f"{gone}: asked {asked} and no workspace member"
                self.assertIn(want, errs)
                print(f"  [{self._testMethodName}] rejected as expected: {want}")

    def test_stage_publishes_nothing_and_leaves_the_tree_alone(self):
        """--stage asks of a private crate what is asked of a published one, in a copy. Here it has no description: nothing is staged, and
        no manifest of the tree says that the crate is published."""
        self.edit(f"{self.PLAN}/Cargo.toml", "publish = true", "publish = false")
        (self.root / self.PLAN / "LICENSE").unlink()
        self.edit(f"{self.PLAN}/Cargo.toml", "description = ", "# description = ")
        out = Path(self._tmp.name) / "stage"
        rc, said = self.run_main("--stage", str(out))
        self.assertEqual(rc, 1, said)
        self.assertIn("coral-plan-schema: no `description`", said)
        self.assertIn("nothing staged", said)
        self.assertFalse((out / "packages").exists())
        self.assertIn("publish = false", (self.root / self.PLAN / "Cargo.toml").read_text())
        self.assertFalse((self.root / self.PLAN / "LICENSE").exists())

    def test_vendored_spdx_missing_from_cargo_license_is_refused(self):
        # The crate's own declared license is clean; dropping any one vendored id from it is refused, naming that id.
        crate_dir = self.plant_vendoring_crate()
        cur = cargo_license(crate_dir / "Cargo.toml")
        self.assertEqual(publish.license_errors(self.VENDOR_NAME, self.root, crate_dir, cur), [])
        vendored = [t for t in cur.split(" AND ") if t != "MIT"]
        self.assertTrue(vendored, cur)
        for gone in vendored:
            declared = " AND ".join(t for t in cur.split(" AND ") if t != gone)
            errs = publish.license_errors(self.VENDOR_NAME, self.root, crate_dir, declared)
            self.assertTrue(any(f"omits vendored SPDX id(s) {gone}" in e for e in errs), (gone, errs))

    def test_license_scan_reads_only_packaged_upstreams(self):
        # A crate whose manifest lists its package in `include` answers for the UPSTREAM.toml files that
        # `cargo package --list` ships, not every one under it.
        crate_dir = self.plant_vendoring_crate()
        (crate_dir / "kernels/h100").mkdir(parents=True)
        (crate_dir / "kernels/h100/UPSTREAM.toml").write_text('[[file]]\npath = "a.cu"\nlicense = "GPL-2.0-only"\n')
        # control: with no `include`, every UPSTREAM.toml under the crate counts, the unshipped one too
        self.assertIn("GPL-2.0-only", publish.third_party_licenses(crate_dir, lister=None))
        toml = crate_dir / "Cargo.toml"
        toml.write_text(toml.read_text().replace(
            'readme = "README.md"\n', 'readme = "README.md"\ninclude = ["/Cargo.toml", "/src/**", "/vendor/**"]\n'))
        listed = lambda d: ["Cargo.toml", "Cargo.toml.orig", "src/lib.rs", "vendor/UPSTREAM.toml"]
        self.assertEqual(publish.third_party_terms(crate_dir, listed), set(self.VENDOR_TERMS))
        self.assertNotIn("GPL-2.0-only", publish.third_party_licenses(crate_dir, listed))
        # negative control: a packaged UPSTREAM.toml still counts, wherever it sits
        self.assertIn("GPL-2.0-only", publish.third_party_licenses(
            crate_dir, lambda d: listed(d) + ["kernels/h100/UPSTREAM.toml"]))
        # cargo is not asked when no pattern reaches one, and is when a pattern cannot be read
        for include, asked in (('"/Cargo.toml", "/src/**/*.rs"', False), ('"/Cargo.toml", "/[unclosed"', True), ('"/kernels/"', True)):
            with self.subTest(include=include):
                toml.write_text(re.sub(r"(?m)^include = .*$", f"include = [{include}]", toml.read_text()))
                calls = []
                publish.packaged_upstreams(crate_dir, lambda d: calls.append(d) or [])
                self.assertEqual(calls, [crate_dir] * asked)

    def test_spdx_terms_keep_with_exceptions_whole(self):
        # `X WITH Y` is one term; AND, OR and parentheses separate terms; spacing is normalized.
        self.assertEqual(
            publish.spdx_terms("MIT AND (Apache-2.0  WITH LLVM-exception OR BSD-3-Clause) AND Apache-2.0"),
            {"MIT", "Apache-2.0 WITH LLVM-exception", "BSD-3-Clause", "Apache-2.0"},
        )
        self.assertEqual(publish.spdx_terms(""), set())

    def test_license_with_exception_does_not_cover_the_plain_license(self):
        # Control for whole-term matching: a crate vendoring plain Apache-2.0 files is refused when its Cargo.toml
        # declares only `Apache-2.0 WITH LLVM-exception`; a substring or id match would wrongly accept it.
        crate_dir = self.plant_vendoring_crate()
        self.assertIn("Apache-2.0", publish.third_party_terms(crate_dir))
        cur = cargo_license(crate_dir / "Cargo.toml")
        declared = " AND ".join(t for t in cur.split(" AND ") if t != "Apache-2.0")
        self.assertIn("Apache-2.0 WITH LLVM-exception", declared)
        errs = publish.license_errors(self.VENDOR_NAME, self.root, crate_dir, declared)
        self.assertTrue(any("omits vendored SPDX id(s) Apache-2.0" in e for e in errs), errs)
        # And the reverse: plain Apache-2.0 does not cover vendored `Apache-2.0 WITH LLVM-exception` files.
        declared = " AND ".join(t for t in cur.split(" AND ") if t != "Apache-2.0 WITH LLVM-exception")
        errs = publish.license_errors(self.VENDOR_NAME, self.root, crate_dir, declared)
        self.assertTrue(any("Apache-2.0 WITH LLVM-exception" in e and "omits" in e for e in errs), errs)


class Owed(unittest.TestCase):
    def test_main_ends_with_it_and_only_an_unreadable_record_changes_its_exit_status(self):
        for rc, unread, want in ((0, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)):
            out = io.StringIO()
            with self.subTest(rc=rc, unread=unread), mock.patch.object(publish, "package", lambda *a, r=rc: r), mock.patch.object(publish, "check", lambda *a: ([], [])), \
                    mock.patch.object(publish, "metadata", lambda ws: {"packages": []}), mock.patch.object(publish, "gpu_coverage", lambda ws, u=unread: (u, ["publish: the last word"])), \
                    contextlib.redirect_stdout(out):
                self.assertEqual(publish.main(["--package"]), want)
            self.assertEqual(out.getvalue().splitlines()[-1], "publish: the last word")


class LockfileAside(unittest.TestCase):
    """`cargo package` runs with the untracked workspace Cargo.lock moved aside (a lock left by a whole-workspace build
    made `--package --doc` fail on a dev-dependency's test-support feature), and the lock comes back after."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lock = Path(self.tmp.name) / "Cargo.lock"

    def tearDown(self):
        self.tmp.cleanup()

    def test_an_existing_lock_is_absent_during_the_run_and_restored_after(self):
        self.lock.write_text("lock v1")
        with publish.lockfile_aside(self.lock):
            self.assertFalse(self.lock.exists())
            self.lock.write_text("written by cargo package")
        self.assertEqual(self.lock.read_text(), "lock v1")

    def test_the_lock_comes_back_when_the_run_fails(self):
        self.lock.write_text("lock v1")
        with self.assertRaises(RuntimeError):
            with publish.lockfile_aside(self.lock):
                raise RuntimeError("cargo package failed")
        self.assertEqual(self.lock.read_text(), "lock v1")

    def test_no_lock_before_leaves_no_lock_after(self):
        with publish.lockfile_aside(self.lock):
            self.lock.write_text("written by cargo package")
        self.assertFalse(self.lock.exists())


PARTS = 4  # processes of a whole run, each with its own copy of the tree


def whole_run() -> int:
    """Every test, dealt over PARTS processes. In one process the suite takes longer than the 30 s a bar
    gives a suite, and the bar would leave it to main."""
    ids = [t.id().removeprefix("__main__.") for s in unittest.defaultTestLoader.loadTestsFromModule(sys.modules["__main__"])
           for t in s]
    t0 = time.monotonic()
    procs = [subprocess.Popen([sys.executable, __file__, *ids[k::PARTS]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True) for k in range(PARTS)]
    outs = [p.communicate()[0] for p in procs]
    ran = 0
    for out in outs:
        n = re.search(r"^Ran (\d+) tests? in .*$", out, re.M)
        ran += int(n[1]) if n else 0
        print(re.sub(r"^Ran \d+ tests? in .*$", "", out, flags=re.M))
    ok = ran == len(ids) and not any(p.returncode for p in procs)  # a part that died ran fewer
    print(f"Ran {ran} tests in {time.monotonic() - t0:.3f}s\n\n{'OK' if ok else f'FAILED ({ran} of {len(ids)} ran)'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(whole_run()) if len(sys.argv) == 1 else unittest.main(verbosity=2)
