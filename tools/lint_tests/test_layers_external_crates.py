"""Lint controls: class LayersExternalCrates (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import shutil
from pathlib import Path

from lint_harness import LayersCase, crate_path


class LayersExternalCrates(LayersCase):
    """cargo-strata: external crates: which layers may take which, and that no path dependency leaves the workspace."""

    def test_verified_layers_use_only_vstd(self):
        self.t.dep_line(crate_path("coral-kernel-manifest"), 'serde = "1"')
        self.only_strata("`coral-kernel-manifest` -> `serde`", "may depend on external crates `vstd`, `verus_builtin`, `verus_builtin_macros` only")

    def test_tcb_may_use_libc_only(self):
        self.t.dep_line(crate_path("coral-driver-cuda"), 'libc = "0.2"')
        self.assertEqual(self.t.strata(), [])
        self.t.dep_line(crate_path("coral-driver-cuda"), 'regex = "1"')
        self.only_strata("`coral-driver-cuda` -> `regex`", "may depend on external crates")

    def test_cargo_coral_takes_only_its_allowed_external_crates(self):
        # serde, serde_json and clap are allowed (the clean tree uses them); any other crates.io crate is refused.
        self.t.dep_line(crate_path("cargo-coral"), 'regex = "1"')
        self.only_strata("`cargo-coral` -> `regex`", "external")

    def test_build_dependencies_count_as_external(self):
        self.t.dep_line(crate_path("coral-kernel-manifest"), 'cc = "1"', "build-dependencies")
        self.only_strata("`coral-kernel-manifest` -> `cc` (build dependency)", "may depend on external crates")

    def test_offline_tools_may_use_external_crates(self):
        # A fresh crate in the layer (by directory), so no deletion on main removes the site; it takes an external crate
        # as a normal and as a build dependency (a layer judges build dependencies only with `external_build`).
        rel = "tools/offline/planted"
        self.t.new_crate(rel, "coral-offline-planted")
        self.t.dep_line(rel, 'itoa = "1"')
        self.t.dep_line(rel, 'cc = "1"', "build-dependencies")
        self.assertEqual(self.t.strata(), [])

    def test_no_path_dependency_leaves_the_workspace(self):
        outside = self.t.root.parent / "outside" / "outside-foo"
        self.addCleanup(shutil.rmtree, outside.parent, True)
        (outside / "src").mkdir(parents=True)
        (outside / "Cargo.toml").write_text('[package]\nname = "outside-foo"\nversion = "0.1.0"\nedition = "2021"\n')
        (outside / "src" / "lib.rs").write_text("")
        crate = crate_path("coral-kernel-manifest")
        up = "../" * (len(Path(crate).parts) + 1)
        self.t.dep_line(crate, f'outside-foo = {{ path = "{up}outside/outside-foo" }}')
        errs = self.t.strata()
        self.assertTrue(errs and all("outside-foo" in e for e in errs), errs)
        self.assertTrue(any(e.startswith("error[path-dep]") for e in errs), errs)
