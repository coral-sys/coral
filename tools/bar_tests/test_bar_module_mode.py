import os
import subprocess

from bar_harness import PARTIAL, clean_env


class BarModuleMode:
    PART_OF = "Bar"

    # module mode (--module CRATE MODULE)

    def test_module_mode_verifies_and_prints_the_lines_it_relied_on(self):
        rc, out = self.bar(module=("alpha", "session"))
        self.assertEqual(rc, 0, out)
        self.assertIn("relied on: note: verifying module session (driver stderr, alpha.alpha.", out)
        self.assertIn(f"relied on: {PARTIAL}", out)
        self.assertIn("verus focus -p alpha --lib -- --verify-module session",
                      (self.stub / "cargo-verus.args").read_text())
        self.assertIn("RESULT: PASS", out)
        self.assertFalse((self.stub / "clippy.args").exists(), "module mode runs only the Verus step")

    def test_module_mode_on_an_unchanged_tree_verifies_again(self):  # control (a): never a replay
        self.assertEqual(self.bar(module=("alpha", "session"))[0], 0)
        rc, out = self.bar(module=("alpha", "session"))
        self.assertEqual(rc, 0, out)
        self.assertIn(f"relied on: {PARTIAL}", out)
        self.assertEqual(self.git_status(), "", "module mode must not change the checkout's content")

    def test_module_mode_cached_replay_fails(self):  # control (b): the driver did not run
        rc, out = self.bar(module=("alpha", "session"), STUB_FRESH="alpha",
                           STUB_REPLAY="note: verifying module session")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL alpha: the Verus driver did not run for it in this run", out)
        self.assertNotIn("relied on:", out, "a note cargo re-printed from its store is not evidence")
        self.assertIn("RESULT: FAIL", out)

    def test_module_mode_wrapper_not_engaged_fails(self):  # control (b): lines print but none is tied to the crate
        rc, out = self.bar(module=("alpha", "session"), STUB_IGNORE_CARGO="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL alpha: the Verus driver did not run for it in this run", out)

    def test_module_mode_missing_results_line_fails(self):  # control (b)
        rc, out = self.bar({"alpha": "-"}, module=("alpha", "session"))
        self.assertEqual(rc, 1, out)
        self.assertIn("printed no partial-verification results line", out)

    def test_module_mode_errors_fail(self):  # control (c): a module that fails Verus
        rc, out = self.bar({"alpha": "verification results:: 4 verified, 1 errors"}, module=("alpha", "session"),
                           STUB_BUILD_RC="101")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL alpha: 1 errors", out)
        self.assertIn("FAIL cargo verus focus exit 101", out)

    def test_module_mode_zero_verified_fails(self):  # negative control: nothing checked
        rc, out = self.bar({"alpha": "verification results:: 0 verified, 0 errors"}, module=("alpha", "session"))
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL alpha: 0 verified", out)

    def test_module_mode_without_the_module_line_fails(self):  # negative control: wrong or missing module
        rc, out = self.bar({"alpha.module": "-"}, module=("alpha", "session"))
        self.assertEqual(rc, 1, out)
        self.assertIn('no "verifying module session" line', out)

    def test_module_mode_submodule_line_does_not_count(self):  # negative control: session::overlap is not session
        rc, out = self.bar({"alpha.module": "note: verifying module session::overlap"}, module=("alpha", "session"))
        self.assertEqual(rc, 1, out)
        self.assertIn('no "verifying module session" line', out)

    def test_module_mode_results_line_without_the_partial_mark_fails(self):  # negative control: flag not applied
        rc, out = self.bar(module=("alpha", "session"), STUB_NO_PARTIAL="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("printed no partial-verification results line", out)

    def test_module_mode_lib_and_bin_crate_verifies_the_lib(self):  # positive: the bin lacks the module
        rc, out = self.bar(module=("alpha", "session"), STUB_BINS="alpha:alpha-cli", STUB_LIB_MODULES="session")
        self.assertEqual(rc, 0, out)
        self.assertIn(f"relied on: {PARTIAL}", out)
        self.assertNotIn("alpha_cli", out, "the bin target is not built in module mode")
        self.assertIn("RESULT: PASS", out)

    def test_module_mode_lib_and_bin_crate_without_lib_restriction_fails(self):  # the stub models the defect
        # The same crate built without --lib (a mode that does not restrict to the lib): the bin's compiler run fails the build.
        self.bar(module=("alpha", "session"), STUB_BINS="alpha:alpha-cli")  # warm, so the next build compiles anew
        env = clean_env(PATH=f"{self.stub / 'bin'}:{os.environ['PATH']}", STUB_DIR=str(self.stub),
                        CARGO_TARGET_DIR=str(self.tmp / "target"), STUB_BINS="alpha:alpha-cli",
                   RUSTC_WRAPPER=str(self.stub / "bin" / "verus"), STUB_VERUS_ARGS="--verify-module session")
        (self.ws / "alpha" / "src" / "lib.rs").touch()
        out = subprocess.run(["cargo", "build", "-p", "alpha"], cwd=self.ws, env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 101, out.stdout + out.stderr)
        self.assertIn("could not find module session", out.stderr)

    def test_module_mode_lib_and_bin_crate_missing_module_fails(self):  # negative control: fail closed
        rc, out = self.bar(module=("alpha", "nosuch"), STUB_BINS="alpha:alpha-cli", STUB_LIB_MODULES="session")
        self.assertEqual(rc, 1, out)
        self.assertIn("could not find module nosuch", out)
        self.assertIn("printed no partial-verification results line", out)
        self.assertIn('no "verifying module nosuch" line', out)
        self.assertIn("FAIL cargo verus focus exit", out)
        self.assertIn("RESULT: FAIL", out)

    # A module whose file holds only `mod` lines: Verus refuses it and lists its submodules (STUB_LIB_MODULES omits it).
    ITEMLESS = "session toy::bigram toy::bigram::lemmas toy::store"

    def test_module_mode_module_of_only_submodules_verifies_them(self):
        rc, out = self.bar(module=("alpha", "toy"), STUB_LIB_MODULES=self.ITEMLESS)
        self.assertEqual(rc, 0, out)
        self.assertIn("module toy has no Verus items of its own; verifying its submodules: toy::bigram toy::store", out)
        self.assertEqual((self.stub / "driver-modules.args").read_text().splitlines()[-2:],
                         ["toy", "toy::bigram toy::store"], out)  # the outermost listed modules under toy, once each
        self.assertIn("relied on: note: module toy holds no Verus items of its own; verified as its submodules", out)
        self.assertIn("relied on: note: verifying module toy::bigram (driver stderr, alpha.alpha.", out)
        self.assertIn(f"relied on: {PARTIAL}", out)
        self.assertIn("RESULT: PASS", out)

    def test_module_mode_nested_module_expands_to_its_leaf_verus_modules(self):
        # Verus refuses ops::rwkv7 (only `mod` lines) and lists ops::rwkv7::{kinds, wkv7}; `ops` itself and ops::rwkv7
        # are both unlisted, so `ops` expands to the outermost listed modules under it at any depth.
        mods = "ops::add ops::add::lemmas ops::rwkv7::kinds ops::rwkv7::wkv7 session"
        rc, out = self.bar(module=("alpha", "ops::rwkv7"), STUB_LIB_MODULES=mods)
        self.assertEqual(rc, 0, out)
        self.assertEqual((self.stub / "driver-modules.args").read_text().splitlines()[-1],
                         "ops::rwkv7::kinds ops::rwkv7::wkv7", out)
        self.assertIn("relied on: note: verifying module ops::rwkv7::kinds", out)
        rc, out = self.bar(module=("alpha", "ops"), STUB_LIB_MODULES=mods)
        self.assertEqual(rc, 0, out)
        self.assertEqual((self.stub / "driver-modules.args").read_text().splitlines()[-1],
                         "ops::add ops::rwkv7::kinds ops::rwkv7::wkv7", out)

    def test_module_mode_module_of_only_submodules_needs_their_evidence(self):  # negative control: 0 verified
        rc, out = self.bar({"alpha": "verification results:: 0 verified, 0 errors"}, module=("alpha", "toy"),
                           STUB_LIB_MODULES=self.ITEMLESS)
        self.assertEqual(rc, 1, out)
        self.assertIn("verifying its submodules: toy::bigram toy::store", out)
        self.assertIn("FAIL alpha: 0 verified", out)
        self.assertNotIn("printed no partial-verification results line", out, "the refused first run is not counted")

    def test_module_mode_module_of_only_submodules_without_their_notes_fails(self):  # negative control
        rc, out = self.bar({"alpha.module": "-"}, module=("alpha", "toy"), STUB_LIB_MODULES=self.ITEMLESS)
        self.assertEqual(rc, 1, out)
        self.assertIn('no "verifying module toy" line', out)

    def test_module_mode_submodule_errors_fail(self):  # negative control: a failing submodule fails the module
        rc, out = self.bar({"alpha": "verification results:: 4 verified, 1 errors"}, module=("alpha", "toy"),
                           STUB_LIB_MODULES=self.ITEMLESS, STUB_BUILD_RC="101")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL alpha: 1 errors", out)

    def test_module_mode_unknown_crate_is_a_usage_error(self):  # negative control
        rc, out = self.bar(module=("nosuch", "session"))
        self.assertEqual(rc, 2, out)
        self.assertIn("no library crate named nosuch", out)

    def git_status(self) -> str:
        return subprocess.run(self.git + ["status", "--porcelain"], capture_output=True, text=True,
                              check=True).stdout
