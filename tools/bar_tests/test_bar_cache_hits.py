import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from bar_harness import HERE, clean_env


class BarCacheHits:
    PART_OF = "Bar"

    # cache hits: a crate cargo finds fresh passes only on a recorded pass for the same build output

    def record(self, crate: str) -> Path:
        return self.tmp / "target" / "bar-verus-pass" / f"{crate}.json"

    def partial(self) -> Path:
        """The target dir `cargo verus focus` builds in (cargo-verus: CARGO_TARGET_DIR/verus-partial)."""
        return self.tmp / "target" / "verus-partial"

    def test_cache_hit_with_a_recorded_pass_is_verified_cached(self):
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertTrue(self.record("alpha").exists(), "a passing crate gets a record")
        rc, out = self.bar()  # the same head again: cargo finds both crates fresh and runs no compiler
        self.assertEqual(rc, 0, out)
        self.assertIn("ok   alpha: 5 verified (cached): cargo found it fresh, unchanged since a passing bar run", out)
        self.assertIn("results lines seen 0; 2 verified (cached)", self.row(out, "verus"))
        self.assertFalse((self.stub / "clean.args").exists(), "a matching cache hit cleans nothing")

    def test_cache_hit_without_a_record_is_re_verified(self):  # negative control: never pass blind
        rc, out = self.bar(STUB_FRESH="alpha")  # fresh in cargo, built by something that left no record
        self.assertEqual(rc, 0, out)
        self.assertIn("re-verify alpha: cargo found it fresh, but no recorded pass for it in this target dir", out)
        self.assertEqual(self.args("clean").strip(), f"clean -p alpha in {self.partial()}",
                         "only the cached crate is cleaned, in the target dir focus builds in")
        self.assertIn("1 re-verified after cargo clean -p", self.row(out, "verus"))
        runs = [r.split(" -- ")[0] for r in self.args("cargo-verus").strip().splitlines()]
        self.assertEqual(len(runs), 2, runs)
        self.assertEqual(runs[1], runs[0], "the second run asks for the whole selection, so what stands on alpha is built on its new output")
        self.assertIn("ok   alpha: 5 verified", out.split("re-verifying", 1)[1])
        self.assertNotIn("(cached)", out)

    def test_cache_hit_rebuilt_since_its_record_is_re_verified(self):  # negative control: a focus run in between
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        # Another build of the same unit (`cargo verus focus`, a --verify-module run) writes its files anew; cargo then
        # finds it fresh, but nothing says that build verified the whole crate.
        rmeta = self.partial() / "debug" / "deps" / "libalpha-stub.rmeta"
        rmeta.unlink()
        rmeta.write_text("alpha, partial\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("re-verify alpha: cargo found it fresh, but its build output is not the one its recorded pass", out)
        self.assertIn("ok   gamma: 5 verified (cached)", out)
        self.assertEqual(self.args("clean").strip(), f"clean -p alpha in {self.partial()}")

    def test_cache_hit_under_another_verus_release_is_re_verified(self):  # negative control
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        rc, out = self.bar(VERUS_RELEASE="stub-next")
        self.assertEqual(rc, 0, out)
        self.assertIn("its recorded pass was under another Verus release", out)
        self.assertNotIn("(cached)", out)

    def dep_build(self, selected: str, dep: str) -> None:
        """Another `cargo verus focus -p SELECTED` in the same target dir: it compiles DEP unverified, as a dependency."""
        e = clean_env(PATH=f"{self.stub / 'bin'}:{os.environ['PATH']}", STUB_DIR=str(self.stub),
                      CARGO_TARGET_DIR=str(self.tmp / "target"), STUB_DEP_BUILT=dep)
        e.pop("CARGO", None)
        subprocess.run(["cargo-verus", "verus", "focus", "-p", selected], cwd=self.ws, env=e, check=True,
                       capture_output=True)

    def test_crate_verified_in_a_failed_run_is_cached_next_run(self):
        # alpha fails, gamma verifies: gamma's pass is recorded although the run failed (a record is per crate, keyed
        # on its build output), so the next run on the same gamma reads it as a cache hit, not a missing compiler run.
        rc, out = self.bar({"alpha": "verification results:: 4 verified, 1 errors"})
        self.assertEqual(rc, 1, out)
        self.assertTrue(self.record("gamma").exists(), out)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("ok   gamma: 5 verified (cached)", out)
        self.assertIn("ok   alpha: 5 verified", out)
        self.assertNotIn("no artifact message", out)

    def test_crate_built_unverified_as_a_dependency_is_re_verified(self):  # negative control: focus skips deps
        self.dep_build("gamma", "alpha")  # alpha now fresh in cargo, compiled without verification, no record
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("re-verify alpha: cargo found it fresh, but no recorded pass for it in this target dir", out)
        # gamma too: that run verified it, but not under bar, so it left no record
        self.assertEqual(self.args("clean").strip(), f"clean -p alpha -p gamma in {self.partial()}")
        self.assertIn("ok   alpha: 5 verified", out.split("re-verifying", 1)[1])
        self.assertNotIn("alpha: 5 verified (cached)", out)

    def test_probe_focus_run_then_bar_re_verifies(self):
        # A probe `cargo verus focus -p alpha` in the slot (no bar shim, so no record), then bar on the same head and
        # target dir: alpha is fresh with no record, so bar cleans it where focus built it and verifies it again.
        self.dep_build("alpha", "")
        self.assertTrue((self.partial() / "debug" / "deps" / "libalpha-stub.rmeta").exists(), "the probe built alpha")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("re-verify alpha: cargo found it fresh, but no recorded pass for it in this target dir", out)
        self.assertIn("ok   alpha: 5 verified", out.split("re-verifying", 1)[1])
        self.assertNotIn("still no compiler run", out)
        self.assertTrue(self.record("alpha").exists(), "the re-verified pass is recorded")

    def test_probe_focus_run_then_bar_cleaning_the_default_target_dir_fails(self):  # negative control
        # bar as it was: `cargo clean -p` in CARGO_TARGET_DIR leaves focus's unit in verus-partial fresh, so the second
        # build runs no compiler. It must fail (never pass unverified); the test above passes only through the fix.
        script = self.ws / "tools" / "bar.sh"
        text = script.read_text()
        assert 'CARGO_TARGET_DIR=$vtarget cargo clean' in text
        script.write_text(text.replace('CARGO_TARGET_DIR=$vtarget cargo clean', 'cargo clean'))
        self.dep_build("alpha", "")
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL alpha: still no compiler run after cargo clean -p alpha (not verified)", out)
        self.assertFalse(self.record("alpha").exists())

    def test_fresh_crate_with_a_record_for_other_content_is_re_verified(self):  # negative control: stale record
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.commit("alpha/src/lib.rs", "// new content\n")  # alpha's record now names the old content's output
        self.dep_build("gamma", "alpha")  # compiled unverified at the new content: cargo finds it fresh next
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertIn("re-verify alpha: cargo found it fresh, but its build output is not the one its recorded pass", out)
        self.assertEqual(self.args("clean").strip(), f"clean -p alpha in {self.partial()}")
        self.assertNotIn("alpha: 5 verified (cached)", out)

    def test_failed_crate_gets_no_record(self):  # negative control: only a pass is recorded
        rc, out = self.bar({"alpha": "verification results:: 4 verified, 1 errors"})
        self.assertEqual(rc, 1, out)
        self.assertFalse(self.record("alpha").exists(), "a failing crate was recorded")
        self.assertTrue(self.record("gamma").exists())

    def test_zero_verified_with_verus_code_gets_no_record(self):  # negative control: the Verus panic case
        rc, out = self.bar({"alpha": "verification results:: 0 verified, 0 errors"})
        self.assertEqual(rc, 1, out)
        self.assertFalse(self.record("alpha").exists())

    def test_cache_hit_whose_clean_does_not_take_fails(self):  # negative control: still no results line
        rc, out = self.bar(STUB_FRESH_ALWAYS="alpha")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL alpha: still no compiler run after cargo clean -p alpha (not verified)", out)
        self.assertIn("failing: alpha", self.row(out, "verus"))

    def test_fresh_crate_without_a_record_fails_when_the_build_failed(self):  # negative control
        # alpha fails; gamma is fresh with no record. The step fails anyway, so gamma is not re-verified, and it is
        # reported as failing, never as passed.
        rc, out = self.bar({"alpha": "verification results:: 4 verified, 1 errors"}, STUB_FRESH="gamma")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL gamma: cargo found it fresh with no matching recorded pass; not re-verified, the build failed",
                      out)
        self.assertNotIn("re-verifying", out)

    def test_absent_crate_after_a_failed_build_reads_not_built(self):
        # A build that stops early reports no artifact for the crates it did not reach.
        stop = self.stub / "bin" / "cargo"
        stop.write_text(stop.read_text().replace('-p | --package)\n          p=$2; shift 2\n',
                                                 '-p | --package)\n          p=$2; shift 2\n'
                                                 '          [ "$p" = "${STUB_STOP_AT:-}" ] && '
                                                 '{ echo "error: could not compile \\`dep\\` (lib) due to 1 previous error" >&2; '
                                                 'exit 101; }\n', 1))
        # A dependency outside the selection fails Verus (here "dep"): cargo never builds gamma. cargo clean -p
        # gamma cannot help, so the line names the crate that stopped the build, and nothing is re-verified.
        rc, out = self.bar(STUB_STOP_AT="gamma")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL gamma: not built in this run (cargo verus focus stopped at an earlier failure: dep)", out)
        self.assertIn("1 not built (the build stopped at an earlier failure in dep)", self.row(out, "verus"))
        self.assertFalse((self.stub / "clean.args").exists(), "a crate the build never reached was cleaned")

    def test_missing_results_line_fails_and_names_the_crate(self):  # negative control (b)
        rc, out = self.bar({"alpha": "-"})
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL alpha: compiler run alpha.alpha.", out)
        self.assertIn("results lines seen 1; failing: alpha", self.row(out, "verus"))

    def test_verified_zero_in_a_crate_with_verus_code_fails(self):  # negative control (c): the Verus panic case
        rc, out = self.bar({"alpha": "verification results:: 0 verified, 0 errors"})
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL alpha: 0 verified, but its sources hold a verus! block", out)

    def test_errors_fail(self):  # negative control
        rc, out = self.bar({"gamma": "verification results:: 4 verified, 1 errors"})
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL gamma: 1 errors", out)

    def test_build_exit_code_fails_even_with_every_line(self):  # negative control
        rc, out = self.bar(STUB_BUILD_RC="101")
        self.assertEqual(rc, 1, out)
        self.assertIn("cargo verus focus exit 101", self.row(out, "verus"))

    def test_wrapper_not_engaged_fails(self):  # negative control: the lines print but none is tied to a crate
        rc, out = self.bar(STUB_IGNORE_CARGO="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL alpha: no compiler run and no artifact message from cargo (the shim not engaged?)", out)
        self.assertIn("results lines seen 0; failing: alpha gamma", self.row(out, "verus"))

    def test_lint_failure_fails_without_the_word_error(self):  # negative control (d)
        rc, out = self.bar(STUB_LINT_RC="1")
        self.assertEqual(rc, 1, out)
        self.assertNotIn("error", (self.tmp / "target").joinpath(*self.log("lint-gates.log")).read_text().lower())
        self.assertEqual(self.row(out, "lint").split()[1], "1", out)

    def test_lint_controls_skips_a_missing_suite_only_under_main_tooling(self):
        # An older tree lacks a suite main added later; under main's tooling it is skipped, never "can't open file".
        tmp = Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree, tmp)
        (tmp / "coral" / "tools").mkdir(parents=True)
        shutil.copy(HERE / "lint_controls.sh", tmp / "coral" / "tools" / "lint_controls.sh")
        env = clean_env(BAR_TOOLS_FROM_MAIN_APPLIED="1")
        out = subprocess.run(["bash", "coral/tools/lint_controls.sh", "--dry-run"], cwd=tmp, env=env,
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("skip ci/test_pre_push_fmt.py: not in this tree", out.stdout)
        # negative control: without the flag a missing suite is not skipped (it runs and fails loudly)
        env.pop("BAR_TOOLS_FROM_MAIN_APPLIED")
        out = subprocess.run(["bash", "coral/tools/lint_controls.sh", "--dry-run"], cwd=tmp, env=env,
                             capture_output=True, text=True)
        self.assertNotIn("not in this tree", out.stdout)
        self.assertIn("== lint-controls: python3 ci/test_pre_push_fmt.py", out.stdout)

    def test_lint_controls_skips_test_bar_only_under_main_tooling(self):
        # The pool ran main's bar.sh on an older tree: test_bar.py (main's tool, tested by main's CI) is skipped.
        script, root = HERE / "lint_controls.sh", HERE.parent.parent
        env = clean_env(BAR_TOOLS_FROM_MAIN_APPLIED="1")
        out = subprocess.run(["bash", str(script), "--dry-run"], cwd=root, env=env, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("skip coral/tools/test_bar.py", out.stdout)
        self.assertNotIn("== lint-controls: python3 coral/tools/test_bar.py", out.stdout)
        self.assertIn("== lint-controls: python3 coral/tools/test_hygiene.py", out.stdout)
        # negative control: without the flag the full list keeps test_bar.py
        env.pop("BAR_TOOLS_FROM_MAIN_APPLIED")
        out = subprocess.run(["bash", str(script), "--dry-run"], cwd=root, env=env, capture_output=True, text=True)
        self.assertIn("== lint-controls: python3 coral/tools/test_bar.py", out.stdout)
