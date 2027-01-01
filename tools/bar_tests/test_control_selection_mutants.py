import re
import subprocess
import tempfile

from bar_harness import HERE, clean_env


class ControlSelectionMutants:
    PART_OF = "ControlSelection"

    MUTANTS = "coral/.verus-mutants.toml"

    MANUAL = '\n[[manual_mutant]]\nid = "M-planted-gone"\nfile = "x.rs"\nreplace = "a"\nwith = "b"\n'

    def test_mutants_config_entry_edit_selects_only_that_entry(self):  # not the full list
        # The live file without a manual mutant the base had: Clean, the tests that name the file (they write it, read its planted
        # settings: PlantedScoped, or make a workspace of one crate with it: PlantedSites), and what an item file
        # config/planted-faults/M-planted-gone.toml would select. No other suite (test_bar names the file only as a path).
        runs, summary = self.select(self.MUTANTS, env=self.root_base(lambda t: t + self.MANUAL, self.MUTANTS))
        self.assertEqual(runs, ["coral/tools/test_lint.py -j 4 Clean.test_clean_tree_passes_both"
                                " EightChips.test_a_text_that_the_script_does_not_write_is_refused"
                                " EightChips.test_the_files_are_what_the_script_writes"
                                " KeptControls.test_a_control_that_follows_its_code_and_a_new_one_pass"
                                " KeptControls.test_a_control_that_moves_with_its_function_needs_no_line"
                                " KeptControls.test_a_lost_control_is_refused_unless_the_body_retires_it"
                                " KeptControls.test_a_new_control_in_the_source_is_refused_and_an_old_one_may_move"
                                " KeptControls.test_a_weakened_control_is_refused_unless_the_body_names_it"
                                " KeptControls.test_an_exact_revert_takes_the_controls_that_its_landing_brought"
                                " ManualAnchors.test_a_manual_mutant_whose_anchor_is_gone_or_duplicated_is_refused"
                                " ManualAnchors.test_a_scoped_manual_mutant_matches_by_tokens_inside_its_fn"
                                " ManualAnchors.test_a_scoped_manual_mutant_whose_text_is_in_another_fn_is_refused"
                                " ManualAnchors.test_every_manual_mutant_finds_its_anchor_once"
                                " ManualAnchors.test_the_step_names_every_manual_mutant_that_is_refused"
                                " PlantedChecksRun.test_a_control_kept_outside_the_source_guards_the_function_it_changes"
                                " PlantedScoped.test_a_build_the_runner_cannot_forget_is_no_verdict"
                                " PlantedScoped.test_a_dead_control_fails_after_the_fallback"
                                " PlantedScoped.test_a_refusal_checked_in_another_module_falls_back_to_the_whole_package"
                                " PlantedScoped.test_a_refusal_in_the_sites_module_passes_on_that_module_alone"
                                " PlantedScoped.test_a_run_that_names_no_profile_is_as_fast"
                                " PlantedScoped.test_a_run_that_refused_nothing_is_never_a_refusal"
                                " PlantedScoped.test_run_control_accepts_only_a_refusal_at_the_named_function"
                                " PlantedScoped.test_run_control_takes_the_clean_proof_and_a_full_machine_is_not_judged"
                                " PlantedScoped.test_the_verified_profile_runs_no_baseline"
                                " PlantedScoped.test_the_verified_profile_still_fails_a_dead_control"
                                " PlantedSites.test_a_control_in_another_form_is_refused"
                                " PlantedSites.test_a_control_no_run_compiles_is_refused"
                                " PlantedSites.test_a_control_outside_the_source_whose_place_changed_is_refused_by_name"
                                " PlantedSites.test_a_file_without_its_control_is_refused"
                                " PlantedSites.test_a_planted_control_without_a_site_is_refused"
                                " PlantedSites.test_every_planted_control_has_a_site"
                                " PlantedSites.test_the_small_tree_is_sound"
                                " SplitConfigs.test_planted_control_defined_twice"
                                " SplitConfigs.test_planted_control_file_named_after_another_id"
                                " StopListGit.test_a_moved_enum_passes_on_a_real_diff_and_a_new_variant_does_not"
                                " StopListGit.test_a_rename_and_main_moving_on_pass"
                                " StopListGit.test_each_form_is_refused_on_a_real_diff"
                                " StopListGit.test_kinds_and_marks_on_a_real_diff"])
        self.assertTrue(summary.startswith("selected: test_lint[38 tests]"), summary)
        # a comment-only edit changes no entry: Clean and the tests that write the file
        runs, _ = self.select(self.MUTANTS, env=self.root_base(lambda t: t + "# planted comment\n", self.MUTANTS))
        self.assertEqual(len(runs), 1)
        self.assertNotIn("named_after_another_id", runs[0])

    def test_one_more_test_naming_a_pinned_file_selects_these_tests(self):  # else the test above is red on main and not run by the bar
        suite = "coral/tools/lint_tests/test_planted_sites.py"
        at = "    def test_every_manual_mutant_finds_its_anchor_once("
        pinned = "ControlSelection.test_mutants_config_entry_edit_selects_only_that_entry"

        def bar(planted: str, **env: str) -> list[str]:
            runs = self.select(suite, env=self.root_base(lambda t: t.replace(at, planted + at, 1), suite) | env)[0]
            return next((r.split()[1:] for r in runs if r.startswith("coral/tools/test_bar.py")), [])
        # the suite names the file on both sides; the merge base has one more test that does, itself or by a helper
        self.assertIn(pinned, bar('    def test_planted(self):\n        self.t.edit(".verus-mutants.toml", "a", "b")\n\n'))
        self.assertIn(pinned, bar('    def planted(self):\n        self.t.edit(".verus-mutants.toml", "a", "b")\n\n'
                                  "    def test_planted(self):\n        self.planted()\n\n"))
        # a second file of that name in the tree (a scratch index names it) takes nothing away
        with tempfile.TemporaryDirectory() as d:
            two = {"GIT_INDEX_FILE": f"{d}/index"}
            git = lambda *a: subprocess.run(["git", "-C", str(self.ROOT), *a], env=clean_env(**two), check=True, capture_output=True, text=True).stdout
            git("read-tree", "HEAD")
            blob = git("rev-parse", f"HEAD:{self.MUTANTS}").strip()
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},coral/tests/external/.verus-mutants.toml")
            self.assertGreaterEqual(len(git("ls-files", "*/.verus-mutants.toml").split()), 2)
            self.assertIn(pinned, bar('    def test_planted(self):\n        self.t.edit(".verus-mutants.toml", "a", "b")\n\n', **two))
        # negative controls: a test that names no file, and a docstring
        self.assertNotIn(pinned, bar("    def test_planted(self):\n        self.assertTrue(self)\n\n"))
        self.assertNotIn(pinned, bar('    def test_planted(self):\n        ".verus-mutants.toml"\n\n'))

    def test_mutants_config_shared_setting_selects_what_uses_the_tool(self):  # not the full list
        for what, edit in {
            "a run setting": lambda t: re.sub(r"(?m)^timeout_seconds = \d+", "timeout_seconds = 1", t, 1),
            "an include change": lambda t: t.replace("include = [", 'include = ["planted.d", ', 1),
            "with an entry": lambda t: re.sub(r"(?m)^timeout_seconds = \d+", "timeout_seconds = 1", t, 1) + self.MANUAL,
        }.items():
            with self.subTest(what=what):
                runs, summary = self.select(self.MUTANTS, env=self.root_base(edit, self.MUTANTS))
                self.assertTrue(summary.startswith("selected: test_lint["), summary)
                suites = {r.split()[0].rsplit("/", 1)[1] for r in runs}
                self.assertEqual(suites, {"test_lint.py", "test_cap_delta.py", "test_hygiene.py", "test_bar.py", "test_affected.py"})
                for t in ("Clean.test_clean_tree_passes_both", "PlantedSites.test_every_planted_control_has_a_site",
                          "PlantedScoped.test_the_verified_profile_runs_no_baseline",
                          "SplitConfigs.test_planted_control_file_named_after_another_id",
                          "ManualAnchors.test_every_manual_mutant_finds_its_anchor_once"):
                    self.assertIn(t, runs[0])
                self.assertNotIn("Boundaries.test_model_name_in_core_and_the_serving_blocks", runs[0])
                bar = next(r for r in runs if "test_bar.py" in r)
                self.assertIn("ControlSelection.test_mutants_config_shared_setting_selects_what_uses_the_tool", bar)
                self.assertNotIn("Bar.test_overhead_budget_exceeded_is_logged", bar)

    def test_mutants_config_unreadable_edit_selects_the_full_list(self):  # negative controls: fail closed
        cases = {
            "an unparsable side": lambda t: t + self.MANUAL + "x = [\n",
            "a manual mutant without an id": lambda t: t + "\n[[manual_mutant]]\nfile = \"x.rs\"\n",
        }
        for what, edit in cases.items():
            with self.subTest(what=what):
                runs, summary = self.select(self.MUTANTS, env=self.root_base(edit, self.MUTANTS))
                self.assertEqual(runs, self.FULL)
                self.assertTrue(summary.startswith("full list (coral/.verus-mutants.toml changed"), summary)
        # no merge base to read the edit against
        runs, summary = self.select(self.MUTANTS)
        self.assertEqual(runs, self.FULL)
        self.assertIn("CORAL_PLAN_BASE unset", summary)

    def test_nested_cargo_lock_adds_nothing(self):  # cargo's output for a crate outside the workspace
        alone, _ = self.select("coral/config/lint-rules/bytes.toml")
        # Built from parts, so no suite names it as one string: it adds nothing.
        unnamed = "/".join(("coral", "tests", "planted-unnamed", "Cargo.lock"))
        self.assertEqual(self.select("coral/config/lint-rules/bytes.toml", unnamed)[0], alone)
        # This suite's file names this one as a literal: it adds that file's tests, and nothing else.
        lock = "coral/tests/planted-outside/Cargo.lock"
        runs = self.select("coral/config/lint-rules/bytes.toml", lock)[0]
        self.assertEqual(runs[:-1], alone[:-1])
        for r in (runs[-1], alone[-1]):  # a rule's edit runs the tests that read the real rules (test_rules_of_this_tree.py)
            self.assertTrue(r.startswith("coral/tools/test_bar.py "), r)
        self.assertLess(set(alone[-1].split()), set(runs[-1].split()))
        self.assertNotIn("ControlSelection.test_nested_cargo_lock_adds_nothing", alone[-1].split())
        self.assertIn("ControlSelection.test_nested_cargo_lock_adds_nothing", runs[-1].split())
        self.assertNotIn("Bar.test_fail_fast_stops_after_a_failed_verus_step", runs[-1].split())
        # Alone, the unnamed lock selects nothing, said so in the note (an empty --plan output, by contrast, runs the
        # full list); negative control: the workspace's own lock runs the full list
        runs, summary = self.select(unnamed)
        self.assertEqual(runs, [])
        self.assertTrue(summary.startswith("selected: none ("), summary)
        self.assertEqual(self.select("coral/Cargo.lock")[0], self.FULL)

    def test_anchored_file_selects_its_tests_and_clean(self):  # not the full list
        runs, summary = self.select("coral/support/collections/src/lib.rs")
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_contract_items.py", "coral/tools/test_rust_items.py"])
        self.assertIn("Clean.test_clean_tree_passes_both", runs[0])
        self.assertNotIn("CollCallCallsite.test_a_collective_call_outside_the_bindings_is_refused", runs[0])
        self.assertTrue(summary.startswith("selected: test_lint["), summary)

    def test_offline_tool_manifest_is_attributed_like_a_crate(self):  # not the full list
        runs, _ = self.select("coral/tools/offline/litmus-isa/Cargo.toml")
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_hygiene.py",
                                                        "coral/tools/test_feature_check.py", "coral/tools/test_affected.py", "coral/tools/test_contract_items.py"])
        self.assertIn("Clean.test_clean_tree_passes_both", runs[0])
        self.assertNotIn("CollCallCallsite.test_a_collective_call_outside_the_bindings_is_refused", runs[0])

    def test_every_anchor_constant_is_used(self):  # a dead anchor makes its file run lint-tests for no control
        src = (HERE / "test_lint.py").read_text()
        for m in re.finditer(r'^([A-Z][A-Z0-9_]+) = "([^"]+/[^"]+)"$', src, re.M):
            with self.subTest(name=m.group(1)):
                self.assertGreater(len(re.findall(rf"\b{m.group(1)}\b", src)), 1, f"{m.group(1)} is never used")

    def test_cargo_coral_source_selects_the_controls_that_run_it(self):  # not the full list
        runs, summary = self.select("coral/tools/cli/src/cost.rs")
        self.assertEqual(sorted(r.split()[0] for r in runs), ["coral/tools/test_bar.py", "coral/tools/test_contract_items.py", "coral/tools/test_lint.py", "coral/tools/test_rust_items.py"])
        lint = next(r for r in runs if r.startswith("coral/tools/test_lint.py"))
        self.assertIn("Clean.test_clean_tree_passes_both", lint)
        self.assertIn("PlantedScoped.", lint)  # builds and runs cargo-coral
        self.assertIn("test_cargo_coral_binary_may_print", lint)  # lints cargo-coral's own source
        self.assertNotIn("CollCallCallsite.test_a_collective_call_outside_the_bindings_is_refused", lint)
        self.assertTrue(summary.startswith("selected: "), summary)

    def test_tool_with_its_own_suite_selects_that_suite(self):
        runs, _ = self.select("coral/tools/bar.sh")
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py", "coral/tools/test_bar.py"])
        # the tests that read tools/ by pattern (lint.sh does not run bar.sh, so no doc-gate test names it), and the
        # stop-list end-to-end tests:
        self.assertEqual(set(runs[0].split()[3:]), self.tools_dir_readers() | {
            # plan() matches the stop-list git controls' `main` by name to test_lint.py's own `main` (which reads
            # LINT_SH_TOOLS_OUTSIDE_THE_CONTROLS, naming bar.sh)
            "StopListGit.test_each_form_is_refused_on_a_real_diff",
            "StopListGit.test_kinds_and_marks_on_a_real_diff",
            "StopListGit.test_a_moved_enum_passes_on_a_real_diff_and_a_new_variant_does_not",
            "StopListGit.test_a_rename_and_main_moving_on_pass",
            # and the `main` of make_eight.py, which these two run, likewise
            "EightChips.test_a_text_that_the_script_does_not_write_is_refused", "EightChips.test_the_files_are_what_the_script_writes",
            # reads its suite_failures()
            "RunnerLimit.test_the_bar_names_what_failed_and_what_was_cut"})
        self.assertEqual(self.select("ci/disk_guard.py")[0], ["ci/test_disk_guard.py"])
