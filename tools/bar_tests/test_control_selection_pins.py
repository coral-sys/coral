import re


PINS = "coral/tools/lint-tools.env"
KNOWN_RED = "coral/tools/lint_tests/known_red.toml"
RED_ID = "CollCallCallsite.test_a_collective_call_outside_the_bindings_is_refused"


def bump(tool: str):
    """An edit giving the merge base another <TOOL>_REV pin than this tree's (so this tree reads as the bump)."""
    return lambda text: re.sub(rf"^{tool}_REV=[0-9a-f]+", f"{tool}_REV={'0' * 40}", text, count=1, flags=re.M)


# No repository of verus-lint to ask: its two versions cannot be compared.
NO_REPOSITORY = {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "url.file:///nowhere/.insteadOf", "GIT_CONFIG_VALUE_0": "https://github.com/"}


class ControlSelectionPins:
    """lint_controls.sh --changed for the tool pins (lint-tools.env) and the known-red list: a pin runs what runs its
    tool, one that no rule knows everything; a known-red entry its own test. (Of verus-lint, when its two versions can be compared, what
    they judge by other code: test_lint_tool_kinds.py.)"""

    PART_OF = "ControlSelection"

    def bumped(self, runs: list[str]) -> None:
        """Every suite whole, and of test_bar.py, which runs no lint tool, what reads the pins."""
        bar = "coral/tools/test_bar.py"
        self.assertEqual([r for r in runs if not r.startswith(bar)],
                         [r for r in self.FULL if r != bar])
        ids = next(r for r in runs if r.startswith(bar)).split()[1:]
        self.assertIn("ControlSelection.test_a_pin_that_no_rule_knows_runs_every_suite", ids)
        self.assertNotIn("ControlSelection.test_profile_edit_selects_what_reads_profiles", ids)

    def test_a_pin_that_no_rule_knows_runs_every_suite(self):
        runs, summary = self.select(PINS, env=self.root_base(lambda t: t.replace("VERUSFMT_VERSION=", "VERUSFMT_VERSION=9"), PINS) | {"LINT_CONTROLS_NO_LINT": "1"})
        self.bumped(runs)
        self.assertTrue(summary.startswith("selected: test_lint test_cap_delta"), summary)

    def test_another_verus_lint_that_cannot_be_compared_runs_every_control(self):
        # verus-lint 0.8.63 gave 227 new findings. Its version can change any rule, so every control runs, those that start
        # a lint tool too, although the bar leaves them to main for other edits. No suite that starts none of it.
        runs, _ = self.select(PINS, env=self.root_base(bump("VERUS_LINT"), PINS) | {"LINT_CONTROLS_NO_LINT": "1"} | NO_REPOSITORY)
        self.assertEqual(runs[:2], ["coral/tools/test_lint.py -j 6", "coral/tools/test_cap_delta.py"])
        self.assertNotIn("coral/tools/test_pr_size.py", [r.split()[0] for r in runs])

    def test_another_cargo_strata_runs_what_runs_it(self):
        runs, summary = self.select(PINS, env=self.root_base(bump("CARGO_STRATA"), PINS) | {"LINT_CONTROLS_NO_LINT": "1"})
        self.assertRegex(summary, r"; another version of a lint tool: asked [1-9]\d\d? of [1-9]\d{3} lint controls, those that it can change, and coral-main-tests asks the rest$")
        ids = runs[0].split()
        self.assertEqual(ids[0], "coral/tools/test_lint.py")
        for t in ("BoundaryLayers.", "Applications.", "ToolBuild.", "Clean.test_clean_tree_passes_both"):
            self.assertTrue([i for i in ids if i.startswith(t)], (t, ids))
        self.assertNotIn("WireDataOnly.test_each_form_of_source_is_refused", ids)
        self.assertNotIn("coral/tools/test_cap_delta.py", [r.split()[0] for r in runs])

    def test_a_verus_mutants_bump_runs_what_runs_it(self):  # not the full list
        no_lint = {"LINT_CONTROLS_NO_LINT": "1"}
        runs, summary = self.select(PINS, env=self.root_base(bump("VERUS_MUTANTS"), PINS) | no_lint)
        self.assertTrue(summary.startswith("selected: test_lint["), summary)
        for t in ("PlantedSites.test_every_planted_control_has_a_site",  # through the harness's planted_sites
                  "PlantedScoped.test_a_refusal_in_the_sites_module_passes_on_that_module_alone",
                  "LintGateSelection.test_manual_shards_run_each_package_once_and_every_failure_counts",
                  "ToolInstall.test_installed_tools_are_printed", "Clean.test_clean_tree_passes_both"):
            self.assertIn(t, runs[0])
        self.assertNotIn("Boundaries.test_model_name_in_core_and_the_serving_blocks", runs[0])
        # negative control: beside another version of verus-lint every control runs
        both = lambda t: bump("VERUS_LINT")(bump("VERUS_MUTANTS")(t))
        self.assertIn("coral/tools/test_lint.py -j 6", self.select(PINS, env=self.root_base(both, PINS) | no_lint | NO_REPOSITORY)[0])

    def test_a_comment_edit_of_the_pins_runs_clean(self):
        runs, _ = self.select(PINS, env=self.root_base(lambda t: t + "# planted comment\n", PINS))
        self.assertEqual(runs, ["coral/tools/test_lint.py -j 4 Clean.test_clean_tree_passes_both"])

    def test_the_pins_with_no_base_run_the_full_list(self):  # negative control: fail closed
        self.assertEqual(self.select(PINS)[0], self.FULL)

    def test_known_red_entry_removal_runs_that_test_only(self):
        entry = (f'\n[[red]]\nid = "coral/tools/test_lint.py::{RED_ID}"\nreason = "r"\nowner = "o"\n'
                 "expires = 2026-12-18T12:00:00-08:00\n")
        runs, summary = self.select(KNOWN_RED, env=self.root_base(lambda t: t + entry, KNOWN_RED))
        self.assertEqual(runs, [f"coral/tools/test_lint.py -j 4 {RED_ID}"])
        self.assertTrue(summary.startswith("selected: test_lint[1 tests]"), summary)

    def test_known_red_entry_naming_no_suite_runs_the_full_list(self):  # negative control: fail closed
        entry = '\n[[red]]\nid = "nowhere.py::X.test_y"\nreason = "r"\nowner = "o"\nexpires = 2026-12-18T12:00:00-08:00\n'
        runs, _ = self.select(KNOWN_RED, env=self.root_base(lambda t: t + entry, KNOWN_RED))
        self.assertIn("coral/tools/test_lint.py -j 6", runs)
