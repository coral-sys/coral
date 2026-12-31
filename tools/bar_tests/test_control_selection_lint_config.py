from unittest import mock


class ControlSelectionLintConfig:
    PART_OF = "ControlSelection"

    LINT_ROOT = "coral/verus-lint.toml"

    def test_a_comment_edit_of_the_lint_root_selects_clean(self):  # not the full list, which is nearly all of a bar's time
        runs, _ = self.select(self.LINT_ROOT, env=self.root_base(lambda t: t + "# planted comment\n", self.LINT_ROOT))
        self.assertEqual(runs, ["coral/tools/test_lint.py -j 4 Clean.test_clean_tree_passes_both"])

    def test_a_value_edit_of_the_lint_root_selects_its_readers(self):
        # A value decides which files are test code or which rules load, so any lint control may change: that suite
        # whole, and the other suites that name the file.
        for what, edit in (("a test file glob", lambda t: t.replace("test_files = [", 'test_files = [ "planted/**",', 1)),
                           ("the rule directory", lambda t: t.replace("include = [", 'include = ["planted.d", ', 1)),
                           ("a new key", lambda t: "made_up = false\n" + t)):
            with self.subTest(what=what):
                runs, _ = self.select(self.LINT_ROOT, env=self.root_base(edit, self.LINT_ROOT))
                self.assertEqual(runs[:2], ["coral/tools/test_lint.py -j 6", "coral/tools/test_cap_delta.py"])
                self.assertTrue(all(r.startswith("coral/tools/test_bar.py ControlSelection.") for r in runs[2:]), runs)
                self.assert_the_guards_reading_runs(runs)

    def test_a_lint_root_edit_that_cannot_be_read_selects_the_full_list(self):  # negative control: fail closed
        for env in (None, self.root_base(lambda t: t + "x = [\n", self.LINT_ROOT)):
            with self.subTest(env=env):
                runs, summary = self.select(self.LINT_ROOT, env=env)
                self.assertEqual(runs, self.FULL)
                self.assertTrue(summary.startswith(f"full list ({self.LINT_ROOT} changed"), summary)

    def test_a_rule_file_selects_its_own_controls(self):
        runs, _ = self.select("coral/config/lint-rules/capability-hygiene.toml")
        self.assertEqual([r.split()[0] for r in runs],
                         ["coral/tools/test_lint.py", "coral/tools/test_cap_delta.py", "coral/tools/test_rule_controls.py",
                          "coral/tools/test_hygiene.py",  # its structural-rule pins read config/lint-rules
                          "coral/tools/test_bar.py"])
        self.assert_the_guards_reading_runs(runs)
        tests = runs[0].split()
        self.assertIn("PortedSourceRules.test_capability_plain_and_owned_values_pass", tests)
        self.assertNotIn("MappedHostCopiesOnly.test_copies_pass", tests)  # another rule's

    def assert_the_guards_reading_runs(self, runs: list[str]) -> None:
        """Of test_bar.py, at least the tests of the sign guard's reading of the real rules (test_rules_of_this_tree.py)."""
        [bar] = [r.split()[1:] for r in runs if r.startswith("coral/tools/test_bar.py ")]
        self.assertEqual([t for t in bar if t.startswith("RulesOfThisTree.")],
                         ["RulesOfThisTree.test_a_key_that_the_guard_does_not_know_is_named", "RulesOfThisTree.test_the_rules_of_this_tree_are_read"])
        self.assertEqual([t for t in bar if t.startswith("RulesInLock.")], [])  # its cases are made up: no rule's edit changes them

    def test_an_edit_of_a_rule_that_the_sign_guard_reads_runs_its_reading(self):
        # a new key in this rule can turn red only the one test that reads the real rules, so the bar must pick that test.
        self.assert_the_guards_reading_runs(self.select("coral/config/lint-rules/tcb-uninterp-assumptions.toml")[0])

    def test_the_supply_chain_configuration_selects_nothing(self):  # not the full list, which takes minutes
        runs, summary = self.select("coral/deny.toml")
        self.assertEqual(runs, [])
        self.assertTrue(summary.startswith("selected: none"), summary)
        # beside another file it adds nothing to that file's selection
        env = self.root_base(lambda t: t + "# planted comment\n", self.LINT_ROOT)
        self.assertEqual(self.select("coral/deny.toml", self.LINT_ROOT, env=env)[0], self.select(self.LINT_ROOT, env=env)[0])

    def test_the_supply_chain_configuration_runs_all_once_the_lint_gate_reads_it(self):  # negative control
        import test_lint  # noqa: PLC0415
        suites = ["coral/tools/test_lint.py"]
        self.assertEqual(test_lint.plan(["coral/deny.toml"], suites), (None, {}))
        real = test_lint.Path.read_text
        for line in ("step deny cargo deny --config deny.toml check", 'step deny bash "$here/deny_check.sh"'):
            def with_step(path, *a, line=line, **k):
                return real(path, *a, **k) + (f"{line}\n" if path.name == "lint.sh" else "")

            with self.subTest(line=line), mock.patch.object(test_lint.Path, "read_text", with_step):
                why, _ = test_lint.plan(["coral/deny.toml"], suites)
                self.assertTrue(why and why.startswith("coral/deny.toml changed"), why)
