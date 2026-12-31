import shutil
import subprocess

from bar_harness import HERE


class BarOwnTests:
    """A request's check runs the tests that the request itself adds or edits, and no other: the crates' other tests and the tools' suites are asked of
    main's newest commit. BAR_ALL_TESTS=1, which the other tests here have from clean_env, runs them all."""

    PART_OF = "Bar"

    def with_module(self, edit: str, text: str = "#[test]\nfn t() {}\n") -> None:
        """alpha has a test module; the diff under test edits `edit` alone."""
        (self.ws / "alpha/src/lib.rs").write_text((self.ws / "alpha/src/lib.rs").read_text() + "#[cfg(test)]\nmod own_tests;\n")
        (self.ws / "alpha/src/own_tests.rs").write_text("#[test]\nfn old() {}\n")
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "a test module"], check=True)
        self.commit(edit, text)

    def test_an_edit_of_a_crate_that_edits_no_test_runs_none(self):
        self.with_module("alpha/src/lib.rs", "// edit\n")
        rc, out = self.bar(BAR_ALL_TESTS="")
        self.assertEqual((rc, self.ran_binaries()), (0, []), out)
        self.assertIn("the diff edits no test of these crates, theirs are left to coral-main-tests: alpha", self.row(out, "test"))
        rc, out = self.bar()  # control: with all of them
        self.assertEqual((rc, self.ran_binaries()), (0, ["alpha/alpha"]), out)

    def test_the_tests_that_it_edits_run_and_a_red_one_is_red(self):
        self.with_module("alpha/src/own_tests.rs")
        rc, out = self.bar(BAR_ALL_TESTS="")
        self.assertEqual((rc, self.ran_binaries()), (0, ["alpha/alpha own_tests::"]), out)
        self.assertIn("own tests run: alpha: the tests the diff adds or edits (unit: own_tests", self.row(out, "test"))
        rc, out = self.bar(BAR_ALL_TESTS="", STUB_TEST_FAIL_ON="own_tests::")
        self.assertEqual(rc, 1, out)

    def test_an_edited_lint_rule_asks_its_own_controls(self):
        """One more allowed line in a rule's file must ask that rule's controls, or it is green here and refused on main."""
        rule = "/".join(("config", "lint-rules", "one-rule.toml"))  # in parts: a file that names the folder is asked for every rule
        (self.ws / "tools/test_lint.py").write_text("""import os, sys
def asked_by(paths):
    own = {"coral/tools/test_lint.py": ["OneRule.test_a", "OneRule.test_b"], "coral/tools/test_other.py": ["Other.test_c"]}
    return "no list" if os.environ.get("STUB_NO_LIST") else own if paths in (["coral/%s"], ["coral/alpha/src/moved.rs"], ["coral/gamma/Cargo.toml"]) else {}
if __name__ == "__main__":
    print("controls", *sys.argv[1:])
    sys.exit(int(os.environ.get("STUB_RULE_RC", "0")))
""" % rule)
        (self.ws / "tools/test_other.py").write_text("import sys\nprint('other', *sys.argv[1:])\n")
        (self.ws / "alpha/src/moved.rs").write_text("pub fn moved() {}\n")
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qam", "a stand-in for test_lint.py"], check=True)
        self.commit(rule, "# edit\n")
        rc, out = self.bar(BAR_ALL_TESTS="")
        self.assertEqual(rc, 0, out)
        self.assertIn("rule-controls", self.row(out, "lint"))
        self.assertEqual((self.stub / "lint_controls.changed").read_text().split(), [])  # its readers are asked by --also alone
        self.assertIn("controls -j 4 OneRule.test_a OneRule.test_b\n", out)
        self.assertIn("other Other.test_c\n", out)
        for env, word in (({"STUB_RULE_RC": "1"}, "controls -j 4"), ({"STUB_NO_LIST": "1"}, "which controls ask an edited rule or a removed file is not known: no list")):
            rc, out = self.bar(BAR_ALL_TESTS="", **env)
            self.assertEqual(rc, 1, out)
            self.assertIn("FAILED: rule-controls", self.row(out, "lint"))
            self.assertIn(word, out)
        self.commit("alpha/src/lib.rs", "// edit\n")
        self.assertNotIn("rule-controls", self.row(self.bar(BAR_ALL_TESTS="")[1], "lint"))
        # a file that goes and a crate whose name goes ask the controls that say them; a crate's manifest with another edit asks none
        (self.ws / "alpha/src/moved.rs").unlink()
        self.commit("alpha/src/lib.rs", "// its file goes\n")
        rc, out = self.bar(BAR_ALL_TESTS="")
        self.assertEqual(rc, 0, out)
        self.assertIn("controls -j 4 OneRule.test_a OneRule.test_b\n", out)
        self.assertEqual(self.bar(BAR_ALL_TESTS="", STUB_RULE_RC="1")[0], 1)
        self.commit("gamma/Cargo.toml", "# a note\n")
        self.assertNotIn("rule-controls", self.row(self.bar(BAR_ALL_TESTS="")[1], "lint"))
        (self.ws / "gamma/Cargo.toml").write_text((self.ws / "gamma/Cargo.toml").read_text().replace('name = "gamma"', 'name = "delta"'))
        self.commit("gamma/Cargo.toml", "")
        self.assertIn("controls -j 4 OneRule.test_a OneRule.test_b\n", self.bar(BAR_ALL_TESTS="")[1])

    def test_a_lost_import_is_red_and_is_named(self):
        top = self.ws.parent / "ci"
        top.mkdir(exist_ok=True)
        (top / "type_users.py").write_text("import os, sys\nif sys.argv[1:2] != ['--lost']:\n    sys.exit(0)\nif os.environ.get('STUB_BREAKS'):\n    raise ValueError('planted')\n"
                                           "print('coral/w/src/a.rs: imports alpha::gone, which this change takes away')\nsys.exit(1)\n")
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "a stand-in for type_users.py"], check=True)
        self.commit("alpha/src/lib.rs", "// edit\n")
        rc, out = self.bar(BAR_ALL_TESTS="")
        self.assertEqual(rc, 1, out)
        self.assertIn("  lint: lost-names: coral/w/src/a.rs: imports alpha::gone, which this change takes away", out)
        rc, out = self.bar(BAR_ALL_TESTS="", STUB_BREAKS="1")  # control: a program that breaks names nothing
        self.assertEqual(rc, 0, out)
        self.assertIn("lost-names: no answer (exit 1); an import of a name that is gone is left to main", out)

    def test_a_new_lint_rule_is_tried_on_the_requests_that_are_about_to_land(self):
        (self.ws / "tools/try_rules.py").write_text("import os, sys\nprint('asked', sys.argv[sys.argv.index('--on') + 1])\nif os.environ.get('STUB_BREAKS'):\n    raise ValueError('planted')\n"
                                                    "print('try-rules: #7 would be refused: error[new]: coral/b.rs:1:1: says fresh')\nprint('try-rules: new on 1 of 2 requests that have passed or are signed: 1 finding(s)')\nsys.exit(1)\n")
        subprocess.run([*self.git, "add", "-A"], check=True)
        (self.ws / "tools/test_lint.py").write_text("def asked_by(paths):\n    return {}\n")  # no control of the rule: rule-controls has nothing to run
        subprocess.run([*self.git, "commit", "-qam", "stand-ins for try_rules.py and test_lint.py"], check=True)
        self.commit("/".join(("config", "lint-rules", "new.toml")), '[ast.rules.new]\nkind = "x"\n')
        on = f"7:{'a' * 40},8:{'b' * 40}"
        rc, out = self.bar(BAR_ALL_TESTS="", CORAL_TRY_ON=on)
        self.assertEqual(rc, 1, out)
        self.assertIn("asked " + on, out)
        self.assertIn("  lint: try-rules: try-rules: #7 would be refused: error[new]: coral/b.rs:1:1: says fresh", out)
        self.assertRegex(self.row(out, "lint"), r"try-rules \d+ s \(1 of 2 asked\)")
        rc, out = self.bar(BAR_ALL_TESTS="", CORAL_TRY_ON=on, STUB_BREAKS="1")  # control: a program that breaks refuses nobody
        self.assertEqual(rc, 0, out)
        self.assertIn("try-rules: no answer (exit 1); whom the rule meets is seen on main", out)
        self.assertNotIn("try-rules", self.row(self.bar(BAR_ALL_TESTS="")[1], "lint"))  # nobody to try it on
        self.commit("alpha/src/lib.rs", "// edit\n")
        self.assertNotIn("try-rules", self.row(self.bar(BAR_ALL_TESTS="", CORAL_TRY_ON=on)[1], "lint"))  # no rule is touched

    def test_a_test_that_waits_for_old_words_is_red_and_is_named(self):  # else main is red in a test that no check of the request runs
        def put(rel, text):  # in place of what stands there
            (self.ws / rel).write_text(text)
            self.commit(rel, "")
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        shutil.copy(HERE.parent.parent / "ci/old_quotes.py", ci / "old_quotes.py")
        subprocess.run([*self.git, "add", "-A"], check=True)
        self.commit("alpha/src/lib.rs", 'pub fn f() { panic!("no plugin has the row\'s id {}", 1) }\n')
        self.commit("tests/external/run/tests/refused.rs", 'fn t() { asks("no plugin has the row\'s id"); }\n')
        base = subprocess.run([*self.git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        put("alpha/src/lib.rs", 'pub fn f() { panic!("no plugin has the operator\'s id {}", 1) }\n')
        rc, out = self.bar(base=base, BAR_ALL_TESTS="")
        self.assertEqual(rc, 1, out)
        self.assertIn('  lint: old-quotes: coral/tests/external/run/tests/refused.rs:1: waits for "no plugin has the row\'s id", which no source says any more', out)
        put("tests/external/run/tests/refused.rs", 'fn t() { asks("no plugin has the operator\'s id"); }\n')
        rc, out = self.bar(base=base, BAR_ALL_TESTS="")
        self.assertEqual(rc, 0, out)
        (ci / "old_quotes.py").write_text("raise ValueError('planted')\n")  # a program that breaks names nothing
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "it breaks"], check=True)
        self.assertEqual(self.bar(base=base, BAR_ALL_TESTS="")[0], 0)

    def test_the_tool_suites_run_for_an_edited_tool_or_control_file_alone(self):
        """A page is handed over as well, but only as a file whose readers are asked beside the check's own suites (--also)."""
        calls = lambda: self.args("lint_controls.sh") if (self.stub / "lint_controls.sh.args").exists() else ""
        self.commit("README.md", "edit\n")
        rc, out = self.bar(BAR_ALL_TESTS="")
        self.assertEqual(rc, 0, out)
        self.assertIn(" ALSO=coral/README.md ", calls())
        self.assertEqual((self.stub / "lint_controls.changed").read_text().split(), [])
        self.commit("tools/lint_tests/test_day0_ratchets.py", "# edit\n")
        rc, out = self.bar(BAR_ALL_TESTS="")
        self.assertIn("--changed", calls(), out)
        self.assertEqual((self.stub / "lint_controls.changed").read_text().split(), ["coral/tools/lint_tests/test_day0_ratchets.py"])
        self.commit("tools/hygiene.py", "# edit\n")
        self.bar(BAR_ALL_TESTS="")
        self.assertEqual((self.stub / "lint_controls.changed").read_text().split(), ["coral/tools/hygiene.py"])
