import importlib.util
import re
import sys

from bar_harness import HERE


class ControlSelectionLintSh:
    PART_OF = "ControlSelection"

    LINT_SH = "coral/tools/lint.sh"

    def test_lint_sh_one_gate_edit_selects_its_tests_only(self):  # not the full list
        # The live lint.sh adds a line to the kbuild gate's function: Clean, the tests that run lint.sh, no other suite.
        runs, summary = self.select(self.LINT_SH, env=self.root_base(
            lambda t: t.replace("kbuild_tests() {\n", "kbuild_tests() {\n  : planted\n", 1), self.LINT_SH))
        self.assertEqual([r.split()[0] for r in runs], ["coral/tools/test_lint.py"])
        for t in ("Clean.test_clean_tree_passes_both", "LintGateSelection.test_only_runs_the_named_gate_and_names_the_rest",
                  "LintShGates.test_live_file_cuts_into_one_section_per_gate"):
            self.assertIn(t, runs[0])
        self.assertNotIn("LayersVendorFfi.test_core_runtime_never_imports_vendor_ffi", runs[0])
        self.assertTrue(summary.startswith("selected: test_lint["), summary)
        # negative control: an edit of the prsize gate keeps the suite of the script it runs
        runs, _ = self.select(self.LINT_SH, env=self.root_base(
            lambda t: re.sub(r"(?m)^step prsize .*\n", lambda m: m.group(0) + ": planted\n", t, 1), self.LINT_SH))
        self.assertIn("coral/tools/test_pr_size.py", [r.split()[0] for r in runs])

    def test_lint_sh_shared_edit_selects_the_full_list(self):  # negative control: fail closed
        runs, summary = self.select(self.LINT_SH, env=self.root_base(
            lambda t: t.replace("step() {\n", "step() {\n  : planted\n", 1), self.LINT_SH))
        self.assertEqual(runs, self.FULL)
        self.assertTrue(summary.startswith("full list (coral/tools/lint.sh changed: line "), summary)
        self.assertIn("of setup changed", summary)

    def test_lint_sh_gate_edit_never_drops_a_test_that_exercises_it(self):  # negative control, every gate
        # For an edit inside each gate's section of the live lint.sh, the selection keeps Clean, every test that runs
        # lint.sh's gates, every test naming the gate and the own suite of each tools/ script the section runs.
        spec = importlib.util.spec_from_file_location("test_lint_for_test_bar", HERE / "test_lint.py")
        tl = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = tl
        spec.loader.exec_module(tl)
        live = (self.ROOT / self.LINT_SH).read_text()
        sh, src, lines = tl.LintSh(live), tl._Source(), live.splitlines()
        suites = [r.split()[0] for r in self.FULL]
        for k, gates in sh.gates.items():
            first = sh.region.index(k)  # the base has one more line after the section's `echo "== ` line
            base = "\n".join(lines[:first + 1] + [": planted"] + lines[first + 1:]) + "\n"
            with self.subTest(gates=sorted(gates)):
                runs, summary = self.select(self.LINT_SH, env=self.root_base(lambda t: base, self.LINT_SH))
                self.assertTrue(summary.startswith("selected: "), summary)
                sel = {r.split()[0]: r.split()[1:] for r in runs}
                want = src.tests_of(tl.BASELINE) | src.tests_for_lines(src.lint_sh_gate_runs())
                for g in gates:
                    want |= src.tests_for_lines(src.string_lines(g, exact=True))
                got = sel.get(suites[0], ["-j", "4"])[2:] or src.all_tests()
                self.assertEqual(want - set(got if suites[0] in sel else []), set())
                for t in sh.tools(k):
                    if f"coral/tools/test_{t.rsplit('.', 1)[0]}.py" in suites:
                        self.assertIn(f"coral/tools/test_{t.rsplit('.', 1)[0]}.py", sel)
