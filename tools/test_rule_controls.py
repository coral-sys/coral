#!/usr/bin/env python3
"""Every rule in config/lint-rules/ has a control in tools/lint_tests/, and an edit of a rule file runs that control before the
merge: test_lint.py's plan(), asked for each rule file, must select it. A suite of its own in lint_controls.sh's list, so
an edit of any rule file runs it (about 6 s; it starts no lint tool).

Run: python3 coral/tools/test_rule_controls.py
"""

from __future__ import annotations

import ast
import functools
import importlib.util
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(HERE / "lint_tests"))
from lint_harness import control_files, with_family  # noqa: E402

ME = "coral/tools/test_lint.py"


def rule_selector():
    """tools/test_lint.py as a module (it defines no test), its reads of the suites kept over many plan() calls."""
    name = "coral_lint_runner_for_rule_controls"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "test_lint.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        source = mod._Source()
        mod._Source = lambda: source
        mod._suite_names, mod._suite_parts = functools.cache(mod._suite_names), functools.cache(mod._suite_parts)
        sys.modules[name] = mod
    return sys.modules[name]


@functools.cache
def parsed(path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def controls_of(ids: set[str]) -> dict[str, tuple[set[str], set[str]]]:
    """The controls of the rules `ids`, read from the control files without plan()'s own attribution: control file ->
    (its classes, its tests that hold a rule's id, directly or through a module constant; none when only a helper of the
    file does)."""
    def holds(node, names=frozenset()) -> bool:
        return any(isinstance(x, ast.Constant) and x.value in ids or isinstance(x, ast.Name) and x.id in names
                   for x in ast.walk(node))
    out = {}
    for path in control_files():
        tree = parsed(path)
        if not holds(tree):
            continue
        names = frozenset(t.id for n in tree.body if isinstance(n, ast.Assign) and holds(n.value)
                          for t in n.targets if isinstance(t, ast.Name))
        classes = [c for c in tree.body if isinstance(c, ast.ClassDef)]
        out[path.name] = ({c.name for c in classes},
                          {f"{c.name}.{m.name}" for c in classes for m in c.body
                           if isinstance(m, ast.FunctionDef) and m.name.startswith("test") and holds(m, names)})
    return out


class RuleControls(unittest.TestCase):
    """Every rule in config/lint-rules/ has a control, and an edit of a rule file runs its own (plan())."""

    def assert_selected(self, controls: dict, got: set[str]) -> None:
        for name, (classes, tests) in controls.items():
            self.assertEqual(tests - got, set(), f"{name}: controls an edit of the rule would not run")
            self.assertTrue(tests or any(g.split(".")[0] in classes for g in got), f"{name}: no test of it is selected")

    def test_every_rule_file_selects_its_own_controls(self):
        suites = re.search(r"^SUITES=\((.*?)\)", (HERE / "lint_controls.sh").read_text(), re.S | re.M).group(1).split()
        uncontrolled = set()
        for f in sorted((WS / "config/lint-rules").glob("*.toml")):
            ids = set(re.findall(r"^\[ast\.rules\.([\w-]+)\]", f.read_text(encoding="utf-8"), re.M))
            controls = controls_of(with_family(ids))
            why, sel = rule_selector().plan([f"coral/config/lint-rules/{f.name}"], suites)
            with self.subTest(rule=f.name):
                self.assertIsNone(why)
                self.assertIn(ME, sel)
                if sel[ME]:  # empty: the whole suite
                    self.assert_selected(controls, set(sel[ME]))
            if not controls:
                uncontrolled |= ids
        self.assertEqual(uncontrolled, set(), "a rule with no control in tools/lint_tests/")

    def test_a_files_own_ceiling_has_size_hards_controls_and_no_other_instance_has_its_rules(self):
        self.assertIn("Hygiene.test_a_file_over_2000_lines_cannot_grow_past_its_ceiling", controls_of(with_family({"size-hard-std-fx-planted"}))["test_hygiene.py"][1])
        for other in ("closed-by-default-planted", "size-planted", "size-hardplanted"):  # planted: each is a rule without a control
            self.assertEqual(controls_of(with_family({other})), {}, other)

    def test_a_selection_that_misses_a_rules_control_is_refused(self):  # negative control: a mapping that drifted
        with self.assertRaises(AssertionError):
            self.assert_selected(controls_of({"raw-copy-callsite"}), {"MappedHostCopiesOnly.test_copies_pass"})
        print(f"  [{self._testMethodName}] rejected as expected")


if __name__ == "__main__":
    unittest.main()
