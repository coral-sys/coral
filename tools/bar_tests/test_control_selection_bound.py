"""ControlSelection part: what a check leaves to main of the tool suites' tests that a change selects (lint_controls.sh LINT_CONTROLS_WITHIN_S, control_shards.py --within)."""

import re
import shutil
import subprocess
import tempfile
import types
from pathlib import Path
from unittest import mock

from bar_harness import HERE, clean_env, control_shards, listed_once


class ControlSelectionBound:
    PART_OF = "ControlSelection"

    # A suite with one part: seconds as recorded, and a room of ten.
    COSTS = {"Tests.test_c1": 1, "Tests.test_c2": 1, "Tests.test_c3": 1, "Tests.test_c4": 1, "Tests.test_names_it": 4, "Tests.test_dear": 9, "Sign.test_guard": 2}

    def bounded(self, change: dict[str, str], plan: str = "", table: str | None = None, tool: str = "echo one\n", dear: str = "pass", also: bool = False, **env: str) -> tuple[set[str], str]:
        """The tests of the small suite that a check with `change` starts, and all that lint_controls.sh says."""
        with tempfile.TemporaryDirectory() as d:
            tools = Path(d) / "coral/tools"
            (tools / "bar_tests").mkdir(parents=True)
            suite = "coral/tools/test_" + "bar.py"
            text = (HERE / "lint_controls.sh").read_text()
            (tools / "lint_controls.sh").write_text(re.sub(r"(?ms)^SUITES=\(.*?\)$", f"SUITES=({suite})", text))
            shutil.copy(HERE / "control_shards.py", tools)
            (tools / "control_shards.tsv").write_text(table or "".join(f"{suite}\t{t}\t{s}\n" for t, s in self.COSTS.items()))
            (tools / "test_lint.py").write_text(f"import sys\ndata_files, whole_tree_tests = lambda *a: [], lambda *a: dict()\nif __name__ == '__main__' and sys.argv[1] == '--plan': print({plan or 'full	every one'!r})\n")
            (tools / ("test_" + "bar.py")).write_text("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).parent / 'bar_tests'))\nfrom test_needs_sign import *\nfrom test_others import *\n")
            (tools / "bar_tests/test_needs_sign.py").write_text("import unittest\nclass Sign(unittest.TestCase):\n    def test_guard(self): pass\n")
            (tools / "bar_tests/test_others.py").write_text("import unittest\nclass Tests(unittest.TestCase):\n" + "".join(
                f"    def {t.split('.')[1]}(self):\n        {'alpha_beta = 1' if 'names' in t else dear if 'dear' in t else 'pass'}\n" for t in self.COSTS if t.startswith("Tests")))
            (tools / "tool.sh").write_text(tool)
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
            git("init", "-q")
            git("add", "-A")
            git("commit", "-qm", "main")
            base = git("rev-parse", "HEAD")
            for f, (old, new) in ((f, t.split(" => ")) for f, t in change.items()):
                p = tools / f
                p.write_text(p.read_text().replace(old, new) if p.is_file() else new)
            git("add", "-A")
            git("commit", "-qm", "the change")
            changed = Path(d) / "changed"
            changed.write_text("".join(f"coral/tools/{f}\n" for f in change))
            r = subprocess.run(["bash", str(tools / "lint_controls.sh"), "--changed", str(changed), "--summary", f"{d}/summary", "--dry-run"], cwd=d, capture_output=True, text=True,
                               env=clean_env(**{"CORAL_PLAN_BASE": base, "LINT_CONTROLS_WITHIN_S": "10", "LINT_CONTROLS_PARTS": "1", "LINT_CONTROLS_ALSO": str(changed) if also else "", **env}))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            ran = re.search(rf"(?m)^== lint-controls: python3 {re.escape(suite)}(.*)$", r.stdout)
            self.assertIsNotNone(ran, r.stdout + r.stderr)
            return set(ran[1].split()) or set(self.COSTS), r.stdout + (Path(d) / "summary").read_text()

    def test_the_cheapest_run_and_the_dear_one_is_left_by_name(self):
        ran, out = self.bounded({"tool.sh": "one => alpha_beta"})
        self.assertEqual(ran, set(self.COSTS) - {"Tests.test_dear"})  # the guard, the one that names what changed, the four cheap ones
        self.assertIn("LEFT TO MAIN: full list (every one), 1 tests of 9 recorded seconds are left to main", out)
        self.assertIn("test_" + "bar:Tests.test_dear", out)
        self.assertIn("1 tests of 9 recorded seconds left to main (of 1 suites", out)

    def test_a_test_that_is_tied_to_the_edited_file_runs_though_the_choice_left_it(self):
        """The merge base did not reach --also, so the tests that hold every list of the guards to a rule were asked by no check, and three landings in a week turned main red by them."""
        holds = "[move_rights.lists(f) for f in HERE.glob('*.py')]"
        for line, dear, also, runs in (("A = 'std/devices'", holds, True, True), ("A = 1", holds, True, False), ("A = 'std/devices'", "pass", True, False), ("A = 'std/devices'", holds, False, False)):
            with self.subTest(line=line, dear=dear, also=also):
                ran, out = self.bounded({"tool.py": f"x => {line}\n"}, dear=dear, also=also)
                self.assertEqual("Tests.test_dear" in ran, runs, out)
                self.assertEqual("ALSO ASKED: 1 tests of 9 recorded seconds, because they hold every list of the guards to a rule" in out, runs, out)
                self.assertNotIn("is not known", out)

    def test_what_the_choice_left_is_asked_by_a_tie_to_the_file_alone(self):
        bar = "coral/tools/test_" + "bar.py"
        costs = {(bar, "T.a"): 40.0, (bar, "T.b"): 4.0, (bar, "T.c"): 9.0, (bar, "T.d"): 1.0}
        got = {(bar, "T.a"), (bar, "T.b"), (bar, "T.d")}
        none = {k: (lambda *a: set()) for k in ("by_value", "guard_lists", "by_path", "copied", "listing", "real_tree")}
        ask = lambda chosen, asked: control_shards.also([chosen], [asked], ["ci/x.py"], [bar], costs)[0]  # noqa: E731
        for kind, more in (("guard_lists", "\tT.b\tT.a"), ("by_path", "\tT.b\tT.a"), ("copied", "\tT.b\tT.a"), ("listing", "\tT.b"), ("by_value", ""), ("real_tree", "")):
            with self.subTest(kind), mock.patch.multiple(control_shards, **none | {kind: lambda *a: got}):
                self.assertEqual(ask(f"{bar}\tT.d", bar), [f"{bar}\tT.d{more}"])
                self.assertEqual(ask(f"{bar}\tT.d", "full\tevery one"), [f"{bar}\tT.d{more}"])
                self.assertEqual(ask(bar, bar), [bar])  # control: it runs whole

    def test_an_edited_test_runs_whatever_it_costs_and_so_does_a_guard_of_signs(self):
        ran, _ = self.bounded({"bar_tests/test_others.py": "test_dear(self):\n        pass => test_dear(self):\n        x = 1"})
        self.assertEqual(ran, {"Tests.test_dear", "Sign.test_guard"})
        ran, _ = self.bounded({"bar_tests/test_others.py": "import unittest => import unittest\n# a word"})  # control: a file edited beside its tests
        self.assertNotIn("Tests.test_dear", ran)

    def test_a_test_that_names_the_change_goes_before_cheaper_ones_up_to_half_of_the_room(self):
        ran, _ = self.bounded({"tool.sh": "one => alpha_beta"}, LINT_CONTROLS_WITHIN_S="9")
        self.assertNotIn("Tests.test_names_it", ran)  # half of what the guard leaves is 3.5, and the cheap ones leave 3
        ran, _ = self.bounded({"tool.sh": "one => alpha_beta"})
        self.assertIn("Tests.test_names_it", ran)

    def test_the_guards_are_these_files(self):
        """A new test of what a sign reads is named by its file. The one that tells whether the sign reads all of affected.py was left to main, and main went red by it."""
        here = {f.name for f in HERE.glob("bar_tests/test_*.py") if control_shards.GUARDS.search(f"/{f.relative_to(HERE).as_posix()}")}
        self.assertEqual(here, {"test_" + n + ".py" for n in ("bar_needs_sign", "sign_homes", "move_" + "rights", "rules_of_this_tree", "rules_in_lock", "lock_closure", "gates_in_lock", "layers_in_lock", "bar_claim_reach")})  # one in parts: a test that says a tool's name is asked for all that the tool reads

    def test_a_test_that_names_the_shell_function_around_the_changed_line_goes_before_too(self):
        script = "alpha_beta() {\n  echo one\n}\nother_one() {\n  echo two\n}\n"
        costs = {**self.COSTS, "Tests.test_names_it": 3, **{f"Tests.test_c{i}": 2 for i in range(1, 5)}}  # of the 8 that the guard leaves, the four cheap ones take all
        table = "".join(f"coral/tools/test_{'bar.py'}\t{t}\t{s}\n" for t, s in costs.items())
        for word, chosen in (("one", True), ("two", False)):  # the line says no name; in the other function it is nobody's
            with self.subTest(word=word):
                ran, _ = self.bounded({"tool.sh": f"echo {word} => echo new"}, tool=script, table=table)
                self.assertEqual("Tests.test_names_it" in ran, chosen)
        self.assertEqual(control_shards.functions_around("a() {\n  x\n}\ny\nb() { z; }\nw\n", {2, 4, 6}), {"a"})
        self.assertEqual(control_shards.functions_around("a() {\n  x\n}\ny\nb() { z; }\nw\n", {5}), {"b"})
        lists = "names=(\n  one\n)\nshort=(a b)\ny\nf() {\n  own=1\n}\n"
        self.assertEqual([control_shards.functions_around(lists, {n}) for n in (1, 2, 4, 5, 7)], [{"names"}, {"names"}, set(), set(), {"f"}])  # a list over several lines holds its lines

    def test_only_what_the_plan_selects_is_chosen_from(self):
        suite = "coral/tools/test_" + "bar.py"
        ran, out = self.bounded({"tool.sh": "one => two"}, plan=f"{suite}\tTests.test_dear\tTests.test_c1", LINT_CONTROLS_WITHIN_S="5")
        self.assertEqual(ran, {"Tests.test_c1"})
        self.assertIn("LEFT TO MAIN: 1 tests", out)

    def test_every_test_runs_when_nobody_bounds_it_or_the_choice_fails_or_a_lint_tool_is_another(self):
        for what, change, more in (("no bound", {"tool.sh": "one => two"}, {"LINT_CONTROLS_WITHIN_S": ""}), ("no merge base", {"tool.sh": "one => two"}, {"CORAL_PLAN_BASE": ""}),
                                   ("a table that does not read", {"tool.sh": "one => two"}, {"table": "no table\n"}), ("another lint tool", {"lint-tools.env": "x => X=1\n"}, {})):
            with self.subTest(what=what):
                ran, out = self.bounded(change, **more)
                self.assertEqual(ran, set(self.COSTS), out)
                self.assertNotIn("LEFT TO MAIN", out)
                self.assertEqual("so every entry runs" in out, "table" in more, out)

    def test_what_a_lint_tool_needs_before_its_first_case_takes_room(self):
        lint = "coral/tools/test_" + "lint.py"
        ids = listed_once(lint)[:30]
        plan, table = ["\t".join([lint, *ids])], {(lint, i): 1.0 for i in ids}
        for ready, runs in ((0, 5), (3, 2), (5, 0)):
            out, left = control_shards.within(plan, 5, 1, [], "HEAD", ready=ready, table=table)
            self.assertEqual((sum(len(ln.split("\t")) - 1 for ln in out), len(left)), (runs, 30 - runs))
        self.assertEqual(control_shards.within(plan, 5, 1, [], "HEAD", keep=lint, table=table), (plan, []))  # a suite that is not to be bounded

    def test_a_test_that_reads_an_edited_tool_by_a_constant_is_asked(self):
        """A path built from parts is seen by no choice by the text: an edit of sign_same.py did not ask GatesInLock."""
        text = ("TOOLS = 'coral/tools'\nSAME = f'{TOOLS}/sign' + '_same.py'\nMORE = {'a': [ROOT / 'ci' / 'x.py']}\nTREE = listing()\ndef read(): return open(SAME)\ndef twice(): return read()\n"
                "class Shared(T):\n    def setUp(self): SAME\n    def test_a(self): pass\n    def test_b(self): pass\n"
                "class Part:\n    PART_OF = 'Bar'\n    def test_c(self): twice()\n    def test_d(self): MORE\n    def test_e(self): TREE, TOOLS\n")
        values = {"TOOLS": "coral/tools", "SAME": "coral/tools/sign_same.py", "MORE": {"a": [control_shards.ROOT / "ci" / "x.py"]}, "TREE": ["ci/x.py", *map(str, range(400))]}
        for changed, asks in (("coral/tools/sign_same.py", {"Shared.test_a", "Shared.test_b", "Bar.test_c"}), ("ci/x.py", {"Bar.test_d"}), ("coral/tools/other.py", set())):
            with self.subTest(changed=changed):
                self.assertEqual(control_shards.value_readers(text, values, {changed}), asks)
        same = "coral/tools/sign" + "_same.py"  # the real case
        got = control_shards.by_value(["coral/tools/test_" + "bar.py"], [same])
        self.assertIn(("coral/tools/test_" + "bar.py", "GatesInLock.test_the_gates_stand_under_no_condition"), got)

    def test_a_test_that_reads_a_file_by_a_table_of_a_tool_is_asked(self):
        """The sign guard's table names a workflow. A request took a job out of that file, and the test that holds the two together ran on main alone."""
        bar, flow = "coral/tools/test_" + "bar.py", ".github/workflows/coral-main-" + "probes.yml"
        ours = types.ModuleType("guard")
        ours.__file__, ours.LINES, ours.OTHER = str(control_shards.HERE / "guard.py"), {flow: 1}, {"ci/x.py": 1}
        away = types.ModuleType("away")
        away.__file__, away.LINES = "/usr/lib/away.py", {flow: 1}
        text = ("def each(): return guard.LINES\nclass T(U):\n    def test_a(self): guard.LINES.items()\n    def test_b(self): guard.OTHER\n    def test_c(self): each()\n    def test_d(self): away.LINES\n    def test_e(self): guard.lines()\n")
        self.assertEqual(control_shards.value_readers(text, {"guard": ours, "away": away}, {flow}), {"T.test_a", "T.test_c"})
        self.assertIn((bar, "PremiseAsk.test_the_lines_that_run_the_ledgers_rule_ask"), control_shards.by_value([bar], [flow]))  # the real case
        config = "/".join(("coral", "config"))
        self.assertEqual(control_shards.said_by_tools([flow, f"{config}/layers/no-tool-" + "says-this.toml", ".github/workflows/nor-" + "this.yml", "coral/a.rs", "ci/x.py"]), [flow])
        with mock.patch.object(control_shards, "by_value", lambda s, c: {(bar, "T.a")} if c == [flow] else set()), mock.patch.object(control_shards, "real_tree", lambda s, c: set()), \
                mock.patch.object(control_shards, "of_data", lambda s, c: []):
            for changed, more in ((flow, [f"{bar}\tT.a"]), ("coral/a.rs", ["none\tno control"])):
                self.assertEqual(control_shards.also(["none\tno control"], ["none\tno control"], [changed], [bar], {})[0], more)

    def test_a_test_that_says_a_piece_of_a_changed_line_goes_first(self):
        """With seven other files in the same request the cheapest took all the room, and the one that says the job that went was left."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)  # noqa: E731
            (root / "test_x.py").write_text('class T(U):\n    def test_a(self):\n        f("judges-it:", """\n text """)\n    def test_b(self):\n        f("another")\n    def test_c(self):\n        f("jobs:")\n')
            (root / "flow.yml").write_text("jobs:\n  judges-it:\n    x\n  other:\n")
            git("init", "-q"), git("add", "-A"), git("commit", "-qm", "x")
            (root / "flow.yml").write_text("jobs:\n  other:\n")
            tests = {("test_x.py", f"T.test_{c}") for c in "abc"}
            with mock.patch.object(control_shards, "ROOT", root):
                self.assertEqual(control_shards.quoting(tests, ["flow.yml"], "HEAD"), {("test_x.py", "T.test_a")})  # `jobs:` stands in no changed line
                self.assertEqual(control_shards.quoting(tests, ["flow.yml"], ""), set())
        bar = "coral/tools/test_" + "bar.py"
        costs = {(bar, "T.a"): 15.0, (bar, "T.b"): 9.0, (bar, "T.c"): 4.0}
        for first, want in (({(bar, "T.a")}, f"{bar}\tT.a\tT.c"), (set(), f"{bar}\tT.c\tT.b")):
            with mock.patch.object(control_shards, "by_value", lambda s, c: set(costs)), mock.patch.object(control_shards, "quoting", lambda *a: first), mock.patch.object(control_shards, "real_tree", lambda s, c: set()):
                self.assertEqual(control_shards.also(["none\tno control"], ["none\tno control"], ["ci/x.py"], [bar], costs)[0], [want])

    def test_what_is_asked_beside_the_choice_is_bounded_and_named(self):
        bar, items = "coral/tools/test_" + "bar.py", "coral/tools/test_" + "contract_items.py"
        costs = {(bar, "T.a"): 5.0, (bar, "T.b"): 9.0, (bar, "T.c"): 7.0, (bar, "T.d"): 1.0, (items, "L.q"): 0.6, (items, "L.r"): 1.9}
        ask = lambda chosen, asked, changed: control_shards.also(chosen, asked, changed, [bar, items], costs)  # noqa: E731
        with mock.patch.object(control_shards, "by_value", lambda s, c: {k for k in costs if k[0] == bar}), \
                mock.patch.object(control_shards, "real_tree", lambda s, c: {k for k in costs if k[0] == items} if c[0].endswith(".rs") else set()):
            out, say = ask([f"{items}\tL.x"], [f"{items}\tL.x"], ["ci/x.py"])
            self.assertEqual(out, [f"{bar}\tT.d\tT.a\tT.c", f"{items}\tL.x"])  # 13 s; the fourth would be 22
            self.assertRegex(say[1], r"^LEFT TO MAIN: 1 tests of 9 .*:T\.b$")
            out, say = ask(["none\tno control"], ["none\tno control"], ["coral/a.rs"])
            self.assertEqual((out, len(say)), ([f"{items}\tL.q"], 1))
            none = ["none\tno control"]
            self.assertEqual(ask(none, none, ["coral/x.md"]), (none, []))  # control: nothing to add
            self.assertEqual(ask([f"{bar}\tT.d"], [bar], ["ci/x.py"]), ([f"{bar}\tT.d"], []))  # what the plan names is its own to choose and to leave

    def test_the_suites_that_read_an_edited_list_are_asked_the_cheapest_first(self):
        """A list below release/replays came without its name in test_replay_sources.py: the check had asked no suite, and main was red."""
        suites, replays = control_shards.suites_of_lint_controls(), "coral/tools/test_" + "replay_sources.py"
        nothing = ["none\tno control"]
        out, say = control_shards.also(nothing, nothing, ["coral/" + "release/replays/mi210/two-gpus.txt"], suites, {(replays, i): 0.0 for i in control_shards.suite_ids(replays)})  # the cheapest, whatever else reads that folder
        self.assertIn(replays, [ln.split("\t")[0] for ln in out])
        self.assertTrue(any(x.startswith("ALSO ASKED, because they read an edited data file: ") and "test_replay_sources (" in x for x in say), say)
        a, b, c = "coral/tools/test_a.py", "coral/tools/test_b.py", "coral/tools/test_c.py"
        costs = {(a, "T.x"): 12.0, (b, "T.y"): 7.0, (c, "T.z"): 9.0}
        with mock.patch.object(control_shards, "of_data", lambda s, ch: [(a, ["T.x"]), (b, ["T.y"]), (c, ["T.z"])]):
            out, say = control_shards.also(nothing, nothing, ["x.txt"], [a, b, c], costs)
            self.assertEqual(out, [f"{b}\tT.y", f"{c}\tT.z"])  # 16 of 20 s, and the third is 12
            self.assertEqual(say, ["ALSO ASKED, because they read an edited data file: test_b (1 tests, 7 s), test_c (1 tests, 9 s)", "LEFT TO MAIN, because they read an edited data file: test_a (1 tests, 12 s)"])
            self.assertEqual(control_shards.also([f"{b}\tT.y"], [b, f"{a}\tT.x"], ["x.txt"], [a, b, c], costs)[0], [f"{b}\tT.y", f"{c}\tT.z"])  # what the plan names already stays as it was chosen
        self.assertEqual(control_shards.of_data(suites, ["coral/core/x.rs", "coral/tools/affected.py", "ci/x.py"]), [])  # control: sources and tools go by the other ways

    def test_of_a_suite_that_is_too_long_the_tests_that_name_an_edited_file_are_asked(self):
        """A new served target edited the page and the test of limit (8), and main was red by the one test of a suite of 44 s that holds them together."""
        suite = "coral/tools/test_" + "affected.py"
        want = "NamedFileTests.test_what_moves_a_served_target_asks_limit_8_of_it_before_the_merge"
        ids = [want, "NamedFileTests.test_test_fns_follow_inline_modules_and_skip_strings"]
        self.assertEqual(control_shards.that_name(suite, ids, ["coral/tests/plans/tests/served/left_in_scratch" + ".rs"]), [want])
        self.assertEqual(control_shards.that_name(suite, ids, ["coral/x.rs"]), [])  # control: too short a name says nothing
        nothing, costs = ["none\tno control"], {(suite, want): 2.0, (suite, ids[1]): 43.0}
        with mock.patch.object(control_shards, "of_data", lambda s, ch: [(suite, ids)]):
            out, say = control_shards.also(nothing, nothing, ["ci/bar_gate_" + "tests.tsv", "coral/a.toml"], [suite], costs)
        self.assertEqual(out, [f"{suite}\t{want}"])
        self.assertTrue(any(x.startswith("LEFT TO MAIN, because they read an edited data file: test_affected (2 tests, 45 s)") for x in say), say)

    def test_a_test_that_builds_the_path_it_reads_is_asked_when_that_file_changes(self):
        """A landing changed what running.rs says; the test that reads it by `f"runtime/serving/src/{f}.rs"` was not asked, and main was red."""
        bar, suites, nothing = "coral/tools/test_" + "bar.py", control_shards.suites_of_lint_controls(), ["none\tno control"]
        want, session = "PremiseAsk.test_this_tree_is_read_whole", "coral/runtime/serving/src/" + "running/passes.rs"
        self.assertIn((bar, want), control_shards.by_path(suites, [session]))
        out, say = control_shards.also(nothing, nothing, [session], suites, {(bar, want): 0.0})
        self.assertIn(want, "\n".join(out))
        self.assertTrue(any(x.startswith("ALSO ASKED: ") and "their own text says the path of an edited file" in x and f"test_bar:{want}" in x.split() for x in say), say)
        self.assertEqual(control_shards.by_path(suites, ["coral/runtime/serving/src/" + "no_such_file.rs", "coral/tools/affected.py"]), set())  # controls: no file; a tool goes by the other ways
        fn = lambda text: control_shards.ast.parse(text).body[0]  # noqa: E731
        reads = 'def t(self):\n    for f in ("a", "b"):\n        (ROOT / f"core/{f}.rs").read_text()\n    x = f"core/{y}.md", "std/z.rs"\n'
        self.assertEqual(control_shards.spelled(fn(reads)), {"core/a.rs", "core/b.rs", "core/", "std/z.rs"})
        self.assertEqual(control_shards.spelled(fn(reads.replace("ROOT", "made"))), set())  # control: a tree of its own

    def test_a_file_that_comes_or_goes_asks_the_tests_that_list_the_tree(self):
        """A request added a list beside a source; the test that holds every file of the tree to two patterns names no file, was not asked, and main was red."""
        with tempfile.TemporaryDirectory() as d:
            root, git = Path(d), lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
            (root / "coral/tools").mkdir(parents=True)
            (root / "coral/a.txt").write_text("a\n")
            (root / "coral/b.txt").write_text("b\n")
            (root / "coral/tools/test_tree.py").write_text('class T(U):\n    def test_all(self):\n        run(["git", "-C", str(HERE), "ls-files"])\n    def test_made(self):\n        run(["git", "-C", self.d, "ls-files"])\n    def helper(self):\n        run([HERE, "ls-files"])\n')
            git("init", "-q"), git("add", "-A"), git("commit", "-qm", "x")
            (root / "coral/a.txt").write_text("another\n")
            (root / "coral/b.txt").unlink()
            (root / "coral/new.txt").write_text("n\n")
            git("add", "-A"), git("commit", "-qm", "y")
            suite = "coral/tools/test_tree.py"
            with mock.patch.object(control_shards, "ROOT", root):
                ask = lambda *changed, base="HEAD~1": control_shards.listing([suite], list(changed), base)  # noqa: E731
                self.assertEqual((ask("coral/new.txt"), ask("coral/b.txt")), ({(suite, "T.test_all")},) * 2)
                self.assertEqual((ask("coral/a.txt"), ask("ci/x.py"), ask("coral/new.txt", base="")), (set(),) * 3)  # controls: an edit, a file outside, no base
        want = "PremiseAsk.test_the_files_that_make_a_graph_are_where_the_list_says"
        with mock.patch.object(control_shards, "git", lambda *a: "coral/new.txt\n"):
            real = control_shards.listing(control_shards.suites_of_lint_controls(), ["coral/new.txt"], "HEAD")
        self.assertIn(("coral/tools/test_" + "bar.py", want), real)

    def test_a_tool_that_a_test_copies_by_its_bare_name_asks_it(self):
        """`for f in ("py_suites.py", ..): shutil.copy(.. / "ci" / f, ..)` says no path. An edit of that tool broke such a test, its check said that no control reads it, and main was red."""
        bar, suites = "coral/tools/test_" + "bar.py", control_shards.suites_of_lint_controls()
        got = {i for s, i in control_shards.copied(suites, ["ci/py_suites.py"]) if s == bar}
        self.assertIn("Bar.test_a_clean_ci_edit_runs_its_suite_and_passes", got)
        self.assertIn("Bar.test_planted_a_place_of_roots_with_none_fails", {i for _, i in control_shards.copied(suites, ["coral/tools/hygiene.py"])})
        self.assertEqual(control_shards.copied(suites, ["coral/core/x.rs", "ci/test_py_suites.py", "ci/py_suites.toml"]), set())  # controls: a source, a suite, no program
        with tempfile.TemporaryDirectory() as d, mock.patch.object(control_shards, "suite_files", lambda s: [Path(d) / "t.py"]):
            (Path(d) / "t.py").write_text('class A:\n    PART_OF = "B"\n    def plant(self):\n        shutil.copy(HERE / "one_tool.py", self.d)\n    def says(self):\n        print("one_tool.py")\n'
                                          "    def test_a(self):\n        self.plant()\n    def test_b(self):\n        self.says()\n    def test_c(self):\n        shutil.copy(HERE / x, 'ci/one_tool.py')\n")
            self.assertEqual(control_shards.copied(["s.py"], ["ci/one_tool.py"]), {("s.py", "B.test_a"), ("s.py", "B.test_c")})  # one that only says the name copies nothing

    def test_a_lint_control_that_copies_an_edited_tool_is_asked_where_a_lint_tool_is_made(self):
        """cap_delta.py got an import. A lint control lays the tools that it needs into a small tree, by name, in its `setUp`: no check asked it, and main was red by the file that it did not copy."""
        lint, want = "coral/tools/test_" + "lint.py", "LintDefaultBase.test_unset_base_refuses_a_new_nested_seq"
        got = control_shards.copied([lint], ["coral/tools/cap_" + "delta.py"])  # the real case
        self.assertIn((lint, want), got)
        self.assertEqual(control_shards.startable(got, False), got)
        self.assertNotIn((lint, want), control_shards.startable(got | {("s.py", "T.test_a")}, True))
        self.assertIn(("s.py", "T.test_a"), control_shards.startable(got | {("s.py", "T.test_a")}, True))
        nothing, none = ["none\tno control"], {k: (lambda *a: set()) for k in ("by_value", "guard_lists", "by_path", "listing", "real_tree")}
        with mock.patch.multiple(control_shards, **none, copied=lambda *a: {(lint, want)}):
            out, say = control_shards.also(nothing, nothing, ["ci/x.py"], [lint], {})
            self.assertEqual((out, len(say), "they copy an edited program" in say[0]), ([f"{lint}\t{want}"], 1, True))
            out, say = control_shards.also(nothing, nothing, ["ci/x.py"], [lint], {}, True)
            self.assertEqual((out, say), (nothing, [f"LEFT TO MAIN: 1 lint controls that copy an edited program into a tree of their own, for they start a lint tool and this check makes none: {want}"]))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(control_shards, "suite_files", lambda s: [Path(d) / "t.py"]):
            (Path(d) / "t.py").write_text('class A:\n    def setUp(self):\n        shutil.copy(HERE / "one_tool.py", self.d)\n    def test_a(self):\n        pass\nclass B:\n    def setUp(self):\n        print("one_tool.py")\n    def test_b(self):\n        pass\n')
            self.assertEqual(control_shards.copied(["s.py"], ["ci/one_tool.py"]), {("s.py", "A.test_a")})

    def test_an_edited_list_of_folders_asks_the_tests_that_hold_all_lists_to_a_rule(self):
        """affected.py got a list with one folder of std/ and without the one that goes with it. The test that refuses it reads the tools by a glob, was left to main, and main was red."""
        with tempfile.TemporaryDirectory() as d:
            root, git = Path(d), lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
            tools = root / "coral/tools"
            tools.mkdir(parents=True)
            (tools / "one.py").write_text("A = 1\n")
            (tools / "test_rule.py").write_text('class T(U):\n    def test_all(self):\n        for f in HERE.glob("*.py"):\n            move_rights.lists(f)\n    def helper(self): pass\n')
            (tools / "test_other.py").write_text('class T(U):\n    def test_x(self):\n        HERE.glob("*.py")\n')
            git("init", "-q"), git("add", "-A"), git("commit", "-qm", "x")
            suites, path = ["coral/tools/test_rule.py", "coral/tools/test_other.py"], "coral/tools/one.py"
            with mock.patch.object(control_shards, "ROOT", root):
                ask = lambda text, *changed: ((tools / "one.py").write_text(text), control_shards.guard_lists(suites, list(changed) or [path], "HEAD"))[1]  # noqa: E731
                self.assertEqual(ask('A = 1\nB = r"^coral/std/(?:kernels|devices)/"\n'), {("coral/tools/test_rule.py", "T.test_all")})
                self.assertEqual(ask("A = 2\n"), set())  # controls: no folder in the lines that changed; an edited test is no list; no base to compare with
                self.assertEqual(ask('B = "std/devices"\n', "coral/tools/test_other.py"), set())
                self.assertEqual(control_shards.guard_lists(suites, [path], ""), set())
        with mock.patch.object(control_shards, "PLACE", re.compile("")), mock.patch.object(control_shards.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="+x\n")):
            real = control_shards.guard_lists(control_shards.suites_of_lint_controls(), [path], "HEAD")
        self.assertIn("MovedCratesKeepTheirLists.test_every_folder_of_std_is_on_each_list_of_the_folder_it_goes_with", {i for _, i in real})  # the real rule is found, and this file, which only quotes it, is not
        self.assertNotIn("ControlSelection", {i.split(".")[0] for _, i in real})

    def test_a_lint_control_that_reads_an_edited_file_by_the_name_of_its_crate_is_asked(self):
        """30 December: three types left data.rs of the plan's schema, a control of 0.03 s that reads that file by crate_path was not asked, and main was red by it."""
        import test_lint  # noqa: PLC0415
        lint, quick, nothing = control_shards.LINT_SUITE, "ContractLiteral.test_no_launch_comes_from_a_default_or_from_a_text", ["none\tno control"]
        file = "coral/" + "plan/schema/src/data.rs"
        ask = lambda path, no_lint=True, secs=0.03: control_shards.also(nothing, nothing, [path], [lint], {(lint, quick): secs}, no_lint)  # noqa: E731
        out, say = ask(file)
        self.assertEqual(out, [f"{lint}\t{quick}"])
        self.assertTrue(any(quick in x and "because they read an edited file of a crate that they name" in x for x in say), say)
        self.assertEqual(ask(file, secs=1.5)[0], nothing)  # controls: too long; another file; a page
        self.assertNotIn(quick, "".join(ask("coral/" + "cli/src/main.rs")[0]))
        self.assertEqual(ask("coral/README.md")[0], nothing)
        with tempfile.TemporaryDirectory() as d:  # how the arguments can be written; the last three read nothing
            planted = Path(d) / "test_planted.py"
            planted.write_text('ALL = ("coral-plan-schema", "coral-plan-ir")\nONE = "src/one.rs"\nTOP = crate_path("coral-plan-schema", ONE)\nclass T(Base):\n    AT = "coral-plan-ir"\n    def test_a(self):\n        for crate, name in (("coral-plan-schema", "x"),):\n'
                               '            read(crate_path(crate, "src/a.rs"))\n        [read(crate_path(c, "src/b.rs")) for c in ALL]\n        read(crate_path(self.AT, "src"))\n    def test_b(self):\n        for crate in ("coral-plan-ir",):\n'
                               '            read(crate_path(crate, "src/c.rs"))\n        self.t.append(crate_path("coral-plan-schema", "src/d.rs"), "x")\n        read(crate_path(given(), "src/e.rs"))\n        read(crate_path("coral-plan-schema"))\n')
            with mock.patch.object(test_lint.lint_harness, "control_files", return_value=[planted]):
                got = sorted((p, ln) for p, (_, ln) in test_lint.crate_file_sites())
        schema, data = (test_lint.lint_harness.crates_by_name()[c] for c in ("coral-plan-schema", "coral-plan-ir"))
        self.assertEqual(got, sorted([(f"{schema}/src/one.rs", 3), (f"{schema}/src/a.rs", 8), (f"{schema}/src/b.rs", 9), (f"{data}/src/b.rs", 9), (f"{data}/src", 10), (f"{data}/src/c.rs", 13)]))

    def test_a_source_edit_asks_the_quick_tests_that_read_the_real_tree(self):
        lint, quick = "coral/tools/test_" + "contract_items.py", "Live.test_no_crate_with_verus_code_can_invoke_a_proc_macro"
        suites, source = control_shards.suites_of_lint_controls(), ["coral/core/x.rs"]
        slow = {k: control_shards.REAL_TREE_S + 1.0 for k in control_shards.real_tree(suites, source)}
        self.assertIn((lint, quick), slow)
        self.assertEqual(control_shards.also([], [], source, suites, slow | {(lint, quick): 1.0})[0], [f"{lint}\t{quick}"])
        self.assertEqual(control_shards.also([], [], source, suites, slow)[0], [])  # control: none of them is quick

    def test_a_tool_that_says_a_name_which_another_lost_is_asked(self):
        """It can say it in a list of texts (`move_rights.py`: "tools/hygiene.py:SOME_TABLE"), and then no test's own reads lead to the edited file."""
        with tempfile.TemporaryDirectory() as d:
            root, git = Path(d), lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@t", *a], capture_output=True, text=True, check=True).stdout.strip()
            for f, text in {"tools/one.py": "OLD_TABLE = {}\nKEPT_TABLE: dict = {}\nx = 1\ndef old_rule(): pass\n", "tools/lists.py": 'READS = {"tools/one.py:OLD_TABLE"}\n', "tools/calls.py": "import one\none.old_rule()\n",
                            "tools/near.py": "MY_OLD_TABLE = x = 1  # KEPT_TABLE\n", "tools/both.py": "OLD_TABLE = 1\n"}.items():
                (root / "coral" / f).parent.mkdir(parents=True, exist_ok=True)
                (root / "coral" / f).write_text(text)
            git("init", "-q")
            git("add", "-A")
            git("commit", "-qm", "main")
            base, one = git("rev-parse", "HEAD"), root / "coral/tools/one.py"
            with mock.patch.object(control_shards, "ROOT", root):
                asks = lambda *files: control_shards.says_gone([f"coral/tools/{f}.py" for f in files], base)  # noqa: E731
                self.assertEqual(asks("one"), [])  # control: nothing is gone
                one.write_text("KEPT_TABLE: dict = {}\ndef old_rule(): pass\n")
                self.assertEqual(asks("one"), ["coral/tools/both.py", "coral/tools/lists.py"])
                self.assertEqual(asks("one", "both"), ["coral/tools/lists.py"])  # one that is edited itself is asked already
                one.unlink()
                self.assertEqual(asks("one"), [f"coral/tools/{n}.py" for n in ("both", "calls", "lists", "near")])
