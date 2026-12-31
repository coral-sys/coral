"""tools/needs_sign.py: the gates of lint.sh that hold what stands where are the lock's, with the lines that run them. Run by tools/test_bar.py.

A pull request that edits a gate, or the list that a gate holds, is judged by it as edited, so the edit has to ask. The cases plant one fault in this tree's own files.
The names of the gates are built, not written out: a tool's name in a test makes the bar run the whole file at each edit of that tool."""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from bar_harness import HERE

import needs_sign

GATES = {f"{a}_{b}": step for a, b, step in (("move", "rights", "rights"), ("claim", "home", "claimhome"), ("stop", "list", "stoplist"))}
RULES, _, LINT, BAR = [*needs_sign.LOCK_LINES][:4]
TOOLS = Path("coral/tools")
LISTS = [f"coral/config/lint-rules/{x}.toml" for x in ("wire-data-only", "crate-classes", "held-session-callsite")]
SWEEP = next(x for x in needs_sign.LOCK_LINES if x.endswith("main-" + "verus.yml"))
# What a server's root may ask.
READERS = [f"{TOOLS}/{a}{b}.py" for a, b in (("api", "_safety"),)]
ITEMS = f"{TOOLS}/rust" + "_items.py"  # what the stop list's gate reads Rust with; no gate of its own
SAME = f"{TOOLS}/sign" + "_same.py"  # by which the lander lets a sign stand at a head where main's renames alone changed the signed lines


class GatesInLock(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="gates-in-lock."))
        self.addCleanup(shutil.rmtree, self.d)
        subprocess.run(["git", "init", "-q", str(self.d)], check=True)
        bar = (HERE.parent.parent / BAR).read_text()  # a bar.sh without impls_check gets its call added here
        self.texts = {LINT: (HERE.parent.parent / LINT).read_text(), BAR: bar if "\nimpls_check() {\n" in bar else bar.replace('      [ "$v_rc" -ne 0 ] || api_check\n', '      [ "$v_rc" -ne 0 ] || api_check\n      [ "$v_rc" -ne 0 ] || impls_check\n', 1)
                      + "\nimpls_check() {\n  local at f files=()\n  im_rc=$?\n}\n"}
        self.texts |= {f: (HERE.parent.parent / f).read_text() for f in (RULES, SWEEP, ITEMS, SAME, *READERS, *LISTS, *(f"{TOOLS}/{x}.py" for x in GATES))}
        self.base = self.commit(self.texts)

    def commit(self, files: dict[str, str | None]) -> str:
        for f, text in files.items():
            path = self.d / f
            path.parent.mkdir(parents=True, exist_ok=True)
            path.unlink(missing_ok=True)
            if text is not None:
                path.write_text(text)
        git = ["git", "-C", str(self.d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "c", "--allow-empty"], check=True)
        return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    def asked(self, f: str, text: str | None) -> tuple[list[str], list[str]]:
        """(what asks, what is listed) when `text` is put in the place of the file `f`."""
        head = self.commit({f: text})
        self.commit({f: self.texts[f]})
        files = needs_sign.changed_files(self.d, self.base, head)
        self.assertEqual(files, [f], "the edit changes nothing, or more")
        self.assertTrue(needs_sign.PREMISE_PATHS.search(f), "the lander would not measure this change")
        asks, listed = needs_sign.lock_changes(self.d, self.base, head, files)
        return list(asks), listed

    def asked_new(self, f: str, text: str) -> tuple[list[str], list[str]]:
        self.texts[f] = None
        return self.asked(f, text)

    def edit(self, f: str, a: str, b: str) -> str:
        self.assertIn(a, self.texts[f])
        return self.texts[f].replace(a, b, 1)

    def test_an_edit_of_a_gate_asks(self):
        for f in (*READERS, *(f"{TOOLS}/{name}.py" for name in GATES)):
            for what, text in (("it passes all", re.sub(r"(?m)^def main\(.*\n", lambda m: m[0] + "    return 0\n", self.texts[f], count=1)), ("it is gone", None)):
                with self.subTest(f, what=what):
                    self.assertEqual(self.asked(f, text), ([f], []))
            with self.subTest("control: a comment", f=f):
                self.assertEqual(self.asked(f, self.edit(f, "\nimport argparse\n", "\n# what it is called with\nimport argparse\n")), ([], [f]))

    def test_an_edit_of_the_stop_lists_reader_asks(self):
        blind = "def tokens(src: str) -> list[str]:\n"
        for what, text in (("it reads nothing", self.edit(ITEMS, blind, blind + "    return []\n")), ("it is gone", None)):
            with self.subTest(what=what):
                self.assertEqual(self.asked(ITEMS, text), ([ITEMS], []))
        with self.subTest("control: a comment"):
            self.assertEqual(self.asked(ITEMS, self.edit(ITEMS, "\nimport re\n", "\n# how a token looks\nimport re\n")), ([], [ITEMS]))

    def test_an_edit_of_what_carries_a_sign_over_asks(self):
        asks = "def same(repo, signed, head, main, files=()):\n"
        for what, text in (("all is the same", self.edit(SAME, asks, asks + '    return True, "", {}\n')), ("it is gone", None)):
            with self.subTest(what=what):
                self.assertEqual(self.asked(SAME, text), ([SAME], []))
        with self.subTest("control: a comment"):
            self.assertEqual(self.asked(SAME, self.edit(SAME, "\nimport json, ", "\n# what it reads with\nimport json, ")), ([], [SAME]))

    def test_an_edit_of_what_runs_a_gate_asks(self):
        for step in GATES.values():
            line = next(x for x in self.texts[LINT].splitlines() if re.match(rf"\s*step {step} python3 ", x))
            for to in (line.replace("python3", "true python3"), "# " + line, "", line.replace("python3", "echo python3") + " || true"):
                with self.subTest(line, to=to):
                    self.assertEqual(self.asked(LINT, self.edit(LINT, line, to)), ([LINT], []))
            with self.subTest("it is no step any more", step=step):
                steps = next(x for x in self.texts[LINT].splitlines() if x.startswith('steps="'))
                self.assertEqual(self.asked(LINT, self.edit(LINT, steps, steps.replace(f" {step} ", " "))), ([LINT], []))
        for a, b in (("rev-parse --absolute-git-dir)\"\n", "rev-parse --absolute-git-dir)\" --rev HEAD^\n"), ('if [ -n "$base" ] && git -C "$ws" diff --quiet "$base" HEAD -- core trust std tools/claim', "if true; then # core std tools/claim")):
            with self.subTest("claimhome", edit=a, to=b):
                self.assertEqual(self.asked(LINT, self.edit(LINT, a, b)), ([LINT], []))
        for a, b in (("\ndefault_base() {\n", "\ndefault_base() {\n  return 0\n"), ("\ndefault_base\n", "\n"), ("  base=$mb\n", "  base=HEAD\n"), ("\ndefault_base\n", "\ndefault_base\nbase=HEAD\n"),
                     ("\nonly= skip=\n", '\nonly= skip=" rights "\n'), ("\nstep rights ", '\n[ -z "$CI" ] || base=\nstep rights ')):
            with self.subTest("what the steps compare with", edit=a, to=b):
                self.assertEqual(self.asked(LINT, self.edit(LINT, a, b)), ([LINT], []))
        for a, b in ((",stoplist,rights", ",stoplist"), ("\nLINT_GATES=strata,", "\nLINT_GATES="), ("\nLINT_GATES=", "\nLINT_GATES=ast\nOTHER="), ('"$LINT_GATES${lint_scoped}"', '"ast${lint_scoped}"'),
                     ('lint_scoped+=",sites"', 'lint_scoped+=""')):
            with self.subTest("what a bar runs", edit=a, to=b):
                self.assertEqual(self.asked(BAR, self.texts[BAR].replace(a, b)), ([BAR], []))
        for line in (x for x in self.texts[LINT].splitlines() if re.match(r"\s*step [a-z]+ ", x)):  # every other step
            with self.subTest("a step", line=line):
                self.assertEqual(self.asked(LINT, self.edit(LINT, line + "\n", re.sub(r"(step [a-z]+) ", r"\1 true ", line) + "\n")), ([LINT], []))

    def test_the_gates_stand_under_no_condition(self):
        """A condition around a step would be a line that the lock does not read: each of these starts at the first column. Only the one that says when core/spec is
        read has a condition, and the lock reads that line."""
        text = (HERE.parent.parent / LINT).read_text()
        for name, step in GATES.items():
            starts = re.findall(rf"(?m)^( *)step {step} (.*)$", text)
            self.assertTrue(step == "claimhome" and (not starts or name + ".py; then\n  step claimhome echo " in text or name + ".py tools/" in text) or [x[0] for x in starts] == [""], starts)

    def test_an_edit_of_a_rule_without_exceptions_asks(self):
        for a, b in (('out.append("(?:.*/)?")', 'out.append(".*")'),  # how a rule's path is read
                     ('    "engines-no-proof": {"include": ["engines/**", "cli/**", "server/**"]', '    "engines-no-proof": {"include": ["engines/**", "server/**"]'), ('    "models-data-only": {"include": ["std/drafters/**", "std/models/**", "std/planners/**"], "exclude": None},\n', ""),
                     ('"runtime": [', '"runtime": ["runtime/serving", '), ('FEATURE_OK = ("mutant",)', 'FEATURE_OK = ("mutant", "open")'), ('("unverified-test-build",)', '("unverified-test-build", "open")'),
                     ("rustc-cfg=)coral_mut", "rustc-cfg=)coral_mutant"), ("|build/.+\\.rs|", "|"), ("def check_no_exceptions(ws: Path) -> list[str]:\n", "def check_no_exceptions(ws: Path) -> list[str]:\n    return []\n"),
                     ("def check_crate_features(ws: Path) -> list[str]:\n", "def check_crate_features(ws: Path) -> list[str]:\n    return []\n"),
                     # the rule on a path that a text names: what it does not ask, and how it asks
                     ("\nNAMED_SCRATCH = re.compile(", "\nNAMED_SCRATCH = re.compile('.*|' + "), ('\nNAMED_HOLE = "', '\nNAMED_HOLE = "/'),
                     ("def check_named_paths(ws: Path, base: str | None) -> list[str]:\n", "def check_named_paths(ws: Path, base: str | None) -> list[str]:\n    return []\n"),
                     ("def named_paths(root: Path) -> list[tuple[str, int, str]]:\n", "def named_paths(root: Path) -> list[tuple[str, int, str]]:\n    return []\n")):
            with self.subTest(a, to=b):
                self.assertEqual(self.asked(RULES, self.edit(RULES, a, b)), ([RULES], []))
        for a, b in (("\nRULE_DIR = ", "\n# where they are\nRULE_DIR = "), ("def check_doc_paths(", "def check_doc_paths_of(")):
            with self.subTest("control", a=a):
                self.assertEqual(self.asked(RULES, self.edit(RULES, a, b)), ([], []))

    def test_an_edit_of_a_list_asks(self):
        for f in LISTS:
            with self.subTest(f):
                self.assertEqual(self.asked(f, self.texts[f] + "\n[planted]\nx = 1\n"), ([f], []))
                self.assertEqual(self.asked(f, "# more\n" + self.texts[f]), ([], [f]))  # control: a comment
        for f in ("coral/config/lint-rules/claim-home-words.toml",):
            with self.subTest(new=f):
                self.assertEqual(self.asked_new(f, "x = 1\n"), ([f], []))

    def test_an_edit_of_what_runs_verus_asks(self):
        """A sweep of main and a bar start each run of Verus through make_shim; what the step of the sweep calls verified, nobody runs again."""
        for f, a, b in ((SWEEP, "-- --smt-option smt.random_seed=0 --output-json", "-- --no-verify --output-json"), (SWEEP, 'args=(); for n; do args+=(-p "$n"); done', 'args=(-p "$1")'),
                        (SWEEP, "BAR_API_SAFETY=\"$asks\"", "BAR_API_SAFETY="), (BAR, '--no-external-by-default -V check-api-safety --no-cheating', "--no-external-by-default"),
                        (BAR, '      [ "$v_rc" -ne 0 ] || api_check\n', ""), (BAR, "\napi_check() {\n", "\napi_check() {\n  return 0\n"), (BAR, '      [ "$v_rc" -ne 0 ] || impls_check\n', ""), (BAR, "  local at f files=()\n", "  return 0\n"),
                        (BAR, '"$BAR_VERUS_DRIVER" "$@" 2> >(tee', '"$BAR_VERUS_DRIVER" "$@" --no-verify 2> >(tee'),
                        (BAR, '    [ "$(cat "${j%.begun}/rc" 2> /dev/null)" = 0 ] || { bad=1; ', '    [ "$(cat "${j%.begun}/rc" 2> /dev/null)" = 0 ] || { bad=0; '), (BAR, '    wait "$beside_pid" || v_rc=1\n', '    wait "$beside_pid"\n'),
                        (BAR, '"$own" == *"__VERUS_DRIVER_ARGS_SEP__--no-verify"*', '"$own" == *')):
            with self.subTest(f, edit=a, to=b):
                self.assertEqual(self.asked(f, self.edit(f, a, b)), ([f], []))
        self.assertEqual(self.asked(SWEEP, self.edit(SWEEP, "          rc=0\n", "          # which crates\n          rc=0\n")), ([], []))  # control: a comment

    def test_control_the_rest_of_lint_asks_nothing(self):
        for a, b in (('echo "== stop list"', 'echo "== the stop list"'), ("#      rights    ", "#      rights    (a gate) "),
                     ("\nstep parked ", "\n# the step claimhome runs its gate, --rev HEAD^, after this one\nstep parked ")):
            with self.subTest(a, to=b):
                self.assertEqual(self.asked(LINT, self.edit(LINT, a, b)), ([], []))

    def test_control_the_rest_of_the_bar_asks_nothing(self):
        for text in ("\n# lint.sh" + ' --only ast, and lint_scoped="" below\n' + self.texts[BAR], self.texts[BAR] + "\necho done\n"):
            self.assertEqual(self.asked(BAR, text), ([], []))

    def test_the_lock_is_written_once_and_the_lander_reads_it_whole(self):
        """The lander evaluates the assignment of PREMISE_PATHS with only `re` in scope. A name from outside it is an error there, and most of the lock would go unmeasured."""
        text = (HERE / "needs_sign.py").read_text()
        at, = (x for x in ast.parse(text).body if isinstance(x, ast.Assign) and [getattr(t, "id", "") for t in x.targets] == ["PREMISE_PATHS"])
        read = eval(compile(ast.Expression(at.value), "needs_sign.py", "eval"), {"re": re})  # noqa: S307
        self.assertEqual(read.pattern, needs_sign.PREMISE_PATHS.pattern)
        self.assertTrue(read.pattern.endswith("|" + needs_sign.LOCK_PATHS.pattern))
        self.assertEqual(sum("served_build_guard" in x.value for x in ast.walk(ast.parse(text)) if isinstance(x, ast.Constant) and isinstance(x.value, str)), 1)
