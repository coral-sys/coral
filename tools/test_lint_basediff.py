#!/usr/bin/env python3
"""Controls for tools/lint_basediff.py (bar.sh's lint-rest: a finding gate fails only on findings the merge base lacks).
Run: python3 coral/tools/test_lint_basediff.py"""
# bar-reads: coral/tools/lint.sh
from __future__ import annotations

import contextlib
import datetime as dt
import io
import os
import subprocess
import sys
import tempfile
import textwrap
import tomllib
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lint_basediff as lb  # noqa: E402

NOW = dt.datetime(2026, 12, 16, 18, 0, tzinfo=dt.timezone.utc)

# A stand-in for hygiene.py: one finding per file named BAD*, on the line holding "BAD" (so a line shift moves it),
# counting the file's lines; a file named CRASH makes it die like a tool error, printing that file's text.
FAKE_HYGIENE = textwrap.dedent('''\
    import sys
    from pathlib import Path
    ws = Path(sys.argv[sys.argv.index("--workspace") + 1])
    crash = ws / "CRASH"
    if crash.exists():
        print("Traceback (most recent call last):", file=sys.stderr)
        print('  File "hygiene.py", line 12, in <module>', file=sys.stderr)
        print(crash.read_text().strip(), file=sys.stderr)
        sys.exit(2)
    n = 0
    for p in sorted(ws.rglob("BAD*")):
        lines = p.read_text().splitlines()
        at = next(i for i, ln in enumerate(lines, 1) if "BAD" in ln)
        print(f"error[crate-readme]: {p.relative_to(ws)}:{at}:1: README has {len(lines)} lines (cap 60)",
              file=sys.stderr)
        n += 1
    print(f"hygiene: {n} finding(s)" if n else "hygiene: ok", file=sys.stderr)
    sys.exit(1 if n else 0)
''')
# A stand-in for cargo-verus-mutants: an `Error:` block with one item per file named PF*, on stderr.
FAKE_VM = textwrap.dedent('''\
    #!/usr/bin/env python3
    import sys
    from pathlib import Path
    ws = Path(sys.argv[sys.argv.index("--manifest-path") + 1])
    pf = sorted(p.name for p in ws.rglob("PF*"))
    print("planted controls: listed")
    if pf:
        print("Error: [planted_features.expect]:", file=sys.stderr)
        for name in pf:
            print(f"  expect entry {name} names no planted control", file=sys.stderr)
        sys.exit(1)
''')
# A stand-in for publish.py: one finding per crate directory holding a file NOGUARD, of only the --findings-for crates
# when given (lint.sh's meta gate), then publish.py's count line.
FAKE_PUBLISH = textwrap.dedent('''\
    import sys
    from pathlib import Path
    ws = Path(sys.argv[sys.argv.index("--workspace") + 1])
    scope = sys.argv[sys.argv.index("--findings-for") + 1].split() if "--findings-for" in sys.argv else None
    errs = [f"{p.parent.name}: its planted-control guard stays on in lib.rs:{len(p.read_text())}"
            for p in sorted(ws.glob("*/NOGUARD")) if scope is None or p.parent.name in scope]
    for e in errs:
        print(f"publish: {e}")
    if errs:
        print(f"publish: {len(errs)} finding(s) in the checked crates")
    sys.exit(1 if errs else 0)
''')
# A stand-in for affected.py --all: its selection on stdout (lint.sh drops it), then one `affected: ...` line on stderr
# for each file SHREAD (a Rust source that reads a .sh file at build time) and for each line of the table `rows` beside
# the script that names no directory of the workspace; a file CRASH ends it with a traceback.
FAKE_AFFECTED = textwrap.dedent('''\
    import sys
    from pathlib import Path
    ws = Path(sys.argv[sys.argv.index("--workspace") + 1])
    assert "--all" in sys.argv
    print("packages=a b")
    if (ws / "CRASH").exists():
        raise SystemError("planted")
    errs = [f"{p.relative_to(ws)} reads a .md, .py or .sh file at build time" for p in sorted(ws.glob("**/SHREAD"))]
    rows = Path(__file__).with_name("rows")
    errs += [f"rows names {r}, which is not a workspace crate" for r in (rows.read_text().split() if rows.exists() else [])
             if not (ws / r).is_dir()]
    for e in errs:
        print(f"affected: {e}", file=sys.stderr)
    sys.exit(1 if errs else 0)
''')
TABLE = '''
[[red]]
gate = "relbuild"
owner = "o"
until = "2026-12-17T00:00:00-08:00"
why = "w"

[[red]]
gate = "mutate"
owner = "o"
until = "2026-12-16T08:00:00-08:00"
why = "expired"
'''


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


class Fixture:
    """A repository whose coral/ workspace has a base commit and a head commit, fake tools beside it, and a lint.sh
    log of the head made by running the fake tool on the head tree."""

    def __init__(self, d: Path):
        self.repo, self.ws, self.tools = d / "repo", d / "repo" / "coral", d / "tools"
        self.ws.mkdir(parents=True)
        self.tools.mkdir()
        (self.tools / "hygiene.py").write_text(FAKE_HYGIENE)
        (self.tools / "publish.py").write_text(FAKE_PUBLISH)
        (self.ws / "tools").mkdir()
        (self.ws / "tools/affected.py").write_text(FAKE_AFFECTED)
        (self.tools / "vm").write_text(FAKE_VM)
        (self.tools / "vm").chmod(0o755)
        (self.tools / "red.toml").write_text(TABLE)
        self.log = d / "lint-rest.log"
        git(self.repo, "init", "-q")
        git(self.repo, "config", "user.email", "t@t")
        git(self.repo, "config", "user.name", "t")
        (self.repo / "README.md").write_text("outside the workspace\n")

    def commit(self, files: dict[str, str | None]) -> str:
        for rel, text in files.items():
            p = self.ws / rel
            if text is None:
                p.unlink()
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text)
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "--allow-empty", "-m", "c")
        return git(self.repo, "rev-parse", "HEAD")

    def head_log(self, step: str, extra_failed: str = "") -> None:
        """lint.sh's log of `step` on the working tree (the head), in lint.sh's format."""
        if step == "meta":
            scope = os.environ.get("CORAL_LINT_META_CRATES")
            p = subprocess.run([sys.executable, str(self.tools / "publish.py"), "--workspace", str(self.ws),
                                *(["--findings-for", scope] if scope is not None else [])], capture_output=True, text=True)
            out = p.stdout + p.stderr
        elif step == "sites":
            p = subprocess.run([str(self.tools / "vm"), "verus-mutants", "list", "--manifest-path", str(self.ws)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            out = p.stderr
        elif step == "complete":
            p = subprocess.run([sys.executable, str(self.ws / "tools/affected.py"), "--workspace", str(self.ws), "--all",
                                "--output", os.devnull], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            out = p.stderr
        else:
            p = subprocess.run([sys.executable, str(self.tools / "hygiene.py"), "--workspace", str(self.ws)],
                               capture_output=True, text=True)
            out = p.stdout + p.stderr
        rc = p.returncode
        failed = ", ".join(x for x in (f"{step} rc={rc}" if rc else "", extra_failed) if x)
        top = max([rc] + [int(x.split("rc=")[1]) for x in extra_failed.split(", ") if x])
        self.log.write_text(f"== cargo-strata\n   (not selected in this run: strata)\n== the gate\n{out}"
                            f"   step {step}: rc={rc} in 3 s\n" + (f"FAIL: {step} rc={rc}\n" if rc else "")
                            + f"== later gate\n   step later: rc=0 in 0 s\nlint.sh: FAILED steps: {failed} (exit {top})\n")

    def judge(self, base: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = lb.main(["--log", str(self.log), "--workspace", str(self.ws), "--base-rev", base,
                          "--tools", str(self.tools), "--vm", str(self.tools / "vm"),
                          "--table", str(self.tools / "red.toml")], now=NOW)
        return rc, out.getvalue()


@contextlib.contextmanager
def mock_env(**kv):
    old = {k: os.environ.get(k) for k in kv}
    os.environ.update(kv)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class BaseDiff(unittest.TestCase):
    def setUp(self):
        self._d = tempfile.TemporaryDirectory()
        self.f = Fixture(Path(self._d.name))
        self.base = self.f.commit({"a/BAD1": "x\nBAD\n", "ok.txt": "fine\n"})

    def tearDown(self):
        self._d.cleanup()

    def test_finding_already_on_base_passes(self):
        self.f.commit({"ok.txt": "an unrelated edit\n"})
        self.f.head_log("hygiene")
        rc, out = self.f.judge(self.base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: hygiene: all 1 head finding(s) are on the merge base", out)
        self.assertRegex(out, r"lint_basediff: cost archive \d+ s, hygiene \d+ s \(rc 1\)")

    def runs(self, d: str, base: str, **env: str) -> tuple[int, str, int]:
        """(rc, what it says, how often a gate ran on the base) of one judgement with the store `d`."""
        ran, real = [], lb.run_gate
        with mock_env(CORAL_CAP_DELTA_CACHE=d, **env), mock.patch.object(lb, "run_gate", lambda *a: ran.append(a[0]) or real(*a)):
            rc, out = self.f.judge(base)
        return rc, out, len(ran)

    def test_a_gates_answer_for_a_commit_is_made_once(self):
        self.f.commit({"b/BAD2": "BAD\n"})
        self.f.head_log("hygiene")
        with tempfile.TemporaryDirectory() as d:
            first, second = self.runs(d, self.base), self.runs(d, self.base)
            self.assertEqual((first[0], first[2], second[0], second[2]), (1, 1, 1, 0), second[1])
            self.assertEqual(*(o[1].split("lint_basediff: cost")[0] for o in (first, second)))  # the same verdict in the same words
            self.assertIn("lint_basediff: cost hygiene 0 s (rc 1, as an earlier check found)", second[1])
            other = self.f.commit({"ok.txt": "of another commit\n"})  # another commit of main, another tool, another file of a tool, another set of crates
            self.f.commit({"c/BAD3": "BAD\n"})
            self.f.head_log("hygiene")
            self.assertEqual(self.runs(d, other)[2], 1)
            self.assertEqual(self.runs(d, self.base)[2], 0)  # control: the first one stands
            self.assertEqual(self.runs(d, self.base, CORAL_LINT_META_CRATES="a")[2], 1)
            (self.f.tools / "table.tsv").write_text("one more row\n")
            self.assertEqual(self.runs(d, self.base)[2], 1)
            tool = self.f.tools / "hygiene.py"
            tool.write_text(tool.read_text().replace('rglob("BAD*")', 'rglob("NONE*")'))
            rc, out, ran = self.runs(d, self.base)
            self.assertEqual((rc, ran), (1, 1))
            self.assertIn("0 on base", out)  # not the old answer of the other tool
            (self.f.tools / "test_x.py").write_text("")  # a test judges nothing
            self.assertEqual(self.runs(d, self.base)[2], 0)

    def test_what_is_kept_and_cannot_be_read_or_crashed_is_asked_again(self):
        base = self.f.commit({"CRASH": "x\n"})
        self.f.commit({"CRASH": None})
        self.f.head_log("hygiene")
        with tempfile.TemporaryDirectory() as d:
            for _ in range(2):  # must fail both times, and ask both times
                rc, out, ran = self.runs(d, base)
                self.assertEqual((rc, ran, os.listdir(d)), (1, 1, []), out)
            self.assertEqual(self.runs(d, self.base)[2], 1)
            (one,) = Path(d).glob("gate-*.json")
            for text in ("{", '{"gate": "sites", "rc": 0, "lines": []}', '{"gate": "hygiene", "rc": 0}', "[]"):
                one.write_text(text)
                self.assertEqual(self.runs(d, self.base)[::2], (0, 1), text)
        for gone in ({"CORAL_CAP_DELTA_CACHE": ""}, {}):  # no folder, and no program beside it: it judges all the same
            with mock_env(**{"CORAL_CAP_DELTA_CACHE": self._d.name, **gone}), mock.patch.dict(sys.modules, {} if gone else {"cap_delta": None}):
                self.assertIsNone(lb.answer_key("hygiene", self.f.tools, self.f.ws, self.base, None))
                self.assertEqual(self.f.judge(self.base)[0], 0)

    def test_what_a_failed_step_says_before_it_is_judged(self):
        end = "   step hygiene: rc=1 in 4 s\n"
        text = "NOTE: x\nerror[a]: docs/a.md:3: gone\nerror[b]: ci/t.py: late\nerror[c]: tools/x.py-old: no\nerror[d]: docs/d.md: no\nerror[e]: docs/e.md: no\n" + end
        self.assertEqual(lb.seen(text, "hygiene", ["ci/t.py", "coral/tools/x.py"]), "in files that you change: error[b]: ci/t.py: late")
        self.assertEqual(lb.seen(text, "hygiene", ["coral/docs/a.md"]), "in files that you change: error[a]: docs/a.md:3: gone")
        self.assertEqual(lb.seen(text, "hygiene", ["coral/other.rs"]), "in no file that you change: error[a]: docs/a.md:3: gone | error[b]: ci/t.py: late | error[c]: tools/x.py-old: no (+2 more)")
        self.assertEqual(lb.seen("Error: [planted]:\n  entry PF-a.b finds nothing\n   step sites: rc=1 in 1 s\n", "sites"), "in no file that you change: Error: [planted]: entry PF-a.b finds nothing")
        self.assertEqual(lb.seen("Traceback\nValueError: planted\n" + end, "hygiene"), "in no file that you change: ValueError: planted")  # a crash
        advice = "error[trust-sign]: this change edits a row\ntrust-sign: advisory here (rc=1), not a failure of this gate\n"  # it stood in the place of the cause
        self.assertEqual(lb.seen(advice + "error[driver-runs]: this change adds to a row\n   step ast: rc=1 in 4 s\n", "ast"), "in files that you change: error[driver-runs]: this change adds to a row")
        self.assertTrue(lb.seen("error[x]: main has this change of old\n   step ast: rc=1 in 4 s\n", "ast").startswith("in no file that you change: "))
        self.assertIn("error[trust-sign]", lb.seen(advice.replace("advisory here", "red here") + "   step ast: rc=1 in 4 s\n", "ast"))  # control
        self.assertEqual(lb.main(["--log", "/dev/null", "--seen", "hygiene"]), 0)

    def test_lint_sh_hands_over_what_a_failed_step_said_before_the_steps_in_front_of_it_end(self):
        text = (HERE / "lint.sh").read_text(encoding="utf-8")
        steps = text[text.index("\nselected() {"):text.index('\necho "== cargo-strata"\n')]
        with tempfile.TemporaryDirectory() as d:
            slow = 'slow() { for _ in $(seq 100); do [ -e "$CORAL_LINT_SEEN/bad.seen" ] && return 0; sleep 0.1; done; return 7; }; bad() { echo "error[x]: a.md: planted"; return 1; }\n'
            r = subprocess.run(["bash", "-c", f'only="" skip="" cores=4 rc=0 failed=()\n{steps}\n{slow}echo "== slow"\nstep slow slow\necho "== bad"\nstep bad bad\necho "== good"\nstep good true\n'],
                               capture_output=True, text=True, timeout=60, env={**os.environ, "CORAL_LINT_SEEN": d, "CORAL_LINT_JOBS": "4"})
            self.assertEqual(sorted(os.listdir(d)), ["bad.seen"], r.stdout + r.stderr)  # not the good one
            self.assertIn("step slow: rc=0", r.stdout)  # the step in front of it waited for the word, and had it
            self.assertEqual(lb.seen(Path(d, "bad.seen").read_text(), "bad", ["a.md"]), "in no file that you change: error[x]: a.md: planted")

    def test_a_tree_main_already_has_refused_is_mains(self):  # no other PR's bar fails for it
        base = self.f.commit({"a/SHREAD": "x\n"})
        self.f.commit({"ok.txt": "an unrelated edit\n"})
        self.f.head_log("complete")
        rc, out = self.f.judge(base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: complete: all 1 head finding(s) are on the merge base", out)

    def test_control_a_diff_that_makes_the_tree_refused_fails(self):
        self.f.commit({"b/SHREAD": "x\n"})
        self.f.head_log("complete")
        rc, out = self.f.judge(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("complete: 1 finding(s) not on the merge base", out)
        self.assertIn("affected: b/SHREAD reads a .md, .py or .sh file at build time", out)

    def test_control_a_bad_row_the_diff_adds_beside_the_script_fails(self):  # the head's script must not excuse it
        base = self.f.commit({"tools/rows": "a\n"})
        self.f.commit({"tools/rows": "a\nno-such-crate\n"})
        self.f.head_log("complete")
        rc, out = self.f.judge(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("complete: 1 finding(s) not on the merge base (1 on head, 0 on base): affected: rows names no-such-crate", out)

    def test_control_a_crash_of_the_completeness_check_is_judged(self):  # also when the base crashes alike
        base = self.f.commit({"CRASH": "x\n"})
        self.f.commit({"ok.txt": "an unrelated edit\n"})
        self.f.head_log("complete")
        rc, out = self.f.judge(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("complete failed (rc 1) with no finding line: the tool crashed: judged", out)

    def test_control_new_finding_in_the_same_gate_fails(self):
        self.f.commit({"b/BAD2": "BAD\n"})
        self.f.head_log("hygiene")
        rc, out = self.f.judge(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("1 finding(s) not on the merge base (2 on head, 1 on base)", out)
        self.assertIn("b/BAD2", out)
        self.assertNotIn("a/BAD1 README", out.split("not on the merge base")[1])

    def test_line_shift_and_count_change_keep_the_same_finding(self):
        self.f.commit({"a/BAD1": "new first line\nx\ny\nBAD\nz\n"})  # BAD moves from line 2 to 4, 2 lines to 5
        self.f.head_log("hygiene")
        rc, out = self.f.judge(self.base)
        self.assertEqual(rc, 0, out)

    def test_control_a_second_copy_of_a_base_finding_is_new(self):
        # The multiset is counted: the base holds the key once, the head twice.
        one = "error[x]: c/BAD:1:1: m"
        ok, msg = lb.judge("hygiene", 1, [one, "error[x]: c/BAD:9:1: m"], 1, [one])
        self.assertFalse(ok, msg)
        self.assertIn("1 finding(s) not on the merge base (2 on head, 1 on base): error[x]: c/BAD: m", msg)
        ok, msg = lb.judge("hygiene", 1, [one], 1, [one, one])
        self.assertTrue(ok, msg)

    def test_control_tool_error_on_head_fails(self):
        self.f.commit({"CRASH": "KeyError: 'owner'\n"})
        self.f.head_log("hygiene")
        rc, out = self.f.judge(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("hygiene failed (rc 2) with no finding line: the tool crashed: judged", out)

    def test_control_identical_tool_error_on_base_fails(self):
        # Fail closed: a crash that both trees share (a missing binary, a broken environment) is not a green gate.
        base = self.f.commit({"CRASH": "KeyError: 'owner'\n"})
        self.f.commit({"ok.txt": "edit\n"})
        self.f.head_log("hygiene")
        rc, out = self.f.judge(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("the merge base run crashes the same way", out)
        self.assertNotIn("NOTE", out.replace("NOTE: gate", ""))

    def test_main_red_row_excuses_only_a_crash(self):
        base = self.f.commit({"CRASH": "KeyError: 'owner'\n"})
        self.f.commit({"ok.txt": "edit\n"})
        (self.f.tools / "red.toml").write_text(TABLE + '\n[[red]]\ngate = "hygiene"\nowner = "o"\n'
                                               'until = "2026-12-17T00:00:00-08:00"\nwhy = "w"\n')
        self.f.head_log("hygiene")
        rc, out = self.f.judge(base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: gate hygiene (no finding line) is red on main", out)
        self.f.commit({"CRASH": None, "b/BAD2": "BAD\n"})  # a finding run: the row does not excuse it
        self.f.head_log("hygiene")
        rc, out = self.f.judge(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("b/BAD2", out)

    def test_control_crash_after_findings_fails(self):
        # A tool that printed some findings, then died: its findings are a subset, not the whole check.
        one = "error[x]: a/BAD1:2:1: m"
        ok, msg = lb.judge("hygiene", 1, [one, lb.TRACEBACK, "KeyError: 'x'"], 1, [one])
        self.assertFalse(ok, msg)
        self.assertIn("a Python traceback", msg)
        ok, msg = lb.judge("hygiene", 2, [one], 1, [one])
        self.assertFalse(ok, msg)
        self.assertIn("with rc 2", msg)
        ok, msg = lb.judge("hygiene", -9, [one], 1, [one])  # killed by a signal
        self.assertFalse(ok, msg)
        ok, msg = lb.judge("hygiene", 1, [one], 1, [one])
        self.assertTrue(ok, msg)

    def test_control_different_tool_error_on_base_fails(self):
        base = self.f.commit({"CRASH": "KeyError: 'owner'\n"})
        self.f.commit({"CRASH": "ValueError: bad until\n"})
        self.f.head_log("hygiene")
        rc, out = self.f.judge(base)
        self.assertEqual(rc, 1, out)

    def test_control_base_error_with_head_findings_fails(self):
        base = self.f.commit({"CRASH": "KeyError: 'owner'\n"})
        self.f.commit({"CRASH": None})
        self.f.head_log("hygiene")
        rc, out = self.f.judge(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("the merge base run errored (rc 2", out)

    def test_control_no_merge_base_is_judged(self):
        self.f.head_log("hygiene")
        rc, out = self.f.judge("")
        self.assertEqual(rc, 1, out)
        self.assertIn("no merge base", out)

    def test_control_unreadable_merge_base_is_judged(self):
        self.f.head_log("hygiene")
        rc, out = self.f.judge("0" * 40)
        self.assertEqual(rc, 1, out)
        self.assertIn("could not run it on the merge base", out)

    def test_sites_error_block_items_are_findings(self):
        base = self.f.commit({"PF-a.toml": "x\n"})
        self.f.commit({"ok.txt": "edit\n"})
        self.f.head_log("sites")
        rc, out = self.f.judge(base)
        self.assertEqual(rc, 0, out)
        self.f.commit({"PF-b.toml": "x\n"})
        self.f.head_log("sites")
        rc, out = self.f.judge(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("expect entry PF-b.toml names no planted control", out)

    def test_meta_finding_of_an_edited_crate_already_on_base_passes(self):
        # every crate lacks the guard on main; a PR editing one of them is not judged on it.
        base = self.f.commit({"alpha/NOGUARD": "x\n", "beta/NOGUARD": "x\n"})
        self.f.commit({"alpha/NOGUARD": "xx\n"})  # a count in the message moves: the same finding
        with mock_env(CORAL_LINT_META_CRATES="alpha"):
            self.f.head_log("meta")
            rc, out = self.f.judge(base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: meta: all 1 head finding(s) are on the merge base (1 there)", out)
        self.assertRegex(out, r"meta \d+ s \(rc 1\)")

    def test_control_meta_finding_the_change_adds_fails(self):
        base = self.f.commit({"beta/NOGUARD": "x\n"})
        self.f.commit({"alpha/NOGUARD": "x\n"})
        with mock_env(CORAL_LINT_META_CRATES="alpha beta"):
            self.f.head_log("meta")
            rc, out = self.f.judge(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("meta: 1 finding(s) not on the merge base (2 on head, 1 on base): publish: alpha:", out)

    def test_control_meta_on_a_crate_the_change_adds_fails(self):
        base = self.f.commit({"ok.txt": "x\n"})
        self.f.commit({"gamma/NOGUARD": "x\n"})
        with mock_env(CORAL_LINT_META_CRATES="gamma"):
            self.f.head_log("meta")
            rc, out = self.f.judge(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("publish: gamma:", out)

    def test_build_gates_still_need_a_table_row(self):
        self.f.commit({"ok.txt": "edit\n"})
        self.f.head_log("hygiene", extra_failed="relbuild rc=2")
        rc, out = self.f.judge(self.base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE: gate relbuild is red on main", out)
        self.f.head_log("hygiene", extra_failed="mutate rc=2")  # its row expired
        rc, out = self.f.judge(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("step mutate failed and is not a finding gate or listed red on main", out)
        self.f.head_log("hygiene", extra_failed="doc rc=1")  # no row
        rc, out = self.f.judge(self.base)
        self.assertEqual(rc, 1, out)

    def test_control_no_failed_steps_line_is_judged(self):
        self.f.log.write_text("something crashed\n")
        rc, out = self.f.judge(self.base)
        self.assertEqual(rc, 1, out)


class Parsing(unittest.TestCase):
    def test_segment_is_the_step_output_only(self):
        log = "== a\nA out\n   step a: rc=1 in 1 s\nFAIL: a rc=1\n== b\nB out\n   step b: rc=1 in 2 s\n"
        self.assertEqual(lb.segment(log, "b"), ["B out"])
        self.assertEqual(lb.segment(log, "a"), ["A out"])
        self.assertEqual(lb.segment(log, "c"), [])

    def test_failed_steps_reads_each_rc(self):
        log = "lint.sh: FAILED steps: hygiene rc=1, relbuild rc=2 (exit 2)\n"
        self.assertEqual(lb.failed_steps(log), [("hygiene", 1), ("relbuild", 2)])
        self.assertIsNone(lb.failed_steps("no summary\n"))

    def test_normalize_keeps_identifier_digits(self):
        a = "error[release-claim]: blocker nyt:docs/guarantee.d/05-what-is-claimed.md#qwen36-x has no owner"
        self.assertEqual(lb.normalize(a), a)
        self.assertEqual(lb.normalize("error[crate-readme]: x/README.md: README has 91 lines (cap 60)"),
                         "error[crate-readme]: x/README.md: README has N lines (cap N)")

    def test_normalize_drops_quoted_locations(self):  # a line shift in a file the message names keeps the key
        msg = "error[x]: a.rs:3:5: no ghost items (iface/src/runner.rs:{}, b.rs:{}:5, c.rs:{}-{})"
        self.assertEqual(lb.normalize(msg.format(295, 9, 10, 12)), lb.normalize(msg.format(415, 19, 30, 41)))
        self.assertNotEqual(lb.normalize(msg.format(295, 9, 10, 12)), lb.normalize(msg.format(295, 9, 10, 12)
                                                                                    .replace("b.rs", "d.rs")))

    def test_real_sites_block(self):
        lines = ["Error: [planted_features.expect]:",
                 "  expect entry PF-x.mut-a: f.rs::g: 2 functions are named `g` in f.rs; name one as Type::method",
                 "  expect entry PF-x.mut-a names no planted control",
                 "Error: something else"]
        got = lb.findings(lines)
        self.assertEqual(sum(got.values()), 3)
        self.assertIn("Error: something else", got)


class Committed(unittest.TestCase):
    def test_finding_gate_commands_match_lint_sh(self):
        # Each base run is lint.sh's own command for the gate: the tool file it names must be the one lint.sh runs.
        lint = (HERE / "lint.sh").read_text()
        self.assertIn('step hygiene python3 "$ws/tools/hygiene.py" --workspace "$ws"', lint)
        self.assertIn('step sites sites_check', lint)
        # Without lint.sh's --none-new-inside: that compares the head with the base, and the base has nothing new.
        self.assertIn('  "$vm" verus-mutants list --planted-only ${base:+--none-new-inside "$base"} --manifest-path "$ws" > /dev/null || return', lint)
        self.assertIn('python3 "$ws/tools/publish.py" --workspace "$ws" --findings-for "$CORAL_LINT_META_CRATES"', lint)


if __name__ == "__main__":
    unittest.main()
