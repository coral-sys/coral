#!/usr/bin/env python3
"""Controls for tools/cap_delta.py (lint.sh gate ast with a base: diff-scoped count caps).

`Controls` builds a small git repository with a workspace whose size caps are tiny, commits a base
that is over every cap, and runs cap_delta.py with the real pinned verus-lint on a change per case: growing an
over-cap crate fails, an unrelated change passes with a NOTE per inherited finding, a new over-cap file fails, a
renamed over-cap file fails, shrinking an over-cap crate passes with a NOTE, and no base keeps every cap absolute.
`Landing` checks that the trusted code's growth is the landing delta (PR merged into main, minus main) both on an
unmerged PR head (bar.sh) and on GitHub's merge commit (CI), with a control that the merge-base number disagrees.
`ClosedByDefaultGate` checks the closed-by-default presence ratchet's exit code: a new finding fails, an existing or
moved one passes; `NoNewOpenSpecGate` checks no-new-open-spec the same way (any new open spec fn under engines/clean/
or std/ fails unless it has a reason line; core/ passes), its replacement of the narrow instance, and the changed-files
mode tools/open_spec_check.sh calls.
`Day0PresenceGate` checks the Day-0 anti-copy ratchets (no-nested-ghost-seq, raw-id-param-ratchet, ...) with Coral's own
rule files: per-file counts, a file at zero, a drop.
`ClosedList` checks that every max_* key in config/lint-rules/ is either diff-scoped or reviewed as absolute.

Run: python3 coral/tools/test_cap_delta.py   (about 5 s; VERUS_LINT_AST=<verus-lint-ast> overrides lint.sh tools)
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
from unittest import mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parent
sys.path.insert(0, str(HERE))
import cap_delta  # noqa: E402


def vla() -> str:
    if os.environ.get("VERUS_LINT_AST"):
        return os.environ["VERUS_LINT_AST"]
    out = subprocess.run(["bash", str(HERE / "lint.sh"), "tools"], capture_output=True, text=True, check=True)
    return dict(line.split("=", 1) for line in out.stdout.splitlines() if "=" in line)["VERUS_LINT_AST"]


CONFIG = """\
[ast.rules.size]
kind = "crate_hygiene"
tests = true
max_file_lines = 30
max_crate_lines = 50

[ast.rules.tcb-inventory]
kind = "tcb_boundary"
include = ["tcb/**"]
tests = true
loc = { count = "code" }
"""


def fns(n: int, tag: str) -> str:
    return "".join(f"pub fn {tag}{i}() {{}}\n" for i in range(n))


class Repo(unittest.TestCase):
    """Each case starts from a base over every cap: crate `a` (56 lines) and file b/src/old.rs (35 lines). The trusted
    code (tcb/, rule instance tcb-inventory, no cap) has 12 non-test and 16 total code lines."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.vla = vla()

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="test-cap-delta-")
        self.repo = Path(self.tmp.name)
        self.ws = self.repo / "ws"
        files = {
            "Cargo.toml": '[workspace]\nmembers = ["a", "b", "tcb/t"]\n',
            "verus-lint.toml": CONFIG,
            "a/Cargo.toml": '[package]\nname = "a"\n',
            "a/src/lib.rs": fns(28, "a"),
            "a/src/x.rs": fns(28, "x"),
            "b/Cargo.toml": '[package]\nname = "b"\n',
            "b/src/lib.rs": fns(3, "b"),
            "b/src/old.rs": fns(35, "o"),
            "tcb/t/Cargo.toml": '[package]\nname = "t"\n',
            "tcb/t/src/lib.rs": fns(12, "t") + "#[cfg(test)]\nmod tests {\n    fn t() {}\n}\n",
        }
        for rel, text in files.items():
            self.write(rel, text)
        self.git("init", "-q")
        self.base = self.commit("base")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write(self, rel: str, text: str) -> None:
        p = self.ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def git(self, *args: str) -> str:
        env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                   GIT_COMMITTER_EMAIL="t@t")
        return subprocess.run(["git", "-C", str(self.repo), *args], capture_output=True, text=True, check=True,
                              env=env).stdout.strip()

    def commit(self, msg: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", msg)
        return self.git("rev-parse", "HEAD")

    def run_gate(self, base: str, body: str | None = None, new_only: bool | None = None) -> tuple[int, str]:
        """cap_delta.main with the pull request body `body` (None: no body source at all); `new_only`: as bar.sh runs
        it (CORAL_LINT_NEW_FINDINGS_ONLY=1) or not; None: the environment's own value."""
        out, err = io.StringIO(), io.StringIO()
        env = {k: v for k, v in os.environ.items() if k not in ("CORAL_PR", "CORAL_PR_BODY")}
        if body is not None:
            env["CORAL_PR_BODY"] = body
        if new_only is not None:
            env[cap_delta.NEW_ONLY_ENV] = "1" if new_only else ""
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            rc = cap_delta.main(["--vla", self.vla, "--workspace", str(self.ws), "--base", base])
        return rc, out.getvalue()

    def assert_reasons_last(self, out: str, errors: int) -> None:
        """A refusal ends the gate's output: its `errors` error lines, with their fixes, then the line that counts them
        (the reason stood above 45 notes and the passing trusted-code lines, and was read as lost)."""
        lines = out.splitlines()
        self.assertTrue(lines[-1].startswith(f"cap_delta: refused for the {errors} error(s) just above"), out)
        at = [i for i, ln in enumerate(lines) if ln.startswith("error[")]
        self.assertEqual(len(at), errors, out)
        after = [ln for ln in lines[at[0]:] if ln.startswith(("NOTE", "warning[", "note[", "tcb-", "cap_delta: base"))]
        self.assertEqual(after, [], out)


class Controls(Repo):
    PLANTED = ('[ast.rules.planted-checks-run]\nkind = "planted_controls_reached"\nlevel = "allow"\n'
               'sites = ["config/planted-faults"]\nallow = [\n    { file = "a/src/x.rs", item = "x0", reason = "r" },\n]\n')

    def _planted_base(self) -> str:
        """A base whose verus-lint.toml includes config/lint-rules/, holding a planted_controls_reached instance (level allow:
        the tool does not run it here) with one allow entry."""
        self.write("verus-lint.toml", 'include = ["config/lint-rules"]\n' + CONFIG)
        self.write("config/lint-rules/planted.toml", self.PLANTED)
        return self.commit("planted base")

    def _planted_gate(self, base: str, body: str | None = None) -> tuple[int, str]:
        self.commit("change")
        return self.run_gate(base, body=body)

    def test_planted_free_changes_pass_the_gate(self) -> None:
        # Must pass: an allow entry removed, a reason reworded, a site added.
        base = self._planted_base()
        self.write("config/lint-rules/planted.toml", self.PLANTED.replace('reason = "r"', 'reason = "reworded"')
                   .replace('["config/planted-faults"]', '["config/planted-faults", "more.d"]'))
        rc, out = self._planted_gate(base)
        self.assertNotIn("allow-ratchet", out)
        self.assertEqual(rc, 0, out)

    def test_planted_allow_ratchet_runs_in_the_gate(self) -> None:
        # Negative control through cap_delta.main: a new allow entry fails the gate; a lead's line accepts it.
        base = self._planted_base()
        self.write("config/lint-rules/planted.toml", self.PLANTED.replace(
            'reason = "r" },\n]\n', 'reason = "r" },\n    { file = "a/src/x.rs", item = "x1", reason = "r" },\n]\n'))
        rc, out = self._planted_gate(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[allow-ratchet]: planted-checks-run: allow entry `x1` in a/src/x.rs is new", out)
        self.assert_reasons_last(out, 2)
        self.assertIn("a run by hand needs CORAL_PR_BODY set to the body", out)
        # A later check that stops half way (a tool error) does not swallow the refusals found before it.
        with mock.patch.object(cap_delta, "load_generated_refresh", return_value=None):
            rc, stopped = self.run_gate(base)
        self.assertEqual(rc, 2, stopped)
        self.assertIn("cap_delta: cannot read the generated blocks", stopped)
        self.assert_reasons_last(stopped, 2)
        rc, out = self.run_gate(base, body="planted-allow-ok: Core lead, x1 moved here from x0's old file")
        self.assertIn("NOTE[allow-ratchet]:", out)
        self.assertNotIn("error[allow-ratchet]", out)

    REACH = ('[ast.rules.proof-reachable]\nkind = "proof_reachable"\nlevel = "warn"\nroots = ["x2"]\n'
             'include = ["a/**"]\noverridable = true\nallow = [\n{}]\n')
    LEMMAS = "verus! {{\npub proof fn x2() {{}}\n{}pub proof fn x0() {{}}\n{}pub proof fn x1() {{}}\n}}\n"

    def test_reach_allow_moved_into_a_comment_passes_and_a_new_comment_fails_the_gate(self) -> None:
        # Through cap_delta.main, git and verus-lint --allowed: the base lists x0 and x1; moving x0 into a comment above
        # it passes; a comment over a lemma the base did not list is a new entry (negative control), which a lead's
        # line accepts.
        self.write("verus-lint.toml", 'include = ["config/lint-rules"]\n' + CONFIG)
        self.write("config/lint-rules/reach.toml", self.REACH.format(self._entry("a/src/x.rs")))
        self.write("a/src/x.rs", self.LEMMAS.format("", ""))
        base = self.commit("reach base")
        mark = "// verus-lint: allow(proof-reachable): {}\n"
        self.write("config/lint-rules/reach.toml", self.REACH.format(""))
        self.write("a/src/x.rs", self.LEMMAS.format(mark.format("moved"), ""))
        rc, out = self._planted_gate(base)
        self.assertNotIn("allow-ratchet", out)
        self.assertEqual(rc, 0, out)
        self.write("a/src/x.rs", self.LEMMAS.format(mark.format("moved"), mark.format("new")))
        rc, out = self._planted_gate(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[allow-ratchet]: proof-reachable: allow entry `x1` in a/src/x.rs is new", out)
        rc, out = self.run_gate(base, body="planted-allow-ok: VS1 lead, x1 waits on its consumer")
        self.assertNotIn("error[allow-ratchet]", out)

    def _entry(self, file: str, item: str = "x0") -> str:
        return f'    {{ file = "{file}", item = "{item}", reason = "r" }},\n'

    def _planted_with(self, *entries: str) -> str:
        return self.PLANTED.replace(self._entry("a/src/x.rs"), "".join(entries))

    def test_planted_entry_following_a_git_rename_passes_the_gate(self) -> None:
        # Must pass: a/src/x.rs moves (git sees a rename) and its entry's path follows it, reason reworded; keeping the
        # old path (a stale entry, judged by the rule itself) is no new entry either.
        base = self._planted_base()
        self.git("mv", "ws/a/src/x.rs", "ws/a/src/y.rs")
        for entries in ((self._entry("a/src/y.rs").replace('"r"', '"moved"'),), (self._entry("a/src/x.rs"),)):
            with self.subTest(entries=entries):
                self.write("config/lint-rules/planted.toml", self._planted_with(*entries))
                rc, out = self._planted_gate(base)
                self.assertNotIn("allow-ratchet", out)
                self.assertEqual(rc, 0, out)

    def test_planted_rename_with_a_widened_entry_fails_the_gate(self) -> None:
        # Negative control: the moved entry passes, but a new item in the renamed file is still a new entry.
        base = self._planted_base()
        self.git("mv", "ws/a/src/x.rs", "ws/a/src/y.rs")
        self.write("config/lint-rules/planted.toml", self._planted_with(self._entry("a/src/y.rs"),
                                                                   self._entry("a/src/y.rs", "x1")))
        rc, out = self._planted_gate(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[allow-ratchet]: planted-checks-run: allow entry `x1` in a/src/y.rs is new", out)
        self.assertNotIn("`x0`", out)

    def test_planted_path_change_without_a_git_rename_fails_the_gate(self) -> None:
        # Negative control: the entry's path moves to a file git does not show as x.rs renamed (x.rs stays, y.rs is
        # new and different), so it is a new entry.
        base = self._planted_base()
        self.write("a/src/y.rs", fns(3, "y"))
        self.write("config/lint-rules/planted.toml", self._planted_with(self._entry("a/src/y.rs")))
        rc, out = self._planted_gate(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[allow-ratchet]: planted-checks-run: allow entry `x0` in a/src/y.rs is new", out)

    def test_planted_deleted_file_keeps_todays_verdict(self) -> None:
        # A deleted file (no rename) with its entry unchanged changes nothing in the instance, as before; the rule
        # itself judges the stale entry.
        base = self._planted_base()
        (self.ws / "a/src/x.rs").unlink()
        rc, out = self._planted_gate(base)
        self.assertNotIn("allow-ratchet", out)
        self.assertEqual(rc, 0, out)

    def test_planted_instance_renamed_away_fails_the_gate(self) -> None:
        # Negative control: replacing the file and its table with another rule's (renamed, kind changed) is no way
        # around the ratchet.
        base = self._planted_base()
        (self.ws / "config/lint-rules/planted.toml").unlink()
        self.write("config/lint-rules/other.toml", '[ast.rules.other]\nkind = "crate_hygiene"\nlevel = "allow"\n')
        rc, out = self._planted_gate(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("planted-checks-run: the base loads this planted_controls_reached instance", out)

    def test_planted_bypass_overridable_fails_the_gate(self) -> None:
        # Bypass 1: `overridable = true` (then an allow comment above the site) is a changed key.
        base = self._planted_base()
        self.write("config/lint-rules/planted.toml", self.PLANTED.replace('level = "allow"\n', 'level = "allow"\noverridable = true\n'))
        rc, out = self._planted_gate(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("planted-checks-run: key `overridable` changes", out)

    def test_planted_bypass_new_feature_fails_the_gate(self) -> None:
        # Bypass 2: a feature added to `features` turns its code into planted code; it is a changed key.
        base = self._planted_base()
        self.write("config/lint-rules/planted.toml", self.PLANTED.replace('level = "allow"\n',
                                                                      'level = "allow"\nfeatures = ["mut-*", "vision"]\n'))
        rc, out = self._planted_gate(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("planted-checks-run: key `features` changes", out)

    def test_planted_bypass_skip_dirs_fails_the_gate(self) -> None:
        # Bypass 3: [ast] skip_dirs in verus-lint.toml stops the tool reading a directory.
        base = self._planted_base()
        self.write("verus-lint.toml", 'include = ["config/lint-rules"]\n[ast]\nskip_dirs = ["checks"]\n' + CONFIG)
        rc, out = self._planted_gate(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("verus-lint.toml: [ast] `skip_dirs` changes", out)

    def test_planted_bypass_include_fails_the_gate(self) -> None:
        # Bypass 4: verus-lint.toml's `include` narrowed so the instance's file is no longer loaded (the file stays).
        base = self._planted_base()
        self.write("verus-lint.toml", "include = []\n" + CONFIG)
        rc, out = self._planted_gate(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("planted-checks-run: the base loads this planted_controls_reached instance and this change does not",
                      out)
        self.assertIn("verus-lint.toml: `include` changes which loaded files hold", out)

    def test_a_growing_an_over_cap_crate_fails(self) -> None:
        self.write("a/src/x.rs", fns(29, "x"))
        self.commit("grow a")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[size]: a/Cargo.toml: crate `a` has 57 lines (cap 50)", out)

    def test_b_unrelated_change_passes_with_notes(self) -> None:
        self.write("b/src/lib.rs", fns(4, "b"))
        self.commit("touch b")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[size]: a/Cargo.toml: max_crate_lines 56 on head, 56 on base (cap 50): over cap on base; "
                      "not made worse; the main watcher enforces it", out)
        self.assertIn("NOTE[size]: b/src/old.rs: max_file_lines 35 on head, 35 on base (cap 30)", out)
        self.assertNotIn("error[", out)

    def test_c_new_file_over_cap_fails(self) -> None:
        self.write("b/src/big.rs", fns(31, "g"))
        self.commit("new big file")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[size]: b/src/big.rs: file has 31 lines (cap 30)", out)
        self.assertIn("NOTE[size]: b/src/old.rs:", out)

    def test_d_no_base_is_absolute(self) -> None:
        rc, out = self.run_gate("")
        self.assertEqual(rc, 1, out)
        self.assertIn("error[size]: a/Cargo.toml: crate `a` has 56 lines (cap 50)", out)
        self.assertNotIn("NOTE", out)

    def test_e_shrinking_an_over_cap_crate_passes_with_note(self) -> None:
        self.write("a/src/x.rs", fns(25, "x"))
        self.commit("shrink a")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[size]: a/Cargo.toml: max_crate_lines 53 on head, 56 on base (cap 50)", out)

    def test_renaming_an_over_cap_file_fails(self) -> None:
        self.git("mv", "ws/b/src/old.rs", "ws/b/src/new.rs")
        self.commit("rename")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[size]: b/src/new.rs: file has 35 lines (cap 30)", out)

    def test_crossing_a_cap_fails(self) -> None:
        self.write("b/src/lib.rs", fns(16, "b"))  # b: 16 + 35 = 51 lines, under the cap of 50 on base
        self.commit("b crosses")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("crate `b` has 51 lines (cap 50)", out)

    def test_unreadable_base_is_a_tool_error(self) -> None:
        # The trusted code's growth cannot be judged without the base, so this is a tool error, not a pass.
        rc, out = self.run_gate("0" * 40)
        self.assertEqual(rc, 2, out)
        self.assertIn("cannot measure the trusted code on base", out)


class MovedManifests(Repo):
    """moved_manifests: a crate is followed by its package name, also where git sees no rename of its manifest."""

    def crate(self, at: str, name: str, up: str) -> None:
        self.write(f"{at}/Cargo.toml", f'[package]\nname = "{name}"\n[dependencies]\n' + "".join(f'd{i} = {{ path = "{up}/d{i}" }}\n' for i in range(20)))

    def test_a_crate_is_followed_by_its_name_alone(self) -> None:
        self.crate("p/old", "one", "../../x")
        base = self.commit("base")
        gone = self.ws / "p/old/Cargo.toml"
        for what, new, want in (
                ("moved", (("n", "one"),), {"p/old/Cargo.toml": "n/Cargo.toml"}),
                ("another name", (("n", "two"),), {}),
                ("two of the name", (("n", "one"), ("m", "one")), {})):
            with self.subTest(what):
                gone.unlink()
                for at, name in new:
                    self.crate(at, name, "../some/other/place")
                self.commit(what)
                self.assertNotIn("p/old/Cargo.toml", cap_delta.renames(self.ws, base)[0])  # what git alone says
                self.assertEqual(cap_delta.moved_manifests(self.ws, base), want)
                self.git("reset", "-q", "--hard", base)
        # The crate moves and brings an exception that it had not: the pair excuses the old one alone.
        rule = '[ast.rules.crate-classes]\nkind = "crate_classes"\nlevel = "deny"\n[ast.rules.crate-classes.tiers]\nexceptions = [{}]\n'
        edge = "{{ crate = '{}', uses = '{}', until = 'T' }}".format
        self.write("config/lint-rules/crate-classes.toml", rule.format(edge("p/old", "t")))
        before = self.commit("one exception")
        gone.unlink()
        self.crate("n", "one", "../some/other/place")
        for more, want in ((), []), ((edge("n", "u"),), ["n uses u"]):
            self.write("config/lint-rules/crate-classes.toml", rule.format(", ".join((edge("n", "t"), *more))))
            self.commit("moved")
            errs, _ = cap_delta.tier_ratchet(cap_delta.file_at(self.ws, None), cap_delta.file_at(self.ws, before), cap_delta.moved_manifests(self.ws, before))
            self.assertEqual([re.search(r"gains `([^`]*)`", e)[1] for e in errs], want, errs)
        self.git("reset", "-q", "--hard", base)
        # `one` dies and `two` moves, with a new manifest that looks like the dead one's: git pairs those two, and the name goes first.
        self.crate("p/two", "two", "../q/r")
        both = self.commit("two crates")
        gone.unlink()
        (self.ws / "p/two/Cargo.toml").unlink()
        self.crate("n", "two", "../../x")
        self.commit("one gone, two moved")
        alone, moved = cap_delta.renames(self.ws, both)[0], cap_delta.moved_manifests(self.ws, both)
        self.assertEqual((alone, moved), ({"p/old/Cargo.toml": "n/Cargo.toml"}, {"p/two/Cargo.toml": "n/Cargo.toml"}))
        self.assertEqual(cap_delta.by_name_first(alone, moved), moved)
        self.git("reset", "-q", "--hard", base)
        self.crate("n", "one", "../some/other/place")  # the old one stays: a copy, no move
        self.commit("a copy")
        self.assertEqual(cap_delta.moved_manifests(self.ws, base), {})
        self.assertEqual(cap_delta.moved_manifests(self.ws, ""), {})

    def test_a_folder_that_moves_reads_the_manifest_of_its_crate_once(self) -> None:  # 1,257 moved files took 111 s, one start of git each
        for at, name in (("p/one", "one"), ("p/two", "two")):
            self.crate(at, name, "../../x")
            for i in range(6):
                self.write(f"{at}/src/f{i}.rs", fns(9, f"{name}{i}x"))
        base = self.commit("two crates")
        for at in ("one", "two"):
            self.git("mv", f"ws/p/{at}", f"ws/{at}-now")
            self.write(f"{at}-now/Cargo.toml", (self.ws / f"{at}-now/Cargo.toml").read_text().replace(f'name = "{at}"', f'name = "{at}-now"'))
        self.commit("both move, with other names")
        real, shown = subprocess.run, []

        def run(a, *x, **k):
            if a[3:4] == ["show"]:
                shown.append(a[-1])
            return real(a, *x, **k)
        with mock.patch.object(cap_delta.subprocess, "run", run):
            paths, crates = cap_delta.renames(self.ws, base)
        self.assertEqual((len(paths), crates), (14, {"one": ["one-now"], "two": ["two-now"]}))
        self.assertEqual(len(shown), 2, shown)


class ConfigDelta(Repo):
    """The base is linted with its own config, so a config change counts like a code change. Rule instance `purity`
    forbids the word `bad`; b/src/p.rs has one, kept out by an `exclude` entry, and `size` keeps b/src/old.rs (35 lines,
    over the file cap of 30) out by another."""

    PURITY = ('[ast.rules.purity]\nkind = "crate_hygiene"\nlevel = "deny"\ninclude = ["b/**"]\ntests = true\n'
              'report_unused_exclude = true\nforbid_identifiers = { pattern = \'(^|_)bad(_|$)\', strings = false }\n'
              'exclude = [{excl}]\n')

    def setUp(self) -> None:
        super().setUp()
        self.write("verus-lint.toml", 'include = ["config/lint-rules"]\n' + CONFIG.replace(
            'max_crate_lines = 50\n', 'max_crate_lines = 50\nexclude = ["b/src/old.rs"]\n'))
        self.write("config/lint-rules/purity.toml", self.purity('"b/src/p.rs", "b/src/q.rs"'))
        self.write("b/src/p.rs", "pub fn bad_one() {}\n")
        self.write("b/src/q.rs", "pub fn good_one() {}\n")
        self.base = self.commit("base with excludes")

    def purity(self, excl: str) -> str:
        return self.PURITY.replace("{excl}", excl)

    def test_base_alone_reports_only_its_stale_exclude(self) -> None:
        # The fixture itself: b/src/q.rs's entry keeps out nothing (a finding on main), the others are needed.
        rc, out = self.run_gate("")
        self.assertIn("exclude entry `b/src/q.rs` keeps out no finding of `purity`", out)
        self.assertNotIn("bad_one", out)
        self.assertNotIn("b/src/old.rs", out)

    def test_deleting_a_needed_exclude_fails_in_the_bar(self) -> None:  # negative control
        self.write("config/lint-rules/purity.toml", self.purity('"b/src/q.rs"'))
        self.commit("drop the needed exclude")
        rc, out = self.run_gate(self.base, new_only=True)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[purity]: b/src/p.rs", out)

    def test_deleting_a_needed_exclude_of_a_count_cap_fails(self) -> None:  # negative control
        # A diff-scoped cap without the new-only mode (CI's gates-lint): b/src/old.rs is over the cap on base only
        # under the head's config, never under the base's own.
        self.write("verus-lint.toml", 'include = ["config/lint-rules"]\n' + CONFIG)
        self.commit("drop the size exclude")
        for new_only in (False, True):
            rc, out = self.run_gate(self.base, new_only=new_only)
            self.assertEqual(rc, 1, out)
            self.assertIn("error[size]: b/src/old.rs: file has 35 lines (cap 30)", out)

    def test_deleting_an_unneeded_exclude_passes(self) -> None:
        self.write("config/lint-rules/purity.toml", self.purity('"b/src/p.rs"'))
        self.commit("drop the stale exclude")
        for new_only in (False, True):
            rc, out = self.run_gate(self.base, new_only=new_only)
            self.assertEqual(rc, 0, out)
            self.assertNotIn("purity", out)

    def test_a_code_change_gives_the_same_delta(self) -> None:
        # Config unchanged: a new forbidden word fails, an unrelated edit passes, exactly as with one config.
        self.write("b/src/r.rs", "pub fn bad_two() {}\n")
        self.commit("new finding")
        rc, out = self.run_gate(self.base, new_only=True)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[purity]: b/src/r.rs", out)
        self.assertIn("NOTE[purity]: 1 finding(s) already on base", out)  # the stale q.rs entry, main's
        (self.ws / "b/src/r.rs").unlink()
        self.write("b/src/lib.rs", fns(4, "b"))
        self.commit("unrelated")
        rc, out = self.run_gate(self.base, new_only=True)
        self.assertEqual(rc, 0, out)

    def test_an_instance_only_the_head_defines_is_judged_on_the_base_too(self) -> None:
        # A new instance's findings already on the base tree are main's (unchanged by linting the base with its own
        # config): with new-only they are dropped as already on base.
        self.write("config/lint-rules/purity2.toml", self.purity('').replace("purity", "purity2"))
        self.commit("new instance")
        rc, out = self.run_gate(self.base, new_only=True)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[purity2]: 1 finding(s) already on base", out)

    def test_a_new_instance_with_a_path_as_key_leaves_the_base_readable(self) -> None:
        # base_config writes the head's instance into the base's config. A key of a nested table that is a path has to be quoted there: without
        # quotes the base has no config, and what is main's (the stale q.rs entry) fails the pull request.
        self.write("config/lint-rules/purity2.toml", self.purity('').replace("purity", "purity2") + '[ast.rules.purity2.counts]\n"b/src/p.rs" = 1\n')
        self.commit("new instance with counts by file")
        rc, out = self.run_gate(self.base, new_only=True)
        self.assertNotIn("cannot lint base", out)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("purity2", out)


class ClosedByDefaultGate(Repo):
    """The closed-by-default presence ratchet end to end: the base has one heavy open spec fn (crate c)."""

    HEAVY = "pub open spec fn {}(x: int) -> bool {{\n    forall|i: int| 0 <= i < x ==> i >= 0\n}}\n"

    def setUp(self) -> None:
        super().setUp()
        self.write("Cargo.toml", '[workspace]\nmembers = ["a", "b", "c", "tcb/t"]\n')
        self.write("verus-lint.toml", CONFIG + '\n[ast.rules.closed-by-default]\nkind = "heavy_open_spec"\n'
                   'level = "warn"\nmax_lines = 8\nmax_conjuncts = 3\nmax_inv_conjuncts = 3\nopen_crate = true\n')
        self.write("c/Cargo.toml", '[package]\nname = "c"\n')
        self.write("c/src/lib.rs", "verus! {\n" + self.HEAVY.format("old_inv") + "}\n")
        self.base = self.commit("base with a heavy open spec")

    def test_a_new_finding_is_refused(self) -> None:
        self.write("c/src/new.rs", "verus! {\n" + self.HEAVY.format("planted_new") + "}\n")
        self.commit("add a heavy open spec")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[closed-by-default]: c/src/new.rs:2:18: c/src/new.rs::planted_new: heavy open spec", out)
        self.assertIn("NOTE[closed-by-default]: 2 finding(s) on head, 1 on base; 1 new (refused", out)

    def test_b_an_existing_finding_passes_with_a_note(self) -> None:
        self.write("b/src/lib.rs", fns(4, "b"))
        self.commit("touch b")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[closed-by-default]: 1 finding(s) on head, 1 on base; 0 new", out)
        self.assertNotIn("error[closed-by-default]", out)

    def test_c_a_moved_finding_is_excused(self) -> None:
        self.write("c/src/lib.rs", "")
        self.write("c/src/moved.rs", "verus! {\n" + self.HEAVY.format("old_inv") + "}\n")
        self.commit("move the heavy open spec")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 0, out)
        self.assertIn("1 moved to another file: c/src/moved.rs::old_inv", out)


class NamesByNameGate(Repo):
    """fn-ending-unexplained with Coral's own rule file: main's names are the baseline, by the function's name alone."""

    OLD = "pub struct Lines;\nimpl Lines { pub fn count_x() {} }\n"

    def setUp(self) -> None:
        super().setUp()
        self.write("Cargo.toml", '[workspace]\nmembers = ["a", "b", "std/planted/r", "tcb/t"]\n')
        self.write("verus-lint.toml", CONFIG + "\n" + (WS / "config/lint-rules/fn-ending-unexplained.toml").read_text())
        self.write("std/planted/r/Cargo.toml", '[package]\nname = "r"\n')
        self.write("std/planted/r/src/lib.rs", self.OLD)
        self.base = self.commit("base: one function in _x")

    def test_a_a_renamed_type_and_another_file_keep_the_name(self) -> None:
        self.write("std/planted/r/src/lib.rs", "pub mod rows;\n")
        self.write("std/planted/r/src/rows.rs", self.OLD.replace("Lines", "Rows"))
        self.commit("the type has a new name and a file of its own")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[fn-ending-unexplained]: 1 finding(s) on head, 1 on base; 0 new", out)

    def test_b_another_name_with_the_ending_is_refused_though_the_old_one_went(self) -> None:
        self.write("std/planted/r/src/lib.rs", self.OLD.replace("count_x", "tally_x"))
        self.commit("another name")
        with mock.patch.object(cap_delta, "renamed_in", side_effect=AssertionError("it builds a program for minutes, whose answer changes nothing here")):
            rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[fn-ending-unexplained]: std/planted/r/src/lib.rs:2:", out)

    def test_b_planted_a_free_function_that_is_only_renamed_is_refused_too(self) -> None:
        self.write("std/planted/r/src/lib.rs", "pub fn count_x() {}\n")
        base = self.commit("base: a free function in _x")
        self.write("std/planted/r/src/lib.rs", "pub fn tally_x() {}\n")
        self.commit("only another name")
        with mock.patch.object(cap_delta, "renamed_in", return_value=({"tally_x": "count_x"}, "")):  # what `cargo coral renamed` says of it
            rc, out = self.run_gate(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[fn-ending-unexplained]: std/planted/r/src/lib.rs:1:", out)

    def test_c_a_second_one_of_the_same_name_is_refused(self) -> None:
        self.write("std/planted/r/src/lib.rs", self.OLD + "pub struct More;\nimpl More { pub fn count_x() {} }\n")
        self.commit("the same name twice")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[fn-ending-unexplained]: std/planted/r/src/lib.rs:4:", out)


class Day0PresenceGate(Repo):
    """The Day-0 anti-copy ratchets end to end, with Coral's own rule files (config/lint-rules/raw-id-param-ratchet.toml,
    no-nested-ghost-seq.toml): per file, main's count is the ceiling, a file at 0 gains none, a drop prints.
    The global-state rule is at zero, so it is deny and no part of the ratchet (its rule file)."""

    DAY0 = ("raw-id-param-ratchet", "no-nested-ghost-seq", "no-nested-ghost-seq-theorems", "no-new-open-spec-runtime", "no-new-open-spec-theorems")
    ONCE = "pub fn take{}(slot: usize) {{}}\n"
    ROWS = "pub fn rows{}(t: Seq<Seq<int>>) {{}}\n"

    def setUp(self) -> None:
        super().setUp()
        self.write("Cargo.toml", '[workspace]\nmembers = ["a", "b", "std/planted/r", "std/planted/s", "tcb/t"]\n')
        rules = "".join("\n" + (WS / "config/lint-rules" / f"{r}.toml").read_text() for r in self.DAY0[:2])
        self.write("verus-lint.toml", CONFIG + rules)
        for c in ("r", "s"):
            self.write(f"std/planted/{c}/Cargo.toml", f'[package]\nname = "{c}"\n')
        self.write("std/planted/r/src/lib.rs", self.ONCE.format(0) + self.ROWS.format(0))
        self.write("std/planted/s/src/lib.rs", "pub fn s() {}\n")
        self.base = self.commit("base: one raw id parameter and one nested Seq in r")

    def test_a_rule_files_are_presence_ratchets(self) -> None:
        for r in self.DAY0:
            with self.subTest(r):
                inst = tomllib.loads((WS / "config/lint-rules" / f"{r}.toml").read_text())["ast"]["rules"][r]
                self.assertEqual(inst["level"], "deny" if r == "no-nested-ghost-seq" else "warn")  # main has none of that one
                self.assertIn(r, cap_delta.PRESENCE_RATCHET)
        self.assertLessEqual(set(self.DAY0[:3]), cap_delta.PRESENCE_BY_FILE)

    def test_b_unchanged_count_passes_with_a_note(self) -> None:
        self.write("std/planted/r/src/lib.rs", "// moved down\n" + self.ONCE.format(0) + self.ROWS.format(0))
        self.commit("shift the sites")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[raw-id-param-ratchet]: 1 finding(s) on head, 1 on base; 0 new", out)
        self.assertIn("NOTE[no-nested-ghost-seq]: 1 finding(s) on head, 1 on base; 0 new", out)

    def test_c_one_more_in_a_file_that_has_one_is_refused(self) -> None:
        self.write("std/planted/r/src/lib.rs", self.ONCE.format(0) + self.ONCE.format(1) + self.ROWS.format(0))
        self.commit("a second raw id parameter in r")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[raw-id-param-ratchet]: std/planted/r/src/lib.rs:2:", out)
        self.assertIn("NOTE[raw-id-param-ratchet]: 2 finding(s) on head, 1 on base; 1 new (refused", out)

    def test_d_a_file_at_zero_gains_none_even_when_another_drops(self) -> None:
        self.write("std/planted/r/src/lib.rs", self.ONCE.format(0))
        self.write("std/planted/s/src/lib.rs", self.ROWS.format(1))
        self.commit("move the nested Seq from r to s")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[no-nested-ghost-seq]: std/planted/s/src/lib.rs:1:", out)

    def test_f_a_new_file_with_one_is_refused(self) -> None:
        """New files with Seq<Seq<Seq<u64>>> params: a new file's base count
        is 0, so its first nested Seq is new."""
        self.write("std/planted/s/src/parts.rs", "pub fn parts(b: Seq<Seq<Seq<u64>>>) {}\n")
        self.commit("a new file with a triple Seq")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[no-nested-ghost-seq]: std/planted/s/src/parts.rs:1:", out)

    def test_g_a_rename_within_its_file_is_count_neutral(self) -> None:
        """A field of a nested Seq can become a method in the same file: a BY_FILE rule compares each file's count, so an in-file rename passes."""
        self.write("std/planted/r/src/lib.rs", self.ONCE.format(0) + self.ROWS.format("_renamed"))
        self.commit("rename the nested-Seq fn within r")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[no-nested-ghost-seq]: 1 finding(s) on head, 1 on base; 0 new", out)

    def test_h_a_rename_plus_one_more_in_the_same_file_is_refused(self) -> None:
        """Control for g: the file's count rises 1 -> 2, so one site is new, rename or not."""
        self.write("std/planted/r/src/lib.rs", self.ONCE.format(0) + self.ROWS.format("_renamed") + self.ROWS.format(9))
        self.commit("rename one nested Seq and add another in r")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("NOTE[no-nested-ghost-seq]: 2 finding(s) on head, 1 on base; 1 new (refused", out)

    def test_i_a_renamed_file_keeps_its_count(self) -> None:
        """A file moves (a git rename): a BY_FILE rule reads the base
        sites of a renamed file under its new path, so the renamed file's sites are not new."""
        old = self.ws / "std/planted/r/src/lib.rs"
        text = old.read_text()
        old.unlink()
        self.write("std/planted/r/src/moved.rs", text)
        self.commit("rename r's lib.rs to moved.rs (same text)")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[no-nested-ghost-seq]: 1 finding(s) on head, 1 on base; 0 new", out)

    def test_j_a_renamed_file_plus_one_more_is_refused(self) -> None:
        """Control for i: the renamed file gains a site, so one is new under its new path."""
        old = self.ws / "std/planted/r/src/lib.rs"
        text = old.read_text()
        old.unlink()
        self.write("std/planted/r/src/moved.rs", text + self.ROWS.format(9))
        self.commit("rename r's lib.rs to moved.rs and add a nested Seq")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[no-nested-ghost-seq]: std/planted/r/src/moved.rs:", out)

    RAW = cap_delta.KNOWN_IN["raw-id-param-ratchet"]
    KNOWN = "# known: std/planted/s/src/lib.rs: `usize` in the signature of `take{}`\n"

    def seen_now(self) -> str:
        """A parameter that main had under a name that the rule does not know gets an id's name, and its line. The base with it."""
        self.write("std/planted/s/src/lib.rs", self.ONCE.format(1))
        self.write(self.RAW, self.KNOWN.format(1))
        return self.commit("a raw id parameter gets its name, with its line")

    def test_k_a_known_site_passes_with_its_line_and_not_without(self) -> None:
        self.seen_now()
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[raw-id-param-ratchet]: 1 of the new finding(s) stand in " + self.RAW, out)
        self.write(self.RAW, "")
        self.commit("the line goes, the site stays")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[raw-id-param-ratchet]: std/planted/s/src/lib.rs:1:", out)

    def test_l_a_new_function_or_a_second_parameter_is_refused_though_lines_stand(self) -> None:
        for name, more in (("a new function", self.ONCE.format(2)), ("the same name twice", "pub mod m { " + self.ONCE.format(1).strip() + " }\n")):
            with self.subTest(name):
                self.seen_now()
                self.write("std/planted/s/src/lib.rs", self.ONCE.format(1) + more)
                self.commit(name)
                rc, out = self.run_gate(self.base)
                self.assertEqual(rc, 1, out)
                self.assertIn("error[raw-id-param-ratchet]: std/planted/s/src/lib.rs:2:", out)

    def test_m_lines_may_only_go_once_the_base_has_some(self) -> None:
        base = self.seen_now()
        self.write("std/planted/s/src/lib.rs", self.ONCE.format(1) + self.ONCE.format(2))
        self.write(self.RAW, self.KNOWN.format(1) + self.KNOWN.format(2))
        self.commit("one more site, with a line of its own")
        rc, out = self.run_gate(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("of `take2`` is new: such lines may only go", out)

    def test_n_a_line_whose_site_is_gone_goes_too(self) -> None:
        base = self.seen_now()
        rc, out = self.run_gate(base)
        self.assertEqual(rc, 0, out)
        self.write("std/planted/s/src/lib.rs", "pub fn s() {}\n")
        self.commit("the site goes, its line stays")
        rc, out = self.run_gate(base)
        self.assertEqual(rc, 1, out)
        self.assertIn("of `take1`` names no finding of this tree: take it out", out)

    def test_e_a_drop_prints_the_lower_count(self) -> None:
        self.write("std/planted/r/src/lib.rs", self.ROWS.format(0))
        self.commit("drop the raw id parameter")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[raw-id-param-ratchet]: 0 finding(s) on head, 1 on base; 0 new", out)


class NoNewOpenSpecGate(Repo):
    """The no-new-open-spec presence ratchet end to end: every open spec fn with a body under engines/clean/ and std/ is
    a finding, core/ is not judged. The base has one in each of engines/clean/runner and std/ops, and judges them with
    the narrow instance this rule replaced (closed-by-default-arms, layout_arm only), as main did."""

    RULE = ('\n[ast.rules.{}]\nkind = "heavy_open_spec"\nlevel = "warn"\ninclude = {}\noverridable = true\n'
            'open_crate = true\nmax_lines = 0\nmax_conjuncts = 3\nmax_inv_conjuncts = 3\n')
    RUNNER = "engines/clean/runner/src/lib.rs"
    STD = "std/ops/src/lib.rs"
    CORE = "core/runtime/core/src/lib.rs"
    LIGHT = "pub open spec fn {}(x: int) -> bool {{ x > 0 }}\n"

    def setUp(self) -> None:
        super().setUp()
        self.write("Cargo.toml", '[workspace]\nmembers = ["a", "b", "engines/clean/runner", "std/ops", '
                   '"core/runtime/core", "tcb/t"]\n')
        self.write("verus-lint.toml", CONFIG + self.RULE.format(
            "closed-by-default-arms", '["engines/clean/iface/src/layout_arm/**"]'))
        for rel, name in ((self.RUNNER, "runner"), (self.STD, "ops"), (self.CORE, "core")):
            self.write(rel.split("/src/")[0] + "/Cargo.toml", f'[package]\nname = "{name}"\n')
        self.files({self.RUNNER: ["old_runner"], self.STD: ["old_std"], self.CORE: ["old_core"]})
        self.base = self.commit("base: open spec fns judged by the narrow instance")
        self.write("verus-lint.toml", CONFIG + self.RULE.format("no-new-open-spec", '["engines/clean/**", "std/**"]'))
        self.rename = self.commit("the workspace-wide instance replaces the narrow one")

    def files(self, fns: dict[str, list[str]], extra: dict[str, str] | None = None) -> None:
        for rel, names in fns.items():
            self.write(rel, "verus! {\n" + "".join(self.LIGHT.format(n) for n in names) + (extra or {}).get(rel, "")
                       + "}\n")

    def gate(self, msg: str) -> tuple[int, str]:
        self.commit(msg)
        return self.run_gate(self.base)

    def test_a_the_replacement_itself_adds_nothing(self) -> None:
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[no-new-open-spec]: 2 finding(s) on head, 2 on base; 0 new", out)

    def test_b_a_new_open_spec_in_runner_or_std_is_refused(self) -> None:
        self.files({self.RUNNER: ["old_runner", "planted_runner"], self.STD: ["old_std", "planted_std"]})
        rc, out = self.gate("add one in runner and one in std")
        self.assertEqual(rc, 1, out)
        for rel, fn in ((self.RUNNER, "planted_runner"), (self.STD, "planted_std")):
            self.assertIn(f"error[no-new-open-spec]: {rel}:3:18: {rel}::{fn}: heavy open spec (1 lines (max 0))", out)
        self.assertIn("NOTE[no-new-open-spec]: 4 finding(s) on head, 2 on base; 2 new (refused", out)

    def test_c_reason_line_closed_opaque_and_core_pass(self) -> None:
        self.files({self.RUNNER: ["old_runner"], self.STD: ["old_std"], self.CORE: ["old_core", "planted_core"]},
                   {self.RUNNER: "// verus-lint: allow(no-new-open-spec): planted reason\n" + self.LIGHT.format("ok")
                    + "pub closed spec fn planted_closed(x: int) -> bool { x > 0 }\n",
                    self.STD: "#[verifier::opaque]\n" + self.LIGHT.format("planted_opaque")})
        rc, out = self.gate("reasoned, closed, opaque and Core spec fns")
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[no-new-open-spec]: 2 finding(s) on head, 2 on base; 0 new", out)

    def test_d_a_bare_or_foreign_allow_comment_is_refused(self) -> None:
        self.files({self.RUNNER: ["old_runner"], self.STD: ["old_std"]},
                   {self.RUNNER: "// verus-lint: allow(no-new-open-spec)\n" + self.LIGHT.format("planted_bare"),
                    self.STD: "// verus-lint: allow(closed-by-default): another rule's reason\n"
                    + self.LIGHT.format("planted_foreign")})
        rc, out = self.gate("an allow comment with no reason, and one naming another rule")
        self.assertEqual(rc, 1, out)
        self.assertIn("planted_bare: heavy open spec (1 lines (max 0)) (the allow comment above gives no reason)", out)
        self.assertIn(f"{self.STD}::planted_foreign: heavy open spec", out)

    def test_e_a_removed_fn_lowers_the_count(self) -> None:
        self.files({self.RUNNER: [], self.STD: ["old_std"]})
        rc, out = self.gate("close old_runner")
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[no-new-open-spec]: 1 finding(s) on head, 2 on base; 0 new", out)

    def test_f_a_new_fn_cannot_take_a_removed_ones_place(self) -> None:
        self.files({self.RUNNER: [], self.STD: ["old_std"]}, {self.RUNNER: self.LIGHT.format("planted_swap").replace("> 0", "> 1")})
        with self.names(""):
            rc, out = self.gate("swap old_runner for a new open spec")
        self.assertEqual(rc, 1, out)
        self.assertIn(f"{self.RUNNER}::planted_swap: heavy open spec", out)

    def names(self, says: str, rc: int = 0):
        """In place of `cargo coral renamed` (its own tests are coral/tools/cli/src/renamed.rs): one that prints `says`, and keeps what it was asked."""
        code = f"import pathlib, sys; pathlib.Path(sys.argv[1]).write_text(' '.join(sys.argv[2:])); print({says!r}); sys.exit({rc})"
        self.asked = self.ws.parent / f"{self.ws.name}.asked"
        self.asked.unlink(missing_ok=True)
        self.addCleanup(self.asked.unlink, missing_ok=True)
        return mock.patch.object(cap_delta, "RENAMED_TOOL", [sys.executable, "-c", code, str(self.asked)])

    def test_h_an_open_spec_that_is_only_renamed_is_the_one_that_was_there(self) -> None:
        self.files({self.RUNNER: ["new_name"], self.STD: ["old_std"]})
        with self.names("old_runner\tnew_name"):
            rc, out = self.gate("a new name")
        self.assertEqual(rc, 0, out)
        self.assertIn(f"2 finding(s) on head, 2 on base; 0 new (refused: a presence ratchet lets the count only drop); 0 moved to another file; 1 only renamed: {self.RUNNER}::old_runner -> new_name", out)
        self.assertEqual(self.asked.read_text(), f"--workspace {self.ws} renamed --base {self.base} {self.RUNNER} {self.RUNNER}")

    def test_h_the_tool_builds_where_no_other_lane_does(self) -> None:  # in the caller's own folder cargo waits for the test lane's build
        code = "import os, sys; print('a\\t' + os.environ.get('CARGO_TARGET_DIR', 'none'))"
        for set_, want in (({"CARGO_TARGET_DIR": "/t"}, "/t/cargo-coral"), ({}, "none")):
            with mock.patch.object(cap_delta, "RENAMED_TOOL", [sys.executable, "-c", code]), mock.patch.dict(os.environ, set_):
                if not set_:
                    os.environ.pop("CARGO_TARGET_DIR", None)
                self.assertEqual(cap_delta.renamed_in(self.ws, self.base, "a.rs", "a.rs"), ({want: "a"}, ""))

    def test_i_planted_each_name_that_is_gone_makes_room_for_one(self) -> None:
        self.files({self.RUNNER: ["new_name", "planted_more"], self.STD: ["old_std"]})
        with self.names("old_runner\tnew_name\nold_runner\tplanted_more"):
            rc, out = self.gate("one renamed, one new")
        self.assertEqual((rc, out.count("error[no-new-open-spec]: ")), (1, 1), out)
        self.assertIn(f"{self.RUNNER}::planted_more: heavy open spec", out)
        self.files({self.RUNNER: ["old_runner"], self.STD: ["old_std", "planted_std"]})
        with self.names("old_std\tplanted_std"):  # the old one is still there
            rc, out = self.gate("nothing renamed")
        self.assertEqual(rc, 1, out)
        self.assertFalse(self.asked.exists(), "nothing is gone: nobody is asked")

    def test_j_planted_without_an_answer_it_is_new(self) -> None:
        self.files({self.RUNNER: ["new_name"], self.STD: ["old_std"]})
        with self.names("old_runner\tnew_name", rc=3):
            rc, out = self.gate("the tool fell")
        self.assertEqual(rc, 1, out)
        self.assertIn("not known what this change only renames: `cargo coral renamed` ended with 3", out)

    def changed(self, *rels: str, head: str = "") -> tuple[int, str]:
        """cap_delta.py --changed on `rels` against the base, of the commit `head` when it is given."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cap_delta.main(["--vla", self.vla, "--workspace", str(self.ws), "--base", self.base, "--head", head,
                                 "--rule", "no-new-open-spec", "--changed", *[str(self.ws / r) for r in rels]])
        return rc, out.getvalue()

    def test_k_changed_mode_leaves_a_renaming_to_the_check(self) -> None:
        self.files({self.RUNNER: ["new_name"], self.STD: ["old_std"]})
        rc, out = self.changed(self.RUNNER)
        self.assertEqual(rc, 0, out)
        self.assertIn(f"{self.RUNNER}::new_name is new and another is gone from its file: the pull request's check says whether it is only renamed", out)
        self.files({self.RUNNER: ["new_name", "planted_more"], self.STD: ["old_std"]})  # one is gone, two are new
        rc, out = self.changed(self.RUNNER)
        self.assertEqual((rc, out.count("error[no-new-open-spec]: ")), (1, 1), out)
        self.files({self.RUNNER: ["old_runner"], self.STD: []})  # one is gone from another file
        self.write("engines/clean/runner/src/fresh.rs", "verus! {\n" + self.LIGHT.format("planted_fresh") + "}\n")
        rc, out = self.changed("engines/clean/runner/src/fresh.rs", self.STD)
        self.assertEqual(rc, 1, out)

    def test_l_changed_mode_judges_a_commit_that_is_not_checked_out(self) -> None:
        self.files({self.RUNNER: ["old_runner", "planted_runner"], self.STD: ["old_std"]})
        self.write("std/fresh/Cargo.toml", '[package]\nname = "fresh"\n')
        self.write("std/fresh/src/lib.rs", "verus! {\n" + self.LIGHT.format("planted_fresh") + "}\n")
        sha = self.commit("two new ones, one in a crate of its own")
        subprocess.run(["git", "-C", str(self.repo), "checkout", "-q", "--detach", self.rename], check=True)
        rels = (self.RUNNER, "std/fresh/src/lib.rs")
        self.assertEqual(self.changed(*rels)[0], 0, "the working tree has none")
        rc, out = self.changed(*rels, head=sha)
        self.assertEqual(rc, 1, out)
        self.assertIn(f"{self.RUNNER}::planted_runner", out)
        self.assertIn("std/fresh/src/lib.rs::planted_fresh", out)
        self.assertEqual(self.changed(self.RUNNER, head="f" * 40)[0], 2, "no such commit")

    def test_m_changed_mode_asks_git_as_often_for_many_files_as_for_one(self) -> None:
        many = [f"std/ops/src/many_{i}.rs" for i in range(40)]
        for i, f in enumerate(many):
            self.write(f, "verus! {\n" + (self.LIGHT.format("planted_last") if i == 39 else f"proof fn p{i}() {{}}\n") + "}\n")
        sha, run, asked = self.commit("many files"), subprocess.run, []

        def counted(cmd, *a, **k):
            asked.append(cmd[0])
            return run(cmd, *a, **k)
        with mock.patch.object(subprocess, "run", counted):
            self.assertEqual(self.changed(many[0], head=sha)[0], 0)
            one, asked[:] = asked.count("git"), []
            rc, out = self.changed(*many, head=sha)
        self.assertEqual(rc, 1, out)
        self.assertIn("std/ops/src/many_39.rs::planted_last", out)
        self.assertEqual(asked.count("git"), one)

    def test_n_changed_mode_reads_a_crate_that_the_commit_moved_away(self) -> None:
        """Nobody has the old crate's manifest any more, but the base: what it held is moved, and not new."""
        self.write("std/fresh/Cargo.toml", '[package]\nname = "fresh"\n')
        self.write("std/fresh/src/lib.rs", "verus! {\n" + self.LIGHT.format("old_fresh") + "}\n")
        self.base = self.commit("a crate")
        shutil.move(self.ws / "std/fresh", self.ws / "std/other")
        rels = ("std/fresh/src/lib.rs", "std/other/src/lib.rs")
        sha = self.commit("it moved")
        self.assertEqual(self.changed(*rels, head=sha), (0, f"NOTE[no-new-open-spec]: 1 file(s) checked against {self.base}; 0 new finding(s)\n"))
        self.write(rels[1], "verus! {\n" + self.LIGHT.format("old_fresh") + self.LIGHT.format("planted_beside") + "}\n")
        rc, out = self.changed(*rels, head=self.commit("one more"))
        self.assertEqual(rc, 1, out)
        self.assertIn("std/other/src/lib.rs::planted_beside", out)

    def test_g_changed_mode_judges_only_the_given_files(self) -> None:
        self.files({self.RUNNER: ["old_runner", "planted_runner"], self.STD: ["old_std"]})
        rc, out = self.changed(self.RUNNER)
        self.assertEqual(rc, 1, out)
        self.assertIn(f"error[no-new-open-spec]: {self.RUNNER}:3:18: {self.RUNNER}::planted_runner", out)
        rc, out = self.changed(self.STD, self.CORE)  # the plant is in a file not given: not judged
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[no-new-open-spec]: 2 file(s) checked", out)
        self.write("engines/clean/runner/src/fresh.rs", "verus! {\n" + self.LIGHT.format("planted_fresh") + "}\n")
        rc, out = self.changed("engines/clean/runner/src/fresh.rs")  # a file the base lacks
        self.assertEqual(rc, 1, out)
        self.assertIn("engines/clean/runner/src/fresh.rs::planted_fresh", out)
        rc, out = self.changed(self.CORE, "../outside.rs")  # Core, and a path outside the workspace: not judged
        self.assertEqual(rc, 0, out)

    def test_h_changed_mode_passes_a_moved_fn(self) -> None:
        self.files({self.RUNNER: [], self.STD: ["old_std", "old_runner"]})
        rc, out = self.changed(self.RUNNER, self.STD)
        self.assertEqual(rc, 0, out)

    def test_i_changed_mode_passes_a_fn_moved_out_of_a_deleted_file(self) -> None:
        # A move into a new file from a file the change deletes (a crate move: git mv), both paths given, passes.
        moved = "engines/clean/runner/src/moved.rs"
        (self.ws / self.RUNNER).unlink()
        self.write(moved, "verus! {\n" + self.LIGHT.format("old_runner") + "}\n")
        rc, out = self.changed(self.RUNNER, moved)
        self.assertEqual(rc, 0, out)
        # Negative control: a new open spec beside the moved one is still refused.
        self.write(moved, "verus! {\n" + self.LIGHT.format("old_runner") + self.LIGHT.format("planted_moved") + "}\n")
        rc, out = self.changed(self.RUNNER, moved)
        self.assertEqual(rc, 1, out)
        self.assertIn(f"{moved}::planted_moved", out)


class BaselineCeiling(Repo):
    """tools/lint_baseline.tsv's size rows are ceilings keyed by path (lint_baseline.py). The base lists crate `a` and
    b/src/old.rs (35 lines) at their counts; old.rs's row allows 40."""

    def setUp(self) -> None:
        super().setUp()
        self.table(40)
        self.base = self.commit("base with a table")

    def table(self, old_rs: int) -> None:
        self.write(cap_delta.BL_TABLE_REL, "".join(f"{k}\n" for k in (
            "error[size]: a/Cargo.toml: crate `a` has at most 56 lines (cap 50)",
            f"error[size]: b/src/old.rs: file has at most {old_rs} lines (cap 30)")))

    def test_two_changes_to_one_over_cap_file_leave_main_passing_in_either_order(self) -> None:
        self.git("checkout", "-q", "-b", "p1")
        self.write("b/src/old.rs", fns(35, "o").split("\n", 1)[1])  # drops the first fn
        p1 = self.commit("p1")
        self.git("checkout", "-q", "-b", "p2", self.base)
        self.write("b/src/old.rs", fns(34, "o"))  # drops the last fn
        p2 = self.commit("p2")
        for first, second in ((p1, p2), (p2, p1)):
            self.git("checkout", "-q", "--detach", first)
            self.git("merge", "-q", "--no-edit", second)
            self.assertEqual((self.ws / "b/src/old.rs").read_text().count("\n"), 33)
            rc, out = self.run_gate("")  # the main watcher: no base
            self.assertEqual(rc, 0, out)
            self.assertIn("NOTE[lint-baseline]: 2 finding(s) listed", out)

    def test_growth_past_the_ceiling_fails_on_main(self) -> None:  # negative control
        self.write("b/src/old.rs", fns(41, "o"))
        self.commit("grow")
        rc, out = self.run_gate("")
        self.assertEqual(rc, 1, out)
        self.assertIn("error[size]: b/src/old.rs: file has 41 lines (cap 30)", out)

    def test_growth_under_the_ceiling_fails_in_a_pull_request(self) -> None:
        self.write("b/src/old.rs", fns(37, "o"))
        self.commit("grow under the ceiling")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[size]: b/src/old.rs: file has 37 lines (cap 30)", out)
        rc, out = self.run_gate("")  # control: on main the ceiling lists it
        self.assertNotIn("error[size]: b/src/old.rs", out)

    def test_a_shrink_in_a_pull_request_passes_with_no_table_edit(self) -> None:
        self.write("b/src/old.rs", fns(33, "o"))
        self.commit("shrink")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 0, out)

    def test_raising_a_ceiling_fails(self) -> None:  # negative control
        self.table(45)
        self.commit("raise")
        rc, out = self.run_gate(self.base)
        self.assertEqual(rc, 1, out)
        self.assertIn("raises a ceiling", out)

    def test_a_file_under_its_cap_makes_its_row_stale(self) -> None:
        self.write("b/src/old.rs", fns(30, "o"))
        self.commit("under the cap")
        rc, out = self.run_gate("")
        self.assertEqual(rc, 1, out)
        self.assertIn("lists a finding this tree no longer has", out)
        self.assertIn("b/src/old.rs: file has at most 40 lines", out)


SIGNED = "tcb-growth: {} non-test / {} total, signed: Core lead"


class BaseCache(Repo):
    """CORAL_CAP_DELTA_CACHE (tools/bar.sh): the base's trusted-code size and findings are kept by base commit, tool and
    base config, so a second bar on the same base runs verus-lint on the head only, with the same verdict; another base
    commit or a head config instance the base lacks misses."""

    def gate(self, base: str) -> tuple[int, str, int]:
        calls = []
        real = cap_delta.run_vla

        def counted(*a, **k):
            calls.append(a[2])
            return real(*a, **k)
        with mock.patch.dict(os.environ, {"CORAL_CAP_DELTA_CACHE": str(self.repo / "cache")}), \
                mock.patch.object(cap_delta, "run_vla", counted):
            rc, out = self.run_gate(base, body="", new_only=True)
        return rc, out, len(calls)

    def test_a_second_run_on_the_same_base_lints_only_the_head(self) -> None:
        self.write("a/src/lib.rs", fns(29, "a"))  # grows crate a past its cap: a finding the verdict must keep
        self.commit("grow a")
        rc1, out1, n1 = self.gate(self.base)
        rc2, out2, n2 = self.gate(self.base)
        self.assertEqual((rc1, out1), (rc2, out2))
        self.assertEqual(n1, 4)  # head, head's trusted size, base's trusted size, base findings
        self.assertEqual(n2, 2)  # the base's two from the cache
        self.assertEqual(len(list((self.repo / "cache").glob("*.json"))), 2)

    def test_another_base_or_a_new_head_instance_misses(self) -> None:  # negative controls
        self.write("b/src/lib.rs", fns(4, "b"))
        mid = self.commit("another base")
        self.gate(self.base)
        self.assertEqual(self.gate(mid)[2], 4)  # another base commit: no hit
        self.write("verus-lint.toml", CONFIG + '\n[ast.rules.size-extra]\nkind = "crate_hygiene"\ntests = true\n'
                   'max_file_lines = 9999\nmax_crate_lines = 9999\n')
        self.commit("head adds an instance")
        rc, out, n = self.gate(self.base)
        self.assertEqual(n, 3)  # the trusted size hits (base commit only); the findings' base config differs: miss

    def test_no_cache_without_the_variable(self) -> None:  # control: CI and local runs are unchanged
        rc, out = self.run_gate(self.base, body="", new_only=True)
        self.assertFalse((self.repo / "cache").exists())


class Growth(Repo):
    """The trusted code's growth check (no committed cap). The base has 12 non-test and 16 total code lines in tcb/;
    `grow(n)` makes it 12 + n non-test and 16 + n total. Every growth control is refused for its own reason, and a
    decrease passes with no line."""

    def grow(self, n: int) -> None:
        self.write("tcb/t/src/lib.rs", fns(12 + n, "t") + "#[cfg(test)]\nmod tests {\n    fn t() {}\n}\n")
        self.commit(f"tcb {n:+d}")

    def test_growth_without_the_line_is_refused(self) -> None:
        self.grow(3)
        rc, out = self.run_gate(self.base, body="Adds a vendor entry point.\n")
        self.assertEqual(rc, 1, out)
        self.assertIn("change +3 non-test / +3 total", out)
        self.assertIn("has no tcb-growth line", out)
        self.assertIn(SIGNED.format("+3", "+3"), out)  # the fix names the exact line

    def test_growth_without_the_line_is_disclosed_in_the_bar(self) -> None:  # CORAL_LINT_SIGNS=advisory (bar.sh)
        self.grow(3)
        with mock.patch.dict(os.environ, {"CORAL_LINT_SIGNS": "advisory"}):
            rc, out = self.run_gate(self.base, body="Adds a vendor entry point.\n")
        self.assertEqual(rc, 0, out)
        got = [ln for ln in out.splitlines() if ln.startswith("DISCLOSE: ")]
        self.assertEqual(len(got), 1, out)
        self.assertRegex(got[0], r"^DISCLOSE: tcb-growth coral/support/sha256 \+3 non-test / \+3 total lines; no matching ")
        self.assertNotIn("error[tcb-growth]", out)
        self.assertIn("change +3 non-test / +3 total", out)  # still measured and printed

    def test_growth_says_how_much_of_it_could_be_proved(self) -> None:
        self.grow(3)
        signed = SIGNED.format("+3", "+3") + "\n"
        self.assertEqual(self.run_gate(self.base, body=signed)[0], 0)  # the head is older than the rule
        self.write("tools/could_be_proved.py", "the rule\n")
        self.commit("the rule")
        rc, out = self.run_gate(self.base, body=signed)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[could-be-proved]: the trusted code grows, and the text", out)
        self.assert_reasons_last(out, 1)
        rc, out = self.run_gate(self.base, body="Words.\n")  # both lines are said at once
        self.assertEqual(rc, 1, out)
        self.assert_reasons_last(out, 2)
        with mock.patch.dict(os.environ, {"CORAL_LINT_SIGNS": "advisory"}):
            rc, out = self.run_gate(self.base, body=signed)
        self.assertEqual(rc, 0, out)  # as the check before the merge runs it: a note, so a text that is mended starts no second one
        self.assertIn("note[could-be-proved]: the trusted code grows, and the text", out)
        line = "could-be-proved: {} lines, why not: a call of the vendor's library\n"
        self.assertEqual(self.run_gate(self.base, body=signed + line.format(0))[0], 0)
        rc, out = self.run_gate(self.base, body=signed + line.format(4))
        self.assertEqual(rc, 1, out)
        self.assertIn("4 lines are more than the 3 by which the trusted code grows", out)

    def test_growth_with_wrong_numbers_is_refused(self) -> None:
        self.grow(3)
        rc, out = self.run_gate(self.base, body=SIGNED.format("+2", "+3") + "\n")
        self.assertEqual(rc, 1, out)
        self.assertIn("the body says +2 non-test / +3 total, but this head grows the trusted code by +3 non-test / "
                      "+3 total", out)

    def test_stale_numbers_after_more_growth_are_refused(self) -> None:
        self.grow(3)
        body = "Summary.\n\n`" + SIGNED.format("+3", "+3") + "`\n"
        rc, out = self.run_gate(self.base, body=body)
        self.assertEqual(rc, 0, out)  # signed for the first push
        self.assertIn("growth +3 non-test / +3 total matches the signed line", out)
        self.grow(5)  # a later push grows it further; the body still says +3
        rc, out = self.run_gate(self.base, body=body)
        self.assertEqual(rc, 1, out)
        self.assertIn("the body says +3 non-test / +3 total, but this head grows the trusted code by +5 non-test / "
                      "+5 total", out)

    def test_growth_with_an_unreadable_body_fails_closed(self) -> None:
        self.grow(1)
        rc, out = self.run_gate(self.base, body=None)
        self.assertEqual(rc, 1, out)
        self.assertIn("body cannot be read (CORAL_PR is not set), so the growth is refused", out)
        self.assert_reasons_last(out, 1)

    def test_two_lines_and_a_malformed_line_are_refused(self) -> None:
        self.grow(1)
        rc, out = self.run_gate(self.base, body=SIGNED.format("+1", "+1") + "\n" + SIGNED.format("+1", "+1"))
        self.assertEqual(rc, 1, out)
        self.assertIn("has 2 tcb-growth lines", out)
        rc, out = self.run_gate(self.base, body="tcb-growth: +1 non-test / +1 total\n")  # unsigned
        self.assertEqual(rc, 1, out)
        self.assertIn("is not in the form", out)

    def test_test_only_growth_needs_no_line(self) -> None:
        # The trusted crates' tests are not trusted code of the binary: growing only them asks no Core lead sign.
        self.write("tcb/t/src/lib.rs", fns(12, "t") + "#[cfg(test)]\nmod tests {\n"
                   + "".join(f"    fn t{i}() {{}}\n" for i in range(4)) + "}\n")
        self.commit("tests only")
        rc, out = self.run_gate(self.base, body=None)
        self.assertEqual(rc, 0, out)
        self.assertIn("change +0 non-test / +3 total", out)
        self.assertIn("only test lines grow (+3 total, +0 non-test); no tcb-growth line needed", out)

    def test_non_test_growth_beside_test_growth_is_still_refused(self) -> None:  # negative control
        self.write("tcb/t/src/lib.rs", fns(13, "t") + "#[cfg(test)]\nmod tests {\n"
                   + "".join(f"    fn t{i}() {{}}\n" for i in range(4)) + "}\n")
        self.commit("one trusted line and tests")
        rc, out = self.run_gate(self.base, body="")
        self.assertEqual(rc, 1, out)
        self.assertIn("change +1 non-test / +4 total", out)
        self.assertIn("has no tcb-growth line", out)

    def test_decrease_without_a_line_passes(self) -> None:
        self.grow(-4)
        rc, out = self.run_gate(self.base, body=None)
        self.assertEqual(rc, 0, out)
        self.assertIn("change -4 non-test / -4 total", out)
        self.assertIn("does not grow", out)

    def test_no_base_records_the_size(self) -> None:
        self.grow(2)
        out, err = io.StringIO(), io.StringIO()
        with tempfile.NamedTemporaryFile("r", suffix=".md") as summary:
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": summary.name}), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                cap_delta.main(["--vla", self.vla, "--workspace", str(self.ws)])
            recorded = Path(summary.name).read_text()
        self.assertIn("14 non-test / 18 total lines (no base: recorded, not compared)", out.getvalue())
        self.assertIn("14 non-test / 18 total lines", recorded)

    def test_counts_follow_each_revisions_own_instance(self) -> None:
        # Adding a file to the instance's include on head counts as growth even though the file existed on base.
        self.write("b/src/extra.rs", fns(2, "e"))
        self.base = self.commit("extra file outside the trusted code")
        self.write("verus-lint.toml", CONFIG.replace('include = ["tcb/**"]', 'include = ["tcb/**", "b/src/extra.rs"]'))
        self.commit("include extra.rs")
        rc, out = self.run_gate(self.base, body="")
        self.assertEqual(rc, 1, out)
        self.assertIn("change +2 non-test / +2 total", out)

    def test_an_excluded_exact_path_does_not_count(self) -> None:
        # A generated data file the instance excludes by exact path is not trusted code: dropping it is a decrease.
        self.write("tcb/t/src/lib.rs", "mod table;\n" + fns(12, "t") + "#[cfg(test)]\nmod tests {\n    fn t() {}\n}\n")
        self.write("tcb/t/src/table.rs", fns(3, "g"))
        self.base = self.commit("a generated table inside the trusted code")
        self.write("verus-lint.toml", CONFIG.replace('include = ["tcb/**"]',
                                                     'include = ["tcb/**"]\nexclude = ["tcb/t/src/table.rs"]'))
        self.commit("exclude the table by its exact path")
        rc, out = self.run_gate(self.base, body="")
        self.assertEqual(rc, 0, out)
        self.assertIn("change -3 non-test / -3 total", out)

    def test_control_a_glob_exclude_is_refused(self) -> None:
        # Must fail: an exclude glob could drop trusted files added later; the count refuses to run on it.
        self.base = self.commit("base")
        self.write("verus-lint.toml", CONFIG.replace('include = ["tcb/**"]',
                                                     'include = ["tcb/**"]\nexclude = ["tcb/t/src/*.rs"]'))
        self.commit("exclude by a glob")
        rc, out = self.run_gate(self.base, body="")
        self.assertEqual(rc, 2, out)
        self.assertIn("exclude takes exact paths, not globs", out)

    def test_code_that_only_a_listed_cfg_compiles_counts_as_tests(self) -> None:
        code = "#[cfg(fake)]\npub fn f() {}\n#[cfg(not(fake))]\npub fn g() {}\n#[cfg(other)]\npub fn h() {}\npub fn i() {}\n"
        self.write("tcb/t/src/lib.rs", code)
        listed = lambda names: CONFIG.replace('count = "code"', f'count = "code", test_cfgs = {names}')  # noqa: E731
        for config, left in ((CONFIG, 7), (listed('["fake"]'), 5), (listed('["third"]'), 7)):  # planted: no list, and a name that is nowhere
            with self.subTest(left):
                self.write("verus-lint.toml", config)
                self.assertEqual(cap_delta.tcb_counts(self.vla, self.ws), ({"non_test": left, "total": 7}, ""))

    def test_the_committed_instance_has_no_cap(self) -> None:
        # A committed cap is what every trusted-code PR used to edit; the growth line replaces it.
        _, inst = cap_delta.tcb_instance(WS)
        self.assertEqual([k for k in inst.get("loc", {}) if k.startswith("max_")], [])


BEGIN = "<!-- begin generated by `kv_schema.py summary --write`: edit the receipts, never this table -->"
END = "<!-- end generated by `kv_schema.py summary --write` -->"
TEXT_SIGNED = "tcb-text: {} changed lines outside generated blocks, signed: Core lead"


def trusted_md(intro: str, count: int, tail: str = "tail") -> str:
    return f"# TCB\n\n{intro}\n\n{BEGIN}\n\n| n |\n| --- |\n| {count} |\n\n{END}\n\n{tail}\n"


class TrustedText(Repo):
    """The trusted-text rule: a changed line of trust/README.md outside its generated blocks needs the Core lead's
    signed `tcb-text:` line with the count; a change inside a block (the generated kernel-evidence table) needs none."""

    def setUp(self) -> None:
        super().setUp()
        self.write(cap_delta.TRUSTED_TEXT, trusted_md("intro", 1))
        self.base = self.commit("trusted text")

    def test_a_change_inside_the_block_needs_no_signature(self) -> None:
        self.write(cap_delta.TRUSTED_TEXT, trusted_md("intro", 2))
        self.commit("regenerated table")
        rc, out = self.run_gate(self.base, body=None)  # not even a readable body
        self.assertEqual(rc, 0, out)
        self.assertIn("no line of trust/README.md outside its generated blocks changes", out)

    def test_a_hand_line_outside_the_block_needs_the_signature(self) -> None:
        # Negative control: one hand-written line changed (1 removed + 1 added) beside a regenerated table.
        self.write(cap_delta.TRUSTED_TEXT, trusted_md("intro, edited", 2))
        self.commit("hand edit")
        rc, out = self.run_gate(self.base, body="Regenerates the table.\n")
        self.assertEqual(rc, 1, out)
        self.assertIn("error[tcb-text]: trust/README.md changes 2 lines outside its generated blocks", out)
        self.assert_reasons_last(out, 1)
        self.assertIn(TEXT_SIGNED.format(2), out)
        rc, out = self.run_gate(self.base, body=None)
        self.assertEqual(rc, 1, out)
        self.assertIn("body cannot be read", out)
        rc, out = self.run_gate(self.base, body=TEXT_SIGNED.format(1) + "\n")  # wrong (stale) count
        self.assertEqual(rc, 1, out)
        self.assertIn("does not sign this change (2 lines", out)
        rc, out = self.run_gate(self.base, body="`" + TEXT_SIGNED.format(2) + "`\n")
        self.assertEqual(rc, 0, out)
        self.assertIn("match the signed line", out)

    def test_a_page_that_moves_counts_the_lines_that_say_another_thing(self) -> None:
        old = self.ws / cap_delta.EARLIER_TEXT
        (self.ws / cap_delta.TRUSTED_TEXT).unlink()
        self.write(cap_delta.EARLIER_TEXT, trusted_md("see `TRUSTED.d/a.md`", 1))
        self.base = self.commit("from before the move")
        for intro, changed in (("see `assumptions/a.md`", 0), ("see `assumptions/b.md`", 2), ("see `assumptions/a.md`, broader", 2)):
            with self.subTest(intro):
                old.unlink(missing_ok=True)
                self.write(cap_delta.TRUSTED_TEXT, trusted_md(intro, 1))
                self.commit("moved")
                rc, out = self.run_gate(self.base, body="")
                self.assertEqual(rc, int(changed > 0), out)
                self.assertIn(f"changes {changed} lines outside" if changed else f"no line of {cap_delta.TRUSTED_TEXT} outside", out)
        with mock.patch.object(cap_delta, "EARLIER_TEXT", "nowhere"):  # without the earlier place the whole page is new
            self.write(cap_delta.TRUSTED_TEXT, trusted_md("see `assumptions/a.md`", 1))
            self.assertIn("error[tcb-text]", self.run_gate(self.base, body="")[1])
        self.write(cap_delta.TRUSTED_TEXT, trusted_md("see `assumptions/a.md`", 1))
        self.base = self.commit("behind the move")
        self.write(cap_delta.TRUSTED_TEXT, trusted_md("see `TRUSTED.d/a.md`", 1))
        self.commit("an old name comes back")
        self.assertIn("changes 2 lines outside", self.run_gate(self.base, body="")[1])

    def test_bar_mode_discloses_a_hand_edit_and_a_pure_removal_as_a_shrink(self) -> None:  # CORAL_LINT_SIGNS
        self.write(cap_delta.TRUSTED_TEXT, trusted_md("intro, edited", 2))
        self.commit("hand edit")
        with mock.patch.dict(os.environ, {"CORAL_LINT_SIGNS": "advisory"}):
            rc, out = self.run_gate(self.base, body="")
        self.assertEqual(rc, 0, out)
        self.assertEqual([ln.split(" lines")[0] for ln in out.splitlines() if ln.startswith("DISCLOSE: ")],
                         ["DISCLOSE: tcb-text coral/trust/README.md +1 / -1"])
        # a pure removal (the tail line deleted, nothing added) is a shrink, never growth
        self.write(cap_delta.TRUSTED_TEXT, trusted_md("intro", 1).replace("\ntail\n", "\n"))
        self.commit("tail removed")
        with mock.patch.dict(os.environ, {"CORAL_LINT_SIGNS": "advisory"}):
            rc, out = self.run_gate(self.base, body="")
        self.assertEqual(rc, 0, out)
        self.assertEqual([ln.split(" lines")[0] for ln in out.splitlines() if ln.startswith("DISCLOSE: ")],
                         ["DISCLOSE: tcb-shrink coral/trust/README.md +0 / -1"])

    def test_moving_a_marker_counts_as_a_hand_change(self) -> None:
        # Negative control: deleting the end marker (so the block would swallow the tail) is a hand change.
        self.write(cap_delta.TRUSTED_TEXT, trusted_md("intro", 1).replace(END + "\n", ""))
        self.commit("marker gone")
        rc, out = self.run_gate(self.base, body="")
        self.assertEqual(rc, 1, out)
        self.assertIn("error[tcb-text]", out)


class Landing(Repo):
    """The growth is the landing delta (PR merged into main, minus main) on both paths: bar.sh runs on the unmerged PR
    head with base = main; CI runs on GitHub's merge commit with base = its first parent (main). Main gains trusted
    code after the PR's merge base by putting b/src/extra.rs into the instance's include, and the PR grows that file,
    so the PR's growth is trusted only once merged. The merge-base measurement disagrees."""

    def setUp(self) -> None:
        super().setUp()
        self.write("b/src/extra.rs", fns(2, "e"))
        self.merge_base = self.commit("extra.rs, outside the trusted code")
        self.git("branch", "-M", "main")
        self.git("checkout", "-q", "-b", "pr")
        self.write("b/src/extra.rs", fns(5, "e"))  # +3 lines in a file main is about to trust
        self.write("tcb/t/src/lib.rs", fns(13, "t") + "#[cfg(test)]\nmod tests {\n    fn t() {}\n}\n")  # +1
        self.pr = self.commit("pr: grow extra.rs and tcb")
        self.git("checkout", "-q", "main")
        self.write("verus-lint.toml", CONFIG.replace('include = ["tcb/**"]', 'include = ["tcb/**", "b/src/extra.rs"]'))
        self.main = self.commit("main: trust extra.rs")

    def ci_merge_checkout(self) -> None:
        """GitHub's refs/pull/N/merge: main with the PR merged in, first parent main."""
        self.git("checkout", "-q", "--detach", self.main)
        self.git("merge", "-q", "--no-ff", "-m", "merge pr", self.pr)

    def test_bar_and_ci_measure_the_same_landing_delta(self) -> None:
        body = SIGNED.format("+4", "+4")
        self.git("checkout", "-q", self.pr)  # bar.sh: the PR head, base origin/main
        rc, bar = self.run_gate(self.main, body=body)
        self.assertEqual(rc, 0, bar)
        self.assertIn("change +4 non-test / +4 total", bar)
        self.assertIn(f"tcb-size: measured landing delta: HEAD merged into {self.main} {self.main[:12]} "
                      "(git merge-tree)", bar)
        self.ci_merge_checkout()  # CI: the merge commit, base HEAD^1
        rc, ci = self.run_gate(self.git("rev-parse", "HEAD^1"), body=body)
        self.assertEqual(rc, 0, ci)
        self.assertIn("change +4 non-test / +4 total", ci)
        self.assertIn("tcb-size: measured landing delta: working tree (HEAD contains", ci)

    def test_control_the_merge_base_measurement_disagrees(self) -> None:
        # The PR head against its merge base sees only the tcb/ line, so the line it would
        # have told the author to sign (+1) is refused by CI's measurement of what lands (+4).
        self.git("checkout", "-q", self.pr)
        rc, old = self.run_gate(self.merge_base, body=SIGNED.format("+1", "+1"))
        self.assertEqual(rc, 0, old)
        self.assertIn("change +1 non-test / +1 total", old)
        self.ci_merge_checkout()
        rc, ci = self.run_gate(self.git("rev-parse", "HEAD^1"), body=SIGNED.format("+1", "+1"))
        self.assertEqual(rc, 1, ci)
        self.assertIn("the body says +1 non-test / +1 total, but this head grows the trusted code by +4 non-test / "
                      "+4 total", ci)

    def test_a_conflict_falls_back_to_the_merge_base_and_says_so(self) -> None:
        self.write("b/src/extra.rs", fns(2, "m"))  # main rewrites the lines the PR rewrote: a content conflict
        self.main = self.commit("main: conflicting edit")
        self.git("checkout", "-q", self.pr)
        rc, out = self.run_gate(self.main, body=SIGNED.format("+1", "+1"))
        self.assertEqual(rc, 0, out)
        self.assertIn("change +1 non-test / +1 total", out)  # PR head minus the merge base
        self.assertIn(f"NOT the landing delta: HEAD into {self.main} {self.main[:12]} conflicts, so working tree "
                      f"minus the merge base {self.merge_base[:12]}", out)


    def test_a_read_only_repository_still_measures_the_landing_delta(self) -> None:
        # The build pool mounts the checkout read-only: merge-tree's objects go to a temporary object directory.
        self.git("checkout", "-q", self.pr)
        objects = self.repo / ".git" / "objects"
        dirs = [objects, *[p for p in objects.rglob("*") if p.is_dir()]]
        for d in dirs:
            d.chmod(0o555)
        try:
            rc, out = self.run_gate(self.main, body=SIGNED.format("+4", "+4"))
        finally:
            for d in dirs:
                d.chmod(0o755)
        self.assertEqual(rc, 0, out)
        self.assertIn("change +4 non-test / +4 total", out)
        self.assertIn("measured landing delta: HEAD merged into", out)

    def test_control_a_merge_tree_failure_is_a_tool_error(self) -> None:
        # Unrelated histories: git refuses the merge for a reason other than a conflict. No silent fallback.
        self.git("checkout", "-q", "--orphan", "other")
        self.main = self.commit("unrelated main")
        self.git("checkout", "-q", self.pr)
        rc, out = self.run_gate(self.main, body=SIGNED.format("+4", "+4"))
        self.assertEqual(rc, 2, out)
        self.assertIn("cannot measure the landing delta against", out)


class PlainExecFnsReport(Repo):
    """The plain-exec-fns report end to end, with Coral's own rule file: a pull request that adds a plain function to a
    verified crate is shown it, and passes."""

    def test_an_added_plain_function_is_shown_and_not_refused(self) -> None:
        self.write("verus-lint.toml", CONFIG + "\n" + (WS / "config/lint-rules/plain-exec-fns.toml").read_text())
        self.write("b/Cargo.toml", '[package]\nname = "b"\n[package.metadata.verus]\nverify = true\n')
        base = self.commit("b is verified and holds plain functions")
        self.write("b/src/lib.rs", fns(3, "b") + "verus! {\npub fn checked() {}\n}\npub fn planted_new() {}\n")
        self.commit("one checked function and one plain one")
        for new_only in (False, True):
            with self.subTest(new_only=new_only):
                rc, out = self.run_gate(base, new_only=new_only)
                self.assertEqual(rc, 0, out)
                named = [ln for ln in out.splitlines() if ln.startswith("note[plain-exec-fns]: b/src/")]
                self.assertEqual(len(named), 1, out)
                self.assertIn("b/src/lib.rs:7:8: b/src/lib.rs::planted_new: executable function", named[0])
                self.assertIn("note[plain-exec-fns]: b: 39 executable function(s) outside `verus!`, 0 in files", out)
                self.assertIn("39 finding(s) on head, 38 on base; 1 new (a report", out)


class SameDefaultReport(Repo):
    """The same-default report end to end, with Coral's own rule file: a setting that a request adds and that every target
    writes alike is named, and nothing is refused."""

    TARGET = "pub const OF: WorldConfig = WorldConfig {{ gpus: {gpus}, pages: Some({pages}){more} }};\n"

    def targets(self, more: str = "") -> None:
        for n in range(3):
            self.write(f"engines/m{n}/card/Cargo.toml", f'[package]\nname = "m{n}"\n')
            self.write(f"engines/m{n}/card/src/lib.rs", self.TARGET.format(gpus=n + 1, pages=100 + n, more=more))

    def test_a_new_setting_that_all_write_alike_is_named_and_not_refused(self) -> None:
        self.write("Cargo.toml", '[workspace]\nmembers = ["a", "b", "tcb/t", "engines/m0/card", "engines/m1/card", "engines/m2/card"]\n')
        rule = (WS / "config/lint-rules/same-default.toml").read_text()
        self.write("verus-lint.toml", CONFIG + "\n" + rule.replace("others = 2", "others = 0").replace("least = 5", "least = 3"))
        self.targets()
        base = self.commit("three targets that differ")
        self.targets(", offloads: false")
        self.commit("a setting that every one of them switches off")
        rc, out = self.run_gate(base)
        self.assertEqual(rc, 0, out)
        self.assertIn("WorldConfig.offloads: field `offloads` of `WorldConfig` is no choice of a target: 3 of 3 literals write `false`", out)
        self.assertIn("NOTE[same-default]: 1 finding(s) on head, 0 on base; 1 new (a report", out)


class PlainCallsRatchet(Repo):
    """The rule on plain calls end to end, with Coral's own rule file: a pull request cannot add a call and silence it by
    a change of the config beside it."""
    LIB = "verus! {\npub fn need(x: u64)\n    requires x < 3,\n{ }\n}\n"
    CALL = "fn planted() { need(1); }\n"
    RULE, CLASSES = "config/lint-rules/no-plain-calls-requires.toml", "config/lint-rules/crate-classes.toml"
    ROW = "trust/assumptions/a.md"

    def setUp(self) -> None:
        super().setUp()
        rule = re.sub(r"(?s)\npending = \[.*?\]", '\npending = [\n  "b",\n]', (WS / self.RULE).read_text())
        self.write("verus-lint.toml", 'include = ["config/lint-rules"]\n' + CONFIG)
        self.write(self.RULE, rule)
        self.write(self.CLASSES, '[ast.rules.crate-classes]\nkind = "crate_classes"\nlevel = "note"\nproposer = [\n]\n'
                                 'trusted = [\n  "tcb/t",\n]\nshell = [\n  "b",\n]\ntrusted_verified = [\n]\n')
        self.write("a/Cargo.toml", '[package]\nname = "a"\n[package.metadata.verus]\nverify = true\n')
        self.write("a/src/lib.rs", self.LIB)
        self.write("b/Cargo.toml", '[package]\nname = "b"\n[dependencies]\na = { path = "../a" }\n')
        self.write("b/src/lib.rs", "fn waits() { a::need(1); }\n")
        self.write(self.ROW, "| Name |\n| --- |\n| `a` |\n")
        self.base = self.commit("a is at zero, b is pending")

    def edit(self, rel: str, old: str, new: str) -> None:
        text = (self.ws / rel).read_text()
        self.assertIn(old, text)
        self.write(rel, text.replace(old, new, 1))

    def refusals(self, what: str) -> list[str]:
        """The rule's and the ratchet's errors, the same with new findings only as without."""
        self.commit(what)
        runs = [self.run_gate(self.base, new_only=n)[1] for n in (False, True)]
        found = [[ln for ln in out.splitlines() if ln.startswith(("error[no-plain", "error[plain-calls"))] for out in runs]
        self.assertEqual(found[0], found[1])
        return found[0]

    def test_a_call_is_refused_whatever_the_change_does_to_the_config(self) -> None:
        self.assertEqual(self.refusals("nothing"), [])
        self.write("a/src/lib.rs", self.LIB + self.CALL)
        alone = self.refusals("the call alone")
        self.assertEqual(len(alone), 1, alone)
        self.assertIn("a/src/lib.rs::planted calls `need`", alone[0])
        for what, rel, old, new, error in (
                ("pending", self.RULE, "\npending = [", '\npending = [\n  "a",', "`pending` gains a: the list only shrinks"),
                ("trusted", self.CLASSES, "\ntrusted = [", '\ntrusted = [\n  "a",', "a becomes trusted, so its trust assumption"),
                ("level", self.RULE, 'level = "deny"', 'level = "note"', "`level` changed from 'deny' to 'note'"),
                ("callers", self.RULE, '["verified", ', "[", "calls from verified crates are no longer refused"),
                ("exclude", self.RULE, "\npending = [", '\nexclude = ["a/**"]\npending = [', "excludes a/**, which the base does not")):
            with self.subTest(what=what):
                text = (self.ws / rel).read_text()
                self.edit(rel, old, new)
                if what == "trusted":
                    self.edit(rel, "\ntrusted_verified = [", '\ntrusted_verified = [\n  "a",')
                found = self.refusals(what)
                self.assertTrue(any(error in ln for ln in found), found)
                self.write(rel, text)

    def test_the_list_shrinks_with_the_last_call_and_not_before(self) -> None:
        self.edit(self.RULE, '  "b",\n', "")
        early = self.refusals("the line goes, the call stays")
        self.assertEqual(len(early), 1, early)
        self.assertIn("b/src/lib.rs::waits calls `need`", early[0])
        self.write("b/src/lib.rs", "")
        self.assertEqual(self.refusals("both go"), [])


class ClosedList(unittest.TestCase):
    def test_every_count_cap_is_listed(self) -> None:
        found: set[tuple[str, str]] = set()
        for f in sorted((WS / "config/lint-rules").glob("*.toml")):
            rule = None
            for line in f.read_text().splitlines():
                code = line.split("#", 1)[0]
                if m := re.match(r"\s*\[ast\.rules\.([\w-]+)\]", code):
                    rule = m[1]
                for key in re.findall(r"\b(max_\w+)\s*=", code):
                    found.add((rule or f.name, key))
        listed = cap_delta.ABSOLUTE_COUNT_CAPS | cap_delta.PRESENCE_RATCHET_CAPS
        unlisted = {(r, k) for r, k in found - listed if cap_delta.diff_scoped(r, k) is None}
        self.assertEqual(unlisted, set(),
                         "a count cap in config/lint-rules/ is neither a size/size-<crate> cap (cap_delta.diff_scoped) "
                         "nor in ABSOLUTE_COUNT_CAPS: decide whether a PR that leaves it untouched may fail on it")
        self.assertEqual(listed - found, set(), "cap_delta lists a cap config/lint-rules/ no longer has")
        self.assertTrue(any(cap_delta.diff_scoped(r, k) for r, k in found), "no size cap found in config/lint-rules/")

    def test_size_hard_ceilings_only_drop_against_the_base(self) -> None:
        """hard_ratchet: lowering or deleting a ceiling passes; raising one, adding an instance or adding an exclude
        against the base fails (negative controls); a base with no size-hard (the change bringing it in) passes."""
        def cfg(ceilings: dict[str, int], excludes: list[str]) -> dict[str, str]:
            texts = {"size-hard.toml": "[ast.rules.size-hard]\nmax_file_lines = 2000\nexclude = [" +
                     ", ".join(f'"{p}"' for p in excludes) + "]\n"}
            for slug, n in ceilings.items():
                texts[f"size-hard-{slug}.toml"] = (f"[ast.rules.size-hard-{slug}]\ninclude = [\"{slug}.rs\"]\n"
                                                   f"max_file_lines = {n}\n")
            return texts
        base = cfg({"a": 2500, "b": 2100}, ["a.rs", "b.rs"])
        self.assertEqual(cap_delta.hard_ratchet(base, base), [])
        self.assertEqual(cap_delta.hard_ratchet(cfg({"a": 2400}, ["a.rs"]), base), [])  # lowered and deleted
        self.assertEqual(cap_delta.hard_ratchet(base, {}), [])  # the change that brings size-hard in
        raised = cap_delta.hard_ratchet(cfg({"a": 2600, "b": 2100}, ["a.rs", "b.rs"]), base)
        self.assertEqual(len(raised), 1, raised)
        self.assertIn("size-hard-a.toml: ceiling raised from 2500 to 2600", raised[0])
        added = cap_delta.hard_ratchet(cfg({"a": 2500, "b": 2100, "c": 3000}, ["a.rs", "b.rs", "c.rs"]), base)
        self.assertEqual(len(added), 2, added)  # the new instance and its exclude
        self.assertTrue(any("size-hard-c.toml: a new file ceiling" in e for e in added), added)
        self.assertTrue(any("excludes c.rs" in e for e in added), added)

    def test_the_plain_calls_config_is_only_tightened(self) -> None:
        """plain_ratchet on made-up files: what may change, and each change that loosens the rule (negative controls)."""
        def tree(pending=("x", "y"), callers=("verified", "shell"), exclude=("e/**",), level="deny", more="",
                 trusted=("t",), crates=("a", "x", "y", "t"), at="trust/assumptions", **rows: str):
            q = lambda names: ", ".join(f'"{n}"' for n in names)
            files = {f"{cap_delta.HARD_DIR}/no-plain-calls-requires.toml":
                     f'[ast.rules.no-plain-calls-requires]\nkind = "unchecked_requires"\nlevel = "{level}"\n{more}'
                     f"exclude = [{q(exclude)}]\ncallers = [{q(callers)}]\npending = [{q(pending)}]\n",
                     f"{cap_delta.HARD_DIR}/crate-classes.toml": f"[ast.rules.crate-classes]\ntrusted = [{q(trusted)}]\n"}
            files |= {f"{c}/Cargo.toml": "" for c in crates} | {f"{at}/{c}.md": r for c, r in rows.items()}
            return files.get
        base = tree(a="row")
        for what, head in {
                "nothing": tree(a="row"), "a crate cleared": tree(pending=("x",), a="row"),
                "a class more refused": tree(callers=("verified", "shell", "proposer"), a="row"),
                "an exclude gone": tree(exclude=(), a="row"), "the help reworded": tree(more='help = "h"\n', a="row"),
                "a pending crate moved": tree(pending=("x", "z"), crates=("a", "x", "z", "t"), a="row"),
                "trusted, its row edited": tree(trusted=("t", "a"), a="another row"),
                "a new crate trusted, with a row": tree(trusted=("t", "n"), a="row", n="its row")}.items():
            with self.subTest(free=what):
                self.assertEqual(cap_delta.plain_ratchet(head, base), [])
        for what, (head, error) in {
                "a crate added": (tree(pending=("x", "y", "a"), a="row"), "`pending` gains a"),
                "a crate for a cleared one": (tree(pending=("x", "a"), a="row"), "`pending` gains a"),
                "a new crate added": (tree(pending=("x", "y", "n"), crates=("a", "x", "y", "t", "n"), a="row"), "gains n"),
                "one crate moved into two": (tree(pending=("x", "m", "n"), crates=("a", "x", "t", "m", "n"), a="row"),
                                             "`pending` gains m"),
                "a class dropped": (tree(callers=("shell",), a="row"), "calls from verified crates are no longer refused"),
                "an exclude added": (tree(exclude=("e/**", "a/**"), a="row"), "excludes a/**"),
                "a report again": (tree(level="note", a="row"), "`level` changed"),
                "files left out": (tree(more='include = ["b/**"]\n', a="row"), "`include` changed"),
                "the rule gone": ({}.get, "`level` changed"),
                "trusted, its row as it was": (tree(trusted=("t", "a"), a="row"), "a becomes trusted"),
                "trusted, without a row": (tree(trusted=("t", "n"), a="row"), "n becomes trusted")}.items():
            with self.subTest(refused=what):
                errs = cap_delta.plain_ratchet(head, base)
                self.assertTrue(any(error in e for e in errs), errs)
        import trust_sign  # noqa: PLC0415
        # The rows moved: a base from before that has them at the earlier place, and a row that only moved is not edited.
        before = tree(at=trust_sign.EARLIER_ASSUMPTIONS_DIRS[-1], a="row")
        self.assertEqual(cap_delta.plain_ratchet(tree(trusted=("t", "a"), a="another row"), before), [])
        self.assertIn("a becomes trusted", "".join(cap_delta.plain_ratchet(tree(trusted=("t", "a"), a="row"), before)))
        old = "in TRUSTED.d"
        self.assertIn("a becomes trusted", "".join(cap_delta.plain_ratchet(tree(trusted=("t", "a"), a="in assumptions"), tree(at=trust_sign.EARLIER_ASSUMPTIONS_DIRS[-1], a=old))))
        self.assertEqual(cap_delta.plain_ratchet(tree(trusted=("t", "a"), a=old), tree(a="in assumptions")), [])  # behind the move it is an edited row, which trust_sign asks a sign for
        # The change that makes the rule refuse compares with a report: free.
        self.assertEqual(cap_delta.plain_ratchet(tree(a="row"), tree(level="note", pending=(), a="row")), [])

    @staticmethod
    def tiers(exceptions=("{ crate = 'a', uses = 't', until = 'T' }", "{ item = 'a/f.rs::g', has = 'unsafe', until = 'T' }"),
              ground=("vstd",), assembly=("r",), outside="t = ['libc']", level="deny", more="", data="d.toml", shell=("s",),
              places=("a", "b", "t", "r", "s"), files=("a/f.rs", "a/g.rs")):
        """A tree with a crate-classes.toml of these lists, its crates and its files, as plain_ratchet reads one."""
        q = lambda names: ", ".join(f'"{n}"' for n in names)  # noqa: E731
        text = (f'[ast.rules.crate-classes]\nkind = "crate_classes"\nlevel = "{level}"\nshell = [{q(shell)}]\n{more}'
                f'[ast.rules.crate-classes.tiers]\ndata = "{data}"\nground = [{q(ground)}]\nassembly = [{q(assembly)}]\n'
                f"outside = {{ {outside} }}\nexceptions = [{', '.join(exceptions)}]\n")
        return ({f"{cap_delta.HARD_DIR}/crate-classes.toml": text} | {f"{c}/Cargo.toml": "" for c in places} | {f: "" for f in files}).get

    def test_the_tiers_are_only_tightened(self) -> None:
        """tier_ratchet on made-up files: what is free, what is refused whatever the body says, and what is noted for the
        signer. An exception follows what `moved` says and nothing else."""
        edge, item = "{ crate = 'a', uses = 't', until = 'T' }", "{ item = 'a/f.rs::g', has = 'unsafe', until = 'T' }"
        base = self.tiers()
        to_n = {"a/Cargo.toml": "n/Cargo.toml", "a/f.rs": "n/f.rs"}
        n_edge, n_item = edge.replace("'a'", "'n'"), item.replace("a/f.rs", "n/f.rs")
        for what, (head, moved) in {
                "nothing": (self.tiers(), {}), "an exception gone": (self.tiers((edge,)), {}), "all gone": (self.tiers(()), {}),
                "another task": (self.tiers((edge.replace("'T'", "'U'"), item)), {}), "the order": (self.tiers((item, edge)), {}),
                "less of each": (self.tiers(ground=(), assembly=(), outside="", shell=()), {}),
                "the help": (self.tiers(more='help = "h"\n'), {}),
                "its crate renamed": (self.tiers((n_edge, n_item)), to_n),
                "what it uses renamed": (self.tiers((edge.replace("'t'", "'n'"), item)), {"t/Cargo.toml": "n/Cargo.toml"}),
                "its file renamed": (self.tiers((edge, item.replace("f.rs", "n.rs"))), {"a/f.rs": "a/n.rs"})}.items():
            with self.subTest(free=what):
                self.assertEqual(cap_delta.tier_ratchet(head, base, moved), ([], []))
        for what, (head, moved, error) in {
                "one more": (self.tiers((edge, item, "{ crate = 'b', uses = 't', until = 'T' }")), {}, "gains `b uses t`"),
                "one for another": (self.tiers((item, "{ crate = 'b', uses = 't', until = 'T' }")), {}, "gains `b uses t`"),
                "the same twice": (self.tiers((edge, edge, item)), {}, "gains `a uses t`"),
                "a glob": (self.tiers((edge.replace("'a'", "'*'"), item)), {}, "gains `* uses t`"),
                "another item": (self.tiers((edge, item.replace("::g", "::h"))), {}, "gains `a/f.rs::h has unsafe`"),
                "another word": (self.tiers((edge, item.replace("unsafe", "external_body"))), {}, "::g has external_body`"),
                # The old crate is gone and a new one came, but git shows no rename between them.
                "to an unrelated new crate": (self.tiers((n_edge, item), places=("n", "b", "t", "r", "s")), {}, "gains `n uses t`"),
                "renamed elsewhere": (self.tiers((n_edge, item)), {"a/Cargo.toml": "m/Cargo.toml"}, "gains `n uses t`"),
                "one crate split in two": (self.tiers((n_edge, edge.replace("'a'", "'m'"), n_item)), to_n, "gains `m uses t`"),
                "renamed, and the old name kept": (self.tiers((n_edge, edge, n_item)), to_n, "gains `a uses t`"),
                "renamed, and another edge": (self.tiers((n_edge.replace("'t'", "'b'"), n_item)), to_n, "gains `n uses b`"),
                "a report again": (self.tiers(level="note"), {}, "`level` changed from 'deny' to 'note'"),
                "other data": (self.tiers(data="e.toml"), {}, "`tiers.data` changed"),
                "files left out": (self.tiers(more='exclude = ["a/**"]\n'), {}, "`exclude` changed")}.items():
            with self.subTest(refused=what), mock.patch.dict(os.environ, {"CORAL_PR_BODY": "tier-ok: Core lead, x"}):
                errs, notes = cap_delta.tier_ratchet(head, base, moved)
                self.assertEqual((len(errs), notes), (1, []), errs)
                self.assertIn(error, errs[0])
        for what, (head, note) in {
                "ground": (self.tiers(ground=("vstd", "x")), "`ground` gains `x`"),
                "assembly": (self.tiers(assembly=("r", "x")), "`assembly` gains `x`"),
                "outside, a package": (self.tiers(outside="t = ['libc', 'x']"), "`outside` gains `t: x`"),
                "outside, a crate": (self.tiers(outside="t = ['libc'], b = ['libc']"), "`outside` gains `b: libc`"),
                "a crate for a shell": (self.tiers(shell=("s", "a")), "`shell` gains `a`"),
                "a crate for a proposer": (self.tiers(more='proposer = ["a"]\n'), "`proposer` gains `a`")}.items():
            with self.subTest(noted=what):
                errs, notes = cap_delta.tier_ratchet(head, base, {})
                self.assertEqual((errs, len(notes)), ([], 1), notes)
                self.assertIn(note, notes[0])
        # The lines that an excepted item is trusted with only fall. A first number, and another name inside the file with the number of the one gone, are free.
        said = lambda n, at="a/f.rs::g", *more: self.tiers((edge, *(f"{{ item = '{a}', has = 'external_body', lines = {k}, until = 'T' }}" for a, k in ((at, n), *more))))  # noqa: E731
        unread = lambda: self.fail("the body is read only when a number rises")  # noqa: E731
        for head, before in ((said(8), said(9)), (said(9), self.tiers((edge, item.replace("unsafe", "external_body")))), (said(9, "a/f.rs::h"), said(9)),
                             (said(3, "a/f.rs::h"), said(9))):
            self.assertEqual(cap_delta.tier_ratchet(head, before, {}, unread), ([], []))
        line = "lines-rise: {} from 9 to 10, signed: Core lead"
        for name, head, moved in (("a/f.rs::g", said(10), {}), ("n/f.rs::g", said(10, "n/f.rs::g"), {"a/f.rs": "n/f.rs"}), ("a/f.rs::h", said(10, "a/f.rs::h"), {})):
            for body in ("", None, line.format("a/f.rs::x"), line.format(name).replace("10", "11"), line.format(name).replace("Core lead", "me")):
                with self.subTest(name=name, body=body):
                    errs, notes = cap_delta.tier_ratchet(head, said(9), moved, lambda body=body: (body, "a test"))
                    self.assertEqual((len(errs), notes), (1, []), errs)
                    self.assertIn(f"`{name}`: `lines` rises from 9 to 10, and it only falls", errs[0])
                    self.assertIn(line.format(name), errs[0])
            errs, notes = cap_delta.tier_ratchet(head, said(9), moved, lambda: (f"Text.\n{line.format(name)}\n", "a test"))
            self.assertEqual((errs, len(notes)), ([], 1), notes)
        # Two that got other names at once, with each other's numbers or their own: which is which is not known.
        two = said(9, "a/f.rs::g", ("a/f.rs::k", 5))
        for m, n in ((9, 5), (5, 9)):
            errs, _ = cap_delta.tier_ratchet(said(m, "a/f.rs::h", ("a/f.rs::z", n)), two, {}, unread)
            self.assertEqual([re.search(r"gains `a/f.rs::(\w)", e)[1] for e in errs], ["h", "z"], errs)
        self.assertEqual(cap_delta.tier_ratchet(said(9, "a/f.rs::h", ("a/f.rs::k", 5)), two, {}, unread), ([], []))
        # Not another name: one more in the file, one in another file, and two for one that is gone.
        for head, gains in ((said(9, "a/f.rs::g", ("a/f.rs::h", 1)), "h"), (said(9, "a/g.rs::h"), "h"), (said(4, "a/f.rs::h", ("a/f.rs::k", 4)), "hk")):
            errs, _ = cap_delta.tier_ratchet(head, said(9), {}, unread)
            self.assertEqual([re.search(r"::(\w) has external_body`: the list only shrinks", e)[1] for e in errs], list(gains), errs)
        # The tiers or the file gone: refused. The change that makes the rule refuse compares with a report: free.
        plain = lambda f: '[ast.rules.crate-classes]\nkind = "crate_classes"\nlevel = "deny"\n' if f.endswith("classes.toml") else None  # noqa: E731
        for head in (plain, {}.get):
            self.assertTrue(cap_delta.tier_ratchet(head, base, {})[0])
        for before in (self.tiers((), level="note"), plain, {}.get):
            self.assertEqual(cap_delta.tier_ratchet(base, before, {}), ([], []))

    def test_planted_checks_run_config_is_closed_by_default(self) -> None:
        """allow_ratchet: removing an allow entry, rewording a reason and adding a site pass; every other change to the
        instance (a new allow entry, a dropped site, any key added, removed or changed), the instance gone, and any
        [ast] change fail (negative controls); a base without the instance passes."""
        main = '[ast]\ntest_features = ["test-support"]\ntest_files = ["**/tests/**"]\n'
        def cfg(*items: str, extra: str = "", reason: str = "r", sites: str = '"config/planted-faults"', m: str = main,
                kind: str = "planted_controls_reached") -> dict:
            entries = "".join(f'    {{ file = "a.rs", item = "{i}", reason = "{reason}" }},\n' for i in items)
            text = (f'[ast.rules.planted-checks-run]\nkind = "{kind}"\nsites = [{sites}]\n{extra}'
                    f"allow = [\n{entries}]\n")
            return cap_delta.config_of('include = ["config/lint-rules"]\n' + m, [("config/lint-rules/p.toml", text)])
        base = cfg("f", "g")
        free = {"same": cfg("f", "g"), "an entry removed": cfg("f"), "a reason reworded": cfg("f", "g", reason="o"),
                "a site added": cfg("f", "g", sites='"config/planted-faults", "more.d"')}
        for what, head in free.items():
            with self.subTest(free=what):
                self.assertEqual(cap_delta.allow_ratchet(head, base), [])
        self.assertEqual(cap_delta.allow_ratchet(cfg("f", "g", "h"), cap_delta.config_of(main, [])), [])
        refused = {
            "allow entry `h` in a.rs is new": cfg("f", "g", "h"),
            "`sites` entry `config/planted-faults` is gone": cfg("f", "g", sites='"other.d"'),
            "key `roots` changes": cfg("f", "g", extra='roots = ["*"]\n'),
            "key `features` changes": cfg("f", "g", extra='features = ["mut-*", "vision"]\n'),
            "key `overridable` changes": cfg("f", "g", extra="overridable = true\n"),
            "key `test_callers` changes": cfg("f", "g", extra='test_callers = ["x/**"]\n'),
            "key `dev_features` changes": cfg("f", "g", extra='dev_features = ["dev-*"]\n'),
            "key `exclude` changes": cfg("f", "g", extra='exclude = ["x/**"]\n'),
            "key `include` changes": cfg("f", "g", extra='include = ["a/**"]\n'),
            "key `level` changes": cfg("f", "g", extra='level = "warn"\n'),
            "the base loads this planted_controls_reached instance and this change does not": cfg(
                "f", "g", kind="crate_hygiene"),
            "[ast] `test_files` changes": cfg("f", "g", m=main.replace('"**/tests/**"', '"**/tests/**", "x/**"')),
            "[ast] `test_features` changes": cfg("f", "g", m=main.replace('"test-support"', '"test-support", "dev"')),
            "[ast] `skip_dirs` changes": cfg("f", "g", m=main + 'skip_dirs = ["checks"]\n'),
        }
        for needle, head in refused.items():
            with self.subTest(refused=needle):
                errs = cap_delta.allow_ratchet(head, base)
                self.assertTrue(any(needle in e for e in errs), errs)

    def test_allow_ratchet_follows_git_renames_only(self) -> None:
        """allow_ratchet with the change's renames: an entry whose path follows its file's rename is unchanged; the
        same path change with no rename, a rename that does not match, or a new item in the renamed file is a new
        entry (negative controls)."""
        def cfg(*entries: tuple[str, str]) -> dict:
            rows = "".join(f'    {{ file = "{f}", item = "{i}", reason = "r" }},\n' for f, i in entries)
            text = f'[ast.rules.proof-reachable]\nkind = "proof_reachable"\nallow = [\n{rows}]\n'
            return cap_delta.config_of('include = ["config/lint-rules"]\n', [("config/lint-rules/p.toml", text)])
        base = cfg(("old/a.rs", "f"), ("old/b.rs", "g"))
        moved = cfg(("new/a.rs", "f"), ("old/b.rs", "g"))
        self.assertEqual(cap_delta.allow_ratchet(moved, base, {"old/a.rs": "new/a.rs"}), [])
        self.assertEqual(cap_delta.allow_ratchet(base, base, {"old/a.rs": "new/a.rs"}), [])
        for what, head, ren, needle in [
            ("no rename", moved, {}, "`f` in new/a.rs is new"),
            ("another file renamed", moved, {"old/b.rs": "new/a.rs"}, "`f` in new/a.rs is new"),
            ("renamed elsewhere", moved, {"old/a.rs": "other/a.rs"}, "`f` in new/a.rs is new"),
            ("widened", cfg(("new/a.rs", "f"), ("new/a.rs", "h"), ("old/b.rs", "g")), {"old/a.rs": "new/a.rs"},
             "`h` in new/a.rs is new"),
        ]:
            with self.subTest(refused=what):
                errs = cap_delta.allow_ratchet(head, base, ren)
                self.assertEqual(len(errs), 1, errs)
                self.assertIn(needle, errs[0])

    def test_allowed_findings_are_entries_keyed_by_their_item(self) -> None:
        """allowed_entries: each finding of the instance at level allow (one an allow comment keeps out, verus-lint
        --allowed) is an entry, keyed by the item its message names; other levels and instances are none."""
        diags = [
            {"rule": "proof-reachable", "level": "allow", "file": "a/src/x.rs",
             "message": "a/src/x.rs::Foo::lemma_m: proof function is reached from no root (`t`): nothing calls it "
                        "(kept out by the allow comment on line 3: r1)"},
            {"rule": "proof-reachable", "level": "error", "file": "a/src/x.rs", "message": "a/src/x.rs::f: unreached"},
            {"rule": "other", "level": "allow", "file": "a/src/x.rs", "message": "a/src/x.rs::g: x"},
        ]
        self.assertEqual(cap_delta.allowed_entries(diags, "proof-reachable"),
                         [{"file": "a/src/x.rs", "item": "Foo::lemma_m"}])

    def test_allow_ratchet_reads_an_overridable_instances_allowed_findings(self) -> None:
        """allow_ratchet over with_allowed: a listed entry moved into a comment (now an allowed finding) is unchanged;
        a comment keeping out another lemma is a new entry (negative control); a non-overridable instance's allowed
        findings are not read."""
        def cfg(listed: list[str], kept: list[str], over: bool = True) -> dict:
            rows = "".join(f'    {{ file = "a/src/x.rs", item = "{i}", reason = "r" }},\n' for i in listed)
            text = (f'[ast.rules.proof-reachable]\nkind = "proof_reachable"\noverridable = {str(over).lower()}\n'
                    f'allow = [\n{rows}]\n')
            c = cap_delta.config_of('include = ["config/lint-rules"]\n', [("config/lint-rules/p.toml", text)])
            diags = [{"rule": "proof-reachable", "level": "allow", "file": "a/src/x.rs",
                      "message": f"a/src/x.rs::{k}: proof function is reached from no root"} for k in kept]
            return cap_delta.with_allowed(c, diags)
        base = cfg(["f", "g"], [])
        self.assertEqual(cap_delta.allow_ratchet(cfg(["g"], ["f"]), base), [])
        self.assertEqual(cap_delta.allow_ratchet(cfg([], ["f", "g"]), base), [])
        errs = cap_delta.allow_ratchet(cfg(["f", "g"], ["h"]), base)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("allow entry `h` in a/src/x.rs is new", errs[0])
        self.assertEqual(cap_delta.allow_ratchet(cfg(["f", "g"], ["h"], over=False), cfg(["f", "g"], [], over=False)),
                         [])

    def test_planted_allow_ok_accepts_ratchet_errors(self) -> None:
        """allow_ok_verdict: one `planted-allow-ok: <Name> lead, <reason>` line accepts the errors; none, two or a
        malformed one keeps them (negative controls)."""
        errs = ["error[allow-ratchet]: config/lint-rules/ (planted_controls_reached): allow entry `h in a.rs` is new; x"]
        kept, notes = cap_delta.allow_ok_verdict(errs, lambda: ("Moves a check.\n\nplanted-allow-ok: Core lead, the "
                                                               "check moved to b.rs\n", "test"))
        self.assertEqual(kept, [])
        self.assertIn("accepted by `planted-allow-ok: Core lead, the check moved to b.rs`", notes[0])
        for body in ("no line", "planted-allow-ok: nobody", "planted-allow-ok: A lead, x\nplanted-allow-ok: B lead, y",
                     None):
            with self.subTest(body=body):
                kept, _ = cap_delta.allow_ok_verdict(errs, lambda b=body: (b, "test"))
                self.assertGreater(len(kept), 1)

    def test_every_size_instance_is_diff_scoped_by_name(self) -> None:
        """A new signed exception `size-<crate>` needs no edit to cap_delta: its two caps are diff-scoped by rule
        name, scoped_rules lints it on the base, and its finding compares against the base's."""
        cap = {"rule": "size-foo", "level": "deny", "message": "file has 40 lines (cap 30)", "file": "f.rs"}
        crate = {"rule": "size-foo", "level": "deny", "file": None,
                 "message": "engines/foo/Cargo.toml: crate `coral-foo` has 21500 lines (cap 21000)"}
        self.assertEqual(cap_delta.cap_key(cap), (("size-foo", "max_file_lines", "f.rs"), 40, 30))
        self.assertEqual(cap_delta.cap_key(crate),
                         (("size-foo", "max_crate_lines", "engines/foo/Cargo.toml"), 21500, 21000))
        kept, _ = cap_delta.compare([cap, crate], [cap, crate])
        self.assertEqual(kept, [])
        self.assertEqual(cap_delta.scoped_rules({"size", "size-foo", "rlimit-cap", "closed-by-default"}),
                         ["closed-by-default", "size", "size-foo"])
        # Control: a name that only starts like one, or another rule's cap, stays absolute.
        for rule in ("sizes", "size_foo", "rlimit-cap"):
            self.assertIsNone(cap_delta.cap_key(dict(cap, rule=rule)), rule)
        self.assertIsNone(cap_delta.diff_scoped("size-foo", "max_rlimit"))

    def test_non_cap_findings_stay(self) -> None:
        other = {"rule": "size", "level": "deny", "message": "crate name `x` is forbidden", "file": None}
        cap = {"rule": "size", "level": "deny", "message": "file has 40 lines (cap 30)", "file": "f.rs"}
        kept, notes = cap_delta.compare([other, cap], [cap])
        self.assertEqual(kept, [other])
        self.assertEqual(len(notes), 1)

    def test_presence_ratchet_refuses_only_new_findings(self) -> None:
        # closed-by-default: a heavy open spec on head that is not on base is raised to deny and the run exits 1.
        def heavy(fn: str) -> dict:
            return {"rule": "closed-by-default", "level": "warn", "file": "a/src/lib.rs",
                    "message": f"a/src/lib.rs::{fn}: heavy open spec (quantifier)"}
        old, new = heavy("old_inv"), heavy("planted_new")
        # A pull request that adds a heavy open spec fails: the new finding is raised to deny.
        kept, notes = cap_delta.compare([old, new], [old])
        self.assertEqual([(d["message"], d["level"]) for d in kept], [(new["message"], "deny")])
        self.assertIn("1 new", " ".join(notes))
        # One that leaves the base's findings, or removes some, keeps nothing and passes.
        self.assertEqual(cap_delta.compare([old], [old, new])[0], [])
        # The same fn with other criteria is the same key: editing an existing finding is not new.
        changed = dict(old, message="a/src/lib.rs::old_inv: heavy open spec (14 lines (max 10))")
        self.assertEqual(cap_delta.compare([changed], [old])[0], [])
        # A move: the same item leaves its file for another in one change. Same count, not new; the NOTE counts it.
        moved = dict(old, file="b/src/lib.rs", message="b/src/lib.rs::old_inv: heavy open spec (quantifier)")
        kept, notes = cap_delta.compare([moved], [old])
        self.assertEqual(kept, [])
        self.assertIn("1 moved to another file: b/src/lib.rs::old_inv", " ".join(notes))
        # cfg twins: the same item twice in one file (a normal form and a planted-control form) moved together is two
        # moves, not one move and one new finding.
        twin = dict(old, line=old.get("line", 1) + 50)
        mt = dict(moved, line=moved.get("line", 1) + 50)
        kept, notes = cap_delta.compare([moved, mt], [old, twin])
        self.assertEqual(kept, [])
        self.assertIn("2 moved to another file", " ".join(notes))
        # Control: twins in the base, but head adds a third copy elsewhere: one is new.
        kept, _ = cap_delta.compare([moved, mt, dict(moved, file="d/src/lib.rs",
                                                     message="d/src/lib.rs::old_inv: heavy open spec (quantifier)")],
                                    [old, twin])
        self.assertEqual(len(kept), 1)
        # Negative controls: a move that also adds a second copy of the item, or a new item, still fails (one gone base
        # finding excuses one head finding), and so does a new item named like a base one that stays in place.
        copy = dict(old, file="c/src/lib.rs", message="c/src/lib.rs::old_inv: heavy open spec (quantifier)")
        kept, _ = cap_delta.compare([moved, copy], [old])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["level"], "deny")
        self.assertEqual(len(cap_delta.compare([moved, new], [old])[0]), 1)
        self.assertEqual(len(cap_delta.compare([old, copy], [old])[0]), 1)
        # Without a base (main) the findings print only as one NOTE and never fail.
        kept, notes = cap_delta.compare([old, new], None)
        self.assertEqual(kept, [])
        self.assertIn("2 finding(s) on this tree", " ".join(notes))

    def test_a_report_names_what_a_change_adds_and_refuses_nothing(self) -> None:
        # plain-exec-fns: the pull request that adds a plain function to a verified crate shows it, at the rule's level.
        def plain(path: str, fn: str) -> dict:
            return {"rule": "plain-exec-fns", "level": "note", "file": path, "line": 3,
                    "message": f"{path}::{fn}: executable function Verus does not check"}
        def row(n: int) -> dict:
            return {"rule": "plain-exec-fns", "level": "note", "file": None, "line": 0,
                    "message": f"a: {n} executable function(s) outside `verus!`"}
        old, new = plain("a/src/lib.rs", "T::old"), plain("a/src/lib.rs", "planted_new")
        kept, notes = cap_delta.compare([row(2), old, new], [row(1), old])
        self.assertEqual(kept, [row(2), new])
        self.assertEqual(notes, ["NOTE[plain-exec-fns]: 2 finding(s) on head, 1 on base; 1 new (a report: named above, "
                                 "not refused); 0 moved to another file"])
        # The base's own function is not named again, nor one that moved to another file; the crate's line always is.
        self.assertEqual(cap_delta.compare([row(1), dict(old, line=9)], [row(1), old])[0], [row(1)])
        self.assertEqual(cap_delta.compare([row(1), plain("b/src/lib.rs", "T::old")], [row(1), old])[0], [row(1)])
        # Without a base (main) every function is named.
        self.assertEqual(cap_delta.compare([row(2), old, new], None), ([row(2), old, new], []))
        # The changed-files hook judges files with no manifest flag, so it does not take this rule.
        self.assertNotIn("plain-exec-fns", cap_delta.PRESENCE_RATCHET)

    def test_a_call_turned_from_a_note_into_a_refusal_is_not_excused(self) -> None:
        # no-plain-calls-requires: a pull request that deletes a crate's `pending` line while the crate still has the
        # call must fail, although the base has the same call as a note.
        def call(level: str, line: int) -> dict:
            return {"rule": "no-plain-calls-requires", "level": level, "file": "a/src/lib.rs", "line": line,
                    "message": f"a/src/lib.rs::f calls `g`: Verus does not check its requires here (declared at b.rs:{line})"}
        head, base = [call("deny", 9)], [call("note", 3)]
        kept, _ = cap_delta.compare(head, base)
        self.assertEqual(kept, head)
        kept, notes = cap_delta.only_new(head, cap_delta.new_only_base(base, {}))
        self.assertEqual((kept, notes), (head, []))
        # One main refuses already is main's, as with every rule.
        kept, _ = cap_delta.only_new(head, cap_delta.new_only_base([call("deny", 3)], {}))
        self.assertEqual(kept, [])
        # A call that stays a note is not named again.
        self.assertEqual(cap_delta.compare([call("note", 9)], base)[0], [])

    def test_new_only_keeps_a_raised_presence_site(self) -> None:
        # Pull requests run new-only (CORAL_LINT_NEW_FINDINGS_ONLY): a presence site compare() raised to deny must not
        # be excused by a base site with the same file and message, or a second use in a file that has one passes.
        msg = "a spinoff prover past its cap"

        def site(line: int) -> dict:
            return {"rule": "spinoff-prover-cap", "level": "warn", "file": "a/src/x.rs", "line": line, "message": msg}
        base, head = [site(3)], [site(3), site(9)]
        kept, _ = cap_delta.compare(head, base)
        self.assertEqual([(d["line"], d["level"]) for d in kept], [(9, "deny")])
        kept, _ = cap_delta.only_new(kept, cap_delta.new_only_base(base, {}), None)
        self.assertEqual([(d["line"], d["level"]) for d in kept], [(9, "deny")])
        # Control: the same base site still excuses an ordinary deny finding of another rule with that key.
        other = {"rule": "bytes", "level": "deny", "file": "a/src/x.rs", "line": 1, "message": "m"}
        kept, _ = cap_delta.only_new([other], cap_delta.new_only_base([dict(other, line=2)], {}), None)
        self.assertEqual(kept, [])

    def test_presence_by_file_counts_sites_per_file(self) -> None:
        msg = "forbidden attribute `verifier::spinoff_prover`"

        def site(f: str, line: int) -> dict:
            return {"rule": "spinoff-prover-cap", "level": "warn", "file": f, "line": line, "message": msg}
        a1, a2, b1 = site("a/src/lib.rs", 1), site("a/src/lib.rs", 9), site("b/src/lib.rs", 3)
        # Same sites (lines may shift): nothing new; fewer sites: nothing new.
        self.assertEqual(cap_delta.compare([dict(a1, line=4), a2, b1], [a1, a2, b1])[0], [])
        self.assertEqual(cap_delta.compare([a1], [a1, a2, b1])[0], [])
        # One more in a file that has some: refused at deny (the one message is shared, so the count is per file).
        kept, notes = cap_delta.compare([a1, a2, site("a/src/lib.rs", 20), b1], [a1, a2, b1])
        self.assertEqual([(d["file"], d["level"]) for d in kept], [("a/src/lib.rs", "deny")])
        self.assertIn("1 new", " ".join(notes))
        self.assertIn("4 finding(s) on head, 3 on base", " ".join(notes))  # sites, not files
        # A site in a file that had none: refused, even when another file drops one in the same change (no move
        # excuse: the total staying equal does not let a site appear somewhere new).
        self.assertEqual(len(cap_delta.compare([a1, b1, site("c/src/lib.rs", 1)], [a1, a2, b1])[0]), 1)
        # A renamed file (renames(): {old path: new path}) keeps its sites under the new path; without the rename the
        # same sites in the new file are new (control).
        ren = ({"a/src/lib.rs": "z/src/lib.rs"}, {})
        moved = [dict(a1, file="z/src/lib.rs"), dict(a2, file="z/src/lib.rs"), b1]
        self.assertEqual(cap_delta.compare(moved, [a1, a2, b1], ren)[0], [])
        self.assertEqual(len(cap_delta.compare(moved, [a1, a2, b1])[0]), 2)
        # Control: closed-by-default keeps its move excuse (keyed by item, not file).
        heavy = {"rule": "closed-by-default", "level": "warn", "file": "a/src/lib.rs",
                 "message": "a/src/lib.rs::inv: heavy open spec (quantifier)"}
        moved = dict(heavy, file="b/src/lib.rs", message="b/src/lib.rs::inv: heavy open spec (quantifier)")
        self.assertEqual(cap_delta.compare([moved], [heavy])[0], [])



class TrustSign(unittest.TestCase):
    """Controls for tools/trust_sign.py (lint.sh gate ast with a base): a trust assumption change needs the Core lead's line.

    Each case builds a repository whose workspace `coral/` has trust/README.md (not a row: tcb-text gates it) and
    the row files trust/assumptions/a.md and trust/assumptions/b.md, commits a base, then
    commits the change."""

    def setUp(self) -> None:
        import trust_sign
        self.ts = trust_sign
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ws = self.root / "coral"
        self.git("init", "-q", "-b", "main")
        self.git("config", "core.autocrlf", "false")
        self.write("trust/README.md", "# TCB\n\nHand-written text.\n")
        self.write("trust/assumptions/a.md", "| `a` | premise A |\n\nUnchanged middle text.\n\n| `a` | scope A |\n")
        self.write("trust/assumptions/b.md", "| `b` | premise B |\n")
        self.write("src/lib.rs", "fn f() {}\n")
        self.base = self.commit("base")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def git(self, *args: str) -> str:
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t"}
        return subprocess.run(["git", "-C", str(self.root), *args], capture_output=True, text=True, check=True,
                              env=env).stdout.strip()

    def write(self, rel: str, text: str) -> None:
        p = self.ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def commit(self, msg: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", msg)
        return self.git("rev-parse", "HEAD")

    def run_it(self, body: str | None) -> tuple[bool, str]:
        ok, lines = self.ts.verdict(self.ws, self.base, "HEAD", lambda: (body, "the test body"))
        return ok, "\n".join(lines)

    def test_no_row_change_passes_without_a_line(self) -> None:
        self.write("src/lib.rs", "fn g() {}\n")
        self.commit("code only")
        ok, out = self.run_it(None)
        self.assertTrue(ok, out)

    def test_rows_that_move_with_their_folder_ask_by_what_they_say(self) -> None:
        """A commit from before the move keeps the rows in another folder. Compared by today's path alone, the move is an edit of every row, and an edit on a
        branch from before it is none."""
        now, was = self.ws / self.ts.ASSUMPTIONS_DIR, self.ws / self.ts.EARLIER_ASSUMPTIONS_DIRS[-1]
        says = lambda at: f"| `b` | premise B, beside row `{at}/a.md`, see `{page[at]}/50-trust.md` |\n"  # noqa: E731
        page = {self.ts.EARLIER_ASSUMPTIONS_DIRS[-1]: "docs/guarantee.d", self.ts.ASSUMPTIONS_DIR: "docs/guarantee"}
        was.parent.mkdir(parents=True, exist_ok=True)
        now.rename(was)
        (was / "b.md").write_text(says(self.ts.EARLIER_ASSUMPTIONS_DIRS[-1]))
        self.base = self.commit("from before the move")
        (was / "a.md").write_text("| `a` | premise A, broader |\n")
        self.commit("a branch that did not move them")
        self.assertIn("edits trust assumption(s) a;", self.run_it("")[1])
        self.git("reset", "-q", "--hard", self.base)
        now.parent.mkdir(exist_ok=True)
        was.rename(now)
        (now / "b.md").write_text(says(self.ts.ASSUMPTIONS_DIR))
        self.commit("moved, and the path that a row names with them")
        ok, out = self.run_it(None)
        self.assertTrue(ok, out)
        with mock.patch.object(self.ts, "EARLIER_ASSUMPTIONS_DIRS", ()):  # without the earlier place every row is new
            self.assertIn("edits trust assumption(s) a, b;", self.run_it("")[1])
        moved = self.git("rev-parse", "HEAD")
        for what, row, edit in (("a word", "a", lambda f: f.write_text(f.read_text().replace("premise A", "premise A, broader"))),
                                ("another path", "b", lambda f: f.write_text(says(self.ts.ASSUMPTIONS_DIR).replace("a.md", "c.md"))),
                                ("a lost row", "a", Path.unlink), ("a row more", "c", lambda f: f.write_text("| `c` | premise C |\n"))):
            with self.subTest(moved_with=what):
                self.git("reset", "-q", "--hard", moved)
                edit(now / f"{row}.md")
                head = self.commit("moved and edited")
                ok, out = self.run_it("")
                self.assertFalse(ok)
                self.assertIn(f"edits trust assumption(s) {row};", out)
                self.assertTrue(self.run_it(f"Core lead: {row} WEAKER, signed at {head}")[0])
        # Behind the move the same words are an edit like any other: the old name in a row, whole or its last part alone.
        self.base = moved
        for what, text in (("the old path", says(self.ts.EARLIER_ASSUMPTIONS_DIRS[-1])), ("one word", says(self.ts.ASSUMPTIONS_DIR).replace("assumptions", "TRUSTED.d"))):
            with self.subTest(after_the_move=what):
                self.git("reset", "-q", "--hard", moved)
                (now / "b.md").write_text(text)
                self.commit("an old name comes back")
                self.assertIn("edits trust assumption(s) b;", self.run_it("")[1])

    def test_row_edit_without_a_line_is_refused(self) -> None:
        self.write("trust/assumptions/a.md", "| `a` | premise A, narrower |\n")
        self.commit("edit a")
        for body in (None, "", "tcb-growth: +1 non-test / +1 total, signed: Core lead"):
            ok, out = self.run_it(body)
            self.assertFalse(ok, body)
            self.assertIn("edits trust assumption(s) a", out)

    def test_an_unsigned_row_is_disclosed_when_advisory(self) -> None:  # CORAL_LINT_TRUST_SIGN=advisory (bar.sh)
        self.write("trust/assumptions/a.md", "| `a` | premise A, narrower |\n")
        self.commit("edit a")
        out = io.StringIO()
        env = {"CORAL_LINT_TRUST_SIGN": "advisory", "CORAL_PR_BODY": ""}
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out):
            self.ts.main(["--workspace", str(self.ws), "--base", self.base])
        got = [ln for ln in out.getvalue().splitlines() if ln.startswith("DISCLOSE: ")]
        self.assertEqual(len(got), 1, out.getvalue())
        self.assertTrue(got[0].startswith("DISCLOSE: trust-sign a trust assumption changed;"), got)
        out = io.StringIO()  # negative control: unset, no DISCLOSE line (the gate fails on it)
        with mock.patch.dict(os.environ, {"CORAL_PR_BODY": ""}), contextlib.redirect_stdout(out):
            self.assertEqual(self.ts.main(["--workspace", str(self.ws), "--base", self.base]), 1)
        self.assertNotIn("DISCLOSE:", out.getvalue())

    def test_signed_at_head_passes(self) -> None:
        self.write("trust/assumptions/a.md", "| `a` | premise A, narrower |\n")
        self.write("trust/assumptions/c.md", "| `c` | premise C |\n")
        head = self.commit("edit a, add c")
        ok, out = self.run_it(f"Summary.\n\n`Core lead: a NARROWER, c NEW, signed at {head}`\n")
        self.assertTrue(ok, out)
        ok, out = self.run_it(f"Core lead: a c NEW, signed at {head}.")  # one class over several rows
        self.assertTrue(ok, out)
        # WEAKER: a broader premise on an existing row (more is trusted), a Core label the line must be able to carry.
        ok, out = self.run_it(f"Core lead: a WEAKER, c NEW, signed at {head}")
        self.assertTrue(ok, out)

    def test_a_subset_of_the_rows_is_refused(self) -> None:
        self.write("trust/assumptions/a.md", "| `a` | premise A, narrower |\n")
        self.write("trust/assumptions/b.md", "| `b` | premise B, stronger |\n")
        head = self.commit("edit a and b")
        ok, out = self.run_it(f"Core lead: a NARROWER, signed at {head}")
        self.assertFalse(ok, out)
        self.assertIn("missing: b", out)
        ok, out = self.run_it(f"Core lead: a NARROWER, b STRONGER, code-pin SAME, signed at {head}")
        self.assertFalse(ok, out)
        self.assertIn("not touched: code-pin", out)

    # The verus-lint config (its one include), a require_witness instance that declares the trust ledger, and that
    # ledger: prose, another table, then the trusted-premise table.
    ROOT = 'include = ["config/lint-rules"]\n'
    LEDGER_PATH = "docs/guarantee/50-trust.md"
    WITNESS = ('[ast.rules.w]\nkind = "require_witness"\ntrusted = ["exp_facts"]\n'
               'trusted_ledger = { path = "docs/guarantee/50-trust.md", columns = ["Premise"] }\n')
    LEDGER = ("Some prose naming `hole_land`.\n\n| Clause | Statement |\n| --- | --- |\n| `T` | trusted clause |\n\n"
              "| Premise | What it assumes | Who reads it |\n| --- | --- | --- |\n"
              "| `exp_facts()` | the exponential's laws | the softmax proof |\n")

    def ledger_base(self, ledger: str = LEDGER) -> None:
        self.write("verus-lint.toml", self.ROOT)
        self.write("config/lint-rules/w.toml", self.WITNESS)
        self.write(self.LEDGER_PATH, ledger)
        self.base = self.commit("a trust ledger and the rule that declares it")

    def refused(self, why: str) -> None:
        """The change fails closed: trust_sign raises (exit 2) with `why` in its message."""
        with self.assertRaisesRegex(RuntimeError, why):
            self.run_it(None)

    def symlink(self, rel: str, target: str) -> None:
        p = self.ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() or p.is_symlink():
            p.unlink()
        os.symlink(target, p)

    def test_a_trust_ledger_row_needs_its_signature(self) -> None:
        # Planted control: a trust ledger row is what a require_witness `trusted` premise must match, and a trusted
        # premise is not an open hole, so adding, editing or deleting one needs `Core lead: trust-premise <name> CLASS`.
        # Prose, other tables and the `Who reads it` cell need none.
        self.ledger_base()
        self.write(self.LEDGER_PATH, self.LEDGER.replace("Some prose naming", "Prose now naming")
                   .replace("trusted clause", "trusted clause, edited").replace("the softmax proof", "two proofs"))
        self.commit("prose, another table and who reads it only")
        ok, out = self.run_it(None)
        self.assertTrue(ok, out)
        self.write(self.LEDGER_PATH, self.LEDGER + "| `hole_land()` (planted) | a hole made a premise | - |\n")
        head = self.commit("a proof hole made a trusted premise")
        for body in (None, "", f"Core lead: hole_land NEW, signed at {head}"):
            ok, out = self.run_it(body)
            self.assertFalse(ok, body)
            self.assertIn("edits trust assumption(s) trust-premise hole_land", out)
        ok, out = self.run_it(f"Core lead: trust-premise hole_land NEW, signed at {head}")
        self.assertTrue(ok, out)
        self.write(self.LEDGER_PATH, self.LEDGER.replace(
            "| `exp_facts()` | the exponential's laws | the softmax proof |\n", ""))
        head = self.commit("drop exp_facts")
        ok, out = self.run_it(f"Core lead: trust-premise exp_facts NARROWER, signed at {head}")
        self.assertTrue(ok, out)

    def test_a_row_verus_lint_reads_is_a_row_here(self) -> None:
        # Planted controls for the reader: verus-lint joins a deeper-indented line to the row above it, splits lines at
        # `\n` only (not U+2028, `\x1c`, `\x0b`, `\x85`, nor a lone `\r`, which a text-mode read would turn into `\n`).
        # A reader that split or ended the table there would read the rows after it as another table with no
        # `Premise` column, so a planted hole would go unsigned.
        self.ledger_base()
        for name, planted in (
                ("hole_a", "| plain | x\n  y | - |\n| `hole_a()` | after a continuation line | - |\n"),
                ("hole_b", "| prose first,\n  then `hole_b()` | its name on a continuation | - |\n"),
                ("hole_c", "| plain | x\u2028more | - |\n| `hole_c()` | after U+2028 in a cell | - |\n"),
                ("hole_d", "| plain | x\x1c\x0b\x85 | - |\n| `hole_d()` | after other line breaks | - |\n"),
                ("hole_cr", "| plain | x | p |\r\r| Other |\n| --- |\n| `hole_cr()` | after lone carriage returns | - |\n")):
            self.write(self.LEDGER_PATH, self.LEDGER + planted)
            self.commit(f"plant {name}")
            ok, out = self.run_it(None)
            self.assertFalse(ok, name)
            self.assertIn(f"trust-premise {name}", out)
            self.write(self.LEDGER_PATH, self.LEDGER)
            self.commit(f"drop {name}")

    def test_a_trusted_list_change_needs_its_signature(self) -> None:
        # Planted control: trusting another name is a trust change.
        self.ledger_base()
        self.write("config/lint-rules/w.toml", self.WITNESS.replace('["exp_facts"]', '["exp_facts", "hole_land"]'))
        head = self.commit("trust another name")
        ok, out = self.run_it(None)
        self.assertFalse(ok, out)
        self.assertIn("edits trust assumption(s) witness-trusted w", out)
        self.assertTrue(self.run_it(f"Core lead: witness-trusted w WEAKER, signed at {head}")[0])

    def test_the_inputs_are_constrained_or_refused(self) -> None:
        # Planted controls: every input verus-lint could read differently from this check is refused outright.
        self.ledger_base()
        cases = (
            ("an extra include", lambda: self.write("verus-lint.toml", 'include = ["config/lint-rules", "extra.toml"]\n'),
             "not exactly"),
            ("another ledger file", lambda: self.write("config/lint-rules/w.toml", self.WITNESS.replace(
                self.LEDGER_PATH, "docs/other.md")), "the only trust ledger is"),
            ("another column", lambda: self.write("config/lint-rules/w.toml", self.WITNESS.replace(
                '["Premise"]', '["Premise", "Clause"]')), "the only trust ledger is"),
            ("a .MD spelling", lambda: self.write("config/lint-rules/w.toml", self.WITNESS.replace(
                "50-trust.md", "50-trust.MD")), "the only trust ledger is"),
            ("a ./ path", lambda: self.write("config/lint-rules/w.toml", self.WITNESS.replace(
                '"docs/', '"./docs/')), "the only trust ledger is"),
            ("a symlinked config", lambda: self.symlink("config/lint-rules/link.toml", "w.toml"), "not a regular file"),
            ("a symlinked ledger", lambda: (self.write("docs/real.md", self.LEDGER),
                                            self.symlink(self.LEDGER_PATH, "../real.md")), "not a regular file"),
            ("a symlinked ledger directory", lambda: (self.write("docs/real/50-trust.md", self.LEDGER),
                                                      self.git("rm", "-rq", "coral/docs/guarantee"),
                                                      self.symlink("docs/guarantee", "real")), "not a directory"),
            ("invalid UTF-8 in the ledger", lambda: (self.ws / self.LEDGER_PATH).write_bytes(b"| Premise |\n\xff\n"),
             "not valid UTF-8"),
            ("a name on two rows", lambda: self.write(self.LEDGER_PATH, self.LEDGER + "| `exp_facts()` | again | - |\n"),
             "has two rows"),
            ("a non-blank line after the table", lambda: self.write(
                self.LEDGER_PATH, self.LEDGER + "A non-blank line right after the table.\n"), "put a blank line after it"),
            ("config/lint-rules as a file", lambda: (self.git("rm", "-rq", "coral/config/lint-rules"),
                                                self.write("config/lint-rules", self.WITNESS)),
             "must be the rule-instance directory"),
            ("a directory under config/lint-rules", lambda: self.write("config/lint-rules/zz/w.toml", self.WITNESS),
             "only plain files may sit"),
            ("a rule defined twice", lambda: self.write("config/lint-rules/w2.toml", self.WITNESS),
             "is defined in both config/lint-rules/w.toml and config/lint-rules/w2.toml"),
            ("a rule in the root and a rule file", lambda: self.write(
                "verus-lint.toml", self.ROOT + '[ast.rules.w]\nkind = "named_items"\n'),
             "is defined in both verus-lint.toml and config/lint-rules/w.toml"),
            ("a symlinked root config", lambda: (self.write("root.toml", self.ROOT),
                                                 self.symlink("verus-lint.toml", "root.toml")), "not a regular file"),
            ("a file on the ledger path", lambda: (self.git("rm", "-rq", "coral/docs"), self.write("docs", "x\n")),
             "is not a directory"),
            ("an invalid UTF-8 path under config/lint-rules",
             lambda: (self.ws / "config/lint-rules").joinpath(os.fsdecode(b"\xff.toml")).write_text("\n"),
             "not valid UTF-8"))
        for what, plant, why in cases:
            plant()
            self.commit(what)
            with self.subTest(what):
                self.refused(why)
            self.git("reset", "-q", "--hard", self.base)

    def test_git_decides_the_checkout_attributes(self) -> None:
        # Planted controls: git's own check-attr decides (on a temporary index read from the commit), so each pattern
        # form and macro git resolves is refused, including those a hand-written matcher missed: `**/` matching its
        # own directory, `a/**/b` matching `a/b`, backslash escapes, `[^x]` negation, a POSIX class, a macro used
        # before its definition line, and chained macros.
        self.ledger_base()
        cases = (  # (the .gitattributes, from the repository root; its text; the attribute git then gives)
            ("coral/config/lint-rules/.gitattributes", "**/w.toml eol=crlf\n", "eol"),
            ("coral/docs/guarantee/.gitattributes", "**/50-trust.md eol=crlf\n", "eol"),
            ("coral/.gitattributes", "config/lint-rules/**/w.toml text\n", "text"),
            (".gitattributes", "coral/docs/**/guarantee/50-trust.md working-tree-encoding=ISO-8859-1\n",
             "working-tree-encoding"),
            ("coral/.gitattributes", "verus\\-lint.toml ident\n", "ident"),
            ("coral/config/lint-rules/.gitattributes", "w\\.toml filter=planted\n", "filter"),
            ("coral/config/lint-rules/.gitattributes", "[^x].toml crlf\n", "crlf"),
            ("coral/.gitattributes", "[[:lower:]]erus-lint.toml text=auto\n", "text"),
            (".gitattributes", "coral/verus-lint.toml planted\n[attr]planted eol=crlf\n", "eol"),
            (".gitattributes", "[attr]a b\n[attr]b ident\ncoral/verus-lint.toml a\n", "ident"),
            (".gitattributes", "*.md merge=list-hunk\ncoral/docs/guarantee/50-trust.md "
             "working-tree-encoding=ASCII//TRANSLIT\n", "working-tree-encoding"),
            ("coral/config/lint-rules/.gitattributes", "* eol=crlf\n", "eol"),
            (".gitattributes", "[attr]planted filter=planted\nverus-lint.toml planted\n", "filter"),
            # The literal value `unspecified`, which a named check-attr query prints like no attribute.
            ("coral/.gitattributes", "verus-lint.toml eol=unspecified\n", "eol"))
        for where, text, attr in cases:
            (self.root / where).write_text(text)
            self.git("add", where)  # only it: the files it covers keep their blobs
            self.git("commit", "-q", "-m", where)
            with self.subTest(text):
                self.refused(f"has the checkout attribute `{attr}`")
            self.git("reset", "-q", "--hard", self.base)

    def test_the_attributes_are_the_commits_own(self) -> None:
        # Planted controls: the attributes are read from the commit judged, never from the working tree or the real
        # index. A commit that is not checked out still has its own attribute refused; a .gitattributes only in the
        # working tree and the index (not committed) is not the commit's, so it passes.
        self.ledger_base()
        planted = "coral/verus-lint.toml eol=crlf\n"
        (self.root / ".gitattributes").write_text(planted)
        self.git("add", ".gitattributes")
        self.git("commit", "-q", "-m", "a planted attribute")
        head = self.git("rev-parse", "HEAD")
        self.git("reset", "-q", "--hard", self.base)  # neither the working tree nor the index has it now
        with self.assertRaisesRegex(RuntimeError, "has the checkout attribute `eol`"):
            self.ts.verdict(self.ws, self.base, head, lambda: (None, "the test body"))
        self.write("src/lib.rs", "fn g() {}\n")
        self.commit("code only, no attributes")
        (self.root / ".gitattributes").write_text(planted)
        self.git("add", ".gitattributes")  # in the working tree and the index, never committed
        ok, out = self.run_it(None)
        self.assertTrue(ok, out)

    def test_the_translit_exploit_is_refused(self) -> None:
        # Planted control, end to end: a rule whose blob holds `trusted` inside one string (between curly quotes),
        # then a `working-tree-encoding=ASCII//TRANSLIT` that makes the quotes straight in the checkout verus-lint
        # reads. The blob trusts nothing (so without the attribute check nothing needs a signature); the checkout
        # trusts exp_facts.
        self.ledger_base()
        lq, rq = "\u201c", "\u201d"  # curly quotes: plain characters inside a TOML string
        rule = (f'[ast.rules]\nx = {{ kind = "require_witness", distinct_from = "D{rq}, trusted = [{lq}exp_facts{rq}], '
                f'trusted_ledger = {{ path = {lq}docs/guarantee/50-trust.md{rq}, columns = [{lq}Premise{rq}] }}, '
                f'witness = {lq}W" }}\n')
        self.write("config/lint-rules/x.toml", rule)
        self.commit("a rule whose blob trusts nothing")
        self.assertNotIn("trusted", tomllib.loads(rule)["ast"]["rules"]["x"])
        self.assertTrue(self.run_it(None)[0])
        (self.ws / "config/lint-rules/.gitattributes").write_text("**/*.toml working-tree-encoding=ASCII//TRANSLIT\n")
        self.git("add", "coral/config/lint-rules/.gitattributes")  # only it: x.toml keeps its blob
        self.git("commit", "-q", "-m", "an encoding for the checkout")
        (self.ws / "config/lint-rules/x.toml").unlink()
        self.git("checkout", "--", "coral/config/lint-rules/x.toml")
        checkout = tomllib.loads((self.ws / "config/lint-rules/x.toml").read_text())["ast"]["rules"]["x"]
        self.assertEqual(checkout["trusted"], ["exp_facts"])  # what verus-lint reads
        self.refused("has the checkout attribute `working-tree-encoding`")

    def test_harmless_attributes_and_a_tree_with_no_root_config_pass(self) -> None:
        # Must pass: the repository's own .gitattributes (merge drivers, `*.pdf binary`) gives these files no
        # checkout attribute; `.toml` and `a.toml.` in config/lint-rules are not `*.toml` files to verus-lint (Rust's
        # `extension()`), so neither is read; and with no verus-lint.toml, verus-lint reads no rule instance, so
        # nothing is trusted and a ledger row needs no signature.
        self.ledger_base()
        (self.root / ".gitattributes").write_text((WS.parent / ".gitattributes").read_text())
        unread = self.WITNESS.replace(self.LEDGER_PATH, "docs/other.md")  # refused if read: rule w twice, a ledger
        self.write("config/lint-rules/.toml", unread)
        self.write("config/lint-rules/a.toml.", unread)
        self.commit("the repository's attributes and two files verus-lint does not read")
        ok, out = self.run_it(None)
        self.assertTrue(ok, out)
        self.git("rm", "-q", "coral/verus-lint.toml")
        self.base = self.commit("no root config")
        self.write(self.LEDGER_PATH, self.LEDGER + "| `hole_land()` | not trusted by anyone | - |\n")
        self.commit("a row nobody trusts")
        ok, out = self.run_it(None)
        self.assertTrue(ok, out)

    def test_the_ledger_reader_ports_verus_lints(self) -> None:
        # The port of verus-lint-ast's ledger::logical_lines: `\n` only, a trailing `\r` dropped, byte indentation,
        # Rust's whitespace (U+001C is not whitespace in Rust).
        ts = self.ts
        self.assertEqual(ts.rust_lines("a\r\nb c\n\nd\n"), ["a", "b c", "", "d"])
        self.assertEqual(ts.rust_lines("a\rb\n"), ["a\rb"])
        self.assertEqual(ts.logical_lines("| a |\n  b\n\u3000c\n| d |\n e\n"), [(1, "| a | b c"), (4, "| d | e")])
        rows = ts.ledger_rows("| Premise |\n| --- |\n| `x()` \x1c |\n", ["Premise"], "t")
        self.assertEqual(list(rows), ["x"])

    def merged_into_newer_main(self, pr_edit) -> tuple[str, str]:
        """A newer main edits row a's first sentence after the PR's base; the PR (`pr_edit` on the base) is merged
        into it the way the pool bar merges (first parent main). Returns (the PR commit, the merge); origin/main is the
        newer main."""
        self.git("checkout", "-q", "-b", "pr", self.base)
        pr_edit()
        pr = self.commit("the PR")
        self.git("checkout", "-q", "main")
        self.write("trust/assumptions/a.md", "| `a` | premise A, as main now says |\n\nUnchanged middle text.\n\n"
                   "| `a` | scope A |\n")
        main = self.commit("main edits row a after the PR's base")
        self.git("update-ref", "refs/remotes/origin/main", main)
        tree = self.git("merge-tree", "--write-tree", main, pr)
        merge = self.git("commit-tree", tree, "-p", main, "-p", pr, "-m", "bar merge")
        self.git("checkout", "-q", "--detach", merge)
        return pr, merge

    def test_mains_row_edit_after_the_prs_base_is_not_the_prs(self) -> None:
        # The bar pins --base at the PR's old merge base and runs on the head merged into a newer main: row a's edit is
        # main's own commit, not the PR's.
        self.merged_into_newer_main(lambda: self.write("src/lib.rs", "fn g() {}\n"))
        ok, out = self.run_it(None)
        self.assertTrue(ok, out)
        self.assertIn("no trust assumption changes", out)

    def test_a_pr_that_edits_a_row_merged_into_newer_main_is_still_charged_for_its_own_rows(self) -> None:
        pr, _ = self.merged_into_newer_main(
            lambda: self.write("trust/assumptions/b.md", "| `b` | premise B, narrower |\n"))
        ok, out = self.run_it(None)
        self.assertFalse(ok, out)
        self.assertIn("edits trust assumption(s) b and the pull request body", out)
        ok, out = self.run_it(f"Core lead: b NARROWER, signed at {pr}")
        self.assertTrue(ok, out)

    def test_a_signed_sentence_of_a_row_main_also_edits_stays_signed_after_the_bar_merge(self) -> None:
        # The PR edits row a's last sentence, main its first: the PR's own delta is the same on the merge.
        pr, _ = self.merged_into_newer_main(lambda: self.write(
            "trust/assumptions/a.md",
            "| `a` | premise A |\n\nUnchanged middle text.\n\n| `a` | scope A, narrower |\n"))
        ok, out = self.run_it(f"Core lead: a NARROWER, signed at {pr}")
        self.assertTrue(ok, out)

    def test_change_base_is_the_newest_main_the_head_contains_never_a_base_off_main(self) -> None:
        pr, merge = self.merged_into_newer_main(lambda: self.write("src/lib.rs", "fn g() {}\n"))
        main = self.git("rev-parse", "origin/main")
        self.assertEqual(self.ts.change_base(self.ws, self.base, merge), main)
        # A PR that merged main itself (first parent the PR): measured from that main, not from its first parent.
        self.git("checkout", "-q", "pr")
        self.git("merge", "-q", "--no-edit", main)
        self.assertEqual(self.ts.change_base(self.ws, self.base, "HEAD"), main)
        # A stacked PR measured from its parent branch, which main does not contain: kept.
        self.git("checkout", "-q", "-b", "child", pr)
        self.write("src/child.rs", "fn c() {}\n")
        self.commit("child")
        self.assertEqual(self.ts.change_base(self.ws, pr, "HEAD"), pr)
        # No origin/main: the merge base as given.
        self.git("update-ref", "-d", "refs/remotes/origin/main")
        self.assertEqual(self.ts.change_base(self.ws, self.base, merge), self.base)

    def test_a_deleted_row_needs_its_signature(self) -> None:
        (self.ws / "trust/assumptions/b.md").unlink()
        head = self.commit("delete b")
        self.assertFalse(self.run_it(f"Core lead: a SAME, signed at {head}")[0])
        self.assertTrue(self.run_it(f"Core lead: b NARROWER, signed at {head}")[0])

    def test_old_sha_with_the_row_changed_since_is_refused(self) -> None:
        self.write("trust/assumptions/a.md", "| `a` | premise A, narrower |\n")
        signed = self.commit("edit a")
        self.write("trust/assumptions/a.md", "| `a` | premise A, edited after the signature |\n")
        self.commit("edit a again")
        ok, out = self.run_it(f"Core lead: a NARROWER, signed at {signed}")
        self.assertFalse(ok, out)
        self.assertIn("changed after the signed commit", out)

    def test_old_sha_with_only_other_changes_since_passes(self) -> None:
        self.write("trust/assumptions/a.md", "| `a` | premise A, narrower |\n")
        signed = self.commit("edit a")
        self.write("src/lib.rs", "fn g() {}\n")
        self.write("trust/README.md", "# TCB\n\nHand-written text, edited.\n")
        self.commit("code and trust/README.md text")
        ok, out = self.run_it(f"Core lead: a NARROWER, signed at {signed}")
        self.assertTrue(ok, out)

    def test_old_sha_survives_a_merge_of_main_that_edits_the_same_file(self) -> None:
        # Another change lands on main and edits row a's other line; merging main into the signed branch keeps the
        # signature (the change's own delta is unchanged), and a later edit of its own line still does not.
        self.write("trust/assumptions/a.md", "| `a` | premise A, narrowed |\n\nUnchanged middle text.\n\n| `a` | scope A |\n")
        signed = self.commit("edit a")
        self.git("checkout", "-q", "-b", "other", self.base)
        self.write("trust/assumptions/a.md", "| `a` | premise A |\n\nUnchanged middle text.\n\n| `a` | scope A, landed |\n")
        main = self.commit("main edits the other line")
        self.git("checkout", "-q", "-")
        self.git("merge", "-q", "--no-edit", main)
        self.base = main
        ok, out = self.run_it(f"Core lead: a NARROWER, signed at {signed}")
        self.assertTrue(ok, out)
        self.write("trust/assumptions/a.md", "| `a` | premise A, edited again |\n\nUnchanged middle text.\n\n| `a` | scope A, landed |\n")
        self.commit("edit the signed line after the signature")
        ok, out = self.run_it(f"Core lead: a NARROWER, signed at {signed}")
        self.assertFalse(ok, out)
        self.assertIn("changed after the signed commit", out)

    def test_old_sha_survives_main_editing_another_sentence_of_the_same_line(self) -> None:
        # A row is one table line. Main edits another sentence of that line: the signature stands (the change's own
        # sentences are unchanged). Negative control: a later edit of one of the signed sentences voids it.
        line = "| `a` | First clause. Second clause; third clause. |\n"
        self.write("trust/assumptions/a.md", line)
        self.base = self.commit("one-line row")
        self.write("trust/assumptions/a.md", line.replace("First clause.", "First clause, narrowed."))
        signed = self.commit("edit the first sentence")
        self.git("checkout", "-q", "-b", "other2", self.base)
        self.write("trust/assumptions/a.md", line.replace("third clause.", "third clause, landed on main."))
        main = self.commit("main edits the third sentence")
        self.git("checkout", "-q", "-")
        # One line, so git reports a conflict; the resolution keeps both sentences' edits.
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t"}
        subprocess.run(["git", "-C", str(self.root), "merge", "-q", "--no-edit", main], capture_output=True, env=env)
        self.write("trust/assumptions/a.md", "| `a` | First clause, narrowed. Second clause; third clause, landed on main. |\n")
        self.git("add", "-A")
        self.git("commit", "-q", "-m", "merge main, both sentences kept")
        self.base = main
        ok, out = self.run_it(f"Core lead: a NARROWER, signed at {signed}")
        self.assertTrue(ok, out)
        self.write("trust/assumptions/a.md", "| `a` | First clause, narrowed again. Second clause; third clause, landed on main. |\n")
        self.commit("edit the signed sentence after the signature")
        ok, out = self.run_it(f"Core lead: a NARROWER, signed at {signed}")
        self.assertFalse(ok, out)
        self.assertIn("changed after the signed commit", out)

    def test_sentences_split_a_line_at_periods_and_semicolons(self) -> None:
        self.assertEqual(self.ts.sentences("| `a` | One. Two; three `x.y` four. |\nNext line."),
                         ["| `a` | One.", "Two;", "three `x.y` four.", "|", "Next line."])
        # A row over indented lines has the same ones, and one more line of it is one more sentence; at the row's own indentation it is no part of it.
        self.assertEqual(self.ts.sentences("| `a` | One.\n  Two; three\n  `x.y` four. |\nNext line."),
                         ["| `a` | One.", "Two;", "three `x.y` four.", "|", "Next line."])
        self.assertEqual(self.ts.sentences("| `a` | One.\n  Two. |\n"), ["| `a` | One.", "Two.", "|"])
        self.assertEqual(self.ts.sentences("| `a` | One.\n  Planted.\n  Two. |\n"), ["| `a` | One.", "Planted.", "Two.", "|"])
        self.assertEqual(self.ts.sentences("| `a` | One\nTwo. |\n"), ["| `a` | One", "Two.", "|"])

    def test_a_shallow_checkout_fetches_the_signed_commits_history(self) -> None:
        # coral-next checks out the PR's merge commit at depth 2, so the signed commit, an older commit of the PR, comes
        # without the history its own delta needs; the gate deepens it instead of failing as a tool error.
        self.write("trust/assumptions/a.md", "| `a` | premise A, narrowed |\n\nUnchanged middle text.\n\n| `a` | scope A |\n")
        signed = self.commit("edit a")
        for i in range(3):
            self.write("src/lib.rs", f"fn f{i}() {{}}\n")
            self.commit(f"later code {i}")
        self.git("checkout", "-q", "-b", "other", self.base)
        for i in range(3):
            self.write("src/other.rs", f"fn o{i}() {{}}\n")
            main = self.commit(f"main {i}")
        self.git("checkout", "-q", "-")
        self.git("merge", "-q", "--no-edit", main)
        clone = self.root.parent / (self.root.name + "-shallow")
        subprocess.run(["git", "clone", "-q", "--depth=2", f"file://{self.root}", str(clone)], check=True,
                       capture_output=True)
        subprocess.run(["git", "-C", str(clone), "fetch", "-q", "--depth=1", "origin", main], check=True,
                       capture_output=True)
        self.addCleanup(shutil.rmtree, clone, True)
        self.assertNotEqual(subprocess.run(["git", "-C", str(clone), "merge-base", main, signed],
                                           capture_output=True).returncode, 0, "the control needs a shallow clone")
        ok, lines = self.ts.verdict(clone / "coral", main, "HEAD",
                                    lambda: (f"Core lead: a NARROWER, signed at {signed}", "the test body"))
        self.assertTrue(ok, "\n".join(lines))

    def test_trusted_md_text_is_left_to_tcb_text(self) -> None:
        # trust/README.md's text has its own signed gate (cap_delta.py tcb-text); this gate names no row for it.
        self.write("trust/README.md", "# TCB\n\nHand-written text, weakened.\n")
        self.commit("prose of the page")
        ok, out = self.run_it(None)
        self.assertTrue(ok, out)
        self.assertIn("no trust assumption changes", out)

    def test_malformed_lines_are_refused(self) -> None:
        self.write("trust/assumptions/a.md", "| `a` | premise A, narrower |\n")
        head = self.commit("edit a")
        for body, why in ((f"Core lead: a, signed at {head}", "carry no class"),
                          (f"Core lead: a WEAKLY, signed at {head}", "carry no class"),
                          (f"Core lead: a NEW, signed at {head[:12]}", "full 40-character"),
                          (f"Core lead: a NEW, signed at {'0' * 40}", "does not have"),
                          (f"Core lead: a NEW, signed at {head}\nCore lead: a NEW, signed at {head}", "not exactly one"),
                          ("Core lead: a NEW", "not in the form"),
                          (f"Core lead: a NEW (narrower premise, see below), signed at {head}", "notes go on their own line"),
                          (f"Core lead: a NEW, (checked against main), signed at {head}", "notes go on their own line")):
            ok, out = self.run_it(body)
            self.assertFalse(ok, body)
            self.assertIn(why, out, body)

    def test_a_line_that_signs_no_row_is_not_counted(self) -> None:  # its premise line turned main red
        self.write("trust/assumptions/a.md", "| `a` | premise A, narrower |\n")
        head = self.commit("edit a")
        row = f"Core lead: a NARROWER, signed at {head}"
        for other in (f"Core lead: premise 1, signed at {head}", f"Core lead: premise: 3 (`x` STRONGER (much), y new), signed at {head}",
                      f"Core lead: premise 2 signed at {head} (recorded)", f"`Core lead: claim text of section 05, signed at {head}`",
                      f"Core lead: spec signed at {head}"):
            for body in (f"{row}\n{other}", f"{other}\n\n{row}\n"):
                ok, out = self.run_it(body)
                self.assertTrue(ok, f"{body}\n{out}")
            ok, out = self.run_it(other)  # control: it never signs a row
            self.assertFalse(ok, other)
            self.assertIn("0 `Core lead:` lines for trust assumptions, not exactly one", out)
            ok, out = self.run_it(f"{row}\n{other}\n{row}")  # control: two trust lines are still two
            self.assertFalse(ok, other)
            self.assertIn("2 `Core lead:` lines for trust assumptions, not exactly one", out)

    def test_a_mixed_or_malformed_line_is_refused_beside_a_good_one(self) -> None:
        self.write("trust/assumptions/a.md", "| `a` | premise A, narrower |\n")
        head = self.commit("edit a")
        row = f"Core lead: a NARROWER, signed at {head}"
        mixed, count = "it mixes trust assumptions with another sign; write two lines", "a premise line gives the number of premises"
        for bad, why in ((f"Core lead: a NARROWER, premise 1, signed at {head}", mixed),
                         (f"Core lead: premise 1, a NARROWER, signed at {head}", mixed),
                         (f"Core lead: premise 1 (one more) `b` SAME, signed at {head}", mixed),
                         (f"Core lead: premise 1 (a note not closed, b SAME, signed at {head}", mixed),
                         (f"Core lead: claim text, a NARROWER, signed at {head}", mixed),
                         (f"Core lead: claim text; a WEAKER; signed at {head}", mixed),  # a class beside other punctuation is one too
                         (f"Core lead: spec a WEAKER., signed at {head}", mixed),
                         (f"Core lead: premise 1: a **WEAKER**, signed at {head}", mixed),
                         (f"Core lead: spec a/WEAKER, signed at {head}", mixed),
                         (f"Core lead: premise, signed at {head}", count),
                         (f"Core lead: premise one, signed at {head}", count),
                         (f"Core lead: tcb-growth +1/+1, signed at {head}", "2 `Core lead:` lines for trust assumptions"),
                         (f"Core lead: premise-x SAME, signed at {head}", "2 `Core lead:` lines for trust assumptions")):  # a row's name, no premise
            for body in (bad, f"{row}\n{bad}", f"{bad}\n{row}"):
                ok, out = self.run_it(body)
                self.assertFalse(ok, body)
                if body != bad:
                    self.assertIn(why, out, body)
                self.assertIn(self.ts.PREMISE_FORM if why in (mixed, count) else "signed at", out)


NO_PRINT = """
[ast.rules.no-print]
kind = "crate_hygiene"
include = ["b/**"]
forbid_macros = ["println"]
"""


class NewOnly(Repo):
    """CORAL_LINT_NEW_FINDINGS_ONLY=1 (tools/bar.sh pre-merge): a finding of any rule already on the base is main's and
    is dropped with a NOTE; a finding the change adds still fails; without a base every finding stays."""

    def setUp(self) -> None:
        super().setUp()
        self.write("verus-lint.toml", CONFIG + NO_PRINT)
        self.write("b/src/lib.rs", 'pub fn p() { println!("x"); }\n')
        self.base = self.commit("base with a no-print finding")

    def gate(self, base: str, new_only: bool) -> tuple[int, str]:
        with mock.patch.dict(os.environ, {cap_delta.NEW_ONLY_ENV: "1" if new_only else ""}):
            return self.run_gate(base)

    def test_a_finding_on_base_is_dropped(self) -> None:
        self.write("b/src/lib.rs", '\n\npub fn p() { println!("x"); }\n')  # shifted lines: still the same finding
        self.commit("shift b")
        rc, out = self.gate(self.base, True)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE[no-print]: 1 finding(s) already on base", out)
        self.assertNotIn("error[", out)

    def test_b_control_absolute_without_the_env(self) -> None:
        self.write("b/src/lib.rs", '\n\npub fn p() { println!("x"); }\n')
        self.commit("shift b")
        rc, out = self.gate(self.base, False)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[no-print]", out)

    def test_c_an_added_finding_fails(self) -> None:
        self.write("b/src/lib.rs", 'pub fn p() { println!("x"); }\npub fn q() { println!("y"); }\n')
        self.commit("add a print")
        rc, out = self.gate(self.base, True)
        self.assertEqual(rc, 1, out)
        self.assertEqual(out.count("error[no-print]"), 1, out)

    def test_d_no_base_is_absolute(self) -> None:
        rc, out = self.gate("", True)
        self.assertEqual(rc, 1, out)
        self.assertIn("error[no-print]", out)


class SaidEarly(Repo):
    """With CORAL_LINT_SEEN (bar.sh) the head's findings on the change's own lines are told when the head's run ends, before the base and the trusted code have an answer."""

    def early(self) -> tuple[str, bool, str]:
        """(what was told, whether it was there before the base was laid out, the gate's output)"""
        seen, real, before = self.repo / "seen", cap_delta.archived, []
        seen.mkdir(exist_ok=True)

        def later(*a, **k):
            end = time.monotonic() + self.wait
            while not (seen / "ast.seen").exists() and time.monotonic() < end:
                time.sleep(0.05)
            before.append((seen / "ast.seen").exists())
            return real(*a, **k)
        with mock.patch.dict(os.environ, {cap_delta.SEEN_ENV: str(seen)}), mock.patch.object(cap_delta, "archived", later):
            _, out = self.run_gate(self.base, body="", new_only=True)
        f = seen / "ast.seen"
        return f.read_text() if f.exists() else "", all(before) and bool(before), out

    def setUp(self) -> None:
        super().setUp()
        self.wait = 20
        self.write("verus-lint.toml", CONFIG + NO_PRINT)
        self.write("b/src/lib.rs", 'pub fn p() { println!("x"); }\n' + fns(4, "b"))
        self.base = self.commit("base with a no-print finding")

    def test_a_finding_on_a_new_line_is_told_before_the_base_answers(self) -> None:
        self.write("b/src/lib.rs", 'pub fn p() { println!("x"); }\n' + fns(4, "b") + 'pub fn q() { println!("y"); }\n')
        self.write("b/src/old.rs", fns(36, "o"))  # over the cap on the base, and longer now: told by its file
        self.commit("add a print")
        said, first, out = self.early()
        self.assertTrue(first)
        self.assertRegex(said, r"(?s)^error\[.*\n   step ast: rc=1 in \d+ s\n$")
        self.assertEqual((said.count("error[no-print]: b/src/lib.rs:6:"), said.count("error[no-print]"), said.count("error[size]: b/src/old.rs"), said.count("a/src")), (1, 1, 1, 0), said)
        for line in (ln for ln in said.splitlines() if ln.startswith("error[")):  # the gate itself says each of them
            self.assertIn(line, out)

    def test_main_s_own_is_not_told(self) -> None:
        self.wait = 2
        self.write("b/src/lib.rs", 'pub fn p() { println!("x"); }\n' + fns(5, "b"))
        self.write("b/src/old.rs", fns(34, "o") + "\n")  # over the cap still, no longer than before
        self.commit("nothing refused")
        self.assertEqual(self.early()[:2], ("", False))

    def test_a_fault_of_it_is_no_fault_of_the_gate(self) -> None:
        self.wait = 2
        self.write("b/src/lib.rs", 'pub fn p() { println!("x"); }\npub fn q() { println!("y"); }\n')
        self.commit("add a print")
        with mock.patch.object(cap_delta, "on_changed_lines", side_effect=ValueError("planted")):
            said, _, out = self.early()
        self.assertEqual((said, out.count("error[no-print]")), ("", 1), out)


class OneRunSaysBoth(Repo):
    """The findings and what the allow comments keep out come from one run a tree, and what is kept out is no finding on either side."""

    def test_an_allowed_finding_counts_nowhere_and_its_sibling_does(self) -> None:
        self.write("verus-lint.toml", CONFIG + NoNewOpenSpecGate.RULE.format("heavy", '["b/**"]').replace('"warn"', '"deny"'))
        light, mark = NoNewOpenSpecGate.LIGHT.format, "// verus-lint: allow(heavy): planted\n"
        inside = "verus! {{\n{}}}\n".format
        said = mark + light("p")
        self.write("b/src/lib.rs", inside(said))
        base = self.commit("an allowed finding")
        self.write("b/src/lib.rs", inside(said + mark + light("q")))
        self.commit("another, allowed")
        real, asked = cap_delta.run_vla, []

        def counted(*a, **k):
            got = real(*a, **k)
            if "--allowed" in a[-1]:
                asked.append((a[3], sum(d["level"] == "allow" for d in got[1])))
            return got
        with mock.patch.object(cap_delta, "run_vla", counted):
            rc, out = self.run_gate(base, body="", new_only=True)
        self.assertEqual((rc, "[heavy]" in out), (0, False), out)
        self.assertEqual(sorted(asked), [([], 1), ([], 2)])  # the base and the head, one run each, every rule; each has what is kept out
        self.write("b/src/lib.rs", inside(said + light("q")))
        self.commit("not allowed")
        rc, out = self.run_gate(base, body="", new_only=True)
        self.assertEqual((rc, out.count("error[heavy]")), (1, 1), out)


class NewOnlyWithTable(Repo):
    """The base's no-print finding is also a tools/lint_baseline.tsv row. A table row and a base finding excuse the
    same finding of main, never two: else, where a third `choose|` comes to a file with two, both on the base and both
    in the table, only_new excuses two head findings by the base and the table's two rows excuse the third:
    the bar passes and main fails."""

    def setUp(self) -> None:
        super().setUp()
        self.write("verus-lint.toml", CONFIG + NO_PRINT)
        self.write("b/src/lib.rs", 'pub fn p() { println!("x"); }\n')
        self.commit("a no-print finding")
        rc, out = self.gate("", False)
        line = next(ln for ln in out.splitlines() if ln.startswith("error[no-print]"))
        self.write(cap_delta.BL_TABLE_REL, cap_delta.bl_key(line) + "\n")
        self.base = self.commit("list the no-print finding in the table")

    gate = NewOnly.gate

    def test_e_an_added_finding_like_a_listed_one_fails(self) -> None:
        self.write("b/src/lib.rs", 'pub fn p() { println!("x"); }\npub fn q() { println!("x"); }\n')
        self.commit("add a second print with the same message")
        rc, out = self.gate(self.base, True)
        self.assertEqual(rc, 1, out)
        self.assertEqual(out.count("error[no-print]"), 1, out)
        rc, out = self.gate("", False)  # the main watcher fails it too: the table lists one
        self.assertEqual(out.count("error[no-print]"), 1, out)

    def test_f_control_the_listed_finding_alone_passes(self) -> None:
        self.write("b/src/lib.rs", '\n\npub fn p() { println!("x"); }\n')
        self.commit("shift b")
        rc, out = self.gate(self.base, True)
        self.assertEqual(rc, 0, out)
        self.assertNotIn("error[", out)


class NewOnlyKey(unittest.TestCase):
    """only_new's key: a file:line:col a message quotes is not part of it; every other word and number is."""

    def test_a_quoted_location_that_moved_is_the_same_finding(self) -> None:
        msg = ("`impl BlockSource for Pages` does not define the ghost items (engines/clean/iface/src/runner.rs:{}, "
               "engines/clean/iface/src/runner.rs:{}:5)")
        f = lambda m, file="engines/clean/serve/src/gpu.rs": {"rule": "ghost-trait-impls", "level": "deny",
                                                              "file": file, "line": 267, "col": 5, "message": m}
        base = [f(msg.format(295, 301))]
        out, notes = cap_delta.only_new([f(msg.format(415, 421))], base)  # lines added above the trait in runner.rs
        self.assertEqual(out, [], notes)
        # negative controls: another file, another item, or a count that grew is still new
        for d in (f(msg.format(415, 421), file="engines/clean/serve/src/cpu.rs"),
                  f(msg.replace("Pages", "Slots").format(415, 421))):
            self.assertEqual(cap_delta.only_new([d], base)[0], [d])
        cap = lambda n: {"rule": "size", "level": "deny", "file": "a.rs", "message": f"file has {n} lines (cap 800)"}
        self.assertEqual(cap_delta.only_new([cap(900)], [cap(812)])[0], [cap(900)])


ONE_NAME = """
[ast.rules.one-name-one-type]
kind = "no_duplicate_pub_type_name"
level = "deny"
"""
RUNNER, KERNELS = "coral-clean-runner", "coral-runtime-kernels"


def one_name(file: str, crates: str, item: str = "pub struct Placement") -> dict:
    return {"rule": "one-name-one-type", "level": "deny", "file": file, "line": 3, "col": 1,
            "message": f"`{item}` is also defined in {crates}"}


class ShrunkCrateList(unittest.TestCase):
    """Deleting one of several duplicate definitions (one `pub struct` of two, say)
    shrinks each remaining one-name-one-type finding's crate list: the same finding, matched by the base key it shrank
    from. A superset (a new duplicate) is still new; one base key lists one finding."""

    LAYOUT = "engines/clean/boot/src/layout.rs"

    def test_a_shrunk_crate_list_is_the_base_finding(self) -> None:  # the real case, replayed
        base = [one_name(self.LAYOUT, f"{RUNNER}, {KERNELS}")]
        out, notes = cap_delta.only_new([one_name(self.LAYOUT, RUNNER)], base)
        self.assertEqual(out, [], notes)
        self.assertTrue(any("crate list shrank" in n for n in notes), notes)

    def test_b_a_superset_is_new(self) -> None:
        d = one_name(self.LAYOUT, f"{RUNNER}, {KERNELS}")
        self.assertEqual(cap_delta.only_new([d], [one_name(self.LAYOUT, RUNNER)])[0], [d])

    def test_c_an_exact_match_is_unchanged(self) -> None:
        out, notes = cap_delta.only_new([one_name(self.LAYOUT, RUNNER)], [one_name(self.LAYOUT, RUNNER)])
        self.assertEqual(out, [], notes)
        self.assertEqual(notes, ["NOTE[one-name-one-type]: 1 finding(s) already on base, not added by this change "
                                 f"({cap_delta.NEW_ONLY_ENV}; the main watcher and coral-main-quick enforce them)"])

    def test_d_one_base_key_lists_one_finding_of_its_own_file_item_and_rule(self) -> None:
        base = [one_name(self.LAYOUT, f"{RUNNER}, {KERNELS}")]
        twice = [one_name(self.LAYOUT, RUNNER), one_name(self.LAYOUT, KERNELS)]
        self.assertEqual(len(cap_delta.only_new(twice, base)[0]), 1)
        others = [one_name("engines/clean/boot/src/other.rs", RUNNER),  # another file
                  one_name(self.LAYOUT, RUNNER, item="pub struct Plan"),  # another item
                  dict(one_name(self.LAYOUT, RUNNER), rule="other-rule"),  # another rule
                  dict(one_name(self.LAYOUT, RUNNER), level="warn")]  # not a deny finding: kept as is
        for d in others:
            self.assertEqual(cap_delta.only_new([d], base)[0], [d], d)

    def test_e_a_table_row_follows_the_shrink(self) -> None:
        old = f"error[one-name-one-type]: {self.LAYOUT}:N:N: `pub struct Placement` is also defined in {RUNNER}, {KERNELS}"
        new = f"error[one-name-one-type]: {self.LAYOUT}:N:N: `pub struct Placement` is also defined in {RUNNER}"
        # bl_added_rows: the regenerated row replaces the base row it shrank from; a grown row is added.
        self.assertEqual(cap_delta.bl_added_rows(new + "\n", old + "\n"), [])
        self.assertEqual(cap_delta.bl_added_rows(old + "\n", new + "\n"), [old])
        self.assertEqual(cap_delta.bl_added_rows(new + "\n" + new + "\n", old + "\n"), [new])  # one row for one
        # generate rewrites the row instead of dropping it, and never adds a superset.
        import lint_baseline
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / cap_delta.BL_TABLE_REL).parent.mkdir(parents=True)
            (ws / cap_delta.BL_TABLE_REL).write_text(old + "\n")
            self.assertIn(new, lint_baseline.bl_generate(ws, False, cap_delta.Counter([new])).splitlines())
            (ws / cap_delta.BL_TABLE_REL).write_text(new + "\n")
            self.assertNotIn(old, lint_baseline.bl_generate(ws, False, cap_delta.Counter([old])))


class ShrunkCrateListGate(Repo):
    """The gate end to end: three crates define `pub struct Placement`, all listed in the table; the change deletes
    one."""

    def setUp(self) -> None:
        super().setUp()
        self.write("verus-lint.toml", CONFIG + ONE_NAME)
        self.write("Cargo.toml", '[workspace]\nmembers = ["a", "b", "tcb/t", "p1", "p2", "p3", "p4"]\n')
        for c in ("p1", "p2", "p3"):
            self.write(f"{c}/Cargo.toml", f'[package]\nname = "{c}"\n')
            self.write(f"{c}/src/lib.rs", "pub struct Placement;\n")
        self.write("p4/Cargo.toml", '[package]\nname = "p4"\n')
        self.write("p4/src/lib.rs", "pub fn f() {}\n")
        self.commit("three Placements")
        self.write(cap_delta.BL_TABLE_REL, "".join(sorted(self.keys())))
        self.base = self.commit("list them")

    def keys(self) -> list[str]:
        rc, out = self.run_gate("", new_only=False)
        return [cap_delta.bl_key(ln) + "\n" for ln in out.splitlines() if ln.startswith("error[one-name-one-type]")]

    @staticmethod
    def new(out: str) -> int:
        """The one-name-one-type findings the gate reports as new (a stale table row's error quotes one too)."""
        return sum(ln.startswith("error[one-name-one-type]") for ln in out.splitlines())

    def test_f_deleting_one_definition_asks_for_a_regenerated_table_only(self) -> None:
        self.write("p3/src/lib.rs", "pub fn g() {}\n")
        self.commit("delete p3's Placement")
        rc, out = self.run_gate(self.base, new_only=True)
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.new(out), 0, out)
        self.assertEqual(out.count("row's crate list shrank with a deleted definition"), 2, out)
        self.assertIn("p3/src/lib.rs", out)  # p3's own row is plainly stale
        # regenerated (as generate writes it: the remaining two rows, each with one crate), it passes
        self.write(cap_delta.BL_TABLE_REL, "".join(sorted(self.keys())))
        self.commit("regenerate")
        rc, out = self.run_gate(self.base, new_only=True)
        self.assertEqual(rc, 0, out)

    def test_g_a_new_duplicate_is_new(self) -> None:
        self.write("p4/src/lib.rs", "pub struct Placement;\n")
        self.commit("a fourth Placement")
        rc, out = self.run_gate(self.base, new_only=True)
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.new(out), 4, out)




class MergedSigns(Repo):
    """Controls for tools/merged_signs.py (coral-main-quick): each commit main took is judged by its own diff and its own message.
    The repository's trusted code is tcb/ (12 non-test, 16 total lines) and its rows are trust/assumptions/."""

    ROW = "trust/assumptions/a.md"

    def setUp(self) -> None:
        super().setUp()
        import merged_signs
        self.ms = merged_signs
        self.git("branch", "-M", "main")
        self.write("verus-lint.toml", 'include = ["config/lint-rules"]\n')  # as in coral/: trust_sign.py reads no other shape
        self.write("config/lint-rules/rules.toml", CONFIG)
        self.write("config/lint-rules/README.md", "Not a rule file.\n")
        self.write(self.ROW, "| `a` | premise A. |\n")
        self.write(cap_delta.TRUSTED_TEXT, trusted_md("intro", 1))
        self.base = self.commit("rows")
        self.bodies: dict[str, str | None] = {}

    def merge(self, body: str | None, files: dict[str, str], msg: str = "a change (#1)") -> str:
        for rel, text in files.items():
            self.write(rel, text)
        sha = self.commit(f"{msg}\n\n{body}" if body else msg)  # as GitHub writes it: the pull request's text is the message's
        self.git("update-ref", "refs/remotes/origin/main", "HEAD")  # as on main: HEAD is main's newest
        self.bodies[sha] = body
        return sha

    def grown(self, n: int) -> dict[str, str]:
        return {"tcb/t/src/lib.rs": fns(12 + n, "t") + "#[cfg(test)]\nmod tests {\n    fn t() {}\n}\n"}

    def check(self, since: str | None = None) -> tuple[int, str]:
        n, lines = self.ms.check(self.ws, self.vla, since or self.base, lambda _, sha: (self.bodies[sha], f"the body of {sha[:7]}"))
        return n, "\n".join(lines)

    def test_growth_needs_its_signed_line(self) -> None:
        sha = self.merge("Adds an entry point.", self.grown(3))
        n, out = self.check()
        self.assertEqual(n, 1, out)
        self.assertIn(f"error[merged-signs]: {sha} is on main without the Core lead's sign: a change (#1)", out)
        self.assertIn(SIGNED.format("+3", "+3"), out)
        self.assertIn(f"late-sign: {sha}", out)
        self.bodies[sha] = "Adds an entry point.\n" + SIGNED.format("+3", "+3")
        self.assertEqual(self.check()[0], 0)
        self.bodies[sha] = SIGNED.format("+2", "+3")
        self.assertEqual(self.check()[0], 1)

    def test_control_a_merge_with_no_trusted_change_passes_and_reads_no_body(self) -> None:
        self.merge(None, {"a/src/lib.rs": fns(29, "a")})
        n, lines = self.ms.check(self.ws, self.vla, self.base, lambda *_: self.fail("read a message"))
        self.assertEqual((n, len(lines)), (0, 1), lines)

    def test_a_shrink_and_test_lines_need_no_line(self) -> None:
        self.merge("", self.grown(-2))
        self.assertEqual(self.check()[0], 0)

    def test_every_merge_of_a_train_is_judged(self) -> None:
        first = self.merge("no line", self.grown(1), "first (#1)")
        self.merge(SIGNED.format("+2", "+2"), self.grown(3), "second (#2)")
        self.merge("", {"a/src/lib.rs": fns(29, "a")}, "third (#3)")
        n, out = self.check()
        self.assertEqual(n, 1, out)
        self.assertIn(f"{first} is on main without", out)
        self.assertNotIn("second (#2)", out)

    def test_a_merge_from_before_the_move_is_judged_where_it_has_the_row_and_the_page(self) -> None:
        import trust_sign
        row, page = f"{trust_sign.EARLIER_ASSUMPTIONS_DIRS[-1]}/a.md", cap_delta.EARLIER_TEXT
        for old, new in ((self.ROW, row), (cap_delta.TRUSTED_TEXT, page)):
            (self.ws / new).parent.mkdir(parents=True, exist_ok=True)
            (self.ws / old).rename(self.ws / new)
        self.base = self.commit("main from before the move")
        first = self.merge("", {row: "| `a` | premise A, broader. |\n"}, "a row (#1)")
        second = self.merge("", {page: trusted_md("another intro", 1)}, "the page (#2)")
        for old, new in ((self.ROW, row), (cap_delta.TRUSTED_TEXT, page)):
            (self.ws / old).parent.mkdir(parents=True, exist_ok=True)
            (self.ws / new).rename(self.ws / old)
        self.merge("", {}, "the move (#3)")
        n, out = self.check()
        self.assertEqual(n, 2, out)
        self.assertTrue(all(f"{sha} is on main without" in out for sha in (first, second)), out)

    def test_a_trust_row_needs_its_line_at_main_too(self) -> None:  # change_base would raise the base to HEAD: nothing to compare
        self.git("checkout", "-q", "-b", "pr")
        self.write(self.ROW, "| `a` | premise A, narrower. |\n")
        head = self.commit("the pull request's head")
        self.git("checkout", "-q", "main")
        sha = self.merge("", {self.ROW: "| `a` | premise A, narrower. |\n"})  # the squash
        n, out = self.check()
        self.assertEqual(n, 1, out)
        self.assertIn("edits trust assumption(s) a", out)
        self.bodies[sha] = f"Core lead: a NARROWER, signed at {head}"
        self.assertEqual(self.check()[0], 0)

    def test_a_line_signed_at_a_commit_with_another_row_text_is_refused(self) -> None:
        self.git("checkout", "-q", "-b", "pr")
        self.write(self.ROW, "| `a` | premise A, a first draft. |\n")
        old = self.commit("signed, then edited")
        self.git("checkout", "-q", "main")
        self.merge(f"Core lead: a NARROWER, signed at {old}", {self.ROW: "| `a` | premise A, narrower. |\n"})
        n, out = self.check()
        self.assertEqual(n, 1, out)
        self.assertIn(f"changed after the signed commit {old[:12]}", out)

    def test_trusted_text_needs_its_line(self) -> None:
        sha = self.merge("", {cap_delta.TRUSTED_TEXT: trusted_md("intro, edited", 2)})
        n, out = self.check()
        self.assertEqual(n, 1, out)
        self.assertIn(TEXT_SIGNED.format(2), out)
        self.bodies[sha] = TEXT_SIGNED.format(2)
        self.assertEqual(self.check()[0], 0)

    def test_a_later_pull_request_signs_it_late(self) -> None:
        a, b = self.merge("", self.grown(1), "a (#1)"), self.merge("", {self.ROW: "| `a` | premise A, narrower. |\n"}, "b (#2)")
        self.merge("", {"a/src/lib.rs": fns(29, "a")}, "late signs (#3)")

        def reworded(body: str) -> None:
            self.git("commit", "-q", "--amend", "-m", f"late signs (#3)\n\n{body}")
            self.git("update-ref", "refs/remotes/origin/main", "HEAD")
            self.bodies[self.git("rev-parse", "HEAD")] = body
        self.assertEqual(self.check()[0], 2)
        reworded(f"Late signs.\n\n`late-sign: {a}`\n{SIGNED.format('+1', '+1')}\n\nlate-sign: {b}\nCore lead: a NARROWER, signed at {b}\n")
        n, out = self.check()
        self.assertEqual(n, 0, out)
        self.assertEqual(out.count("signed late in"), 2)
        reworded(f"late-sign: {a}\n{SIGNED.format('+9', '+9')}\nlate-sign: {b}\n")  # controls: wrong numbers; no line below it
        self.assertEqual(self.check()[0], 2)
        reworded(f"late-sign: {'0' * 40}\n{SIGNED.format('+1', '+1')}")  # another merge's
        self.assertEqual(self.check()[0], 2)

    def test_a_late_line_does_not_sign_its_own_pull_request(self) -> None:
        a = self.merge("", self.grown(1), "a (#1)")
        self.merge(f"late-sign: {a}\n{SIGNED.format('+1', '+1')}", self.grown(2), "b (#2)")
        n, out = self.check()
        self.assertEqual(n, 1, out)
        self.assertIn("b (#2)", out)
        size, text, late = SIGNED.format("+1", "+1"), TEXT_SIGNED.format(2), f"late-sign: {a}\n"  # lint.sh's reading, before the merge: the same
        for body, want in ((f"{late}{size}\n{text}", False), (f"{size}\n{text}\n{late}{size}\n{text}", True)):
            self.assertEqual(cap_delta.growth_verdict({"non_test": 1, "total": 1}, {"non_test": 2, "total": 2}, body, "b")[0], want, body)
            self.assertEqual(cap_delta.text_verdict(2, body, "b")[0], want, body)

    # The signed part of a real pull request's body (its sha replaced by the test's head).
    BODY_22146 = (
        "**Reader:** pm-reader, PASS at {0}.\n\n"
        "Core lead: receipt-codec SAME, receipt-store-read STRONGER, plan/devices STRONGER, signed at {0}\n"
        "premise: 1 (receipts_sourced is over the files themselves and says that key_read and record_passes answered Ok for this key, "
        "its record and this contract's facts)\n"
        "Core lead: premise 1, signed at {0}\n\nauthor: pm-i3\n")

    def test_the_lint_step_and_main_give_one_answer_for_one_body(self) -> None:
        """lint.sh's trust_sign.py on the pull request's head, and this check on its squash, for the same body."""
        import trust_sign
        rows = {f"trust/assumptions/{r}.md": f"| `{r}` | a premise. |\n" for r in ("receipt-codec", "receipt-store-read", "plan/devices")}
        self.merge("", rows)
        base = self.git("rev-parse", "HEAD")
        self.git("checkout", "-q", "-b", "pr")
        for rel, text in rows.items():
            self.write(rel, text.replace("a premise", "another premise"))
        (self.ws / "trust/assumptions/receipt-store-read.md").unlink()
        head = self.commit("the pull request's head")
        self.git("checkout", "-q", "main")
        self.git("merge", "-q", "--squash", "pr")
        sha = self.merge("", {})
        good, late = self.BODY_22146.format(head), f"late-sign: {'1' * 40}\n"
        line = next(ln for ln in good.splitlines() if ln.startswith("Core lead: receipt"))
        for body, want in ((good, True), (line, True), (f"{good}\n{late}{line}", True), (f"{line}\r\nCore lead: spec signed at {head}\r\n", True),
                           ("", False), (f"Core lead: premise 1, signed at {head}", False), (f"{late}{line}", False), (f"{good}{line}", False), (good.replace("premise 1,", "premise 1, code-pin SAME,"), False),
                           (good.replace("premise 1,", "premise,"), False), (good.replace("plan/devices STRONGER", "plan/devices"), False), (good.replace(head, head[:12]), False),
                           (good.replace("receipt-codec SAME, ", ""), False), (good.replace("Core lead: receipt", "> Core lead: receipt"), False)):
            env = {k: v for k, v in os.environ.items() if k not in ("CORAL_PR", "CORAL_LINT_TRUST_SIGN")} | {"CORAL_PR_BODY": body}
            with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()) as before:
                rc = trust_sign.main(["--workspace", str(self.ws), "--base", base, "--head", head])
            self.bodies[sha] = body
            n, after = self.check(base)
            self.assertEqual((rc == 0, n == 0), (want, want), f"{body}\n--- before\n{before.getvalue()}\n--- after\n{after}")

    def test_a_revert_answers_both(self) -> None:
        self.merge("", {self.ROW: "| `a` | premise A, broader. |\n", **self.grown(2)}, "a (#1)")
        self.merge("", {"a/src/lib.rs": fns(29, "a")}, "between (#2)")
        self.assertEqual(self.check()[0], 1)
        self.merge("", {self.ROW: "| `a` | premise A. |\n", **self.grown(0)}, 'Revert "a" (#3)')
        n, out = self.check()
        self.assertEqual(n, 0, out)
        self.merge("", self.grown(2), "again (#4)")  # control: the same growth once more
        self.assertEqual(self.check()[0], 1)

    def test_the_merge_message_is_the_record_and_not_the_text_of_the_pull_request(self) -> None:
        """The line stands in the message of the merge, while an older copy of the text, written over the request's, can take it out there."""
        line = SIGNED.format("+3", "+3")
        for message, text, want, why in ((f"Adds a point.\n\n{line}", "Adds a point.", 0, "signed when it landed, gone from the text since"), ("Adds a point.", "Adds a point.", 1, "in neither"),
                                         ("Adds a point.", f"Adds a point.\n{line}", 1, "put into the text after the merge"), ("", line, 1, "no message is no second chance")):
            with self.subTest(why):
                self.git("reset", "-q", "--hard", self.base)
                sha = self.merge(None, self.grown(3), f"a change (#7)\n\n{message}")
                asked: list[str] = []

                def api(path: str):
                    asked.append(path)
                    return [{"number": 7, "merge_commit_sha": sha, "body": text}]
                with mock.patch.dict(os.environ, {"CORAL_PR_BODY": text, "CORAL_PR": "7"}):
                    n, lines = self.ms.check(self.ws, self.vla, self.base, lambda ws, x: self.ms.message_of(ws, x, api))
                self.assertEqual((n, asked), (want, [f"commits/{sha}/pulls"]), lines)
        n, lines = self.ms.check(self.ws, self.vla, self.base, lambda ws, x: self.ms.message_of(ws, x, lambda path: []))
        self.assertEqual(n, 1, lines)
        self.git("reset", "-q", "--hard", self.base)
        self.merge(None, self.grown(3), f"pushed by hand\n\n{line}")
        n, lines = self.ms.check(self.ws, self.vla, self.base, lambda ws, x: self.ms.message_of(ws, x, lambda path: []))
        self.assertEqual(n, 1, lines)  # no pull request: its message signs nothing
        self.assertIn("a direct push", "\n".join(lines))

    def test_a_direct_push_and_an_unread_body_are_refused(self) -> None:
        self.merge(None, self.grown(1), "pushed by hand")
        n, out = self.check()
        self.assertEqual(n, 1, out)
        self.assertIn("cannot be read", out)

    def test_the_trusted_code_must_be_known(self) -> None:
        self.write("config/lint-rules/rules.toml", CONFIG[:CONFIG.index("[ast.rules.tcb-inventory]")])
        self.base = self.commit("no instance")
        self.merge("", self.grown(1))
        with self.assertRaises(self.ms.ToolError):
            self.check()

    def test_the_range_starts_at_the_last_passed_step(self) -> None:
        step = lambda c: {"jobs": [{"conclusion": "failure", "steps": [{"name": self.ms.STEP, "conclusion": c}]}]}
        old = {"jobs": [{"conclusion": "failure", "steps": [{"name": "Format check", "conclusion": "failure"}]}]}
        run = lambda i, c: {"id": i, "head_sha": f"sha{i}", "conclusion": c}

        def last(runs, jobs):
            def api(path):  # as GitHub: `status` picks by conclusion, `completed` is any, and one answer holds LOOK_BACK runs
                if "/workflows/" not in path:
                    return jobs[int(path.split("/")[2])]
                how = re.search(r"[?&]status=(\w+)", path)[1]
                return {"workflow_runs": [r for r in runs if how in ("completed", r["conclusion"])][:self.ms.LOOK_BACK]}
            return self.ms.last_passed(api)
        self.assertEqual(last([run(3, "failure"), run(2, "failure"), run(1, "success")], {3: step("failure"), 2: step("skipped")}), "sha1")
        self.assertEqual(last([run(3, "failure"), run(2, "failure"), run(1, "success")], {3: step("failure"), 2: step("success")}), "sha2")  # red for something else
        self.assertEqual(last([run(3, "failure"), run(2, "failure")], {3: step("failure"), 2: old}), "sha2")  # before the step existed
        self.assertEqual(last([run(3, "cancelled"), run(2, "success")], {3: {"jobs": []}}), "sha2")
        fast = [run(i, "cancelled") for i in range(200, 100, -1)]  # every push cancels the run of the one before
        self.assertEqual(last([*fast, run(9, "failure"), run(8, "success")], {9: step("failure")}), "sha8")
        with self.assertRaises(self.ms.ToolError):
            last([run(3, "failure")], {3: step("failure")})

    def test_the_workflow_runs_it_on_main_under_the_name_it_looks_for(self) -> None:
        text = (HERE.parent.parent / ".github/workflows/coral-main-quick.yml").read_text()
        step = text[text.index(f"- name: {self.ms.STEP}\n"):].split("      - name:", 1)[0]
        self.assertIn("coral/tools/merged_signs.py", step)
        self.assertGreater(text.index(f"- name: {self.ms.STEP}\n"), text.index("\n  signs:\n"))  # behind the mutants of a lint-manual shard it was cut (12-29)
        self.assertNotIn("matrix.shard", step)
        self.assertIn("github.ref == 'refs/heads/main'", step)
        self.assertNotIn("advisory", step)

    def test_a_shallow_checkout_fetches_the_range(self) -> None:
        shas = [self.merge("", {"a/src/lib.rs": fns(29 + i, "a")}) for i in range(4)]
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(["git", "clone", "-q", "--depth=1", f"file://{self.repo}", t], check=True)
            self.ms.have_range(Path(t) / "ws", shas[0])
            self.assertEqual(self.ms.git(Path(t), "rev-list", "--count", f"{shas[0]}..HEAD"), "3")
            with self.assertRaises(self.ms.ToolError):
                self.ms.have_range(Path(t) / "ws", "0" * 40)

    def test_a_cut_runs_work_is_kept_up_to_the_first_refused_merge(self) -> None:
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(os.environ, {"CORAL_CAP_DELTA_CACHE": t}):
            self.assertEqual(self.ms.come_to(self.ws, self.base), self.base)  # nothing kept
            first = self.merge(SIGNED.format("+1", "+1"), self.grown(1), "first (#1)")
            second = self.merge(SIGNED.format("+1", "+1"), self.grown(2), "second (#2)")
            judge = self.ms.Merge.verdict

            def cut(m, read):
                if m.sha == second:
                    raise KeyboardInterrupt
                return judge(m, read)
            with mock.patch.object(self.ms.Merge, "verdict", cut), self.assertRaises(KeyboardInterrupt):
                self.check()
            self.assertEqual(self.ms.come_to(self.ws, self.base), first)
            self.assertEqual(self.ms.come_to(self.ws, second), second)  # a passed run that is newer than what was kept
            self.assertEqual(self.check(first)[0], 0)
            self.assertEqual(self.ms.come_to(self.ws, self.base), second)
            refused = self.merge("", self.grown(5), "unsigned (#3)")
            self.merge(SIGNED.format("+1", "+1"), self.grown(6), "signed (#4)")
            for _ in range(2):  # control: refused, and refused again by the next run
                n, out = self.check(self.ms.come_to(self.ws, self.base))
                self.assertEqual(n, 1, out)
                self.assertIn(f"{refused} is on main without the Core lead's sign", out)
            self.assertEqual(self.ms.come_to(self.ws, self.base), second)

    def test_the_size_from_the_counted_files_is_the_whole_trees(self) -> None:
        sha = self.merge("", self.grown(2))
        trusted = self.ms.Trusted(self.ws, [sha])
        got = []
        for whole in (True, False):
            with tempfile.TemporaryDirectory() as t:
                tree, why = cap_delta.archived(self.ws, sha, t) if whole else trusted.counted_files(self.ws, sha, t)
                self.assertEqual((tree / "a/src/lib.rs").exists(), whole, why)
                got.append(cap_delta.tcb_counts(self.vla, tree))
        self.assertEqual(got[0], got[1])
        self.assertIsNotNone(got[0][0])

    def test_a_parent_is_measured_once_ever(self) -> None:
        with tempfile.TemporaryDirectory() as t, mock.patch.dict(os.environ, {"CORAL_CAP_DELTA_CACHE": t}), \
                mock.patch.object(cap_delta, "tcb_counts_at", wraps=cap_delta.tcb_counts_at) as measured:
            first = self.merge(SIGNED.format("+1", "+1"), self.grown(1), "first (#1)")
            self.assertEqual(self.check()[0], 0)
            self.assertEqual(measured.call_count, 2)
            self.merge("", {"a/src/lib.rs": fns(29, "a")}, "nothing trusted (#2)")
            self.merge("", self.grown(3), "unsigned (#3)")  # the next run: its parent has the first run's trusted code
            n, out = self.check(first)
            self.assertEqual((n, measured.call_count), (1, 3), out)  # control: the kept size still refuses the growth
            self.assertIn(SIGNED.format("+2", "+2"), out)

    def test_a_shallow_checkout_fetches_the_signed_commits_once(self) -> None:
        for i in range(5):  # more history than the range's own fetch asks for (depth 3 here): the checkout stays shallow
            self.base = self.commit(f"before {i}")

        def signed(branch: str, text: str) -> str:
            self.git("checkout", "-q", "-b", branch)
            self.write(self.ROW, text)
            head = self.commit("the pull request's head")
            self.git("checkout", "-q", "main")
            self.merge(f"Core lead: a NARROWER, signed at {head}", {self.ROW: text})
            return head
        head, second = signed("pr", "| `a` | premise A, narrower. |\n"), signed("pr2", "| `a` | premise A, narrower still. |\n")
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(["git", "clone", "-q", "--depth=1", f"file://{self.repo}", t], check=True)
            with mock.patch.object(self.ms, "DEPTHS", (0, 3)):
                depth = self.ms.have_range(Path(t) / "ws", self.base)
            with mock.patch.object(self.ms.trust_sign, "git", wraps=self.ms.trust_sign.git) as ran:
                n, lines = self.ms.check(Path(t) / "ws", self.vla, self.base, lambda _, sha: (self.bodies[sha], "its message"), depth)
            self.assertEqual(n, 0, lines)
            fetched = [c.args[1:] for c in ran.call_args_list if c.args[1] == "fetch"]
            self.assertEqual(len(fetched), 1, fetched)
            self.assertLessEqual({head, second}, set(fetched[0]))


class PoolBody(unittest.TestCase):
    """read_pr_body on a build-pool host (no gh, no token): not a failed read. With the body run.sh exported it reads
    that copy; without one it says so in one line (cap_delta.NO_CREDENTIALS), and the bar's DISCLOSE line keeps its
    `DISCLOSE: tcb-growth ` form."""

    def read(self, **env: str):
        from unittest import mock
        clean = {k: v for k, v in os.environ.items() if k not in ("GH_TOKEN", "GITHUB_TOKEN", "CORAL_PR_BODY")}
        with mock.patch.dict(os.environ, {**clean, "CORAL_PR": "123", **env}, clear=True), \
                mock.patch.object(cap_delta.shutil, "which", return_value=None):
            return cap_delta.read_pr_body()

    def test_no_credentials_and_no_body_says_so_in_one_line(self):
        body, source = self.read()
        self.assertIsNone(body)
        self.assertEqual(source, cap_delta.NO_CREDENTIALS)
        ok, lines = cap_delta.growth_verdict({"non_test": 10, "total": 10}, {"non_test": 13, "total": 13}, body, source)
        self.assertFalse(ok)
        text = "\n".join(lines)
        self.assertIn("PR body not read on the pool: sign lines are not checked here", text)
        self.assertNotIn("cannot be read", text)
        self.assertNotIn("neither gh nor", text)

    def test_the_exported_body_is_read_without_a_failed_live_read(self):  # control: sign lines still checked
        body, source = self.read(CORAL_PR_BODY="tcb-growth: +3 non-test / +3 total, signed: Core lead")
        self.assertEqual(body, "tcb-growth: +3 non-test / +3 total, signed: Core lead")
        self.assertIn("no live read without credentials", source)
        self.assertNotIn("failed", source)
        ok, _ = cap_delta.growth_verdict({"non_test": 10, "total": 10}, {"non_test": 13, "total": 13}, body, source)
        self.assertTrue(ok)


class NotHere(unittest.TestCase):
    """A host can say that the check runs elsewhere (cap_delta.not_here)."""

    def test_the_hosts_file_refuses_the_run_and_says_where_it_runs(self) -> None:
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ):
            os.environ.pop("CORAL_HEAVY_HERE", None)
            mark = Path(d) / "no-heavy-tools"
            self.assertEqual(cap_delta.not_here(mark), "")
            mark.write_text("use the pool: run.sh\n", encoding="utf-8")
            self.assertEqual(cap_delta.not_here(mark), "use the pool: run.sh")
            with mock.patch.object(cap_delta.os, "getuid", return_value=os.getuid() + 1):
                self.assertEqual(cap_delta.not_here(mark), "" if os.getuid() else "use the pool: run.sh")  # another user's file says nothing
            os.environ["CORAL_HEAVY_HERE"] = "1"
            self.assertEqual(cap_delta.not_here(mark), "")

    def test_main_stops_before_the_first_run(self) -> None:
        with mock.patch.object(cap_delta, "not_here", return_value="use the pool"), mock.patch.object(cap_delta, "run_vla") as run, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(cap_delta.main(["--vla", "x", "--workspace", "."]), 2)
        run.assert_not_called()
        self.assertIn("not run on this host: use the pool", err.getvalue())
        with mock.patch.object(cap_delta, "not_here", return_value="use the pool"), mock.patch.object(cap_delta, "changed_main", return_value=0) as few:
            self.assertEqual(cap_delta.main(["--vla", "x", "--workspace", ".", "--changed", "a.rs"]), 0)  # the push hook's light form runs
        few.assert_called_once()


class InventoryOfTheTests(Repo):
    """`--tcb-crates --inventory tcb-test-inventory`: what is believed in tests alone is counted apart, and is no part of the trusted code's size."""

    def counted(self, *more: str) -> dict:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cap_delta.main(["--vla", self.vla, "--workspace", str(self.ws), "--tcb-crates", *more]), 0)
        return json.loads(out.getvalue())

    def test_each_list_counts_its_own(self) -> None:
        self.write("verus-lint.toml", CONFIG + '\n[ast.rules.tcb-test-inventory]\nkind = "tcb_boundary"\ninclude = ["b/**"]\ntests = true\nloc = { count = "code" }\n')
        self.assertEqual(self.counted()["crates"], {"tcb/t": {"non_test": 12, "total": 16}})
        self.assertEqual(self.counted("--inventory", cap_delta.TEST_RULE)["crates"], {"b": {"non_test": 38, "total": 38}})

    def test_a_list_that_is_not_there_is_an_error(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(cap_delta.main(["--vla", self.vla, "--workspace", str(self.ws), "--tcb-crates", "--inventory", cap_delta.TEST_RULE]), 2)
        self.assertIn("no rule instance tcb-test-inventory", err.getvalue())


class TcbCrates(unittest.TestCase):
    """tcb_crates (`cap_delta.py --tcb-crates`, read by `cargo coral tcb`): the per-crate counts in verus-lint's size
    findings, refused when they are missing or do not sum to the totals."""

    HELP = "shrink the trusted code (per crate: core/tcb/a: 30 lines, 20 non-test; std/b: 5 lines, 5 non-test)"

    def found(self, non_test: int = 25, total: int = 35, help_text: str = HELP) -> list[dict]:
        return [{"rule": "tcb-inventory", "message": f"the trusted code has {non_test} non-test lines (cap 0)",
                 "help": help_text},
                {"rule": "tcb-inventory", "message": f"the trusted code has {total} lines, tests included (cap 0)",
                 "help": help_text}]

    def test_reads_each_crate(self) -> None:
        crates, why = cap_delta.tcb_crates(self.found())
        self.assertEqual(crates, {"core/tcb/a": {"non_test": 20, "total": 30}, "std/b": {"non_test": 5, "total": 5}},
                         why)

    def test_refuses_counts_that_do_not_sum(self) -> None:
        crates, why = cap_delta.tcb_crates(self.found(non_test=26))
        self.assertIsNone(crates)
        self.assertIn("do not sum", why)

    def test_refuses_a_missing_list(self) -> None:
        crates, why = cap_delta.tcb_crates(self.found(help_text="shrink the trusted code"))
        self.assertIsNone(crates)
        self.assertIn("0 distinct per-crate lists", why)

    def test_refuses_an_entry_it_cannot_read(self) -> None:
        bad = "x (per crate: core/tcb/a: 30 lines; std/b: 5 lines, 5 non-test)"
        crates, why = cap_delta.tcb_crates(self.found(help_text=bad))
        self.assertIsNone(crates)
        self.assertIn("cannot read the per-crate entry", why)


class SizeByPart(Repo):
    """The trusted code's size by part, printed by --tcb-size and held in no file. The base has 12 lines, all in tcb/t."""

    def size(self) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = cap_delta.main(["--vla", self.vla, "--workspace", str(self.ws), "--tcb-size"])
        return rc, out.getvalue()

    def test_prints_each_part_and_the_sum(self) -> None:
        with mock.patch.object(cap_delta, "TCB_PARTS", (("Texts", ("tcb/",)), ("Other", ()))):
            rc, out = self.size()
        self.assertEqual(rc, 0, out)
        for row in ("| Texts | 12 |", "| Other | 0 |", "| All of it | 12 |"):
            self.assertIn(row, out)

    def test_a_crate_that_no_part_names_is_in_the_last(self) -> None:
        with mock.patch.object(cap_delta, "TCB_PARTS", (("Texts", ("std/",)), ("Other", ()))):
            rc, out = self.size()
        self.assertEqual(rc, 0, out)
        self.assertIn("| Other | 12 |", out)

    def test_every_part_on_main_has_code(self) -> None:
        found, why = cap_delta.tcb_findings(self.vla, WS)
        self.assertIsNotNone(found, why)
        crates, why = cap_delta.tcb_crates(found)
        self.assertIsNotNone(crates, why)
        self.assertGreater(min(cap_delta.tcb_parts(crates).values()), 0)


if __name__ == "__main__":
    unittest.main()
