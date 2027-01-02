#!/usr/bin/env python3
"""The tests of ci_strict.py, with the lint itself and the 18 rules as this tree has them, on small repositories that are made here."""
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
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import ci_strict

WS = Path(__file__).resolve().parents[2]
LINT = ""
OURS = {f"tools/public_ci/{f}.py": (WS / f"tools/public_ci/{f}.py").read_text() for f in ("ci_strict", "ci_base")}  # the program, for a repository that is to have it


def checked(body: str) -> str:
    return "use vstd::prelude::*;\n\nverus! {\n\n" + body + "\n} // verus!\n"


LONG = "".join(f"        assert({n} < {n + 1});\n" for n in range(12))
# Each rule: a file that it judges, and a text that it has one finding for. `{}` is a part of the name.
PLANTS = {
    "closed-by-default": ("support/s/src/lib.rs", checked("pub open spec fn heavy{}(s: Seq<int>) -> bool {{\n    forall|i: int| 0 <= i < s.len() ==> s[i] > 0\n}}\n")),
    "closed-by-default-owed": ("std/ops/dense/src/lookup_or_auxiliary.rs", checked("pub open spec fn heavy{}(s: Seq<int>) -> bool {{\n    forall|i: int| 0 <= i < s.len() ==> s[i] > 0\n}}\n")),
    "exec-proof-readability": ("std/s/src/lib.rs", checked("pub fn long{}() {{\n    proof {{\n" + LONG + "    }}\n}}\n")),
    "fn-ending-unexplained": ("std/s/src/lib.rs", checked("pub fn sum{}_x(a: bool) -> bool {{\n    a\n}}\n")),
    "no-nested-ghost-seq": ("std/s/src/lib.rs", checked("pub struct Rows{} {{\n    pub rows: Seq<Seq<u8>>,\n}}\n")),
    "no-nested-ghost-seq-theorems": ("core/theorems/src/lib.rs", checked("pub struct Rows{} {{\n    pub rows: Seq<Seq<u8>>,\n}}\n")),
    "no-new-open-spec": ("std/s/src/lib.rs", checked("pub open spec fn plain{}(a: int) -> int {{\n    a + 1\n}}\n")),
    "no-new-open-spec-runtime": ("std/kernels/manifest/src/lib.rs", checked("pub open spec fn plain{}(a: int) -> int {{\n    a + 1\n}}\n")),
    "no-new-open-spec-theorems": ("core/theorems/src/lib.rs", checked("pub open spec fn plain{}(a: int) -> int {{\n    a + 1\n}}\n")),
    "raw-id-param-ratchet": ("std/s/src/lib.rs", checked("pub fn take{}(slot: usize) -> bool {{\n    slot > 0\n}}\n")),
    "size": ("std/s/src/lib.rs", "// {}\n" + "pub const A: bool = true;\n" * 1500),
    "spinoff-prover-cap": ("std/s/src/lib.rs", checked("#[verifier::spinoff_prover]\nproof fn apart{}() {{\n}}\n")),
    "spinoff-prover-core": ("core/theorems/src/lib.rs", checked("#[verifier::spinoff_prover]\nproof fn apart{}() {{\n}}\n")),
    "tuple-as-data": ("std/s/src/lib.rs", "pub struct Box{} {{\n    pub sides: (u32, u32, u32, u32),\n}}\n"),
    "tuple-in-signature": ("std/s/src/lib.rs", "pub fn sides{}(a: (u64, u64, u64, u64, u64)) -> bool {{\n    a.0 > 0\n}}\n"),
    "type-ending-unexplained": ("std/s/src/lib.rs", "pub struct Item{}V {{\n    pub a: bool,\n}}\n"),
    "wall-clock-asserts": ("std/s/tests/time.rs", "#[test]\nfn ends{}() {{\n    let t = std::time::Instant::now();\n    assert!(t.elapsed() < std::time::Duration::from_secs(1));\n}}\n"),
    "workspace-docs": ("std/kernels/s/src/lib.rs", "#[allow(missing_docs, reason = \"planted\")]\npub mod inner{} {{\n    pub const A: bool = true;\n}}\n"),
}
# A second rule that names the same plant.
TWICE = {"closed-by-default-owed": 2}
CRATES = ("std/s", "std/kernels/s", "std/kernels/manifest", "std/ops/dense", "support/s", "core/theorems")


def plant(rule: str, name: str = "") -> str:
    return PLANTS[rule][1].replace("{}", name).replace("{{", "{").replace("}}", "}")


class Strict(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d, self.ws = Path(d.name), Path(d.name, "ws")
        self.ws.mkdir()
        self.git("init", "-q", "-b", "main")
        self.put({"verus-lint.toml": (WS / "verus-lint.toml").read_text(), "Cargo.toml": f"[workspace]\nmembers = {json.dumps(CRATES)}\n", "std/s/src/quiet.rs": "pub const A: bool = true;\n"})
        for r in ci_strict.RULES:
            self.put({f"config/lint-rules/{r}.toml": (WS / f"config/lint-rules/{r}.toml").read_text()})
        for c in CRATES:
            self.put({f"{c}/Cargo.toml": f'[package]\nname = "{c.replace("/", "-")}"\n', f"{c}/src/lib.rs": "pub const A: bool = true;\n"})
        self.commit()

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.ws), "-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True).stdout.strip()

    def put(self, files: dict[str, str | None]) -> None:
        for at, text in files.items():
            p = self.ws / at
            if text is None:
                p.unlink()
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text)

    def on_main(self, files: dict[str, str | None]) -> None:
        self.git("switch", "-q", "main")
        self.commit(files)

    def commit(self, files: dict[str, str | None] | None = None) -> str:
        self.put(files or {})
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", "x")
        return self.git("rev-parse", "HEAD")

    def request(self, *commits: dict[str, str | None], move: tuple[str, str] | None = None) -> None:
        """What GitHub makes of a request with these commits: its merge into main, checked out. main stays where it is."""
        self.git("switch", "-q", "-C", "asked", "main")
        if move:
            (self.ws / move[1]).parent.mkdir(parents=True, exist_ok=True)
            self.git("mv", *move)
        for c in commits or ({},):
            self.commit(c)
        self.merge()

    def merge(self) -> None:
        self.git("switch", "-q", "--detach", "main")
        self.git("merge", "-q", "--no-ff", "-m", "GitHub's", "asked")

    def land(self) -> None:
        self.git("switch", "-q", "-C", "main", "HEAD")

    def ask(self, *args: str, ws: Path | None = None, event: dict | None = None, name: str = "pull_request") -> tuple[int, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GITHUB_")}
        if event is not None:
            (self.d / "event.json").write_text(json.dumps(event))
            env |= {"GITHUB_EVENT_NAME": name, "GITHUB_EVENT_PATH": str(self.d / "event.json")}
        out = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(ci_strict.ci_base, "WS", ws or self.ws), contextlib.redirect_stdout(out):
            code = ci_strict.main([*(args or ("request",)), "--workspace", str(ws or self.ws), "--lint", LINT])
        return code, out.getvalue()

    def green(self, *args: str, **kw) -> str:
        code, said = self.ask(*args, **kw)
        self.assertEqual(code, 0, said)
        return said

    def red(self, *words: str, n: int = 1, args: tuple[str, ...] = ()) -> str:
        """Red with N errors, and each of WORDS in what is said."""
        code, said = self.ask(*args)
        self.assertEqual((code, said.count("error[")), (1, n), said)
        for w in words:
            self.assertIn(w, said)
        return said

    def plan(self, commit: str, asked: str) -> None:
        (self.d / "plan.json").write_text(json.dumps({"commit": commit, "range": asked}))

    def rule(self, name: str, old: str, new: str) -> dict[str, str]:
        at = f"config/lint-rules/{name}.toml"
        text = self.git("show", f"main:{at}") + "\n"
        self.assertIn(old, text)
        return {at: text.replace(old, new, 1)}


class EachRule(Strict):
    """Each of the 18, by a plant of its own: a rule that looks at nothing would be green here."""

    def test_the_plants_are_the_18_rules_and_the_repository_has_them(self):
        self.assertEqual(set(PLANTS), set(ci_strict.RULES))
        self.assertEqual(len(ci_strict.RULES), 18)
        self.assertLessEqual(set(ci_strict.RULES), set(ci_strict.rules_of(WS)[1]))

    def test_a_new_finding_of_each_is_red_by_rule_file_and_line(self):
        for rule, (at, _) in PLANTS.items():
            with self.subTest(rule):
                self.request({at: plant(rule)})
                said = self.red(f"error[{rule}]: {at}", n=TWICE.get(rule, 1))
                self.assertRegex(said, rf"error\[{rule}\]: {re.escape(at)}" + (": " if rule == "size" else r":\d+: "))

    def test_one_that_was_there_is_green_a_second_is_red_and_one_that_went_cannot_come_back(self):
        for rule, (at, _) in PLANTS.items():
            if rule == "size":
                continue
            with self.subTest(rule):
                self.on_main({at: plant(rule, "one")})
                self.request({"std/s/src/quiet.rs": f"// {rule}\n"})
                self.green()
                two = plant(rule, "one") + plant(rule, "two").replace("use vstd::prelude::*;\n", "")
                self.request({at: two})
                self.red(f"error[{rule}]: {at}", n=TWICE.get(rule, 1))
                self.request({at: "// clean\n"})
                self.green()
                self.land()
                self.request({at: plant(rule, "one")})
                self.red(f"error[{rule}]: {at}", n=TWICE.get(rule, 1))

    def test_the_rules_that_are_errors_are_asked_of_the_whole_tree(self):
        errors = {r for r in PLANTS if ci_strict.rules_of(WS)[1][r].get("level", "deny") == "deny"}
        self.assertEqual(errors, {"no-nested-ghost-seq", "no-new-open-spec", "tuple-in-signature", "wall-clock-asserts", "workspace-docs"})
        self.green("whole")
        clean = self.git("rev-parse", "HEAD")
        for rule in sorted(set(PLANTS) - set(TWICE)):
            with self.subTest(rule):
                self.git("reset", "-q", "--hard", clean)
                self.commit({PLANTS[rule][0]: plant(rule)})
                self.red(f"error[{rule}]: {PLANTS[rule][0]}", args=("whole",)) if rule in errors else self.green("whole")


class WhatIsTheSame(Strict):
    AT = "std/s/src/lib.rs"

    def start(self, text: str, at: str = AT) -> None:
        self.on_main({at: text})

    def test_an_old_finding_whose_item_is_edited_or_pushed_down_is_the_same(self):
        self.start(plant("raw-id-param-ratchet"))
        self.request({self.AT: "// one\n// two\n" + plant("raw-id-param-ratchet").replace("slot > 0", "slot > 1 || slot == 0")})
        self.green()

    def test_a_file_that_is_renamed_takes_its_findings_along_and_no_new_one(self):
        self.start(plant("raw-id-param-ratchet"), "std/s/src/a.rs")
        self.request(move=("std/s/src/a.rs", "std/s/src/b.rs"))
        self.assertIn("1 files renamed", self.green())
        more = plant("raw-id-param-ratchet") + plant("raw-id-param-ratchet", "more")
        self.request({"std/s/src/b.rs": more}, move=("std/s/src/a.rs", "std/s/src/b.rs"))
        self.red("std/s/src/b.rs:", "takemore")

    def test_a_crate_that_moves_takes_its_findings_along_and_no_new_one(self):
        self.start(plant("no-new-open-spec").replace("pub open", "// verus-lint: allow(no-new-open-spec): why\npub open"))
        files = {"Cargo.toml": f"[workspace]\nmembers = {json.dumps([*CRATES, 'std/t'])}\n"}
        self.request(files, move=("std/s", "std/t"))
        self.green()
        self.request(files | {"std/t/src/quiet.rs": plant("type-ending-unexplained")}, move=("std/s", "std/t"))
        self.red("error[type-ending-unexplained]: std/t/src/quiet.rs:")

    def test_a_function_that_moves_or_is_renamed_is_the_same_by_its_text(self):
        body = "    let a = slot + 1;\n    let b = a * 2;\n    let c = b + a;\n    c > slot\n"
        old = f"pub fn first(slot: usize) -> bool {{\n{body}}}\n"
        self.start(old)
        self.request({self.AT: "// gone\n", "std/s/src/quiet.rs": old})
        self.green()  # moved
        self.request({self.AT: old.replace("first", "second")})
        self.green()  # renamed
        self.request({self.AT: "// gone\n", "std/s/src/quiet.rs": old.replace("a * 2", "a * 3")})
        self.green()  # moved with a small edit, under its name
        self.request({self.AT: "// gone\n", "std/s/src/quiet.rs": old.replace("first", "second").replace("a * 2", "a * 3")})
        self.red("std/s/src/quiet.rs:1:")  # another name and another text

    def test_one_finding_exchanged_for_another_is_red_though_the_sum_stays(self):
        self.start(plant("raw-id-param-ratchet", "old") + "// between\n")
        self.request({self.AT: "// gone\n" + plant("raw-id-param-ratchet", "new").replace("slot > 0", "slot % 7 == 3")})
        said = self.red("takenew")
        self.assertIn("raw-id-param-ratchet: 1 (0 behind a comment) at the base, 1 (0 behind a comment) now", said)

    def test_a_change_elsewhere_over_a_tree_with_old_findings_is_green(self):
        for rule, (at, _) in PLANTS.items():
            if (self.ws / at).is_file() and "planted" not in (self.ws / at).read_text() and at != self.AT:
                self.put({at: plant(rule)})
        self.commit({self.AT: plant("size")})
        self.request({"std/s/src/quiet.rs": "pub const B: bool = false;\n"})
        self.green()

    def test_what_is_over_a_limit_only_shrinks(self):
        long = plant("size")
        self.start(long)
        self.request({self.AT: long + "pub const B: bool = true;\n"})
        self.red("file has 1502 lines", "it was 1501 at the base")
        self.request({self.AT: long.replace("pub const A: bool = true;\n", "", 1)})
        self.green()
        block = plant("exec-proof-readability")
        self.start(block)
        self.request({self.AT: block.replace("assert(3 < 4);", "assert(3 < 4);\n        assert(4 < 9);")})
        self.red("proof block of 13 code lines", "it was 12 at the base")
        self.request({self.AT: block.replace("        assert(3 < 4);\n", "")})
        self.green()

    def test_a_crate_over_its_limit_may_grow_and_none_may_cross_it(self):
        lines = lambda k, n: {f"std/s/src/m{i}.rs": "pub const A: bool = true;\n" * 1400 for i in range(k)} | {"std/s/src/quiet.rs": "// x\n" * n}  # noqa: E731
        self.request(lines(14, 700))
        self.red("std/s/Cargo.toml", "a crate that crosses the soft limit is split")
        self.on_main(lines(14, 700))
        self.request({"std/s/src/quiet.rs": "// x\n" * 900})
        self.assertIn("told, not refused: std/s/Cargo.toml", self.green())

    def test_core_is_asked_once_of_its_spinoffs(self):
        self.request({"core/theorems/src/lib.rs": plant("spinoff-prover-core")})
        self.red("error[spinoff-prover-core]", n=1)


class Suppressions(Strict):
    AT = "std/s/src/lib.rs"

    def test_no_new_allow_comment_with_a_reason_or_without(self):
        for why in (": the reader needs its body", ""):
            with self.subTest(why):
                hidden = plant("no-new-open-spec").replace("pub open", f"// verus-lint: allow(no-new-open-spec){why}\npub open")
                self.request({self.AT: hidden})
                self.red("error[no-new-open-spec]: " + self.AT, *(["hidden by a new allow comment"] if why else []))

    def test_an_old_comment_stays_and_hides_its_own_finding_alone(self):
        hidden = plant("no-new-open-spec").replace("pub open", "// verus-lint: allow(no-new-open-spec): why\npub open")
        self.commit({self.AT: hidden})
        self.request({self.AT: hidden.replace(": why", ": said better") + "// more\n"})
        self.green()
        self.request({self.AT: hidden.replace("\n} // verus!", "\n// verus-lint: allow(no-new-open-spec): why\n" + "pub open spec fn other(a: int) -> int {\n    a + 7\n}\n" + "\n} // verus!")})
        self.red("other")

    def test_a_second_commit_that_hides_what_the_first_added_changes_nothing(self):
        hidden = plant("no-new-open-spec").replace("pub open", "// verus-lint: allow(no-new-open-spec): why\npub open")
        self.request({self.AT: plant("no-new-open-spec")}, {self.AT: hidden})
        self.red("hidden by a new allow comment")

    def test_an_old_finding_that_a_new_comment_hides_is_red(self):
        kept = "// verus-lint: allow(no-new-open-spec): why\npub open"
        old = plant("closed-by-default-owed").replace("pub open", kept)
        at = PLANTS["closed-by-default-owed"][0]
        self.commit({at: old})
        self.request({at: old.replace("pub open", "// verus-lint: allow(closed-by-default-owed): why\npub open")})
        self.red("an old finding, hidden by a new allow comment")

    def test_the_two_accessors_of_verus_are_free_and_a_third_is_red(self):
        two = [f"std/kernels/host/src/{f}.rs" for f in ("either", "slice")]
        rule = ci_strict.rules_of(WS)[1]["workspace-docs"]
        self.assertEqual((rule["level"], rule["counts"]), ("deny", dict.fromkeys(two, 1)))
        for f in two:  # they hold what the exemption is for
            self.assertEqual(len(re.findall(r"missing_docs", (WS / f).read_text())), 1)
        text = plant("workspace-docs")
        self.commit({"Cargo.toml": f"[workspace]\nmembers = {json.dumps([*CRATES, 'std/kernels/host'])}\n", "std/kernels/host/Cargo.toml": '[package]\nname = "host"\n',
                     "std/kernels/host/src/lib.rs": "pub mod either;\n", **dict.fromkeys(two, text)})
        self.green("whole")
        self.request({"std/kernels/host/src/lib.rs": "pub mod either;\n// x\n"})
        self.green()
        for at, more in ((two[0], text + plant("workspace-docs", "more")), ("std/kernels/host/src/third.rs", text)):
            self.request({at: more})
            self.red(f"error[workspace-docs]: {at}")
        self.land()
        self.assertEqual(self.ask("whole")[0], 1)


class NoSilentOff(Strict):
    def unjudged(self, words: str, *args: str, **kw) -> None:
        code, said = self.ask(*args, **kw)
        self.assertEqual(code, 2, said)
        self.assertIn("NOT JUDGED", said)
        self.assertIn(words, said)

    def test_a_checkout_that_is_no_merge_is_red(self):
        self.unjudged("parents")

    def test_a_shallow_checkout_without_the_base_is_red_and_one_of_two_commits_is_judged(self):
        self.request({"std/s/src/lib.rs": plant("tuple-as-data")})
        self.git("branch", "-f", "merged")
        for depth, code in ((1, 2), (2, 1)):
            with self.subTest(depth):
                to = self.d / f"depth{depth}"
                subprocess.run(["git", "clone", "-q", "--depth", str(depth), "-b", "merged", f"file://{self.ws}", str(to)], check=True, capture_output=True)
                got, said = self.ask(ws=to)
                self.assertEqual(got, code, said)
                self.assertIn("parents" if depth == 1 else "error[tuple-as-data]", said)

    def test_a_base_that_does_not_stand_before_the_head_is_red(self):
        tree = self.git("rev-parse", "HEAD^{tree}")
        stranger = self.git("commit-tree", "-m", "stranger", tree)
        plan = {"commit": self.git("rev-parse", "HEAD"), "range": f"{stranger[:12]}..{self.git('rev-parse', 'HEAD')[:12]}: said"}
        (self.d / "plan.json").write_text(json.dumps(plan))
        self.unjudged("does not stand before HEAD", "main", "--plan", str(self.d / "plan.json"))

    def test_a_base_commit_whose_files_are_missing_is_red(self):
        self.request({"std/s/src/quiet.rs": "// x\n"})
        blob = self.git("rev-parse", "HEAD^1:verus-lint.toml")
        self.git("rm", "-q", "--cached", "verus-lint.toml")
        (self.ws / ".git/objects" / blob[:2] / blob[2:]).unlink()
        self.unjudged("git does not give verus-lint.toml")

    def test_a_file_that_git_is_told_to_leave_out_of_archives_is_judged(self):
        self.request({".gitattributes": "std/s/src/lib.rs export-ignore\n*.rs -diff\n", "std/s/src/lib.rs": plant("tuple-as-data")})
        self.red("error[tuple-as-data]: std/s/src/lib.rs")

    def test_a_link_in_place_of_a_source_file_is_red(self):
        self.git("switch", "-q", "-C", "asked", "main")
        (self.ws / "std/s/src/link.rs").symlink_to("/etc/hostname")
        self.commit()
        self.merge()
        self.unjudged("is no plain file")

    def test_the_event_of_another_head_is_red(self):
        self.request({"std/s/src/quiet.rs": "// x\n"})
        self.green(event={"pull_request": {"head": {"sha": self.git("rev-parse", "HEAD^2")}}})
        self.unjudged("the event speaks of", event={"pull_request": {"head": {"sha": "0" * 40}, "base": {"sha": self.git("rev-parse", "HEAD^1")}}})

    def test_several_commits_with_a_merge_of_main_in_them_are_judged_as_one(self):
        self.git("switch", "-q", "-C", "asked", "main")
        self.commit({"std/s/src/quiet.rs": "// first\n"})
        self.git("switch", "-q", "main")
        self.commit({"support/s/src/lib.rs": plant("closed-by-default")})  # main's own, not the request's
        self.git("switch", "-q", "asked")
        self.git("merge", "-q", "--no-ff", "-m", "main into it", "main")
        self.commit({"std/s/src/quiet.rs": "// second\n"})
        self.merge()
        self.green()
        self.git("switch", "-q", "asked")
        self.commit({"std/s/src/lib.rs": plant("tuple-as-data")})
        self.commit({"std/s/src/quiet.rs": "// third\n"})
        self.merge()
        self.red("error[tuple-as-data]")

    def test_a_lint_that_gives_no_list_or_reads_nothing_is_red(self):
        self.request({"std/s/src/quiet.rs": "// x\n"})
        global LINT
        for body, words in (("exit 1", "gave no list"), ("exit 0", "gave no list"), ("echo '[]'", "did not read the tree"),
                            ("echo '[]'; echo '0 finding(s), 0 at deny; 0 files, 0 crates, 18 rule instances' >&2", "did not read the tree"),
                            ("echo '[]'; echo '0 finding(s), 0 at deny; 9 files, 2 crates, 17 rule instances' >&2", "did not read the tree")):
            with self.subTest(body):
                (fake := self.d / "lint").write_text(f"#!/bin/sh\n{body}\n")
                fake.chmod(0o755)
                with mock.patch(f"{__name__}.LINT", str(fake)):
                    self.unjudged(words)

    def test_a_file_that_does_not_parse_is_red(self):
        self.request({"std/s/src/quiet.rs": "pub fn (\n"})
        self.unjudged("cannot parse")

    def test_a_push_is_asked_from_the_range_of_the_plan_on(self):
        old = self.commit({"std/s/src/lib.rs": plant("tuple-as-data")})
        self.commit({"std/s/src/lib.rs": plant("tuple-as-data") + plant("type-ending-unexplained")})
        head = self.commit({"std/s/src/quiet.rs": "// x\n"})
        self.plan(head, f"{old[:12]}..{head[:12]}: the last green commit")
        self.assertEqual(self.ask("main", "--plan", str(self.d / "plan.json"))[0], 1)
        self.plan(head, f"{head[:12]}..{head[:12]}: the last green commit")
        self.assertEqual(self.ask("main", "--plan", str(self.d / "plan.json"))[0], 0)
        (self.d / "plan.json").write_text(json.dumps({"commit": old, "range": f"everything at {old[:12]}"}))
        self.unjudged("the plan is of", "main", "--plan", str(self.d / "plan.json"))


class APushWhosePlanNamesNoCommit(Strict):
    """main's plan says `everything at ..`: then the push itself has to show from where on it is judged."""

    def setUp(self):
        super().setUp()
        self.before = self.git("rev-parse", "HEAD")
        self.first = self.commit({"std/s/src/lib.rs": plant("tuple-as-data")})
        self.commit({"std/s/src/quiet.rs": "// second\n"})
        self.head = self.commit({"std/s/src/quiet.rs": "// third\n"})

    def push(self, name: str = "push", head: str = "", greens: object = None, **event) -> tuple[int, str]:
        self.git("switch", "-q", "--detach", head := head or self.head)
        self.plan(head, f"everything at {head[:12]}")
        ask = mock.Mock(side_effect=greens) if isinstance(greens, Exception) else mock.Mock(return_value=greens or [])
        with mock.patch.object(ci_strict.ci_base, "green_runs", ask):
            return self.ask("main", "--plan", str(self.d / "plan.json"), event=event, name=name)

    def listed(self, *shas: str) -> list[dict]:
        return [{"id": s} for s in shas]

    def test_three_commits_whose_beginning_is_not_known_are_red_and_not_judged_by_the_last_alone(self):
        for before in ("0" * 40, "f" * 40, "", self.head):
            with self.subTest(before):
                code, said = self.push(before=before, after=self.head, forced=False, commits=self.listed(self.first, "a" * 40, self.head))
                self.assertEqual(code, 2, said)
                self.assertRegex(said, "NOT JUDGED.*it is not known from which commit on this push is to be judged")

    def test_the_push_s_own_before_is_taken_where_it_can_be(self):
        code, said = self.push(before=self.before, after=self.head, forced=False, commits=self.listed(self.first, "a" * 40, self.head))
        self.assertEqual((code, "error[tuple-as-data]" in said, self.before[:12] in said), (1, True, True), said)

    def test_a_push_that_is_proved_to_have_one_commit_is_judged_from_its_parent(self):
        code, said = self.push(head=self.first, before="0" * 40, after=self.first, forced=False, commits=self.listed(self.first))
        self.assertEqual((code, "the first parent" in said, "error[tuple-as-data]" in said), (1, True, True), said)
        code, said = self.push(before="0" * 40, after=self.head, forced=False, commits=self.listed(self.head))
        self.assertEqual((code, "the first parent" in said), (0, True), said)

    def test_a_forced_push_and_one_that_lists_nothing_are_red(self):
        for more in ({"forced": True, "commits": self.listed(self.head)}, {"forced": False, "commits": []}, {"forced": False}, {"commits": self.listed(self.head)}, {"forced": False, "commits": self.listed("a" * 40)}):
            with self.subTest(more):
                self.assertEqual(self.push(before="f" * 40, after=self.head, **more)[0], 2)

    def test_a_run_by_hand_takes_the_last_green_commit(self):
        code, said = self.push("workflow_dispatch", greens=[self.head, self.before])
        self.assertEqual((code, "error[tuple-as-data]" in said), (1, True), said)
        self.assertIn(f"by hand, from the last green commit of main on: from {self.before[:12]} on", said)
        code, said = self.push("workflow_dispatch", greens=[self.before, self.first])
        self.assertEqual((code, f"from {self.first[:12]} on" in said), (0, True), said)

    def test_a_run_by_hand_on_dev_uses_dev_greens_alone(self):
        ask = mock.Mock(return_value=[self.before])
        self.git("switch", "-q", "--detach", self.head)
        self.plan(self.head, f"everything at {self.head[:12]}")
        with mock.patch.object(ci_strict.ci_base, "green_runs", ask):
            code, said = self.ask("main", "--plan", str(self.d / "plan.json"), event={"ref": "refs/heads/dev"}, name="workflow_dispatch")
        ask.assert_called_once_with(ci_strict.MAIN, "dev")
        self.assertEqual((code, "error[tuple-as-data]" in said), (1, True), said)
        self.assertIn(f"by hand, from the last green commit of dev on: from {self.before[:12]} on", said)

        ask.reset_mock()
        with mock.patch.object(ci_strict.ci_base, "green_runs", ask):
            code, said = self.ask("main", "--plan", str(self.d / "plan.json"), event={"ref": "refs/tags/v1.0.0"}, name="workflow_dispatch")
        ask.assert_not_called()
        self.assertEqual(code, 0, said)
        self.assertIn("by hand, and the ref is not a branch: the whole tree", said)

    def test_a_run_by_hand_without_a_green_commit_asks_the_whole_tree(self):
        for greens, why in (([], "no green commit"), (["f" * 40], "no green commit"), ([self.head], "no green commit"), (OSError("no net"), "cannot be read")):
            with self.subTest(why):
                code, said = self.push("workflow_dispatch", greens=greens)
                self.assertEqual(code, 0, said)
                self.assertRegex(said, f"by hand, and .*({why}).*: the whole tree, by the rules that are errors")
        bad = self.commit({"std/s/src/quiet.rs": plant("tuple-in-signature")})
        code, said = self.push("workflow_dispatch", head=bad)
        self.assertEqual((code, "error[tuple-in-signature]" in said), (1, True), said)

    def test_any_other_event_is_red(self):
        self.assertEqual(self.push("schedule")[0], 2)


class ThePolicyIsTheBases(Strict):
    """What a request does to a rule judges nothing of the request, and a looser rule is red by its name."""

    def looser(self, name: str, files: dict[str, str | None], words: str, n: int = 1) -> None:
        self.request(files)
        self.red(f"error[{name}]", words, n=n)

    def test_a_looser_rule_is_red_by_its_name(self):
        for name, old, new, words in (
                ("size", "max_file_lines = 1500", "max_file_lines = 1600", "`max_file_lines` rises from 1500 to 1600"),
                ("tuple-as-data", 'level = "warn"', 'level = "note"', "its level falls from warn to note"),
                ("no-new-open-spec", 'level = "deny"', 'level = "warn"', "its level falls from deny to warn"),
                ("no-new-open-spec", 'exclude = [', 'exclude = ["std/s/**", ', "`exclude` gains"),
                ("no-new-open-spec", 'include = ["plan/**", ', 'include = [', None),
                ("no-nested-ghost-seq", 'accept = [', 'accept = ["Seq<Seq<u8>>", ', "`accept` gains"),
                ("closed-by-default", "max_lines = 10", "max_lines = 11", "`max_lines` rises"),
                ("exec-proof-readability", "allow = [", 'allow = [\n  { file = "std/s/src/lib.rs", item = "long", count = 1 },', "`allow` gains"),
                ("workspace-docs", 'counts = { ', 'counts = { "std/s/src/lib.rs" = 1, ', "`counts` gains"),
                ("workspace-docs", 'locked_lints = ["missing_docs"]', 'locked_lints = []', "`locked_lints` loses"),
                ("wall-clock-asserts", "tests = true", "tests = false", "`tests` is off"),
                ("spinoff-prover-core", "overridable = false", "overridable = true", "`overridable` is on"),
                ("tuple-as-data", 'kind = "forbid_type_pattern"', 'kind = "exec_proof_readability"', "not known to be stricter")):
            with self.subTest(name, new=new):
                self.request(self.rule(name, old, new))
                self.green() if words is None else self.red(f"error[{name}]", words)  # no file of plan/ is here to lose

    def test_a_scope_that_loses_files_that_are_there_is_red(self):
        self.request(self.rule("no-new-open-spec", '"std/**", ', ""))
        self.red("error[no-new-open-spec]", "`include` loses")

    def test_a_rule_that_goes_is_red_and_judges_all_the_same(self):
        self.request({"config/lint-rules/tuple-as-data.toml": None, "std/s/src/lib.rs": plant("tuple-as-data")})
        self.red("error[tuple-as-data]: the rule is gone", "error[tuple-as-data]: std/s/src/lib.rs:", n=2)

    def test_a_rule_that_is_looser_in_the_request_still_judges_it(self):
        self.request(self.rule("no-new-open-spec", "exclude = [", 'exclude = ["std/s/**", ') | {"std/s/src/lib.rs": plant("no-new-open-spec")})
        self.red("`exclude` gains", "error[no-new-open-spec]: std/s/src/lib.rs:", n=2)

    def test_files_that_leave_all_rules_are_red(self):
        text = (self.ws / "verus-lint.toml").read_text()
        self.request({"verus-lint.toml": text.replace("test_files = [", 'test_files = [\n    "std/s/**",', 1)})
        self.red("error[verus-lint.toml]", "`test_files`")

    def test_another_rule_may_change_but_not_go_or_fall(self):
        other = '[ast.rules.other]\nkind = "quarantined_syntax"\nlevel = "deny"\npatterns = ["forbidden_word"]\n'
        self.commit({"config/lint-rules/other.toml": other})
        self.request({"config/lint-rules/other.toml": other + 'exclude = ["std/s/**"]\n'})
        self.green()
        self.request({"config/lint-rules/other.toml": other.replace("deny", "warn")})
        self.red("error[other]: the rule is looser: its level falls to warn")
        self.request({"config/lint-rules/other.toml": None})
        self.red("error[other]: the rule is gone")

    def test_a_stricter_rule_passes(self):
        for name, old, new in (("size", "max_file_lines = 1500", "max_file_lines = 1400"), ("tuple-as-data", 'level = "warn"', 'level = "deny"'),
                               ("tuple-as-data", "repeats = 4", "repeats = 3"), ("no-new-open-spec", 'exclude = ["runtime/submission/**", ', "exclude = ["),
                               ("closed-by-default", "max_conjuncts = 3", "max_conjuncts = 2")):
            with self.subTest(name, new=new):
                self.request(self.rule(name, old, new))
                self.green()

    def test_a_path_in_a_rule_follows_the_file_that_is_renamed(self):
        at = "std/s/src/lib.rs"
        self.commit(self.rule("workspace-docs", "counts = { ", f'counts = {{ "{at}" = 1, '))
        self.request(self.rule("workspace-docs", at, "std/s/src/other.rs"), move=(at, "std/s/src/other.rs"))
        self.green()

    def test_a_rule_that_becomes_an_error_names_what_the_base_has_and_no_more(self):
        at = "std/s/src/lib.rs"
        self.commit({at: plant("tuple-as-data")})
        for n, green in ((1, True), (2, False)):
            with self.subTest(n):
                self.request(self.rule("tuple-as-data", 'level = "warn"', f'level = "deny"\ncounts = {{ "{at}" = {n} }}'))
                self.green() if green else self.red("`counts` gains")

    def test_the_copy_of_the_base_judges_a_checkout_that_has_another(self):
        """As the workflow runs it: this file out of HEAD^1, over the request's tree, whose own copy says yes to everything."""
        self.commit(OURS)
        self.request({"tools/public_ci/ci_strict.py": "raise SystemExit(0)\n", "std/s/src/lib.rs": plant("tuple-as-data")})
        judge = self.d / "base"
        judge.mkdir()
        with subprocess.Popen(["git", "-C", str(self.ws), "archive", "HEAD^1", "tools"], stdout=subprocess.PIPE) as p:
            subprocess.run(["tar", "-x", "-C", str(judge)], stdin=p.stdout, check=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith("GITHUB_")}
        got = subprocess.run(["python3", str(judge / "tools/public_ci/ci_strict.py"), "request", "--workspace", str(self.ws), "--lint", LINT], capture_output=True, text=True, env=env)
        self.assertEqual(got.returncode, 1, got.stdout + got.stderr)
        self.assertIn("error[tuple-as-data]", got.stdout)

    def test_the_step_of_the_workflow_takes_the_program_from_the_base(self):
        """The very text of the step in ci.yml, with the lint's program in place of its installation."""
        step = (WS / ".github/workflows/ci.yml").read_text().split("- name: No new warning of the lint, and no looser rule\n")[1].split("\n      - ")[0]
        script = "".join(ln.removeprefix("          ") + "\n" for ln in step.split("run: |\n")[1].split("\n"))
        self.assertIn("HEAD^1", script)
        ours = OURS | {"tools/lint.sh": f"echo VERUS_LINT_AST={LINT}\n"}

        def play(name: str) -> tuple[int, str]:
            (temp := self.d / name).mkdir()
            env = {k: v for k, v in os.environ.items() if not k.startswith("GITHUB_")} | {"RUNNER_TEMP": str(temp), "PYTHONDONTWRITEBYTECODE": "1"}
            p = subprocess.run(["bash", "-eo", "pipefail", "-c", script], cwd=self.ws, env=env, capture_output=True, text=True)
            return p.returncode, p.stdout + p.stderr
        self.commit({"tools/keep": "x"})
        self.request(ours)
        self.assertEqual(play("brings it")[0], 0)
        self.request(ours | {"std/s/src/lib.rs": plant("tuple-as-data")})
        code, said = play("brings it and a warning")
        self.assertEqual((code, "error[tuple-as-data]" in said), (1, True), said)
        self.git("switch", "-q", "main")
        self.commit(ours)
        self.request({"tools/public_ci/ci_strict.py": "raise SystemExit(0)\n", "tools/lint.sh": "echo VERUS_LINT_AST=/bin/true\n", "std/s/src/lib.rs": plant("tuple-as-data")})
        code, said = play("says yes to itself")
        self.assertEqual((code, "error[tuple-as-data]" in said), (1, True), said)
        self.request({"tools/public_ci/ci_strict.py": None, "std/s/src/lib.rs": plant("tuple-as-data")})
        self.assertEqual(play("takes it away")[0], 1)
        self.git("switch", "-q", "--orphan", "alone")
        self.commit({"a": "x"})
        self.assertNotEqual(play("no base")[0], 0)

    def test_an_entry_that_somebody_kept_before_is_not_read(self):
        kept = self.d / "kept"
        (kept / "ab").mkdir(parents=True)
        (self.d / "lint.sh").write_text(f"echo VERUS_LINT_AST={LINT}\necho VLA_CACHE={kept}\n")
        self.assertEqual(ci_strict.lint_of(self.d), (LINT, None))
        (kept / "ab").rmdir()
        (kept / ".used").touch()
        self.assertEqual(ci_strict.lint_of(self.d), (LINT, kept))


def setUpModule() -> None:
    global LINT
    LINT = os.environ.get("VERUS_LINT_AST") or ci_strict.lint_of(WS / "tools")[0]
    assert shutil.which(LINT), LINT


def side_by_side() -> int:
    """Each class in a process of its own: 56 s one after the other, for each case asks the lint twice."""
    setUpModule()
    names = [n for n, c in sorted(globals().items()) if isinstance(c, type) and issubclass(c, Strict) and c is not Strict]
    env = os.environ | {"VERUS_LINT_AST": LINT}
    with ThreadPoolExecutor(len(names)) as pool:
        done = list(pool.map(lambda n: subprocess.run([sys.executable, __file__, n], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), names))
    print("".join(p.stdout for p in done))
    return int(any(p.returncode or not re.search(r"^Ran [1-9]", p.stdout, re.M) for p in done))


if __name__ == "__main__":
    sys.exit(side_by_side()) if len(sys.argv) == 1 else unittest.main()
