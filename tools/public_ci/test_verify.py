#!/usr/bin/env python3
"""verify_plan.py takes no crate too few, verify_prove.py counts no crate that Verus did not prove, and verify_verdict.py is green for nothing else. Each way to go wrong has a planted case."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_plan as plans  # noqa: E402
import verify_prove as proves  # noqa: E402
import verify_verdict as verdicts  # noqa: E402


class Small(unittest.TestCase):
    """A workspace of a few crates: `top` stands on `mid`, `mid` on `low`; `side` stands alone; `plain` has no proof and stands on `side`; `testing` uses `low` in its tests alone."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.ws = Path(d.name).resolve()
        self.pkgs: list[dict] = []
        self.crate("low", "core/low")
        self.crate("mid", "core/mid", on=["low"])
        self.crate("top", "std/top", on=["mid"], strict=True)
        self.crate("side", "std/side")
        self.crate("plain", "server/plain", on=["side"], verify=False)
        self.crate("testing", "std/testing", on=["low"], kind="dev")
        self.crate("coral-sdk", "sdk", on=["mid"], verify=False)
        self.crate("coral-std", "std", on=["side"], verify=False)
        self.write("tests/external/Cargo.toml", "[workspace]\nmembers = []\n[workspace.dependencies]\nshared = { path = 'CORAL_ROOT/std/side' }\n")
        self.write("tests/external/user/Cargo.toml", "[package]\nname = 'user'\n[package.metadata.verus]\nverify = true\n[dependencies]\nlib = { path = '../lib' }\n")
        self.write("tests/external/lib/Cargo.toml", "[package]\nname = 'lib'\n[dependencies]\ncoral = { package = 'coral-sdk', path = 'CORAL_ROOT/sdk' }\n")
        self.write("tests/external/alone/Cargo.toml", "[package]\nname = 'alone'\n[package.metadata.verus]\nverify = true\n[dependencies]\nshared.workspace = true\n")

    def write(self, at: str, text: str = "") -> None:
        (self.ws / at).parent.mkdir(parents=True, exist_ok=True)
        (self.ws / at).write_text(text)

    def crate(self, name, at, on=(), verify=True, strict=False, kind=None, text="", targets=None, reads=()):
        self.write(f"{at}/Cargo.toml")
        self.write(f"{at}/src/lib.rs", text)
        self.pkgs.append({"name": name, "manifest_path": str(self.ws / at / "Cargo.toml"),
                          "dependencies": [{"name": d, "path": "x", "kind": kind} for d in on] + [{"name": "vstd", "kind": None}],
                          "targets": targets or [{"kind": ["lib"], "src_path": str(self.ws / at / "src/lib.rs")}],
                          "metadata": {"verus": {"verify": verify}, "coral": {**({"check-api-safety": True} if strict else {}), "reads": list(reads)}}})

    def asks(self, *paths: str) -> dict:
        self.tree = plans.Tree(self.ws, {"packages": self.pkgs})
        return plans.reached(self.tree, list(paths))

    def takes(self, paths, crates, outside=()):
        got = self.asks(*([paths] if isinstance(paths, str) else paths))
        self.assertNotIn("every", got)
        self.assertEqual((got["crates"], got["outside"]), (set(crates), set(outside)), got["why"])

    def every(self, words: str, *paths: str):
        self.assertIn(words, self.asks(*paths).get("every", "not every crate"))

    def test_a_crate_and_all_that_stand_on_it(self):
        self.takes("core/low/src/lib.rs", ["low", "mid", "top"], ["user"])
        self.takes("std/top/src/new/file.rs", ["top"])
        self.takes("std/side/src/lib.rs", ["side"], ["alone"])
        self.takes(["std/top/src/lib.rs", "std/side/src/lib.rs"], ["top", "side"], ["alone"])

    def test_a_file_that_is_gone_or_moved_counts_at_both_places(self):
        self.takes(["core/mid/src/gone.rs", "std/side/src/here.rs"], ["mid", "top", "side"], ["user", "alone"])

    def test_every_crate_where_nothing_is_known(self):
        for p in ("Cargo.toml", "outside.lock", "rust-toolchain.toml", "strata.toml", "tools/lint.sh", "tools/test_x.py", ".github/workflows/verify.yml", ".github/actions/setup/action.yml",
                  "config/layers/x.toml", "core/gone/src/lib.rs", "core/file.rs", "newfile", "docs/x.py", "a.md/x.rs"):
            with self.subTest(p):
                self.every("is in no crate", "README.md", "std/side/src/lib.rs", p)
        self.every("is a manifest", "std/side/Cargo.toml")

    def test_pages_ask_for_nothing_with_a_reason(self):
        self.takes(["README.md", "docs/a/b.svg", "core/low/README.md", "LICENSE", "tests/external/README.md"], [])
        self.assertIn("5 of 5 changed files are pages", self.asks("README.md", "docs/a/b.svg", "core/low/README.md", "LICENSE", "tests/external/README.md")["why"][-1])
        self.takes(["README.md", "std/top/src/lib.rs"], ["top"])

    def test_a_page_that_a_crate_compiles_in_is_no_page(self):
        self.write("docs/words.md")
        self.crate("reader", "std/reader", text='#![doc = include_str!("../../../docs/words.md")]')
        self.takes("docs/words.md", ["reader"])

    def test_a_file_that_another_crate_compiles_in(self):
        self.write("core/low/src/shared.rs")
        for n, text in enumerate(('include!("../../../core/low/src/shared.rs");', '#[path = "../../../core/low/src/shared.rs"]\nmod shared;', 'const A: &[u8] = include_bytes!(\n    "../../../core/low/src/shared.rs");', 'x!(include_str! ["../../../core/low/src/shared.rs"]);')):
            with self.subTest(text):
                self.crate(f"taker{n}", f"std/taker{n}", text=text)
                self.assertIn(f"taker{n}", self.asks("core/low/src/shared.rs")["crates"])
                self.assertIn(f"taker{n}", self.asks("core/low/src/shared.rs", "README.md")["crates"])

    def test_a_link_to_a_file_or_a_folder_of_another_place(self):
        self.write("std/side/rules/one.txt")
        (self.ws / "std/top/rules").symlink_to("../side/rules")
        self.takes("std/side/rules/one.txt", ["side", "top"], ["alone"])

    def test_a_declared_folder_and_a_source_outside(self):
        self.write("shared/lib.rs")
        self.crate("declared", "std/declared", reads=["../../shared"])
        self.crate("elsewhere", "std/elsewhere", targets=[{"kind": ["lib"], "src_path": str(self.ws / "shared/lib.rs")}])
        self.assertEqual({"declared", "elsewhere"} & self.asks("std/side/src/lib.rs")["crates"], set())
        self.assertEqual(self.tree.readers("shared/x"), {"declared", "elsewhere"})

    def test_a_crate_whose_reads_cannot_be_listed_is_asked_at_every_change(self):
        for n, (text, targets) in enumerate({'include!(concat!(env!("OUT_DIR"), "/x.rs"));': None, 'include_str!($name);': None, '#[path = "gone.rs"] mod x;': None, "": "custom-build", "fn f() { std::fs::read(p); }": "proc-macro"}.items()):
            with self.subTest(text):
                at = f"std/guess{n}"
                self.crate(f"guess{n}", at, text=text, targets=targets and [{"kind": [targets], "src_path": str(self.ws / at / "src/lib.rs")}])
                self.assertIn(f"guess{n}", self.asks("std/side/src/lib.rs")["crates"])
                self.assertEqual(self.asks("README.md")["crates"], set())

    def test_the_innermost_crate_holds_a_file(self):
        self.crate("inner", "core/low/inner")
        self.takes("core/low/inner/src/lib.rs", ["inner"])

    def test_outside_crates(self):
        self.takes("tests/external/user/src/lib.rs", [], ["user", "alone"])
        self.write("tests/external/user/Cargo.toml", "[package]\nname = 'user'\n[package.metadata.verus]\nverify = true\n[dependencies]\nx = { path = 'CORAL_ROOT/gone' }\n")
        self.takes("std/top/src/lib.rs", ["top"], ["user"])  # it names a folder of no crate, so it is asked always

    def test_no_crate_with_a_proof_is_reached(self):
        self.takes("server/plain/src/main.rs", [])
        self.assertIn("no crate that Verus proves", self.asks("server/plain/src/main.rs")["why"][-1])

    def test_a_plan_holds_each_crate_once_and_is_never_without_a_shard(self):
        cost = {"(together)": (2.0, 0), "low": (10, 500), "mid": (10, 500), "top": (10, 5000), "side": (1, 1)}
        self.asks()
        made = plans.plan(self.tree, {"every": "asked"}, "abc", cost)
        self.assertEqual(sorted(c for s in made["shards"] for c in s["crates"]), ["low", "mid", "side", "testing", "top"])
        self.assertEqual([s["crates"] for s in made["shards"] if "top" in s["crates"]], [["top"]])  # over a shard's time alone
        self.assertEqual([s["strict"] for s in made["shards"] if "top" in s["crates"]], [["top"]])
        self.assertEqual((made["outside"], made["left_out"]), (["alone", "user"], []))
        made = plans.plan(self.tree, self.asks("README.md"), "abc", cost)
        self.assertEqual([s["name"] for s in made["shards"]], ["nothing"])
        self.assertEqual(len(made["left_out"]), 7)

    def test_a_plan_of_nothing_at_all_ends(self):
        self.asks()
        self.tree.proved = set()
        with self.assertRaises(SystemExit):
            plans.plan(self.tree, {"every": "asked"}, "abc", {})


class Request(unittest.TestCase):
    """What git says of a request: the diff of GitHub's merge against the base, or every crate."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.ws, self.was = Path(d.name), plans.WS
        plans.WS = self.ws
        self.addCleanup(setattr, plans, "WS", self.was)
        self.git("init", "-q", "-b", "main")
        self.commit("old.rs", "one\ntwo\nthree\n")
        self.git("switch", "-q", "-c", "work")
        self.git("mv", "old.rs", "new \u00e9.rs")
        self.git("commit", "-qm", "moved")
        self.head = self.git("rev-parse", "HEAD").strip()
        self.git("switch", "-q", "main")
        self.commit("other.rs", "x")
        self.git("merge", "-q", "--no-ff", "-m", "merge", "work")

    def git(self, *a: str) -> str:
        me = {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", **{f"GIT_{w}_{k}": v for w in ("AUTHOR", "COMMITTER") for k, v in (("NAME", "x"), ("EMAIL", "x@example.org"))}}
        return subprocess.run(["git", "-C", str(self.ws), *a], env=os.environ | me, capture_output=True, text=True, check=True).stdout

    def commit(self, name: str, text: str) -> None:
        (self.ws / name).write_text(text)
        self.git("add", "."), self.git("commit", "-qm", name)

    def test_a_moved_file_is_named_at_both_places_and_the_bases_own_change_is_not(self):
        self.assertEqual(sorted(plans.of_request(self.head)), ["new \u00e9.rs", "old.rs"])

    def test_what_is_not_known(self):
        self.assertIn("and the request's head is 0123", plans.of_request("0123"))
        self.assertIn("not told", plans.of_request(""))
        self.git("switch", "-q", "work")
        self.assertIn("has 1 parents", plans.of_request(self.head))
        plans.WS = self.ws / "gone"
        self.assertIn("git does not say", plans.of_request(self.head))

    def test_a_clone_without_the_base(self):
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(["git", "clone", "-q", "--depth", "1", f"file://{self.ws}", f"{d}/x"], check=True)
            plans.WS = Path(d, "x")
            self.assertIn("parents", plans.of_request(self.head))

    def test_a_merge_that_changes_nothing(self):
        tree = self.git("rev-parse", "HEAD^{tree}").strip()
        same = self.git("commit-tree", tree, "-p", "HEAD", "-p", self.head, "-m", "x").strip()
        self.git("checkout", "-q", same)
        self.assertIn("names no changed file", plans.of_request(self.head))


def said(verified=3, errors=0, **more) -> str:
    return json.dumps({"verification-results": {"success": errors == 0, "verified": verified, "errors": errors, "is-verifying-entire-crate": True, "encountered-error": False, "encountered-vir-error": False, **more}}, indent=1)


class Judged(unittest.TestCase):
    """A crate counts by its own result alone."""

    def ask(self, **files: str) -> dict[str, int]:
        with tempfile.TemporaryDirectory() as d:
            Path(d, "results").mkdir()
            for name, text in files.items():
                Path(d, "results", name.replace("__", ".")).write_text(text)
            return proves.judged(Path(d), ["a"])

    def test_a_result(self):
        self.assertEqual(self.ask(a__a__1=said()), {"a": 3})
        self.assertEqual(self.ask(a__a__1=said(), a__main__2=said(1), a__build_script_build__3=""), {"a": 4})

    def test_no_result(self):
        for name, files in {"none": {}, "another crate's": {"b__b__1": said()}, "an error": {"a__a__1": said(errors=1)}, "no function": {"a__a__1": said(0)}, "a part": {"a__a__1": said(**{"is-verifying-entire-crate": False})},
                            "one of two": {"a__a__1": said(), "a__main__2": ""}, "cut": {"a__a__1": said()[:-3]}, "a build script's": {"a__build_script_build__1": said()}, "a success with an error beside it": {"a__a__1": said(**{"encountered-vir-error": True})}}.items():
            with self.subTest(name):
                self.assertEqual(self.ask(**files), {"a": 0})


class Verdict(unittest.TestCase):
    def setUp(self):
        self.plan = {"commit": "c", "why": ["w"], "crates": ["a", "b"], "outside": ["p"], "left_out": ["z"],
                     "shards": [{"name": "prove-1", "crates": ["a", "b"], "strict": [], "outside": []}, {"name": "outside-1", "crates": [], "strict": [], "outside": ["p"]}]}
        self.answers = {"prove-1": self.answer(["a", "b"], [], {"a": 1, "b": 2}), "outside-1": self.answer([], ["p"], {"external-p": 5})}

    def answer(self, asked, outside, proved, commit="c", wrong=()):
        return {"commit": commit, "asked": asked, "outside": outside, "proved": proved, "wrong": list(wrong)}

    def red(self, words: str):
        red, _ = verdicts.verdict(self.plan, self.answers, "c")
        self.assertTrue(any(words in r for r in red), f"{words!r} not in {red}")

    def test_green(self):
        red, told = verdicts.verdict(self.plan, self.answers, "c")
        self.assertEqual(red, [])
        self.assertIn('2 crates asked, 2 with "0 errors"; 1 parts of tests/external asked, 1 crates in them with "0 errors"; 8 functions', told[0])
        self.assertIn("1 not asked", told[1])

    def test_red(self):
        for words, change in {"prove-1: no answer": lambda: self.answers.pop("prove-1"), "b is not proved": lambda: self.answers["prove-1"]["proved"].pop("b"), "a is not proved": lambda: self.answers["prove-1"]["proved"].update(a=0),
                              "outside-1: no crate of p": lambda: self.answers["outside-1"]["proved"].clear(), "answer is of commit d": lambda: self.answers["prove-1"].update(commit="d"), "plan is of commit d": lambda: self.plan.update(commit="d"),
                              "of other crates than the plan's": lambda: self.answers["prove-1"].update(asked=["a"]), "refused": lambda: self.answers["prove-1"].update(wrong=["refused"]), "did not ask": lambda: self.answers.update(x=self.answers["prove-1"]),
                              "do not hold its crates": lambda: self.plan["crates"].append("c"), "no shard": lambda: self.plan["shards"].clear(), "no reason": lambda: self.plan["why"].clear()}.items():
            with self.subTest(words):
                self.setUp()
                change()
                self.red(words)

    def test_the_program(self):
        with tempfile.TemporaryDirectory() as d:
            at = Path(d)
            ask = lambda: subprocess.run([sys.executable, str(HERE / "verify_verdict.py"), "--plan", str(at / "plan.json"), "--answers", str(at / "answers"), "--commit", "c", "--summary", str(at / "s")], capture_output=True, text=True)
            (at / "answers").mkdir()
            self.assertEqual(ask().returncode, 1)  # no plan
            (at / "plan.json").write_text(json.dumps(self.plan))
            self.assertEqual(ask().returncode, 1)  # no answer
            for n, a in self.answers.items():
                (at / "answers" / f"{n}.json").write_text(json.dumps(a))
            self.assertEqual(ask().returncode, 0)
            (at / "answers/prove-1.json").write_text("{")
            self.assertEqual(ask().returncode, 1)
            self.assertIn("Verify: red", (at / "s").read_text())


class Here(unittest.TestCase):
    """This repository."""

    @classmethod
    def setUpClass(cls):
        meta = subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1", "--manifest-path", str(plans.WS / "Cargo.toml")], capture_output=True, text=True, check=True).stdout
        cls.tree = plans.Tree(plans.WS, json.loads(meta))

    def test_a_base_crate_reaches_the_theorem_the_servers_and_the_outside(self):
        got = plans.reached(self.tree, ["core/spec/src/lib.rs"])
        self.assertLessEqual({"coral-theorems", *self.tree.strict} - {"coral-runtime-executor"}, got["crates"])
        self.assertEqual(got["outside"], set(self.tree.outside))
        self.assertGreater(len(self.tree.strict), 3)

    def test_a_leaf_does_not(self):
        got = plans.reached(self.tree, ["tests/witness/picture/src/lib.rs"])
        self.assertEqual((got["crates"], got["outside"]), ({"coral-witness-picture"}, set()))

    def test_every_shard_is_within_its_time_by_the_table(self):
        cost = plans.costs(plans.COSTS)
        made = plans.plan(self.tree, {"every": "asked"}, "c", cost)
        self.assertEqual((made["crates"], made["outside"]), (sorted(self.tree.proved), self.tree.outside))
        self.assertEqual({s["name"]: s["reckoned"] for s in made["shards"] if s["reckoned"] > plans.BUDGET}, {})
        self.assertLessEqual(len(made["shards"]), 12)


if __name__ == "__main__":
    unittest.main()
