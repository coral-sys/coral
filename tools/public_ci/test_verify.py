#!/usr/bin/env python3
"""verify_plan.py takes no crate too few, verify_prove.py counts no crate that Verus did not prove, and verify_verdict.py is green for nothing else. Each way to go wrong has a planted case."""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ci_workflows  # noqa: E402
import verify_built as built  # noqa: E402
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
                  "config/layers/x.toml", "core/gone/src/lib.rs", "core/file.rs", "newfile", "a.md/x.rs"):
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

    def test_a_folder_that_no_proof_reads_asks_for_none(self):
        self.takes(["config/planted-faults/PF-a.toml", "tests/hardware/bench/x.py", "docs/x.py"], [])
        self.assertIn("3 of them in folders that no proof reads", self.asks("config/planted-faults/PF-a.toml", "tests/hardware/bench/x.py", "docs/x.py")["why"])
        self.takes(["tools/hardware/x.py", "std/top/src/lib.rs"], ["top"])

    def test_a_file_there_that_a_crate_holds_or_reads_asks_for_it(self):
        self.crate("kept", "tests/hardware/kept")
        self.crate("told", "std/told", reads=["../../release/replays"])
        self.takes("tests/hardware/kept/src/lib.rs", ["kept"])
        self.takes("release/replays/a.toml", ["told"])
        self.every("is a manifest", "tests/hardware/kept/Cargo.toml")

    def test_every_other_file_of_no_crate_still_asks_for_all(self):
        for p in ("config/lint-rules/x.toml", "config/layers/x.toml", "strata.toml", "verus-lint.toml", ".verus-mutants.toml", "tools/api_safety.py", "tools/lint.sh", "tools/public_ci/x.py", "tools/hardware.py", "releases/x", ".devcontainer/Dockerfile", "trust/x.toml"):
            with self.subTest(p):
                self.every("is in no crate", "docs/x.py", p)

    def test_who_asks_for_tests_gives_no_such_folder(self):
        self.asks()
        self.assertIn("is in no crate", plans.reached(self.tree, ["tests/hardware/bench/x.py"], unread=())["every"])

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

    def test_the_price_with_a_kept_folder(self):
        self.asks()
        cost = {"(together)": (2.0, 0), "low": (10, 50), "mid": (20, 60), "top": (30, 70), "side": (1, 1)}
        price = lambda names, built_but=None, parts=(): plans.seconds(self.tree, names, parts, cost, built_but)
        self.assertEqual(price(["top"]), plans.SETUP + 10 + 20 + 70)
        self.assertEqual(price(["top"], plans.stale(self.tree, ["std/top/src/lib.rs"])), plans.FETCH + 70)  # nothing below has changed
        self.assertEqual(price(["top"], plans.stale(self.tree, ["core/mid/src/lib.rs"])), plans.FETCH + 20 + 70)  # that one is built again
        self.assertEqual(price(["top"], plans.stale(self.tree, ["core/low/src/lib.rs"])), plans.FETCH + 10 + 20 + 70)  # all of it: a change at the base gives back little
        self.assertEqual(price(["low", "top"], set()), plans.FETCH + 70)  # each by itself: that low is proved too makes nothing above it stale
        self.assertEqual(price(["low", "mid", "top"], set()), plans.FETCH + 180 / 2)  # all of them over the processors
        self.assertEqual(price(["low", "top"], plans.stale(self.tree, ["core/low/src/lib.rs"])), plans.FETCH + 10 + 20 + 70)  # low is built for those above it, and proved
        self.assertEqual(price(["low", "side"], set()), plans.FETCH + 50)
        self.assertEqual(price([], set(), ["user"]), price([], None, ["user"]))
        self.assertEqual(plans.stale(self.tree, ["core/mid/src/lib.rs"]), {"mid", "top", "coral-sdk"})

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


class Apart(unittest.TestCase):
    """Each asked crate by itself: a stand-in for cargo-verus writes what verify_rustc.sh would, and says in which folder it was asked."""

    META = json.dumps({"packages": [{"name": n, "dependencies": [{"name": d, "path": "x", "kind": None} for d in on], "metadata": {"coral": {"check-api-safety": n == "top"}}} for n, on in (("low", []), ("mid", ["low"]), ("top", ["mid"]))]})

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.home = Path(d.name).resolve()
        (self.home / "target/verus-partial").mkdir(parents=True)
        for n in ("deps/liblow-1.vir", "deps/libmid-1.vir", "deps/liblow_er-1.vir", ".cargo-lock"):
            (p := self.home / "target/verus-partial/debug" / n).parent.mkdir(parents=True, exist_ok=True)
            p.write_text("kept")
        self.calls, self.seen, self.fails = [], [], {}

    def run_(self, cmd, **more):
        env, code, out = more.get("env") or {}, 0, ""
        what = "impls" if cmd[0] == "/impls" else "api" if "api_safety.py" in str(cmd) else cmd[0]
        asked = [cmd[k + 1] for k, x in enumerate(cmd) if x == "-p"]
        if what == "cp":
            shutil.copytree(cmd[2], cmd[3], copy_function=os.link)
        elif what == "bash":
            out = "VERUS_LINT_IMPLS=/impls\n"
        elif what == "cargo-verus":
            at, below = Path(env["VERIFY_AT"]), "VERIFY_BELOW" in env
            what = "below" if below else "focus"
            code = 1 if below else self.fails.get(asked[0], 0)
            with (at / "units").open("a") as f:
                f.write(f"low low 0 1 {self.fails.get('below', 0)}\n" if below else f"{asked[0]} {asked[0]} 0 1 {code}\n")
            if not below:
                (at / f"results/{asked[0]}.{asked[0]}.1").write_text(said(errors=code))
                at_work = Path(env["CARGO_TARGET_DIR"]) / "verus-partial/debug"
                for n in (f"deps/lib{asked[0]}-1.vir", ".cargo-lock"):  # Verus and cargo write in place
                    (at_work / n).write_text("proved")
                self.seen.append((asked[0], sorted(p.name for p in at_work.rglob("*.vir") if p.read_text() == "proved")))
                for c in filter(None, env["VERIFY_STRICT"].split()):
                    (at / "api-safety" / c).write_text("0")
        self.calls.append((what, asked, env.get("CARGO_TARGET_DIR", "").removeprefix(str(self.home) + "/")))
        code = self.fails.get(f"{what} {cmd[-1]}", code)
        return subprocess.CompletedProcess(cmd, code, out, "words")

    def ask(self, *crates: str):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(proves.subprocess, "run", self.run_), mock.patch.object(proves, "metadata", return_value=self.META), contextlib.redirect_stderr(io.StringIO()):
            got = proves.prove(list(crates), 0, Path(d), {"CARGO_TARGET_DIR": str(self.home / "target")}, True)
            self.units = (Path(d) / "units").read_text() if (Path(d) / "units").is_file() else ""
            return got

    def test_first_what_stands_below_then_each_in_a_copy_of_its_own(self):
        self.assertEqual(self.ask("low", "mid", "top"), ({"low": 3, "mid": 3, "top": 3}, []))
        self.assertEqual([c for c in self.calls if c[0] == "below"], [("below", ["top"], "target")])  # the crate on which none stands, by its name; all else as its dependency
        self.assertEqual(sorted(c for c in self.calls if c[0] == "focus"), [("focus", [n], f"verify-apart/{n}") for n in ("low", "mid", "top")])
        self.assertEqual(sorted(c for c in self.calls if c[0] == "cargo"), [("cargo", [n], f"verify-apart/{n}/verus-partial") for n in ("low", "mid", "top")])
        self.assertEqual([c[0] for c in self.calls][:2] + [self.calls[-1][0]], ["bash", "below", "api"])
        self.assertEqual({p.read_text() for p in (self.home / "target/verus-partial").rglob("*") if p.is_file()}, {"kept"})  # nobody wrote where the others read
        self.assertEqual(sorted(self.seen), [("low", ["liblow-1.vir"]), ("mid", ["libmid-1.vir"]), ("top", ["libtop-1.vir"])])  # and none saw what another wrote
        self.assertEqual(list((self.home / "verify-apart").iterdir()), [])
        self.assertEqual(len(self.units.splitlines()), 4)

    def test_large_ones_do_not_meet_and_the_small_ones_fill_the_places(self):
        gb, at_work, most, lock, seen = {"l1": 7.0, "l2": 7.0, "l3": 5.0, "huge": 40.0}, set(), [0.0], proves.threading.Lock(), []

        def one(c):
            with lock:
                at_work.add(c)
                seen.append(c)
                most[0] = max(most[0], sum(gb.get(x, proves.SMALL_GB) for x in at_work))
                alone = "huge" not in at_work or at_work == {"huge"}
            proves.time.sleep(0.02)
            with lock:
                at_work.discard(c)
            return c.upper(), alone
        limit = mock.patch.object(proves, "ROOM_GB", 12.0)
        limit.start()
        self.addCleanup(limit.stop)
        order = ["l1", "l2", "l3", "s1", "s2", "s3", "s4"]
        got = proves.in_room(order, gb, one)
        self.assertEqual({c: v[0] for c, v in got.items()}, {c: c.upper() for c in order})
        self.assertLessEqual(most[0], proves.ROOM_GB)
        self.assertLess(seen.index("l3"), seen.index("l2"))  # it has room beside the first, and the second has not
        got = proves.in_room(["l1", "huge", "s1"], gb, one)  # one that is over the room by itself runs, alone
        self.assertEqual((set(got), all(v[1] for v in got.values())), ({"l1", "huge", "s1"}, True))

        def falls(c):
            raise OSError(c)
        with self.assertRaises(OSError):
            proves.in_room(["l1", "l2"], gb, falls)

    def test_the_memory_of_the_large_crates_is_in_the_table(self):
        gb = plans.holds(plans.COSTS)
        self.assertGreater(len(gb), 4)
        self.assertLessEqual(max(gb.values()), proves.ROOM_GB)
        self.assertLessEqual(set(gb), set(plans.costs(plans.COSTS)))

    def test_one_that_falls_takes_none_with_it(self):
        self.fails = {"low": 1}
        got, wrong = self.ask("low", "mid", "top")
        self.assertEqual((got, wrong), ({"low": 0, "mid": 3, "top": 3}, ["low: cargo verus focus ended with 1"]))
        self.assertNotIn("api", [c[0] for c in self.calls])

    def test_what_stands_below_does_not_build(self):
        self.fails = {"below": 1}
        self.assertEqual(self.ask("mid", "top"), ({"mid": 0, "top": 0}, ["low, which stands below the asked crates, does not build"]))
        self.assertNotIn("focus", [c[0] for c in self.calls])

    def test_a_skipped_impl_and_what_plain_rust_may_call_are_red_as_before(self):
        self.fails = {"impls mid": 1}
        self.assertEqual(self.ask("mid", "low")[1], ["mid: verus-lint-impls: an impl that Verus skipped, or no verdict (named above)"])
        self.fails = {"api top": 1}
        self.assertEqual(self.ask("mid", "top")[1], ["tools/api_safety.py refuses a crate that plain Rust calls (named above)"])


class Built(unittest.TestCase):
    """The build folder that main keeps: used when it is the one that was written down and of what this job has, else emptied with the reason. And it never spares an asked crate its proof."""

    MADE = {"rustc": "1", "verus": "2", "lock": "3", "flags": "4", "place": "/x"}
    LEFT = ["ci-times.json"]

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.at = Path(d.name, "target")
        for n in ("verus-partial/debug/a.rmeta", "verus-partial/debug/a.vir", "api-safety/b"):
            (self.at / n).parent.mkdir(parents=True, exist_ok=True)
            (self.at / n).write_text(n)
        (self.at / "api-safety/link").symlink_to("b")
        (self.at / built.MARK).write_text(json.dumps({"made_of": self.MADE, "crates": ["a"], "files": built.files(self.at)}))
        (self.at / "ci-times.json").write_text("{}")

    def ask(self, made=None) -> tuple[str, list[str]]:
        with mock.patch.dict(os.environ, CARGO_TARGET_DIR=str(self.at)), mock.patch.object(built, "made_of", return_value=made or self.MADE), contextlib.redirect_stdout(io.StringIO()) as said:
            why, out = built.fault(self.at), self.at.parent / "out"
            out.write_text("")
            self.assertEqual(built.look(out), 0)
            self.assertEqual(out.read_text(), f"built={'false' if why else 'true'}\n")
            self.assertIn(why, said.getvalue())
            return why, sorted(p.name for p in self.at.iterdir()) if self.at.is_dir() else []

    def tamper(self):
        p = self.at / "verus-partial/debug/a.vir"
        was = p.stat()
        p.write_text(p.read_text().swapcase())
        os.utime(p, ns=(was.st_atime_ns, was.st_mtime_ns))
        self.assertEqual((p.stat().st_size, p.stat().st_mtime_ns), (was.st_size, was.st_mtime_ns))

    def relink(self):
        (self.at / "api-safety/link").unlink()
        (self.at / "api-safety/link").symlink_to("elsewhere")

    def test_the_folder_as_it_was_kept_stays(self):
        (self.at / "ci-times.json").write_text("another list, as each setup writes it")
        self.assertEqual(self.ask(), ("", ["api-safety", "ci-times.json", "verify-built.json", "verus-partial"]))

    def test_any_other_is_emptied_with_its_reason(self):
        mark = lambda text: (self.at / built.MARK).write_text(text)
        change = {"1 of 4 files are missing, new or changed, verus-partial/debug/a.vir": self.tamper, "changed, api-safety/link": self.relink, "changed, api-safety/b": lambda: (self.at / "api-safety/b").unlink(),
                  "changed, verus-partial/more": lambda: (self.at / "verus-partial/more").write_text("x"), "main has kept none": lambda: (self.at / built.MARK).unlink(), "cannot be read (JSONDecodeError)": lambda: mark("{"),
                  "cannot be read (KeyError)": lambda: mark("{}"), "cannot be read (TypeError)": lambda: mark("[]")}
        for words, do in change.items():
            with self.subTest(words):
                self.setUp()
                do()
                why, left = self.ask()
                self.assertIn(words, why)
                self.assertEqual(left, self.LEFT)

    def test_another_value_of_anything_it_was_made_with(self):
        for made in (*({**self.MADE, k: "other"} for k in self.MADE), {**self.MADE, "new": "1"}, {k: v for k, v in self.MADE.items() if k != "flags"}):
            self.setUp()
            why, left = self.ask(made)
            self.assertIn("it was made with another ", why)
            self.assertEqual(left, self.LEFT)

    def test_what_the_setup_left_goes_before_a_folder_is_made_or_laid(self):
        """Left where a kept folder is laid, it would make that folder another than it was; and a new one would not be from nothing."""
        for ci, rc, left in (("", 1, 4), ("true", 0, 1)):
            with mock.patch.dict(os.environ, CARGO_TARGET_DIR=str(self.at), CI=ci), contextlib.redirect_stdout(io.StringIO()) as said:
                self.assertEqual((built.clear(), len(list(self.at.iterdir()))), (rc, left))
        self.assertIn("api-safety verify-built.json verus-partial", said.getvalue())
        flows, actions = ci_workflows.files(HERE.parents[1])
        steps = ci_workflows.read(actions["actions/verus-built/action.yml"])["runs"]["steps"]
        self.assertIn("verify_built.py clear", steps[0]["run"])
        self.assertNotIn("folder", ci_workflows.read(flows["main.yml"])["jobs"]["main"]["needs"])  # main's answer does not wait for it

    def test_no_folder_at_all(self):
        self.at = self.at.parent / "none"
        self.assertEqual(self.ask(), ("main has kept none that fits", []))

    def test_only_the_crates_on_which_none_stands_are_asked_by_name(self):
        crate = lambda name, *on, kind=None: {"name": name, "dependencies": [{"name": d, "path": "x", "kind": kind} for d in on]}
        packages = [crate("low"), crate("plain", "low"), crate("mid", "plain"), crate("top", "mid"), crate("alone"), crate("used-by-tests"), crate("tests", "used-by-tests", kind="dev")]
        self.assertEqual(built.tops({"packages": packages}, {"low", "mid", "top", "alone", "used-by-tests", "tests"}), ["alone", "tests", "top", "used-by-tests"])

    def test_the_flags_that_count(self):
        for name in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_PROFILE_DEV_DEBUG", "CARGO_BUILD_TARGET", "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS", "VERUS_Z3_PATH", "RUSTC_BOOTSTRAP", "__CARGO_TEMPORARY_BUILD_DIR_NEW_LAYOUT_OPT_OUT"):
            self.assertTrue(built.FLAGS.match(name), name)
        self.assertFalse(built.FLAGS.match("GITHUB_RUN_ID"))

    def test_an_asked_crate_is_wiped_where_verus_builds(self):
        calls = []

        def run(cmd, **more):
            calls.append((cmd, more.get("env") or {}))
            return subprocess.CompletedProcess(cmd, 1, "VERUS_LINT_IMPLS=/x\n", "")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(proves.subprocess, "run", run), mock.patch.object(proves, "metadata", return_value='{"packages": []}'):
            got, wrong = proves.prove(["a"], 0, Path(d), {"CARGO_TARGET_DIR": "/t"})
        self.assertEqual([(c[:2], e["CARGO_TARGET_DIR"]) for c, e in calls if c[0] != "bash"], [(["cargo", "clean"], "/t/verus-partial"), (["cargo-verus", "verus"], "/t")])
        self.assertEqual((got, bool(wrong)), ({"a": 0}, True))

    def test_a_new_folder_only_when_a_crate_of_it_has_changed(self):
        meta = json.loads(subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=built.WS, capture_output=True, text=True, check=True).stdout)
        tree = plans.Tree(built.WS, meta)
        lib = lambda n: f"{tree.at[n]}/src/lib.rs"
        since = lambda *paths: built.changed_since(tree, {"coral-graph-ir"}, list(paths))
        self.assertEqual(since(lib("coral-graph-ir"), lib("coral-spec")), ["coral-graph-ir", "coral-spec"])  # itself, and what it stands on
        self.assertEqual(since(lib("coral-plan-verifier"), "README.md", "tools/lint.sh", "config/planted-faults/x.toml"), [])  # what stands on it, and what is in no crate
        self.assertEqual(since(), [])

    def test_only_mains_job_writes_the_folder_and_only_proofs_read_it(self):
        flows, actions = ci_workflows.files(HERE.parents[1])
        steps = [(f, k, s) for f, text in flows.items() for k, j in ci_workflows.read(text)["jobs"].items() for s in j.get("steps", ())]
        self.assertEqual([(f, k) for f, k, s in steps if str(s.get("uses", "")).startswith("actions/cache")], [("folder.yml", "folder")])
        [save] = [s for f, k, s in steps if str(s.get("uses", "")).startswith("actions/cache/save@")]
        self.assertTrue(save["if"].startswith(ci_workflows.ON_MAIN + " && "), save["if"])
        self.assertEqual([(f, k) for f, k, s in steps if s.get("uses") == "./.github/actions/verus-built"], [("ci.yml", "proofs"), ("folder.yml", "folder"), ("verify-crates.yml", "prove")])
        self.assertEqual([(f, k) for f, k, s in steps if "verify_built.py make" in str(s.get("run", ""))], [("folder.yml", "folder")])
        uses = [s["uses"] for s in ci_workflows.read(actions["actions/verus-built/action.yml"])["runs"]["steps"] if "uses" in s]
        self.assertEqual([u.split("@")[0] for u in uses], ["actions/cache/restore"])

    def test_the_nightly_and_a_release_never_read_a_kept_folder(self):
        flows, _ = ci_workflows.files(HERE.parents[1])
        for name in ("nightly.yml", "release.yml"):
            steps = [s for j in ci_workflows.read(flows[name])["jobs"].values() for s in j.get("steps", ())]
            self.assertGreater(len(steps), 3)
            for s in steps:
                self.assertFalse(str(s.get("uses", "")).startswith("actions/cache"), (name, s))
                self.assertEqual((s.get("with") or {}).get("cache", ""), "", (name, s))
                self.assertNotIn("verify_built", str(s.get("run", "")), (name, s))
                self.assertNotEqual(s.get("uses"), "./.github/actions/verus-built", (name, s))


class Verdict(unittest.TestCase):
    def setUp(self):
        self.plan = {"commit": "c", "why": ["w"], "crates": ["a", "b"], "outside": ["p"], "left_out": ["z"],
                     "shards": [{"name": "prove-1", "crates": ["a", "b"], "strict": [], "outside": [], "outside_crates": []}, {"name": "outside-1", "crates": [], "strict": [], "outside": ["p"], "outside_crates": ["external-p", "p-more"]}]}
        self.answers = {"prove-1": self.answer(["a", "b"], [], {"a": 1, "b": 2}), "outside-1": self.answer([], ["p"], {"external-p": 5, "p-more": 1})}

    def answer(self, asked, outside, proved, commit="c", wrong=()):
        return {"commit": commit, "asked": asked, "outside": outside, "proved": proved, "wrong": list(wrong)}

    def red(self, words: str):
        red, _ = verdicts.verdict(self.plan, self.answers, "c")
        self.assertTrue(any(words in r for r in red), f"{words!r} not in {red}")

    def test_green(self):
        red, told = verdicts.verdict(self.plan, self.answers, "c")
        self.assertEqual(red, [])
        self.assertIn('2 crates asked, 2 with "0 errors"; 1 parts of tests/external with 2 crates, 2 with "0 errors"; 9 functions', told[0])
        self.assertIn("1 not asked", told[1])

    def test_red(self):
        for words, change in {"prove-1: no answer": lambda: self.answers.pop("prove-1"), "b is not proved": lambda: self.answers["prove-1"]["proved"].pop("b"), "a is not proved": lambda: self.answers["prove-1"]["proved"].update(a=0),
                              "outside-1: p-more, of tests/external, is not proved": lambda: self.answers["outside-1"]["proved"].pop("p-more"), "external-p, of tests/external, is not proved": lambda: self.answers["outside-1"]["proved"].update({"external-p": 0}),
                              "no crate is expected of p": lambda: self.plan["shards"][1]["outside_crates"].clear(), "answer is of commit d": lambda: self.answers["prove-1"].update(commit="d"), "plan is of commit d": lambda: self.plan.update(commit="d"),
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

    def test_each_folder_that_no_proof_reads_is_there_and_ends_as_a_folder(self):
        public = (plans.WS / ".git").exists()  # there the workspace is the whole repository, and .agents is in it
        for f in plans.NO_PROOF_READS:
            self.assertTrue(f.endswith("/") and ((plans.WS / f).is_dir() or f == ".agents/" and not public), f)

    def test_no_checked_crate_reads_one_of_these_folders_but_where_it_says_so(self):
        """What a checked crate, or one below it, compiles in or says it reads there is asked by `readers`, before the folder is looked at."""
        for n in plans.closure(self.tree.proved, self.tree.on):
            for r in self.tree.reads[n]:
                if (r + "/").startswith(plans.NO_PROOF_READS):
                    self.assertIn(n, self.tree.readers(r + "/x"))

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
