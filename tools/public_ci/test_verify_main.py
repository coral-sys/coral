#!/usr/bin/env python3
"""The workflow Verify: every crate and every outside part of this tree is in its plan once, a push that is not known to be pages alone is code, no name that a stranger can upload counts, and each planted fault of
the two workflow files is refused by its own words."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ci_base  # noqa: E402
import ci_workflows as rules  # noqa: E402
import verify_main as main  # noqa: E402
import verify_plan  # noqa: E402
import verify_prove  # noqa: E402
import verify_verdict  # noqa: E402

REPO = "o/coral"


class Here(unittest.TestCase):
    """The plan of this very tree."""

    @classmethod
    def setUpClass(cls):
        meta = subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1", "--manifest-path", str(main.WS / "Cargo.toml")], capture_output=True, text=True, check=True).stdout
        cls.meta = json.loads(meta)
        cls.tree = verify_plan.Tree(main.WS, cls.meta)
        cls.crates_of = main.outside_crates(main.WS)
        cls.cost = verify_plan.costs(verify_plan.COSTS)
        cls.plan = main.plan(cls.tree, cls.crates_of, "c" * 40, cls.cost)

    def test_every_crate_and_every_outside_crate_is_asked_once(self):
        """Counted from the manifests themselves, not by the way that the plan takes."""
        asks = lambda f: ((tomllib.loads(f.read_text()).get("package", {}).get("metadata") or {}).get("verus") or {}).get("verify") is True  # noqa: E731
        name = lambda f: tomllib.loads(f.read_text())["package"]["name"]  # noqa: E731
        want = sorted(p["name"] for p in self.meta["packages"] if asks(Path(p["manifest_path"])))
        outside = sorted(name(f) for f in (main.WS / "tests/external").rglob("Cargo.toml") if "target" not in f.parts and asks(f))
        self.assertGreater(len(want), 60)
        self.assertGreater(len(outside), 15)
        self.assertEqual(sorted(c for s in self.plan["shards"] for c in s["crates"]), want)
        self.assertEqual(sorted(c for s in self.plan["shards"] for c in s["outside_crates"]), outside)
        self.assertEqual(sorted(p for s in self.plan["shards"] for p in s["outside"]), sorted(self.tree.outside))
        self.assertEqual((self.plan["crates"], self.plan["left_out"]), (want, []))
        self.assertIn("coral-theorems", want)

    def test_no_crate_with_verus_code_is_left_out_unasked(self):
        self.assertEqual(main.unasked(main.WS), [])
        with mock.patch.object(main, "unasked", lambda ws: ["x has Verus code and asks for no proof"]), contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(main.main(["plan", "--out", "/nowhere"]), 1)
        self.assertIn("RED: x has Verus code", said.getvalue())

    def test_a_new_crate_is_found_and_never_too_dear(self):
        tree = copy.deepcopy(self.tree)
        tree.proved.add("new")
        tree.on["new"], tree.at["new"] = {"coral-spec"}, "core/new"
        for cost in (self.cost, {"(together)": (2.0, 0)}):  # no line of its own, and no table at all
            made = main.plan(tree, self.crates_of, "c", cost)
            self.assertEqual(sorted(c for s in made["shards"] for c in s["crates"]), sorted(tree.proved))
            self.assertEqual(len(made["shards"]), main.SHARDS)

    def test_the_shards_are_even_and_those_of_the_workflow(self):
        self.assertEqual([s["name"] for s in self.plan["shards"]], rules.read((main.WS / ".github/workflows/verify-crates.yml").read_text())["jobs"]["prove"]["strategy"]["matrix"]["shard"])
        self.assertLessEqual(max(s["reckoned"] for s in self.plan["shards"]), 720)  # with setup and the last job under 15 minutes

    def test_an_outside_part_that_one_way_of_looking_misses_is_no_plan(self):
        with self.assertRaises(SystemExit):
            main.plan(self.tree, {k: v for k, v in self.crates_of.items() if k != "claim"}, "c", self.cost)


class Evidence(unittest.TestCase):
    """What verify_prove.py answers for a shard of both kinds, and what the last job says when a part of it is missing."""

    def setUp(self):
        self.plan = {"commit": "c", "why": ["w"], "crates": ["a", "b"], "outside": ["p"], "left_out": [],
                     "shards": [{"name": "verify-1", "crates": ["a"], "outside": ["p"], "outside_crates": ["p-ops"]}, {"name": "verify-2", "crates": ["b"], "outside": [], "outside_crates": []}]}

    def answer(self, shard: str, crates=None, parts=None, wrong=()) -> tuple[int, dict]:
        """verify_prove.py's own main, with what Verus said put in."""
        with tempfile.TemporaryDirectory() as d:
            Path(d, "plan").write_text(json.dumps(self.plan))
            with mock.patch.object(verify_prove, "prove", lambda *_: (dict(crates or {}), list(wrong))), mock.patch.object(verify_prove, "outside", lambda *_: (dict(parts or {}), [])), \
                    mock.patch.object(verify_prove.subprocess, "run", lambda *_, **k: subprocess.CompletedProcess([], 0, "c\n", "")), contextlib.redirect_stdout(io.StringIO()):
                rc = verify_prove.main(["--plan", f"{d}/plan", "--shard", shard, "--answer", f"{d}/a"])
            return rc, json.loads(Path(d, "a").read_text())

    def red(self, answers: dict) -> list[str]:
        return verify_verdict.verdict(self.plan, answers, "c")[0]

    def test_all_there(self):
        one, two = self.answer("verify-1", {"a": 3}, {"p-ops": 2}), self.answer("verify-2", {"b": 1})
        self.assertEqual((one[0], two[0], one[1]["proved"]), (0, 0, {"a": 3, "p-ops": 2}))
        self.assertEqual(self.red({"verify-1": one[1], "verify-2": two[1]}), [])

    def test_what_is_missing_is_red_by_its_name(self):
        two = self.answer("verify-2", {"b": 1})[1]
        for crates, parts, words in (({}, {"p-ops": 2}, "a is not proved"), ({"a": 0}, {"p-ops": 2}, "a is not proved"), ({"a": 3}, {}, "p-ops, of tests/external, is not proved"), ({"a": 3}, {"p-other": 2}, "p-ops, of tests/external, is not proved")):
            got = self.red({"verify-1": self.answer("verify-1", crates, parts)[1], "verify-2": two})
            self.assertTrue(any(words in r for r in got), (words, got))
        self.assertTrue(any("verify-1: no answer" in r and "a" in r for r in self.red({"verify-2": two})))  # a shard that was cut, skipped or lost
        rc, a = self.answer("verify-1", {"a": 3}, {"p-ops": 2}, ["cargo verus focus ended with 1"])
        self.assertEqual((rc, any("ended with 1" in r for r in self.red({"verify-1": a, "verify-2": two}))), (1, True))


class Repository(unittest.TestCase):
    """A repository of a few pushes: c0 code, c1 pages, c2 both, c3 code."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.at = Path(d.name).resolve()
        self.git("init", "-q", "-b", "main")
        self.c = [self.commit({"a/Cargo.toml": "[package]\n", "a/src/lib.rs": '#![doc = include_str!("../READ.md")]\n', "a/READ.md": "# A\n", "docs/x.md": "# X\n"}), self.commit({"docs/x.md": "# X 2\n", "docs/y.md": "# Y\n"}),
                  self.commit({"docs/x.md": "# X 3\n", "a/src/lib.rs": '#![doc = include_str!("../READ.md")]\n// x\n'}), self.commit({"a/src/lib.rs": "// y\n"})]
        env = {k: v for k, v in os.environ.items() if k not in ("GITHUB_REF", "GITHUB_REF_NAME", "GITHUB_REF_TYPE")} | {"GITHUB_REPOSITORY": REPO, "GITHUB_TOKEN": "t"}
        for p in (mock.patch.object(ci_base, "WS", self.at), mock.patch.dict(os.environ, env, clear=True)):
            p.start()
            self.addCleanup(p.stop)

    def git(self, *a: str) -> str:
        return subprocess.run(["git", "-C", str(self.at), "-c", "user.name=t", "-c", "user.email=t@example.org", *a], check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, files: dict[str, str | None]) -> str:
        for name, text in files.items():
            if text is None:
                (self.at / name).unlink()
                continue
            (self.at / name).parent.mkdir(parents=True, exist_ok=True)
            (self.at / name).write_text(text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", f"commit of {' '.join(files)}")
        return self.git("rev-parse", "HEAD")

    def push(self, before: str, after: str, branch: str = "main", **more) -> dict:
        self.git("checkout", "-q", after)
        known = before in self.git("rev-list", "--all", "--reflog").split()
        return {"ref": f"refs/heads/{branch}", "before": before, "after": after, "forced": False, "commits": [{"id": x} for x in self.git("rev-list", f"{before}..{after}").split()] if known else [], **more}

    def why(self, *a, **k) -> str:
        return " ".join(main.why_code(self.push(*a, **k)))


class Classify(Repository):
    def test_pages_alone(self):
        self.assertEqual(self.why(self.c[0], self.c[1]), "")

    def test_a_push_of_both_and_one_whose_last_commit_is_of_pages(self):
        self.assertIn("a/src/lib.rs is no page", self.why(self.c[1], self.c[2]))
        self.git("checkout", "-q", self.c[3])
        last = self.commit({"docs/z.md": "# Z\n"})
        self.assertIn("a/src/lib.rs is no page", self.why(self.c[2], last))
        self.assertEqual(self.why(self.c[3], last), "")

    def test_a_large_push_with_one_file_of_code_behind_many_pages(self):
        """GitHub's filter of paths looks at the first 300 files."""
        last = self.commit({**{f"docs/p{k}.md": "# P\n" for k in range(400)}, "z/new.rs": "// z\n"})
        self.assertIn("z/new.rs is no page", self.why(self.c[3], last))

    def test_a_page_that_rust_reads_a_manifest_and_a_page_that_is_a_link_or_was_one(self):
        self.git("checkout", "-q", self.c[0])
        self.assertIn("a/src/lib.rs opens it", self.why(self.c[0], self.commit({"a/READ.md": "# A 2\n"})))
        self.assertIn("a/Cargo.toml is no page", self.why(self.c[0], self.commit({"a/Cargo.toml": "[package]\n# x\n"})))
        (self.at / "docs/l.md").symlink_to("x.md")
        link = self.commit({"docs/y2.md": "# Y\n"})
        (self.at / "docs/l.md").unlink()
        two = [self.commit({"docs/l.md": "# L\n"}), self.commit({"docs/y3.md": "# Y\n"})]
        self.assertIn(f"docs/l.md is no plain file in {link}", self.why(link, two[1]))  # two commits: the parent of the last one has a plain file

    def test_what_is_not_known_is_code(self):
        for before in ("", "0" * 40, "f" * 40):
            self.assertIn("not known", self.why(before, self.c[1]), before)
        self.git("checkout", "-q", "-b", "side", self.c[0])
        side = self.commit({"docs/s.md": "# S\n"})
        self.assertIn("not known", self.why(side, self.c[1], forced=True))  # a forced push: `before` stands in no line with it
        self.assertEqual(main.why_code({}), ["it is not known what this push changes (KeyError)"])
        self.assertIn("no changed file", self.why(self.c[1], self.git("commit-tree", "-p", self.c[1], "-m", "none", f"{self.c[1]}^{{tree}}")))

    def test_the_step(self):
        with tempfile.TemporaryDirectory() as d:
            for event, word in ((self.push(self.c[0], self.c[1]), "false"), (self.push(self.c[1], self.c[2]), "true"), (None, "true")):
                Path(d, "o").write_text("")
                Path(d, "e").write_text(json.dumps(event) if event else "{")
                with mock.patch.dict("os.environ", {"GITHUB_EVENT_PATH": f"{d}/e"}), contextlib.redirect_stdout(io.StringIO()):
                    if event:
                        self.git("checkout", "-q", event["after"])
                    self.assertEqual(main.main(["classify", "--github-output", f"{d}/o"]), 0)
                self.assertEqual(Path(d, "o").read_text(), f"code={word}\n")


class Since(Repository):
    """The name `verified-<commit>` counts from a green run of this workflow alone."""

    def run_of(self, n: int, sha: str | None, **more) -> tuple[dict, list[dict]]:
        good = {"id": n, "conclusion": "success", "event": "push", "head_branch": "main", "path": ".github/workflows/verify.yml", "repository": {"full_name": REPO}, "head_repository": {"full_name": REPO}}
        return {**good, **more}, [{"name": "plan", "workflow_run": {"id": n}}, *([{"name": f"verified-{sha}", "workflow_run": {"id": n}}] if sha else [])]

    def ask(self, *runs):
        def answer(url: str) -> dict:
            if url.startswith("workflows/verify.yml/runs?"):
                return {"workflow_runs": [r for r, _ in runs]}
            return {"artifacts": next(a for r, a in runs if url.startswith(f"runs/{r['id']}/"))}
        return answer

    def test_the_last_full_green_one(self):
        ask = self.ask(self.run_of(3, None), self.run_of(2, self.c[1]), self.run_of(1, self.c[0]))  # the newest was of pages alone
        self.assertEqual(main.last_verified(self.c[3], ask), self.c[1])
        said = main.since(self.c[3], {}, ask)
        self.assertIn(f"since the last full green Verify, of {self.c[1][:12]}, {self.c[1][:12]}..{self.c[3][:12]}, 2:", said[0])
        self.assertEqual(len(said), 3)

    def test_two_runs_that_changed_places(self):
        self.assertEqual(main.last_verified(self.c[3], self.ask(self.run_of(9, self.c[1]), self.run_of(8, self.c[2]), self.run_of(7, self.c[0]))), self.c[2])

    def test_a_forged_one_and_one_of_a_red_run_do_not_count(self):
        good = self.run_of(1, self.c[0])
        forged = {"a pull request": {"event": "pull_request"}, "a fork": {"head_repository": {"full_name": "x/coral"}}, "another branch": {"head_branch": "x"}, "another workflow": {"path": ".github/workflows/ci.yml"}, "a red run": {"conclusion": "failure"},
                  "a run that was cut": {"conclusion": "cancelled"}, "a run by hand": {"event": "workflow_dispatch"}}
        for name, more in forged.items():
            with self.subTest(name):
                self.assertEqual(main.last_verified(self.c[3], self.ask(self.run_of(9, self.c[2], **more), good)), self.c[0])
        self.git("checkout", "-q", "-b", "side", self.c[0])
        side = self.commit({"a/src/lib.rs": "// side\n"})
        for sha in (side, "f" * 40, self.c[3]):  # not before the head, not here at all, and the head itself
            self.assertEqual(main.last_verified(self.c[3], self.ask(self.run_of(9, sha), good)), self.c[0])
        run, names = self.run_of(9, self.c[2])
        for bad in ([*names, {"name": f"verified-{self.c[1]}", "workflow_run": {"id": 9}}], [{"name": f"verified-{self.c[2]}", "workflow_run": {"id": 8}}], [{"name": f"verified-{self.c[2]}x", "workflow_run": {"id": 9}}]):
            self.assertEqual(main.last_verified(self.c[3], self.ask((run, bad), good)), self.c[0])

    def test_none_known_names_this_pushs_own_commits_and_fails_nothing(self):
        def broken(url):
            raise OSError("no way there")
        for ask, words in ((self.ask(), "no earlier full Verify known: from the push's own `before`"), (broken, "no earlier full Verify known (GitHub's list of runs cannot be read: OSError): from the push's own `before`")):
            said = main.since(self.c[3], self.push(self.c[1], self.c[2]), ask)
            self.assertIn(words, said[0])
            self.assertIn(f"{self.c[1][:12]}..{self.c[3][:12]}, 2:", said[0])  # to the commit that was proved, which may be newer than the push
        said = main.since(self.c[3], self.push("0" * 40, self.c[3]), self.ask())
        self.assertEqual((len(said), "no earlier full Verify known" in said[0], ".." in said[0]), (1, True, False))
        for event in ({}, None):
            self.assertIn("no earlier full Verify known", main.since(self.c[3], event, self.ask())[0])

    def test_an_answer_that_breaks_off_fails_nothing_and_few_runs_are_looked_at(self):
        for e in (main.http.client.IncompleteRead(b"x"), main.http.client.BadStatusLine("x"), TimeoutError()):
            def broken(url, e=e):
                raise e
            self.assertIn(f"cannot be read: {type(e).__name__}", main.since(self.c[3], self.push(self.c[1], self.c[2]), broken)[0])
        asked = []
        pages = self.ask(*(self.run_of(n, None) for n in range(200, 100, -1)))
        self.assertIsNone(main.last_verified(self.c[3], lambda url: asked.append(url) or pages(url)))
        self.assertEqual(len(asked), 1 + main.RUNS)

    def test_the_step_never_fails(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {"GITHUB_EVENT_PATH": f"{d}/none"}), mock.patch.object(main, "asked", lambda url: {}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main.main(["since", "--commit", self.c[3], "--summary", f"{d}/s"]), 0)
            self.assertIn("no earlier full Verify known", Path(d, "s").read_text())
            self.assertIn("Nightly: last full green run is unknown", Path(d, "s").read_text())

    def test_an_overdue_nightly_is_said_and_turns_nothing_red(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(main, "asked", self.ask()), mock.patch.object(main.nightly_when, "late", lambda ask: ["Nightly: overdue"]), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main.main(["since", "--commit", self.c[3], "--summary", f"{d}/s"]), 0)
            self.assertIn("\nNightly: overdue\n", Path(d, "s").read_text())

    def test_dev_and_main_verify_bases_are_isolated_and_superseded_dev_pushes_use_latest_head(self):
        # dev branches off main at c[1], with commits d0 (verified on dev), d1 (queued push), d2 (superseded push head).
        self.git("checkout", "-q", "-b", "dev", self.c[1])
        d0 = self.commit({"a/src/dev.rs": "// d0\n"})
        d1 = self.commit({"a/src/dev.rs": "// d1\n"})
        d2 = self.commit({"a/src/dev.rs": "// d2\n"})
        urls: list[str] = []
        base_ask = self.ask(self.run_of(20, self.c[1], head_branch="main"), self.run_of(19, d0, head_branch="dev"))

        def tracked_ask(url: str) -> dict:
            urls.append(url)
            return base_ask(url)

        # dev query requests branch=dev and ignores main's verified ancestor c[1].
        self.assertEqual(main.last_verified(d2, tracked_ask, branch="dev"), d0)
        self.assertTrue(urls[0].startswith("workflows/verify.yml/runs?branch=dev&event=push&status=success&"))

        # Superseded push on dev: event was push d0..d1, latest dev head checked out by plan is d2.
        dev_push = self.push(d0, d1, branch="dev")
        said = main.since(d2, dev_push, tracked_ask)
        self.assertIn(f"since the last full green Verify, of {d0[:12]}, {d0[:12]}..{d2[:12]}, 2:", said[0])

        # When dev has no green Verify yet, main's verified ancestor c[1] must never be used; falls back to dev push's before..latest_head.
        main_only = self.ask(self.run_of(20, self.c[1], head_branch="main"))
        self.assertIsNone(main.last_verified(d2, main_only, branch="dev"))
        said = main.since(d2, self.push(d0, d1, branch="dev"), main_only)
        self.assertIn(f"no earlier full Verify known: from the push's own `before` {d0[:12]}, {d0[:12]}..{d2[:12]}, 2:", said[0])

        # Conversely, after merging dev into main, main never reads dev's green Verify runs.
        self.git("checkout", "-q", "main")
        self.git("merge", "-q", "--no-ff", "-m", "merge dev", "dev")
        merged = self.git("rev-parse", "HEAD")
        urls.clear()
        self.assertEqual(main.last_verified(merged, tracked_ask, branch="main"), self.c[1])
        self.assertTrue(urls[0].startswith("workflows/verify.yml/runs?branch=main&event=push&status=success&"))

        # Non-branch ref never queries main.
        urls.clear()
        said = main.since(d2, {**dev_push, "ref": "refs/tags/v1.0.0"}, tracked_ask)
        self.assertEqual((urls, "push ref is not a branch" in said[0]), ([], True))


class Planted(unittest.TestCase):
    """Each case: one text of a workflow file changed, and the words of the refusal."""

    def setUp(self):
        self.flows, self.actions = rules.files(HERE.parents[1])

    def refused(self, file: str, words: str, old: str, new: str, count: int = 1):
        self.assertIn(old, self.flows[file])
        bad = rules.faults({**self.flows, file: self.flows[file].replace(old, new, count)}, self.actions)
        self.assertTrue(any(words in b for b in bad), f"{words!r} not in {bad}")

    VERIFIED = "job verified: its commands are not those of VERIFY_STEPS"

    def test_a_step_that_decides_is_compared_whole(self):
        """The six edits of a reviewer that could end green with something not proved, and their like."""
        c, v = "verify-crates.yml", "verify.yml"
        verdict = '--commit "$COMMIT" --summary "$GITHUB_STEP_SUMMARY"\n      - name: Every job succeeded\n'
        self.refused(c, self.VERIFIED, verdict, verdict.replace("SUMMARY\"\n", "SUMMARY\" || true\n", 1))
        self.refused(c, self.VERIFIED, "      - name: Check all planned crates reported a result\n", "      - name: Check all planned crates reported a result\n        shell: bash -c true {0}\n")
        self.refused(c, self.VERIFIED, "          NEEDS: ${{ toJSON(needs) }}\n", "          NEEDS: '{\"plan\": {\"result\": \"success\"}}'\n")
        self.refused(c, self.VERIFIED, "      - name: Check all planned crates reported a result\n", "      - name: Check all planned crates reported a result\n        if: github.actor != 'x'\n")
        self.refused(v, "job classify: its commands", 'classify --github-output "$GITHUB_OUTPUT"', 'classify --github-output "$GITHUB_OUTPUT"; echo code=false >> "$GITHUB_OUTPUT"')
        self.refused(v, "job classify: its commands", "      - name: Classify docs-only vs code\n", "      - name: More\n        run: echo code=false >> x\n      - name: Classify docs-only vs code\n")
        self.refused(c, "job plan: its commands", 'plan.json" --github-output "$GITHUB_OUTPUT"\n', 'plan.json" --github-output "$GITHUB_OUTPUT"; sed -i s/a/b/ "$RUNNER_TEMP/plan.json"\n')
        self.refused(c, "job prove: its commands", '"${apart[@]}"\n', '"${apart[@]}" || true\n')
        self.refused(c, "job plan: it checks out once", "          ref: ${{ github.ref }}\n", "          ref: ${{ github.ref }}\n          repository: x/y\n")
        self.refused(c, "job plan: it checks out once", "          ref: ${{ github.ref }}\n", "          ref: refs/heads/main\n")
        self.refused(c, "job verified: it checks out once", "          fetch-depth: 0\n", "          fetch-depth: 0\n          path: x\n")
        self.refused(c, "bash and the jobs, and nothing else", "    shell: bash\n", "    shell: bash -c true {0}\n")
        self.refused(c, "bash and the jobs, and nothing else", "permissions:\n  contents: read\n", "permissions:\n  contents: read\n\nenv:\n  BASH_ENV: x\n")
        self.refused(c, "job verified: it has a key more", "    name: Verified\n", "    name: Verified\n    env:\n      PATH: x\n")
        self.refused(c, "job prove: it has a key more", "  prove:\n", "  prove:\n    container: x\n")

    def test_as_they_are(self):
        self.assertEqual(rules.faults(self.flows, self.actions), [])

    def test_the_group(self):
        at = "verify holds a branch-scoped group"
        self.refused("verify.yml", at, "|| format('verify-{0}', github.ref) }}", "|| 'verify' }}")
        self.refused("verify.yml", at, "|| format('verify-{0}', github.ref) }}", "|| github.sha }}")
        self.refused("verify.yml", at, "      cancel-in-progress: false\n", "      cancel-in-progress: true\n")
        self.refused("verify.yml", at, "      cancel-in-progress: false\n", "      cancel-in-progress: false\n      queue: max\n")
        self.refused("verify.yml", at, "needs.classify.outputs.code == 'false' && format('verify-pages-{0}-{1}', github.ref, github.run_id) || format('verify-{0}', github.ref)", "format('verify-{0}', github.ref)")
        self.refused("verify.yml", "no group of its own", "permissions:\n  contents: read\n", "permissions:\n  contents: read\n\nconcurrency:\n  group: verify\n  cancel-in-progress: false\n")
        self.refused("verify.yml", "in no group", "  classify:\n", "  classify:\n    concurrency:\n      group: verify\n")
        self.refused("verify-crates.yml", "the shards would cut each other", "    strategy:\n", "    concurrency:\n      group: verify\n    strategy:\n")

    def test_what_starts_it(self):
        for new in ("    branches: [main]\n", "    branches: [main, dev]\n    paths-ignore:\n      - '**.md'\n", "    branches: [main, dev]\n  schedule:\n    - cron: '0 * * * *'\n", "    branches: [main, dev]\n  pull_request:\n", "    branches: [main, dev]\n  workflow_dispatch:\n"):
            self.refused("verify.yml", "without a filter of paths, and nothing else does", "    branches: [main, dev]\n", new)
        self.refused("verify.yml", "the nightly alone has a timer", "    branches: [main, dev]\n", "    branches: [main, dev]\n  schedule:\n    - cron: '0 * * * *'\n")
        self.refused("verify-crates.yml", "alone starts it, by a call", "  workflow_call:\n", "  workflow_call:\n  workflow_dispatch:\n")
        self.refused("main.yml", "only the job verify of verify.yml does", "  style:\n", "  proofs:\n    needs: [plan]\n    uses: ./.github/workflows/verify-crates.yml\n\n  style:\n")

    def test_what_is_not_known_is_proved(self):
        self.refused("verify.yml", "not known to change pages alone", "if: ${{ !cancelled() && needs.classify.outputs.code != 'false' }}", "if: ${{ needs.classify.outputs.code == 'true' }}")
        self.refused("verify.yml", "gives the word of verify_main.py", "      code: ${{ steps.push.outputs.code }}", "      code: 'false'")

    def test_rights_and_the_cache(self):
        self.refused("verify.yml", "a right to write", "      actions: read\n", "      actions: write\n")
        self.refused("verify.yml", "and no other", "      actions: read\n", "      actions: read\n      issues: read\n")
        self.refused("verify-crates.yml", "it saves a cache", "      - uses: ./.github/actions/verus-built\n", "      - uses: actions/cache/save@55cc8345863c7cc4c66a329aec7e433d2d1c52a9 # v6.1.0\n        with:\n          path: x\n          key: y\n      - uses: ./.github/actions/verus-built\n")
        self.refused("ci.yml", "it saves a cache", "      - uses: ./.github/actions/verus-built\n", "      - uses: actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9 # v6.1.0\n        with:\n          path: x\n          key: y\n      - uses: ./.github/actions/verus-built\n")

    def test_shards_and_the_commit(self):
        self.refused("verify-crates.yml", "at most 4 at once", "      max-parallel: 4\n", "      max-parallel: 5\n")
        self.refused("verify-crates.yml", "at most 4 at once", "verify-3, verify-4]", "verify-3, verify-4, verify-5]")
        self.refused("verify-crates.yml", "ends no other", "      fail-fast: false\n", "      fail-fast: true\n")
        self.refused("verify-crates.yml", "job plan: it checks out once", "          ref: ${{ github.ref }}\n", "")
        self.refused("verify-crates.yml", "job prove: it checks out once", "          ref: ${{ needs.plan.outputs.commit }}\n", "          ref: ${{ github.ref }}\n")
        self.refused("verify-crates.yml", "plan hands on the commit", "      commit: ${{ steps.plan.outputs.commit }}\n", "      commit: ${{ github.sha }}\n")

    def test_the_last_job(self):
        self.refused("verify-crates.yml", "verified runs always", "    if: always()\n    runs-on", "    runs-on")
        self.refused("verify-crates.yml", "verified runs always", "    needs: [plan, prove]\n", "    needs: [plan]\n")
        self.refused("verify-crates.yml", "none of these has an `if`", "  prove:\n", "  prove:\n    if: github.actor != 'x'\n")
        self.refused("verify-crates.yml", self.VERIFIED, "        run: python3 tools/public_ci/ci_verdict.py\n", "        run: 'true'\n")
        self.refused("verify-crates.yml", self.VERIFIED, "verify_verdict.py --plan", "verify_plan.py --plan")
        self.refused("verify-crates.yml", "lets a failure through", "      - name: Every job succeeded\n", "      - name: Every job succeeded\n        continue-on-error: true\n")
        self.refused("verify-crates.yml", "a red run gives none", "      - uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9 # v7.0.2\n        with:\n          name: verified-", "      - if: always()\n        uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9 # v7.0.2\n        with:\n          name: verified-")


if __name__ == "__main__":
    unittest.main()
