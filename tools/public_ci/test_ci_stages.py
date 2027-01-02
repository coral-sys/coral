#!/usr/bin/env python3
"""ci_stages.py, ci_base.py and ci_part.py: the plans of each event on this very tree, the range of a push on small repositories, and planted faults that the last job has to refuse."""
from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ci_base  # noqa: E402
import ci_part  # noqa: E402
import ci_plan  # noqa: E402
import ci_stages as stages  # noqa: E402
import ci_times  # noqa: E402
import ci_workflows  # noqa: E402
import verify_plan  # noqa: E402

TREES = stages.trees()
GONE = "f" * 40


def ask(stage: str, *paths: str, every: str = "") -> dict:
    p = stages.plan(TREES, stage, every or list(paths), "c" * 40, "planted")
    assert stages.wrong_in(p) == [], stages.wrong_in(p)
    return p


def runs(p: dict) -> set[str]:
    return {i for v in p["jobs"].values() for i in v}


def answers(p: dict) -> dict[str, dict]:
    return {j: {"job": j, "commit": p["commit"], "counts": dict.fromkeys(v, 1), "wrong": []} for j, v in p["jobs"].items()}


def lib(crate: str) -> str:
    return f"{TREES.tests.at[crate]}/src/lib.rs"


class Request(unittest.TestCase):
    def test_pages_alone_ask_the_pages_check_and_every_job_still_answers(self):
        p = stages.of_pages(["docs/architecture.d/README.md"], "c" * 40, "planted")
        self.assertEqual((stages.wrong_in(p), runs(p), p["goes_on"], set(p["jobs"])), ([], {"suite docs"}, {"suite lint": "main"}, {"docs", "proofs", "check"}))
        a = answers(p)
        self.assertEqual(stages.verdict(p, a, p["commit"]), [])
        for j in a:  # a job that did not run or did not answer, for whatever reason
            self.assertTrue(any(g.startswith(f"{j}: no answer") for g in stages.verdict(p, {k: v for k, v in a.items() if k != j}, p["commit"])))
        a["docs"]["counts"] = {"suite docs": 0}
        self.assertEqual(stages.verdict(p, a, p["commit"]), ["docs: suite docs gave no count"])

    def test_a_small_verified_crate_is_proved_and_checked_here(self):
        p = ask("request", lib("coral-collections"))
        self.assertEqual(runs(p), {"verus coral-collections", "check coral-collections"})
        self.assertEqual(p["goes_on"]["tests coral-collections"], "main")

    def test_an_edited_crate_that_does_not_fit_goes_on_by_name(self):
        for crate, where in (("coral-runtime-session", "verify"), ("coral-runtime-execution", "verify")):
            p = ask("request", lib(crate))
            self.assertNotIn(f"verus {crate}", runs(p))
            self.assertEqual(p["goes_on"][f"verus {crate}"], where)
            self.assertTrue(any("GOES TO " in ln and f"verus {crate} (" in ln for ln in stages.told(p)))

    def test_of_two_crates_the_one_that_fits_runs(self):
        p = ask("request", lib("coral-collections"), lib("coral-runtime-session"))
        self.assertIn("verus coral-collections", runs(p))
        self.assertIn("verus coral-runtime-session", p["goes_on"])

    def test_an_unverified_crate_has_no_proof_and_is_checked(self):
        p = ask("request", lib("coral-gemma3-mi210"))
        self.assertNotIn("coral-gemma3-mi210", TREES.proofs.proved)
        self.assertEqual(p["jobs"], {"proofs": [], "check": ["check coral-gemma3-mi210"]})

    def test_only_edited_crates_run_here(self):
        for crate in ("coral-collections", "coral-op-dense", "coral-server-worker"):
            self.assertLessEqual({i.split(" ")[1] for i in runs(ask("request", lib(crate)))}, {crate})

    def test_what_changes_every_crate_goes_on_whole(self):
        for path in ("Cargo.toml", "outside.lock", "rust-toolchain.toml", ".github/workflows/ci.yml", "core/new-crate/Cargo.toml", "core/gone/src/lib.rs"):
            p = ask("request", path)
            self.assertEqual((runs(p), len(p["goes_on"]) > 200, p["docs"]), (set(), True, False), path)

    def test_a_new_unmeasured_verified_crate_is_proved_and_checked_here(self):
        v_cost = {k: v for k, v in TREES.verus_cost.items() if k != "coral-collections"}
        t_cost = {k: v for k, v in TREES.test_cost.items() if k != "coral-collections"}
        with mock.patch.object(TREES, "verus_cost", v_cost), mock.patch.object(TREES, "test_cost", t_cost):
            for paths, want_verus_s in (((lib("coral-collections"),), round(verify_plan.FETCH + verify_plan.UNKNOWN[1])),
                                        (("Cargo.toml", lib("coral-collections")), round(verify_plan.SETUP + verify_plan.UNKNOWN[1]))):
                with self.subTest(paths):
                    p = ask("request", *paths)
                    self.assertEqual(p["jobs"], {"proofs": ["verus coral-collections"], "check": ["check coral-collections"]})
                    self.assertEqual(p["seconds"]["verus coral-collections"], want_verus_s)
                    self.assertEqual(p["seconds"]["check coral-collections"], round(stages.CHECK_SHARE * sum(ci_plan.AVERAGE[:2]) / ci_plan.PROCESSORS))
                    self.assertNotIn("verus coral-collections", p["goes_on"])
                    self.assertNotIn("check coral-collections", p["goes_on"])
                    a = answers(p)
                    self.assertEqual(stages.verdict(p, a, p["commit"]), [])
                    for job, item in (("proofs", "verus coral-collections"), ("check", "check coral-collections")):
                        bad = copy.deepcopy(a)
                        bad[job]["counts"][item] = 0
                        self.assertEqual(stages.verdict(p, bad, p["commit"]), [f"{job}: {item} gave no count"])

    def test_a_new_unmeasured_unverified_crate_is_checked_here(self):
        t_cost = {k: v for k, v in TREES.test_cost.items() if k != "coral-gemma3-mi210"}
        with mock.patch.object(TREES, "test_cost", t_cost):
            p = ask("request", "Cargo.toml", lib("coral-gemma3-mi210"))
        self.assertEqual(p["jobs"], {"proofs": [], "check": ["check coral-gemma3-mi210"]})
        self.assertGreater(p["seconds"]["check coral-gemma3-mi210"], 0)

    def test_a_new_unmeasured_crate_over_verus_budget_still_checks_and_defers_verus(self):
        v_cost = {k: v for k, v in TREES.verus_cost.items() if k != "coral-runtime-session"}
        t_cost = {k: v for k, v in TREES.test_cost.items() if k != "coral-runtime-session"}
        with mock.patch.object(TREES, "verus_cost", v_cost), mock.patch.object(TREES, "test_cost", t_cost):
            p = ask("request", "Cargo.toml", lib("coral-runtime-session"))
        self.assertEqual(p["jobs"], {"proofs": [], "check": ["check coral-runtime-session"]})
        self.assertEqual(p["goes_on"]["verus coral-runtime-session"], "verify")
        self.assertGreater(p["seconds"]["verus coral-runtime-session"], stages.REQUEST_VERUS)

    def test_two_new_independent_unmeasured_crates_both_run_here(self):
        pair = ("coral-collections", "coral-kernel-manifest")
        v_cost = {k: v for k, v in TREES.verus_cost.items() if k not in pair}
        t_cost = {k: v for k, v in TREES.test_cost.items() if k not in pair}
        with mock.patch.object(TREES, "verus_cost", v_cost), mock.patch.object(TREES, "test_cost", t_cost):
            p = ask("request", "Cargo.toml", *(lib(c) for c in pair))
        self.assertEqual(set(p["jobs"]["proofs"]), {f"verus {c}" for c in pair})
        self.assertEqual(set(p["jobs"]["check"]), {f"check {c}" for c in pair})


class Main(unittest.TestCase):
    def test_edited_crates_come_first_and_the_budget_holds(self):
        p = ask("main", lib("coral-op-dense"))
        for j, s in p["reckoned"].items():
            self.assertLessEqual(s, {"tests": stages.MAIN_TESTS}.get(j.split("-")[0], 700), j)
        self.assertIn("tests coral-op-dense", runs(p))

    def test_a_crate_that_much_stands_on_names_what_goes_on(self):
        p = ask("main", lib("coral-collections"))
        self.assertIn("verus coral-runtime-session", p["goes_on"])
        self.assertIn("tests coral-test-plans/served", p["goes_on"])
        self.assertEqual({(i.split(" ")[0] == "verus", w) for i, w in p["goes_on"].items()}, {(True, "verify"), (False, "nightly")})

    def test_main_proves_nothing_and_names_each_proof_that_verify_has(self):
        for p in (ask("main", lib("coral-op-dense")), ask("main", every="planted")):
            proofs = {i for i in p["affected"] if i.startswith("verus ")}
            self.assertTrue(proofs)
            self.assertEqual((proofs & runs(p), {p["goes_on"][i] for i in proofs}), (set(), {"verify"}))
            self.assertTrue(any(ln.startswith("GOES TO VERIFY") for ln in stages.told(p)))

    def test_pages_alone_get_the_lint(self):
        self.assertEqual(runs(ask("main", "docs/architecture.d/README.md")), {"suite lint"})

    def test_the_form_is_asked_of_changed_rust_files_and_goes_on_for_all(self):
        for paths, here in (([lib("coral-collections")], True), (["tools/x.py"], False), (["core/gone/src/lib.rs"], False), (["tools/rust_form.py"], True), (["config/rustfmt.toml"], True)):
            p = ask("main", *paths)
            self.assertEqual(("suite format" in runs(p), p["goes_on"].get("suite format-all")), (here, "nightly"), paths)
        self.assertIn("suite format", runs(ask("main", every="planted")))

    def test_a_file_that_other_crates_tests_open_asks_them(self):
        self.assertTrue({"tests coral-test-plans", "tests coral-cli"} <= set(ask("main", "docs/guarantee/40-statement.md")["affected"]))

    def test_a_file_that_no_proof_reads_asks_every_test_and_no_proof(self):
        for path in ("config/planted-faults/PF-coral-op-dense.mut-x.toml", "tests/hardware/bench/abba.py", "tools/lint_tests/x.py"):
            p = ask("main", path)
            self.assertFalse([i for i in p["affected"] if i.startswith("verus ")], path)
            self.assertLessEqual({f"tests {c}" for c in TREES.tests.at}, set(p["affected"]), path)
            self.assertTrue(p["why"][0].startswith("every test: "), p["why"][0])
        p = ask("main", "tests/hardware/bench/abba.py", lib("coral-op-shaped"))
        self.assertIn("verus coral-op-shaped", p["affected"])
        self.assertNotIn("verus coral-collections", p["affected"])
        self.assertTrue({f"verus {c}" for c in TREES.proofs.proved} <= set(ask("main", "tests/hardware/bench/abba.py", "tools/lint.sh")["affected"]))

    def test_the_folder_that_main_keeps_makes_room(self):
        paths, session = [lib("coral-runtime-executor")], ["coral-runtime-executor"]
        self.assertLess(TREES.verus_s(session, TREES.built_but(paths)), TREES.verus_s(session) - 60)
        h100 = ["coral-shared-h100"]  # built once more by plain rustc: from nothing where what stands below it has changed
        self.assertGreater(TREES.verus_s(h100, TREES.built_but([lib("coral-collections")])), TREES.verus_s(h100, set()) + stages.STRICT - stages.STRICT_KEPT)
        for path in stages.NAMES_FOLDER:
            self.assertIsNone(TREES.built_but([path, *paths]), path)
        self.assertIsNone(TREES.built_but("not known"))

    def test_every_job_of_the_plan_is_a_job_of_the_workflow(self):
        jobs = ci_workflows.read((stages.WS / ".github/workflows/main.yml").read_text())["jobs"]
        self.assertEqual(set(jobs), {"plan", "style", "build", "tests", "main"})
        self.assertEqual({"style", "build", "tests-1"}, set(ask("main", every="planted")["jobs"]))

    def test_what_holds_much_memory_goes_to_the_nightly(self):
        p = ask("main", "tests/plans/src/lib.rs")
        self.assertIn("coral-test-plans/llama", TREES.large)
        self.assertFalse({f"tests {x}" for x in TREES.large} & runs(p))
        self.assertIn("tests coral-test-plans/llama", p["goes_on"])

    def test_an_unmeasured_crate_still_runs_tests_on_main(self):
        t_cost = {k: v for k, v in TREES.test_cost.items() if k != "coral-collections"}
        with mock.patch.object(TREES, "test_cost", t_cost):
            p = ask("main", lib("coral-collections"))
        self.assertIn("tests coral-collections", runs(p))
        self.assertGreater(p["seconds"]["tests coral-collections"], 0)

    def test_everything_is_run_or_named(self):
        p = ask("main", every="planted")
        want = {f"verus {c}" for c in TREES.proofs.proved} | {f"verus tests/external/{x}" for x in TREES.proofs.outside} | {f"tests {x}" for x in ci_plan.pieces(TREES.tests.at, TREES.test_cost)} | {f"suite {s}" for s in stages.SUITES}
        self.assertEqual(set(p["affected"]), want)
        self.assertEqual(runs(p) | set(p["goes_on"]), want)


class LastJob(unittest.TestCase):
    """Each planted fault turns the last job red, by its own words."""

    def setUp(self):
        self.p = ask("main", lib("coral-collections"))
        self.a = answers(self.p)

    def red(self, words: str, p: dict | None = None, a: dict | None = None, commit: str = "c" * 40):
        got = stages.verdict(p or self.p, self.a if a is None else a, commit)
        self.assertTrue(any(words in g for g in got), f"{words!r} not in {got[:4]}")

    def test_green_with_all_answers_though_much_went_on(self):
        self.assertTrue(self.p["goes_on"])
        self.assertEqual(stages.verdict(self.p, self.a, "c" * 40), [])

    def test_a_crate_that_is_in_neither_list(self):
        for take in (lambda p: p["goes_on"].pop("verus coral-runtime-session"), lambda p: p["jobs"]["tests-1"].pop()):
            p = copy.deepcopy(self.p)
            take(p)
            self.red("neither run here nor named as going on", p)

    def test_a_crate_in_both_lists_or_sent_nowhere_or_without_a_cost(self):
        p = copy.deepcopy(self.p)
        p["goes_on"][p["jobs"]["tests-1"][0]] = "nightly"
        self.red("is run here and sent on", p)
        p = copy.deepcopy(self.p)
        p["goes_on"]["verus coral-runtime-session"] = "later"
        self.red("which is no later stage", p)
        p = copy.deepcopy(self.p)
        p["seconds"][p["jobs"]["tests-1"][0]] = None
        self.red("nobody measured it", p)

    def test_a_missing_answer_a_missing_count_and_a_fault(self):
        self.red("tests-1: no answer", a={k: v for k, v in self.a.items() if k != "tests-1"})
        for n in (0, None, "3"):
            a = copy.deepcopy(self.a)
            a["tests-1"]["counts"][self.p["jobs"]["tests-1"][0]] = n
            self.red("gave no count", a=a)
        a = copy.deepcopy(self.a)
        a["build"]["wrong"] = ["it was cut before it ended"]
        self.red("build: it was cut", a=a)
        self.red("of commit", commit="d" * 40)
        self.red("an answer that the plan did not ask", a={**self.a, "other": self.a["build"]})


class Sent(unittest.TestCase):
    """A request's job of proofs that finds no folder of main, or one that lacks much, keeps what fits and names the rest."""

    def test_with_the_folder_all_and_without_it_what_fits(self):
        # Crates that no other proved one stands on: with the folder nothing is built for them, without it all that is below.
        tops = [n for n in TREES.proofs.proved if not (verify_plan.closure({n}, verify_plan.upwards(TREES.proofs.on)) - {n}) & TREES.proofs.proved]
        [names], _ = stages.fill(sorted(tops, key=lambda n: (TREES.verus_s([n]), n)), 1, stages.REQUEST_VERUS, lambda ns: TREES.verus_s(ns, set()))
        self.assertEqual(stages.here(TREES, names, set()), (names, []))
        fits, on = stages.here(TREES, names, None)
        self.assertTrue(fits and on)
        self.assertEqual(sorted(fits + on), sorted(names))
        self.assertLessEqual(TREES.verus_s(fits), stages.REQUEST_VERUS)
        self.assertEqual(stages.here(TREES, ["coral-runtime-session"], None), ([], ["coral-runtime-session"]))
        self.assertEqual(stages.here(TREES, [], None), ([], []))

    def test_what_the_job_sent_on_is_named_by_the_last_job(self):
        p = ask("request", lib("coral-collections"), lib("coral-op-quant"))
        a = answers(p)
        gone = p["jobs"]["proofs"][-1]
        del a["proofs"]["counts"][gone]
        self.assertEqual(stages.verdict(p, a, p["commit"]), [f"proofs: {gone} gave no count"])
        a["proofs"]["goes_on"] = [gone]
        self.assertEqual(stages.verdict(p, a, p["commit"]), [])
        told = stages.as_it_went(p, a)[0]
        self.assertEqual(told["goes_on"][gone], "verify")
        self.assertTrue(any(ln.startswith("GOES TO VERIFY") and gone in ln for ln in stages.told(told)))

    def test_nothing_else_can_be_sent_on(self):
        p, m = ask("request", lib("coral-collections")), ask("main", every="planted")
        for q, job, item in ((p, "check", "check coral-collections"), (p, "proofs", "verus coral-spec"), (p, "proofs", "verus coral-collections"), (m, "tests-1", m["jobs"]["tests-1"][0]), (m, "style", "suite lint")):
            a = answers(q)
            a[job]["goes_on"] = [item]  # the third has a count too
            if item != "verus coral-collections":
                a[job]["counts"].pop(item, None)
            self.assertTrue(any("is not a proof of its own that it can send on" in r for r in stages.verdict(q, a, q["commit"])), (job, item))


class Range(unittest.TestCase):
    """ci_base.of_push on a repository of commits c0..cN, each of which edits one file fN."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.at = Path(d.name)
        self.git("init", "-q", "-b", "main")
        self.c = [self.commit(k) for k in range(6)]
        env = {k: v for k, v in os.environ.items() if k not in ("GITHUB_REF", "GITHUB_REF_NAME", "GITHUB_REF_TYPE")}
        for p in (mock.patch.object(ci_base, "WS", self.at), mock.patch.dict(os.environ, env, clear=True)):
            p.start()
            self.addCleanup(p.stop)

    def git(self, *a: str) -> str:
        return subprocess.run(["git", "-C", str(self.at), "-c", "user.name=t", "-c", "user.email=t@invalid", *a], check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, k: int | str) -> str:
        (self.at / f"f{k}").write_text(str(k))
        self.git("add", "-A")
        self.git("commit", "-q", "-m", str(k))
        return self.git("rev-parse", "HEAD")

    def push(self, before: str, n: int, green: tuple[int, ...] = (), branch: str = "main", **more) -> tuple[list[str] | str, str]:
        """The last N commits pushed onto BEFORE, with green runs on these commits."""
        event = {"ref": f"refs/heads/{branch}", "before": before, "after": self.c[-1], "forced": False, "commits": [{"id": x} for x in self.c[-n:]], **more}
        return ci_base.of_push(event, "main.yml", lambda w, b: [self.c[g] for g in green])

    def test_the_push_itself_when_the_one_before_was_green(self):
        self.assertEqual(self.push(self.c[4], 1, (4, 3))[0], ["f5"])

    def test_after_one_red_push_and_after_two(self):
        self.assertEqual(self.push(self.c[4], 1, (3,))[0], ["f4", "f5"])
        paths, said = self.push(self.c[4], 1, (2,))
        self.assertEqual((paths, "the last green commit of main" in said), (["f3", "f4", "f5"], True))

    def test_a_green_one_newer_than_before_takes_nothing_from_the_push(self):
        paths, said = self.push(self.c[2], 3, (4,))
        self.assertEqual((paths, "is newer" in said), (["f3", "f4", "f5"], True))

    def test_a_change_that_the_push_takes_back_to_the_green_state_is_still_the_pushs(self):
        (self.at / "f4").unlink()
        self.git("commit", "-qam", "back")
        self.c.append(self.git("rev-parse", "HEAD"))
        self.assertEqual(self.push(self.c[5], 1, (3,))[0], ["f4", "f5"])

    def test_no_green_one_known_or_readable(self):
        self.assertEqual(self.push(self.c[3], 2)[0], ["f4", "f5"])

        def broken(*_):
            raise OSError("no way there")
        event = {"ref": "refs/heads/main", "before": self.c[3], "after": self.c[5], "forced": False, "commits": []}
        paths, said = ci_base.of_push(event, "main.yml", broken)
        self.assertEqual((paths, "cannot be read (OSError)" in said), (["f4", "f5"], True))
        self.assertEqual(ci_base.of_push(event, "main.yml", lambda w, b: [GONE])[0], ["f4", "f5"])  # a green commit that is not here

    def test_only_greens_of_this_workflow_on_the_requested_branch_count(self):
        good_main = {"head_sha": "a", "conclusion": "success", "head_branch": "main", "event": "push", "path": ".github/workflows/main.yml"}
        good_dev = {**good_main, "head_sha": "dev_sha", "head_branch": "dev"}
        runs = [good_main, good_dev, {**good_main, "head_sha": "b", "event": "pull_request"}, {**good_main, "head_sha": "c", "path": ".github/workflows/ci.yml"}, {**good_main, "head_sha": "d", "head_branch": "x"}, {**good_main, "head_sha": "e", "conclusion": "failure"}]
        seen_urls: list[str] = []

        def fake_open(req, timeout=30):
            seen_urls.append(req.full_url)
            if len(seen_urls) == 1:
                raise OSError("once")
            return io.BytesIO(json.dumps({"workflow_runs": runs}).encode())

        with mock.patch.dict("os.environ", {"GITHUB_REPOSITORY": "o/r", "GITHUB_TOKEN": "t"}), mock.patch.object(ci_base.urllib.request, "urlopen", side_effect=fake_open), mock.patch.object(ci_base.time, "sleep"):
            self.assertEqual(ci_base.green_runs("main.yml", "main"), ["a"])
            self.assertEqual(ci_base.green_runs("main.yml", "dev"), ["dev_sha"])
        self.assertIn("branch=main&status=success", seen_urls[1])
        self.assertIn("branch=dev&status=success", seen_urls[2])

    def test_dev_and_main_green_bases_cannot_contaminate_each_other(self):
        # dev branches off main at c[2] (an ancestor of both branches), with its own commits d1, d2, d3.
        self.git("checkout", "-q", "-b", "dev", self.c[2])
        d1 = self.commit("d1")
        d2 = self.commit("d2")
        d3 = self.commit("d3")
        seen: list[tuple[str, str]] = []
        by_branch = {"main": [self.c[2], self.c[4]], "dev": [d1]}

        def greens(workflow: str, branch: str) -> list[str]:
            seen.append((workflow, branch))
            return by_branch[branch]

        dev_event = {"ref": "refs/heads/dev", "before": d2, "after": d3, "forced": False, "commits": [{"id": d3}]}
        paths, said = ci_base.of_push(dev_event, "main.yml", greens)
        self.assertEqual((paths, "the last green commit of dev" in said, seen[-1]), (["fd2", "fd3"], True, ("main.yml", "dev")))

        # Even when dev has no green run yet, main's green ancestor c[2] is never read.
        by_branch["dev"] = []
        paths, said = ci_base.of_push(dev_event, "main.yml", greens)
        self.assertEqual((paths, "no green commit is known" in said, seen[-1]), (["fd3"], True, ("main.yml", "dev")))

        # Merging dev into main must not let dev's green runs contaminate main's base.
        by_branch["dev"] = [d3]
        by_branch["main"] = [self.c[4]]
        self.git("checkout", "-q", "main")
        self.git("merge", "-q", "--no-ff", "-m", "merge dev", "dev")
        merged = self.git("rev-parse", "HEAD")
        main_event = {"ref": "refs/heads/main", "before": self.c[5], "after": merged, "forced": False, "commits": [{"id": merged}]}
        paths, said = ci_base.of_push(main_event, "main.yml", greens)
        self.assertEqual((sorted(paths), "the last green commit of main" in said, seen[-1]), (["f5", "fd1", "fd2", "fd3"], True, ("main.yml", "main")))

        # Non-branch refs (tags, PR refs) never fall back to main.
        for bad_ref in ("refs/tags/v1.0.0", "refs/pull/42/merge", "refs/heads/"):
            self.assertIsNone(ci_base.branch_of({"ref": bad_ref}))
        called = []
        paths, said = ci_base.of_push({**main_event, "ref": "refs/tags/v1.0.0"}, "main.yml", lambda w, b: called.append((w, b)) or [self.c[4]])
        self.assertEqual((called, "push ref is not a branch" in said), ([], True))

    def test_one_commit_with_an_unusable_before_takes_its_parent(self):
        for before in ("", "0" * 40, GONE):
            paths, said = self.push(before, 1)
            self.assertEqual((paths, "the first parent" in said), (["f5"], True), before)

    def test_three_commits_with_an_unusable_before_ask_everything(self):
        for before in ("", "0" * 40, GONE):
            paths, _ = self.push(before, 3, (2,))
            self.assertIsInstance(paths, str)
        # The first of the three edits a crate that the others do not touch: it is run, or named.
        self.assertIn("verus coral-collections", ask("main", every=str(self.push(GONE, 3)[0]))["affected"])

    def test_no_parent_without_the_events_proof(self):
        for more in ({"commits": []}, {"commits": None}, {"commits": [{"id": GONE}]}, {"forced": True}, {"forced": None}, {"after": GONE}):
            self.assertIsInstance(self.push(GONE, 1, (4,), **more)[0], str, more)

    def test_a_before_that_is_no_ancestor(self):
        self.git("checkout", "-q", "-b", "side", self.c[3])
        side = self.commit(9)
        self.git("checkout", "-q", "main")
        self.assertEqual(self.push(side, 1)[0], ["f5"])
        self.assertIsInstance(self.push(side, 2)[0], str)

    def test_a_shallow_history_that_does_not_reach_is_no_answer(self):
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(["git", "clone", "-q", "--depth", "2", f"file://{self.at}", d], check=True)
            with mock.patch.object(ci_base, "WS", Path(d)):
                self.assertIsInstance(self.push(self.c[2], 3)[0], str)
                self.assertEqual(self.push(self.c[4], 1, (1,))[0], ["f5"])

    def test_nothing_changed_is_no_answer_either(self):
        self.git("commit", "-q", "--allow-empty", "-m", "empty")
        self.c.append(self.git("rev-parse", "HEAD"))
        self.assertIsInstance(self.push(self.c[5], 1)[0], str)


class Events(unittest.TestCase):
    """main() with what GitHub gives: a pull request, also from a fork, and a start by hand."""

    def plan(self, name: str, event: dict, paths) -> dict:
        with tempfile.TemporaryDirectory() as d:
            Path(d, "e").write_text(json.dumps(event))
            env = {"GITHUB_EVENT_NAME": name, "GITHUB_EVENT_PATH": f"{d}/e", "GITHUB_OUTPUT": f"{d}/o"}
            with mock.patch.dict("os.environ", env), mock.patch.object(verify_plan, "of_request", lambda head: paths), mock.patch.object(stages, "trees", lambda: TREES), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(stages.main(["plan", "--out", f"{d}/p"]), 0)
            return {**json.loads(Path(d, "p").read_text()), "output": Path(d, "o").read_text()}

    def test_a_request_from_a_fork_is_planned_as_any_other(self):
        own, fork = ({"pull_request": {"head": {"sha": "a" * 40, "repo": {"full_name": r, "fork": f}}}} for r, f in (("coral-sys/coral", False), ("somebody/coral", True)))
        paths = [lib("coral-collections")]
        self.assertEqual(self.plan("pull_request", own, paths), self.plan("pull_request", fork, paths))
        with mock.patch.object(stages.ci_docs, "docs_only", lambda paths: True), mock.patch.object(stages, "plan", None):  # the crate graph is not asked
            p = self.plan("pull_request", fork, ["README.md"])
        self.assertEqual((p["output"], p["docs"], runs(p)), ("docs=true\n", True, {"suite docs"}))

    def test_code_beside_pages_takes_the_whole_way(self):
        p = self.plan("pull_request", {"pull_request": {"head": {"sha": "a" * 40}}}, ["docs/architecture.d/README.md", lib("coral-collections")])
        self.assertEqual((p["output"], runs(p)), ("docs=false\n", {"verus coral-collections", "check coral-collections"}))

    def test_the_first_look_writes_its_word_and_no_plan(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "e").write_text(json.dumps({"pull_request": {"head": {"sha": "a" * 40}}}))
            env = {"GITHUB_EVENT_NAME": "pull_request", "GITHUB_EVENT_PATH": f"{d}/e", "GITHUB_OUTPUT": f"{d}/o"}
            for paths, word in (([lib("coral-collections")], "false"), ("git does not say what changed", "false")):
                with mock.patch.dict("os.environ", env), mock.patch.object(verify_plan, "of_request", lambda head, paths=paths: paths), mock.patch.object(stages, "trees", None), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(stages.main(["kind"]), 0)
                self.assertEqual(Path(d, "o").read_text().splitlines()[-1], f"docs={word}")

    def test_a_request_whose_change_git_does_not_tell_is_red(self):
        for paths in ("HEAD has 1 parents, and a merge of the request has two", "git does not say what changed (OSError)"):
            p = stages.plan(TREES, "request", paths, "c" * 40, "planted")
            self.assertTrue(any("it is not known what this request changes" in r for r in stages.wrong_in(p)))
            self.assertTrue(stages.verdict(p, answers(p), p["commit"]))
        self.assertEqual(stages.wrong_in(stages.plan(TREES, "main", "planted", "c" * 40, "planted")), [])

    def test_a_start_by_hand_asks_everything(self):
        p = self.plan("workflow_dispatch", {}, None)
        self.assertEqual((p["stage"], len(p["affected"]) > 200), ("main", True))


class Part(unittest.TestCase):
    def part(self, job: str, items: list[str], got) -> tuple[int, dict]:
        with tempfile.TemporaryDirectory() as d:
            Path(d, "p").write_text(json.dumps({"jobs": {job: items}, "why": ["planted"], "range": "planted"}))
            with mock.patch.object(sys, "argv", ["ci_part.py", job, "--plan", f"{d}/p", "--answer", f"{d}/a/x.json"]), mock.patch.object(ci_part, "run", got), contextlib.redirect_stdout(io.StringIO()):
                code = ci_part.main()
            return code, json.loads(Path(d, "a/x.json").read_text())

    def test_a_count_is_told_and_none_is_red(self):
        said = "   step ast: rc=0 in 44 s\n   step strata: rc=0 in 1 s\n"
        self.assertEqual(self.part("style", ["suite lint"], lambda *a: (0, said))[1]["counts"], {"suite lint": 4})
        for code, text, words in ((0, "", "gave no count"), (1, said, "ended with 1"), (-9, "", "ended with -9")):
            rc, a = self.part("style", ["suite lint"], lambda *_, code=code, text=text: (code, text))
            self.assertEqual((rc, any(words in w for w in a["wrong"])), (1, True), a)

    def test_the_form_since_the_commit_that_the_plan_starts_from(self):
        called = []
        run = lambda cmd, *_: called.append(cmd[1:]) or (0, "rust_form: 3 files: 1 by x")  # noqa: E731
        for asked, args in ((f"{'a' * 12}..{'b' * 12}: the push", ["--base", "a" * 12]), ("everything at bbbb", ["--all"])):
            with mock.patch.object(ci_part, "run", run), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ci_part.of_suites(["format"], asked), ({"suite format": 3}, []))
            self.assertEqual(called.pop(), args)

    def test_tests_that_ran_none_are_red(self):
        rc, a = self.part("tests-1", ["tests coral-collections"], lambda *_: (0, "test result: ok. 0 passed; 0 failed"))
        self.assertEqual((rc, a["wrong"]), (1, ["tests coral-collections gave no count"]))

    def test_a_job_without_items_answers(self):
        self.assertEqual(self.part("proofs", [], None), (0, {"job": "proofs", "commit": mock.ANY, "counts": {}, "wrong": []}))

    def test_a_job_of_proofs_reckons_with_the_folder_it_has(self):
        """BUILT is what the action said; what changed since the folder was kept is what ci_times.py wrote."""
        asked = ["verus coral-collections", "verus coral-shared-h100"]

        def prove(cmd, *_):
            names = cmd[cmd.index("--crates") + 1:cmd.index("--answer")]
            self.assertEqual("--apart" in cmd, built == "true" and changed is not None)
            Path(cmd[-1]).write_text(json.dumps({"proved": dict.fromkeys(names, 7), "wrong": []}))
            return 0, ""
        for built, changed, on in (("true", [], None), ("true", None, asked[1:]), ("false", [], asked[1:]), ("", [], asked[1:]), ("true", ["outside.lock"], asked[1:])):
            with self.subTest((built, changed)), tempfile.TemporaryDirectory() as d:
                if changed is not None:
                    Path(d, ci_times.CHANGED).write_text(json.dumps(changed))
                Path(d, "p").write_text(json.dumps({"stage": "request", "jobs": {"proofs": asked}, "why": ["planted"]}))
                with mock.patch.dict("os.environ", {"BUILT": built, "CARGO_TARGET_DIR": f"{d}/target", "RUNNER_TEMP": d}), mock.patch.object(sys, "argv", ["ci_part.py", "proofs", "--plan", f"{d}/p", "--answer", f"{d}/x"]), \
                        mock.patch.object(stages, "trees", lambda: TREES), mock.patch.object(ci_part, "run", prove), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(ci_part.main(), 0)
                a = json.loads(Path(d, "x").read_text())
                self.assertEqual((a.get("goes_on"), set(a["counts"])), (on, set(asked) - set(on or ())))

    def test_a_job_that_is_cut_has_said_so_before(self):
        def cut(*_):
            raise KeyboardInterrupt
        with tempfile.TemporaryDirectory() as d:
            Path(d, "p").write_text(json.dumps({"jobs": {"clippy": ["suite clippy"]}, "why": ["planted"], "range": "planted"}))
            with mock.patch.object(sys, "argv", ["ci_part.py", "clippy", "--plan", f"{d}/p", "--answer", f"{d}/x"]), mock.patch.object(ci_part, "run", cut), self.assertRaises(KeyboardInterrupt):
                ci_part.main()
            self.assertEqual(json.loads(Path(d, "x").read_text())["wrong"], ["it was cut before it ended"])


if __name__ == "__main__":
    unittest.main()
