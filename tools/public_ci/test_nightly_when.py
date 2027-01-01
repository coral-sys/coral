#!/usr/bin/env python3
"""nightly_when.py leaves a night to another run only on a clear yes, a full green run alone stops the clock, and nightly.yml has the form that makes both true. Each way to go wrong has a planted case."""
from __future__ import annotations

import contextlib
import http.client
import io
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ci_workflows as rules  # noqa: E402
import nightly_when as when  # noqa: E402

REPO = "o/c"
DAY = int(datetime(2027, 1, 2, tzinfo=timezone.utc).timestamp()) // 86400


def stamp(at: str) -> float:
    return datetime.fromisoformat(f"2027-01-{at}:00+00:00").timestamp()


class GitHub:
    """What GitHub says of some runs. Each run: its number, when it was created (`02T08:10`), how it ended or `at work` or `queued`, and the artifacts that it left; all else as of a start by timer."""

    def __init__(self, *runs: dict) -> None:
        self.runs, self.asked = {r["id"]: r for r in runs}, []

    def __call__(self, url: str) -> dict:
        self.asked.append(url)
        if url.startswith("workflows/nightly.yml/runs?branch=main&"):
            return {"workflow_runs": list(self.runs.values())}
        if m := re.fullmatch(r"runs/(\d+)/artifacts\?per_page=100", url):
            return {"artifacts": self.runs[int(m[1])]["left"]}
        return self.runs[int(re.fullmatch(r"runs/(\d+)", url)[1])]


def run(n: int, at: str, how: str = "at work", left: tuple = (), event: str = "schedule", attempt: int = 1, expired: bool = False, **more) -> dict:
    here, sha = {"full_name": REPO}, f"{n:040x}"
    busy = {"at work": "in_progress", "queued": "queued"}.get(how)
    return {"id": n, "created_at": f"2027-01-{at}:00Z", "status": busy or "completed", "conclusion": None if busy else how, "event": event, "run_attempt": attempt, "head_branch": "main", "head_sha": sha,
            "path": ".github/workflows/nightly.yml", "repository": here, "head_repository": here,
            "left": [{"name": x.replace("SHA", sha), "expired": expired, "workflow_run": {"id": n}} for x in left], **more}


PLAN, FULL = ("plan",), ("plan", "nightly-SHA")


class Case(unittest.TestCase):
    def setUp(self):
        p = mock.patch.dict("os.environ", {"GITHUB_REPOSITORY": REPO, "GITHUB_TOKEN": "t", "GITHUB_SERVER_URL": "https://github.com"})
        p.start()
        self.addCleanup(p.stop)

    def works(self, own: dict, *others: dict, clock: str = "09T12:00"):
        """OWN has its turn at CLOCK, which must not matter."""
        return when.decide(own["id"], own["run_attempt"], own["event"], GitHub(own, *others), stamp(clock))


class Decide(Case):
    def test_the_first_start_of_a_night_works(self):
        self.assertEqual(self.works(run(5, "02T08:10"))[:3], (True, DAY, "notice"))
        self.assertEqual(self.works(run(5, "02T08:10"), run(4, "01T08:10", "success", FULL), run(3, "01T15:00", "failure", PLAN))[:2], (True, DAY))

    def test_the_second_does_nothing_whatever_the_first_came_to(self):
        for how, left, loud, word in (("success", FULL, "notice", "passed"), ("failure", PLAN, "error", "FAILED"), ("timed_out", PLAN, "error", "FAILED"), ("at work", (), "notice", "is still running"),
                                      ("at work", PLAN, "notice", "is still running"), ("queued", (), "notice", "is still running")):
            with self.subTest(how):
                works, day, said, lines = self.works(run(5, "02T15:30"), run(4, "02T08:10", how, left))
                self.assertEqual((works, day, said), (False, DAY, loud))
                self.assertIn(word, lines[0])
                self.assertIn(f"https://github.com/{REPO}/actions/runs/4", lines[0])
                self.assertIn("ran nothing", lines[1])

    def test_what_does_not_count(self):
        own = run(5, "02T15:30")
        for what, other in {"cancelled behind its plan": run(4, "02T08:10", "cancelled", PLAN), "red before its plan": run(4, "02T08:10", "failure"), "a start that did nothing": run(4, "02T08:10", "success"),
                            "never began": run(4, "02T08:10", "startup_failure", PLAN), "a word that nobody knows": run(4, "02T08:10", "new word", PLAN), "ended without a word": run(4, "02T08:10", "success", PLAN, conclusion=None),
                            "a state that nobody knows": run(4, "02T08:10", "at work", status="new word"), "another branch": run(4, "02T08:10", "success", FULL, head_branch="x"),
                            "another workflow": run(4, "02T08:10", "success", FULL, path=".github/workflows/ci.yml"), "another event": run(4, "02T08:10", "success", FULL, event="pull_request"),
                            "another repository": run(4, "02T08:10", "success", FULL, head_repository={"full_name": "x/c"})}.items():
            with self.subTest(what):
                self.assertEqual(self.works(own, other)[:2], (True, DAY))
        self.assertFalse(self.works(own, run(4, "02T08:10", "success", FULL))[0])
        foreign = run(4, "02T08:10", "success", PLAN)
        foreign["left"][0]["workflow_run"]["id"] = 9
        self.assertTrue(self.works(own, foreign)[0])

    def test_the_night_is_the_utc_day_of_creation(self):
        late, early = run(4, "02T23:59", "success", FULL), run(5, "03T00:01")
        self.assertEqual(self.works(early, late)[:2], (True, DAY + 1))  # two minutes apart, and each its own night
        self.assertEqual(self.works(run(4, "02T23:59"), run(5, "03T00:01", "success", FULL))[:2], (True, DAY))
        self.assertEqual(self.works(run(6, "03T23:59"), early | {"status": "completed", "conclusion": "failure", "left": run(5, "03T00:01", "failure", PLAN)["left"]})[:2], (False, DAY + 1))

    def test_a_start_that_waits_past_midnight_keeps_its_night(self):
        own = run(5, "02T23:50")
        self.assertEqual(self.works(own, clock="03T04:00")[:2], (True, DAY))
        self.assertEqual(self.works(own, run(4, "02T20:00", "success", FULL), clock="03T04:00")[:2], (False, DAY))
        self.assertEqual(self.works(run(6, "03T08:00"), own, clock="03T08:01")[:2], (True, DAY + 1))  # it does the day before, and takes nothing from this one

    def test_a_start_over_a_day_late_does_the_day_on_which_it_comes(self):
        over = run(5, "03T02:50")  # due on the 2nd at 00:37
        self.assertEqual(self.works(over, run(4, "01T08:00", "success", FULL))[:2], (True, DAY + 1))
        self.assertEqual(self.works(run(6, "03T09:00"), run(5, "03T02:50", "success", FULL))[:2], (False, DAY + 1))  # that day's own start
        self.assertEqual(self.works(run(7, "04T08:00"), run(5, "03T02:50", "success", FULL), run(6, "03T09:00", "success"))[:2], (True, DAY + 2))  # and the next night is done

    def test_two_timed_starts_never_both_work_and_never_both_skip(self):
        for created in (("02T08:10", "02T08:10"), ("02T08:10", "02T15:00")):
            for first in (4, 5):  # whichever of them GitHub lets in first
                for end in (("success", FULL), ("failure", PLAN)):
                    a, b = run(4, created[0], "queued"), run(5, created[1], "queued")
                    one, two = (a, b) if first == 4 else (b, a)
                    did = [self.works(one | {"status": "in_progress"}, two)[0]]
                    one = run(one["id"], one["created_at"][8:16], *(end if did[0] else ("success",)))
                    did.append(self.works(two | {"status": "in_progress"}, one)[0])
                    self.assertEqual(sorted(did), [False, True], (created, first, end))

    def test_a_waiting_start_that_another_displaced_leaves_the_night_to_that_one(self):
        self.assertTrue(self.works(run(6, "02T16:00"), run(5, "02T15:30", "cancelled"))[0])

    def test_by_hand(self):
        hand = lambda n, at, *how: run(n, at, *how, event="workflow_dispatch")
        for other in (run(4, "02T08:10"), run(4, "02T08:10", "success", FULL), run(4, "02T08:10", "queued")):
            self.assertEqual(self.works(hand(5, "02T09:00"), other)[:2], (True, DAY))
        for how in (("at work",), ("queued",), ("success", FULL), ("failure", PLAN)):
            self.assertFalse(self.works(run(5, "02T15:00"), hand(4, "02T09:00", *how))[0], how)
            self.assertFalse(self.works(run(4, "02T08:10"), hand(5, "02T09:00", *how))[0], how)  # by hand while the timed one waited
        self.assertTrue(self.works(run(5, "02T15:00"), hand(4, "02T09:00", "cancelled", PLAN))[0])

    def test_a_run_that_is_started_again_works_and_keeps_its_night(self):
        again = run(4, "02T08:10", attempt=2)
        self.assertEqual(self.works(again, clock="04T10:00")[:2], (True, DAY))
        self.assertEqual(self.works(again, run(5, "02T15:00", "success", FULL))[:2], (True, DAY))
        self.assertFalse(self.works(run(5, "02T15:00"), again)[0])
        self.assertFalse(self.works(run(3, "02T07:00"), again)[0])  # it is at work for its night, though it is the later one
        self.assertTrue(self.works(run(5, "03T08:10"), again)[0])

    def test_every_doubt_runs_the_night(self):
        own, done = run(5, "02T15:30"), run(4, "02T08:10", "success", FULL)
        self.assertFalse(self.works(own, done)[0])
        for e in (http.client.IncompleteRead(b"x"), TimeoutError(), ConnectionResetError(), ValueError("no JSON"), RecursionError()):
            for broken in ("runs/5", "workflows/", "runs/4/"):
                hub = GitHub(own, done)

                def ask(url, hub=hub, broken=broken, e=e):
                    if url.startswith(broken):
                        raise e
                    return hub(url)
                works, day, loud, lines = when.decide(5, 1, "schedule", ask, stamp("02T16:00"))
                self.assertEqual((works, day, loud), (True, DAY, "warning"), (e, broken))
                self.assertIn(type(e).__name__, lines[0])
        for key in ("id", "created_at", "status", "conclusion", "event", "run_attempt", "head_branch", "path", "repository", "head_repository"):
            self.assertTrue(self.works(own, {k: v for k, v in done.items() if k != key} | ({"id": 4, "status": "x"} if key in ("id", "run_attempt") else {}))[0], key)
        for answer in ({}, {"workflow_runs": None}, {"workflow_runs": [None]}, [], None):
            self.assertTrue(when.decide(5, 1, "schedule", lambda url, a=answer: own if url == "runs/5" else a, stamp("02T16:00"))[0], answer)
        self.assertTrue(self.works(own, done | {"created_at": "2027-01-02T08:10:00"})[0])  # no zone


class Late(Case):
    def late(self, *runs: dict, now: str = "06T00:00"):
        return when.late(GitHub(*runs), stamp(now))

    def test_the_clock(self):
        full = run(4, "02T08:00", "success", FULL)
        self.assertEqual(self.late(full, now="04T00:00"), [])  # 40 hours
        [line] = self.late(full, now="04T01:00")
        self.assertIn("no full green run in the last 41 hours", line)
        self.assertIn("actions/runs/4", line)

    def test_a_red_night_and_a_green_start_that_did_nothing_do_not_stop_the_clock(self):
        nights = [run(4, "02T08:00", "success", FULL), run(5, "03T08:00", "failure", PLAN), run(6, "03T15:00", "success")]
        [line] = self.late(*nights, now="04T08:00")
        self.assertIn("no full green run in the last 48 hours", line)
        self.assertIn("actions/runs/4", line)
        self.assertIn("A newer full run FAILED: https://github.com/o/c/actions/runs/5", line)
        self.assertEqual(self.late(*nights, run(7, "04T07:00", "success", FULL), now="04T08:00"), [])

    def test_the_newest_red_one_is_named_and_one_without_a_plan_is_not(self):
        [line] = self.late(run(4, "02T08:00", "success", FULL), run(5, "03T08:00", "failure", PLAN), run(6, "04T08:00", "failure", PLAN), run(7, "04T09:00", "failure"))
        self.assertIn("FAILED: https://github.com/o/c/actions/runs/6", line)
        [line] = self.late(run(4, "02T08:00", "success", FULL), run(7, "04T09:00", "failure"), run(8, "04T10:00"), run(9, "04T11:00", "cancelled", PLAN))
        self.assertNotIn("FAILED", line)

    def test_starts_that_did_nothing_alone(self):
        for runs in ([run(n, "02T08:00", "success") for n in (4, 5, 6)], [run(4, "02T08:00", "success", PLAN)], []):
            [line] = self.late(*runs, now="02T09:00")
            self.assertIn("no full green run found", line)

    def test_without_a_green_one_no_red_one_is_called_newer(self):
        [line] = self.late(run(4, "02T08:00", "failure", PLAN), run(5, "02T12:00", "success", PLAN))
        self.assertTrue(line.endswith("in the last 2 completed runs. A full run FAILED: https://github.com/o/c/actions/runs/4"), line)

    def test_a_name_counts_only_with_its_own_commit_run_and_place(self):
        for bad in (run(4, "05T08:00", "success", ("plan", "nightly-" + "a" * 40)), run(4, "05T08:00", "failure", FULL), run(4, "05T08:00", "success", FULL, head_branch="x"),
                    run(4, "05T08:00", "success", FULL, event="pull_request"), run(4, "05T08:00", "success", FULL, head_repository={"full_name": "x/c"})):
            [line] = self.late(bad)
            self.assertIn("no full green run found", line)

    def test_evidence_that_expired_is_not_known_and_never_green(self):
        [line] = self.late(run(4, "05T08:00", "success", FULL, expired=True))
        self.assertIn("unknown because its artifact has expired", line)
        self.assertNotIn("green run in the last", line)

    def test_a_list_that_cannot_be_read_says_just_that(self):
        for e in (http.client.IncompleteRead(b"x"), TimeoutError(), ValueError("x"), KeyError("x"), RecursionError(), OverflowError(), AssertionError()):
            def ask(url, e=e):
                raise e
            [line] = when.late(ask)
            self.assertRegex(line, r"^Nightly: last full green run is unknown because .* could not be read \(\w+\)\.$")
        self.assertIn("could not be read", when.late(lambda url: {})[0])

    def test_it_ends_whatever_github_does(self):
        answer = threading.Event()
        self.addCleanup(answer.set)
        [line] = when.late(lambda url: answer.wait() and {}, within=0.2)  # it comes back while the question still waits
        self.assertFalse(answer.is_set())
        self.assertIn("could not be read (TimeoutError)", line)
        self.assertLessEqual(when.late.__defaults__[2], 60)

    def test_few_are_looked_at(self):
        hub = GitHub(*(run(n, "02T08:00", "success") for n in range(4, 44)))
        when.late(hub)
        self.assertEqual(len(hub.asked), 1 + when.LOOKS)


class Step(Case):
    def test_what_the_job_writes(self):
        own, red = run(5, "02T15:30"), run(4, "02T08:10", "failure", PLAN)
        for others, works in (((red,), "false"), ((), "true")):
            with tempfile.TemporaryDirectory() as d, mock.patch.dict("os.environ", {"GITHUB_RUN_ID": "5", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_EVENT_NAME": "schedule"}), \
                    mock.patch.object(when.decide, "__defaults__", (GitHub(own, *others), None)), contextlib.redirect_stdout(io.StringIO()) as said:
                self.assertEqual(when.main(["--github-output", f"{d}/o", "--summary", f"{d}/s"]), 0)
                self.assertEqual(Path(d, "o").read_text(), f"day={DAY}\nworks={works}\n")
                if others:
                    self.assertTrue(Path(d, "s").read_text().startswith("Tonight's full Nightly FAILED: https://github.com/o/c/actions/runs/4\n"))
                    self.assertIn("\n::error title=Nightly::Tonight's full Nightly FAILED", said.getvalue())

    def test_a_step_that_dies_gives_no_answer(self):
        """Then the job `night` is red, and by nightly.yml the night runs all the same."""
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([sys.executable, str(HERE / "nightly_when.py"), "--github-output", f"{d}/o"], env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertFalse(Path(d, "o").exists())


class Form(unittest.TestCase):
    """nightly.yml: its conditions, played by GitHub's rules, and each rule of ci_workflows.py with a planted fault."""

    def setUp(self):
        self.flows, self.actions = rules.files(HERE.parents[1])
        self.text = self.flows["nightly.yml"]
        self.jobs = rules.read(self.text)["jobs"]

    def ends(self, night: str, works: str, plan: str = "success", shard: str = "success") -> dict[str, str]:
        """How each job ends. Each `if` here says `!cancelled()` or `always()`, so GitHub reads it alone and does not ask for success of what stands before."""
        got = {"night": night}
        for k, would in (("plan", plan), ("shard", shard), ("summary", "")):
            text = self.jobs[k]["if"].removeprefix("${{").removesuffix("}}")
            self.assertRegex(text, r"!cancelled\(\)|always\(\)")
            text = re.sub(r"needs\.(\w+)\.result", lambda m: repr(got[m[1]]), text.replace("!cancelled()", "True").replace("always()", "True").replace("needs.night.outputs.works", repr(works)))
            self.assertRegex(text, r"^[\w\s'!=&|()]+$")
            runs = eval(text.replace("&&", " and ").replace("||", " or ").strip())
            got[k] = "skipped" if not runs else would or ("success" if {got[n] for n in self.jobs[k]["needs"]} == {"success"} else "failure")
        return got

    def test_a_skip_starts_no_other_job(self):
        self.assertEqual(self.ends("success", "false"), {"night": "success", "plan": "skipped", "shard": "skipped", "summary": "skipped"})

    def test_a_night_that_works(self):
        self.assertEqual(set(self.ends("success", "true").values()), {"success"})
        self.assertEqual(self.ends("success", "true", shard="failure")["summary"], "failure")
        self.assertEqual(self.ends("success", "true", plan="failure"), {"night": "success", "plan": "failure", "shard": "skipped", "summary": "failure"})

    def test_when_the_job_night_fails_the_night_runs_and_is_red(self):
        for works in ("", "false", "true"):
            self.assertEqual(self.ends("failure", works), {"night": "failure", "plan": "success", "shard": "success", "summary": "failure"})
        self.assertEqual(self.ends("success", "")["plan"], "success")

    def refused(self, words: str, old: str, new: str):
        self.assertIn(old, self.text)
        bad = rules.faults({**self.flows, "nightly.yml": self.text.replace(old, new, 1)}, self.actions)
        self.assertTrue(any(words in b for b in bad), f"{words!r} not in {bad}")

    def test_the_timers(self):
        spare = re.search(r"    - cron: '7 8 \* \* \*'.*\n", self.text)[0]
        for new in ("", "    - cron: '7 2 * * *'\n", "    - cron: '0 8 * * *'\n", "    - cron: '7 8 * * 1'\n", "    - cron: '7 */8 * * *'\n", spare + "    - cron: '7 16 * * *'\n"):
            self.refused("two timers a day", spare, new)
        self.refused("two timers a day", "  workflow_dispatch:\n", "")
        self.refused("two timers a day", "  workflow_dispatch:\n", "  workflow_dispatch:\n  push:\n    branches: [main]\n")

    def test_the_groups(self):
        self.refused("the timed starts are one group", "|| 'nightly-hand'", "|| 'nightly'")
        self.refused("the timed starts are one group", "&& 'nightly'", "&& github.run_id")
        self.refused("the timed starts are one group", "cancel-in-progress: false", "cancel-in-progress: true")

    def test_the_job_night(self):
        w = "job night: it is not in its form"
        self.refused(w, "nightly_when.py --github-output \"$GITHUB_OUTPUT\" --summary", "nightly_when.py --summary")
        self.refused(w, "--summary \"$GITHUB_STEP_SUMMARY\"\n\n", "--summary \"$GITHUB_STEP_SUMMARY\"; echo works=false >> \"$GITHUB_OUTPUT\"\n\n")
        self.refused(w, "works: ${{ steps.when.outputs.works }}", "works: 'false'")
        self.refused(w, "      actions: read ", "      actions: none ")
        self.refused(w, "  night:\n", "  night:\n    if: github.event_name == 'schedule'\n")
        self.refused(w, "        id: when\n", "        id: when\n        if: github.event_name == 'schedule'\n")
        self.refused("a right to write", "      actions: read ", "      actions: write ")

    def test_what_follows_it(self):
        self.refused("job plan: it is not in its form", " && (needs.night.result != 'success' || needs.night.outputs.works != 'false') }}\n    runs-on", " && needs.night.outputs.works == 'true' }}\n    runs-on")
        self.refused("job plan: it is not in its form", "    needs: [night]\n", "")
        self.refused("its four jobs", "  shard:\n", f"  more:\n    runs-on: {rules.MACHINE}\n    timeout-minutes: 5\n    steps:\n      - run: 'true'\n\n  shard:\n")
        self.refused("job plan: it is not in its form", "${DAY:+--day \"$DAY\"} ", "")
        self.refused("job plan: it is not in its form", "DAY: ${{ needs.night.outputs.day }}", "DAY: ''")
        self.refused("job shard: it is not in its form", "    if: ${{ !cancelled() && needs.plan.result == 'success' }}", "    #")
        self.refused("job shard: it is not in its form", "needs.plan.result == 'success'", "needs.plan.result != 'skipped'")
        self.refused("job summary: it is not in its form", "needs: [night, plan, shard]", "needs: [plan, shard]")
        self.refused("job summary: it is not in its form", "${{ always() && (", "${{ success() && (")

    def test_the_name_of_a_full_green_run(self):
        w = "job summary: it is not in its form"
        last = self.text[self.text.index("      # The last step"):]
        self.refused(w, last, "")
        self.refused(w, "name: nightly-${{ github.sha }}", "name: nightly-x")
        self.refused(w, last, last.replace("      - uses: actions/upload", "      - if: always()\n        uses: actions/upload"))
        self.refused(w, last, last + "      - run: 'true'\n")
        self.refused(w, "        run: python3 tools/public_ci/ci_verdict.py\n", "        run: python3 tools/public_ci/ci_verdict.py || true\n")
        self.refused(w, "--commit \"$GITHUB_SHA\" --summary \"$GITHUB_STEP_SUMMARY\"\n", "--commit \"$GITHUB_SHA\" --summary \"$GITHUB_STEP_SUMMARY\" || true\n")
        self.refused(w, "      - name: How many of how many\n", "      - name: How many of how many\n        if: success()\n")
        self.refused("job plan: it is not in its form", "          name: plan\n          path: plan.json\n", "          name: nightly-${{ github.sha }}\n          path: plan.json\n")

    def test_what_a_reviewer_could_change_and_stay_green(self):
        top, last, plan = "at the top stand", "job summary: it is not in its form", "job plan: it is not in its form"
        many = "      - name: How many of how many\n"
        self.refused(last, "          NEEDS: ${{ toJSON(needs) }}\n", "          NEEDS: '{\"night\": {\"result\": \"success\"}}'\n")
        self.refused(top, "defaults:\n", "env:\n  BASH_ENV: x\n\ndefaults:\n")
        self.refused(last, "    name: Nightly summary\n", "    name: Nightly summary\n    env:\n      BASH_ENV: x\n")
        self.refused(top, "    shell: bash\n", "    shell: bash -c true {0}\n")
        self.refused(last, "    name: Nightly summary\n", "    name: Nightly summary\n    defaults:\n      run:\n        shell: bash -c true {0}\n")
        self.refused(last, many, many + "        env:\n          PYTHONPATH: x\n")
        self.refused(last, many, many + "        working-directory: x\n")
        at = self.text.index("  summary:\n")
        for job, old, new in ((last, "          persist-credentials: false\n", "          persist-credentials: false\n          repository: x/y\n"), (last, "          persist-credentials: false\n", "          persist-credentials: false\n          ref: x\n")):
            self.refused(job, self.text[at:], self.text[at:].replace(old, new, 1))
        self.refused(plan, "      - uses: actions/upload-artifact", "      - run: sed -i s/a/b/ plan.json\n      - uses: actions/upload-artifact")
        self.refused(plan, "shards: ${{ steps.plan.outputs.shards }}", "shards: '[]'")
        self.refused("job shard: it is not in its form", "--answer \"answers/$SHARD.json\"\n", "--answer \"answers/$SHARD.json\" || true\n")
        self.refused("job shard: it is not in its form", "      fail-fast: false\n", "")
        self.refused("without inputs", "  workflow_dispatch:\n", "  workflow_dispatch:\n    inputs:\n      x:\n        type: string\n")


if __name__ == "__main__":
    unittest.main()
