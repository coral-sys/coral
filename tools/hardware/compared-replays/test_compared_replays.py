#!/usr/bin/env python3
"""round.py on made-up logs: a clean run is clean, and each fault of a log is refused for that fault. No card, no cluster.

Run: python3 coral/tools/hardware/compared-replays/test_compared_replays.py"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import round as rounds  # noqa: E402

COMMIT = "c" * 40
RUN = {"name": "a", "server": "s", "cases": ["brought32x512"], "others": ["brought32x512"], "pays": ["brought32x512"], "minutes": 5}
WITHOUT, WITH = (f"32 512 1506 {x * 64}" for x in "ab")
PROGRAM = f"""[  1.0 s] PLAN {WITHOUT}
[  1.0 s] plan 20 has the line {WITHOUT}
[  1.0 s] plan 39 has the line {WITH}
[  2.0 s] brought32x512: plan 39 Using(RowBucket {{ rows: 32, steps: 512 }})
[  3.0 s] LINE brought32x512 | the graph, four queued | ODD 0 of 300 | 5 bytes a round | scratch differs in 0 | 1.0 ms a round
[  3.0 s] LINE brought32x512 | the graph, one round at a time | ODD 0 of 100 | 5 bytes a round | scratch differs in 0 | 1.0 ms a round
[  3.0 s] LINE brought32x512 | its launches with no wait, four queued | ODD 0 of 100 | 5 bytes a round | scratch differs in 0 | 1.0 ms a round
[  3.0 s] LINE brought32x512 | others' pages and states behind the graph | ODD 0 of 1 | 7 pieces | 1.0 ms a round
[  3.0 s] LINE brought32x512 | control: one pointer moved by a row | SEEN 4 of 4 | 5 bytes a round | scratch differs in 0 | 1.0 ms a round
"""
LOG = f"""node n1, job 77, driver amdgpu 7, start 2026-01-02T03:04:05Z, commit {COMMIT}, program abc
firmware MEC of the node's GPUs: 0x60
program: exit 101 at 2026-01-02T03:14:05Z
ROUND GOOD: brought32x512
"""


class Judge(unittest.TestCase):
    def verdict(self, program: str = PROGRAM, log: str = LOG) -> rounds.Verdict:
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "program.log").write_text(program)
            (Path(d) / "run.log").write_text(log)
            return rounds.judge(Path(d), RUN, COMMIT)

    def test_a_clean_run(self):
        v = self.verdict()
        self.assertEqual((v.why, v.rounds, v.kinds, v.job, v.firmware), ([], 500, 1, "77", "0x60"))
        self.assertEqual(v.paid, [WITH])  # the plan that the case took, and not the other of its size

    def test_each_fault_is_refused_for_itself(self):
        for what, program, log, says in (
            ("a round that differs", PROGRAM.replace("ODD 0 of 300", "ODD 1 of 300"), LOG, "1 of 300 rounds differ"),
            ("another's page that differs", PROGRAM.replace("ODD 0 of 1 |", "ODD 1 of 1 |"), LOG, "1 of 1 rounds differ"),
            ("a fault that was not seen", PROGRAM.replace("SEEN 4 of 4", "SEEN 3 of 4"), LOG, "seen in 3 of 4"),
            ("too few rounds", PROGRAM.replace("ODD 0 of 300", "ODD 0 of 299"), LOG, "299 rounds, not 300"),
            ("no planted fault", re.sub(r".*control:.*\n", "", PROGRAM), LOG, "no planted fault"),
            ("a case that did not run", PROGRAM.replace("brought32x512", "brought32x320"), LOG, "0 rounds, not 300"),
            ("a line in another form", PROGRAM.replace("SEEN 4 of 4", "SEEN"), LOG, "a line that is not read"),
            ("no plan is named", PROGRAM.replace("plan 39 Using", "Using"), LOG, "no plan is named"),
            ("no end", PROGRAM, LOG.replace("ROUND GOOD", "ROUND BAD"), "its last line"),
            ("cut off", PROGRAM, "", "its last line: no log"),
            ("another commit", PROGRAM, LOG.replace(COMMIT, "d" * 40), "another commit"),
        ):
            with self.subTest(what):
                why = self.verdict(program, log).why
                self.assertTrue(any(says in x for x in why), why)


class Lists(unittest.TestCase):
    TEXT = f"# A list.\n# round: old\ngpus 2\n{WITH} compared 5 {'e' * 40}\n"

    def test_the_round_and_each_line_are_new_and_nothing_else(self):
        v = Judge.verdict(Judge())
        got = rounds.written(self.TEXT, rounds.round_line(COMMIT, [v]), [f"{WITH} compared 77 {COMMIT}"])
        self.assertEqual(got, "# A list.\n# round: 2026-01-02 from 03:04 to 03:14 (UTC), by the program of cccccccc; 1 of 1 kinds of planted faults were seen in every round of theirs; the GPUs' firmware: MEC 0x60\n"
                              f"gpus 2\n{WITH} compared 77 {COMMIT}\n")

    def test_the_smallest_step_comes_first(self):
        mine = [f"{size} {n * 64} compared 7 {COMMIT}" for size, n in (("32 2432 1112", "1"), ("32 2432 149", "2"), ("7 8 9", "3"))]
        self.assertEqual([x.split()[2] for x in rounds.written(self.TEXT, "# round: x", mine).splitlines()[3:]], ["9", "149", "1112"])

    def test_a_list_without_its_place_and_a_plan_twice_are_refused(self):
        one = f"{WITH} compared 77 {COMMIT}"
        for text, mine in ((self.TEXT, []), (self.TEXT, [one, one]), (self.TEXT.replace("# round: old\n", ""), [one])):
            with self.subTest(mine), self.assertRaises(rounds.Bad):
                rounds.written(text, "# round: x", mine)


class Tree(unittest.TestCase):
    """The files of this tree agree with each other."""

    def test_the_lists_and_the_runs_agree(self):
        said = rounds.table()
        for run in said["runs"]:
            self.assertLessEqual({*run["pays"], *run["others"]}, set(run["cases"]), run["name"])
        for name in sorted({s["list"] for s in said["servers"].values()}):
            text = (rounds.ROOT / rounds.LISTS / name).read_text(encoding="utf-8")
            pays = [case for run in said["runs"] if said["servers"][run["server"]]["list"] == name for case in run["pays"]]
            self.assertEqual(len(pays), len(rounds.listed(text)), name)
            self.assertEqual(sum(line.startswith(rounds.ROUND) for line in text.splitlines()), 1, name)

    def test_the_plan_lines_are_made_with_the_pages_of_the_start(self):
        text = re.sub(r"[\s_]", "", (rounds.ROOT / "coral/tests/plans/tests/compared_plan_lines.rs").read_text(encoding="utf-8"))
        for name, server in rounds.table()["servers"].items():
            window = f"Some({server['window']})" if "window" in server else "None"
            pages = f"Some(({server['pages']},{window}))" if "pages" in server else "None"
            self.assertIn(f'Server{{name:"{name}",target:"{server["target"]}",gpus:{server["gpus"]},pages:{pages},}}', text, name)
            if "pages" in server:
                told = dict(zip(server["options"][::2], server["options"][1::2], strict=True))
                self.assertEqual((told["--pages"], told.get("--window-kept-pages")), (str(server["pages"]), str(server["window"]) if "window" in server else None), name)

    @unittest.skipUnless(shutil.which("bash"), "no bash")
    def test_the_scripts_are_whole(self):
        for name in ("run.sh", "node.sh", "on-pool.sh"):
            self.assertEqual(subprocess.run(["bash", "-n", str(HERE / name)], capture_output=True, text=True).stderr, "", name)

    def test_the_node_refuses_a_run_without_its_settings(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "run.env").write_text("COMMIT=x\n")
            done = subprocess.run(["bash", str(HERE / "node.sh"), d], capture_output=True)
            self.assertEqual((done.returncode, (Path(d) / "run.log").read_text()), (3, "ROUND VOID: run.env says no TARGET\n"))


if __name__ == "__main__":
    unittest.main()
