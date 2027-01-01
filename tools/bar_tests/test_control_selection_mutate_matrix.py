"""ControlSelection part: coral-main-quick's lint-mutate and lint-manual matrices match the shard counts their lint.sh
runs pass. Alone in
its file and naming the workflow by its literal name, so plan() links an edit of that workflow to this one test."""

import importlib.util
import os
import re
import subprocess
import tempfile
from pathlib import Path

from bar_harness import HERE, wf_job


class ControlSelectionMutateMatrix:
    PART_OF = "ControlSelection"

    def test_mutate_matrix_matches_the_shard_count(self):
        job = wf_job("lint-mutate", "coral-main-quick.yml")  # literal: an edit of the workflow selects this test
        m = re.search(r'CORAL_LINT_MUTATE_SHARD="\$SHARD/(\d+)" bash coral/tools/lint\.sh --no-base --only mutate', job)
        self.assertIsNotNone(m, "coral-main-quick lint-mutate must pass CORAL_LINT_MUTATE_SHARD=$SHARD/N")
        full = re.search(r"(?m)^        shard: \[([0-9, ]+)\]$", job)
        self.assertIsNotNone(full)
        self.assertEqual([int(x) for x in full.group(1).split(",")], list(range(1, int(m.group(1)) + 1)))

    def test_main_asks_first_what_a_check_had_no_answer_for(self):
        """`planted-unasked:` in the message of a landing: lint.sh's mutate_first, over a repository of its own and a stand-in for the tool."""
        text = (HERE / "lint.sh").read_text()
        body = text[text.index("FIRST_S=150\n"):text.index("\nstep mutate mutate_shard\n")]
        job = wf_job("lint-mutate", "coral-main-quick.yml")
        depth, most = (int(re.search(rf"{word}(\d+)", job)[1]) for word in ("fetch-depth: ", "CORAL_LINT_MUTATE_FIRST="))
        self.assertGreater(depth, most)  # else it reads fewer messages than it says
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            faults, tool = root / "coral/config/planted-faults", root / "tool"
            faults.mkdir(parents=True)
            for name, edit in (("PF-a.mut-x", True), ("PF-a.mut-old", True), ("PF-a.mut-inside", False), ("PF-b.mut-y", True)):
                (faults / f"{name}.toml").write_text(f'[[planted_features.expect."{name}".edit]]\n' if edit else "[a]\n")
            tool.write_text('#!/bin/bash\necho "$*" >> "$(dirname "$0")/asked"\necho "$SAYS"\n')
            tool.chmod(0o755)
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@example.com", *a], check=True, capture_output=True)  # noqa: E731
            git("init", "-q")
            git("add", "-A")
            git("commit", "-qm", "Old\n\nplanted-unasked: PF-a.mut-old")
            git("commit", "-q", "--allow-empty", "-m", "A landing\n\nplanted-unasked: PF-a.mut-x PF-a.mut-inside PF-a.mut-gone PF-b.mut-y\r\nbar: now\n")
            git("commit", "-q", "--allow-empty", "-m", "The newest")
            ask = lambda n, says="ok": subprocess.run(["bash", "-c", f'{body}\nmutate_first a c'], env={**os.environ, "ws": f"{d}/coral", "vm": str(tool), "CORAL_LINT_MUTATE_FIRST": n, "SAYS": says}, capture_output=True, text=True)  # noqa: E731
            for n, says, rc, asked in (("2", "ok", 0, ["PF-a.mut-x"]), ("2", "BROKEN  PF-a.mut-x", 1, ["PF-a.mut-x"]), ("3", "ok", 0, ["PF-a.mut-old", "PF-a.mut-x"]), ("1", "ok", 0, None), ("", "ok", 0, None)):
                with self.subTest(n=n, says=says):
                    (root / "asked").unlink(missing_ok=True)
                    r = ask(n, says)
                    self.assertEqual(r.returncode, rc, r.stderr)
                    got = (root / "asked").read_text() if (root / "asked").exists() else None
                    self.assertEqual(got, asked and f"verus-mutants compile --manifest-path {d}/coral " + " ".join(f"--mutant {x}" for x in asked) + "\n")

    def test_manual_matrix_matches_the_shard_count(self):
        job = wf_job("lint-manual", "coral-main-quick.yml")  # literal: an edit of the workflow selects this test
        m = re.search(r'CORAL_LINT_MANUAL_SHARD="\$SHARD/(\d+)" bash coral/tools/lint\.sh --no-base --only manual', job)
        self.assertIsNotNone(m, "coral-main-quick lint-manual must pass CORAL_LINT_MANUAL_SHARD=$SHARD/N")
        full = re.search(r"(?m)^        shard: \[([0-9, ]+)\]$", job)
        self.assertIsNotNone(full)
        self.assertEqual([int(x) for x in full.group(1).split(",")], list(range(1, int(m.group(1)) + 1)))
        # the small checks that are no mutants go with the shortest shard
        spec = importlib.util.spec_from_file_location("mutate_shard", HERE / "mutate_shard.py")
        ms = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ms)
        n = int(m.group(1))
        load = ms.manual_loads([{"package": p} for p in ms.MANUAL_S for _ in range(9)], list(ms.MANUAL_S), n)
        cost = [sum(load[p] for p in x) for x in ms.assign(load, n)]
        # a job has 600 s, and the one with the small checks runs the format check too, 170 s at most. A shard took up to 1.33 times the sum of its seconds on a build machine.
        self.assertLess(1.33 * max(cost), 600, cost)
        self.assertLess(1.33 * min(cost) + 170, 600, cost)
        self.assertEqual(set(re.findall(r"matrix\.shard == (\d+)", job)), {str(cost.index(min(cost)) + 1)}, cost)
