import importlib.util
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from bar_harness import HERE, clean_env, control_shards, listed_once, wf_job

class ControlSelectionShards:
    PART_OF = "ControlSelection"

    @staticmethod
    def shard_units(stdout: str, every: dict[str, list[str]]) -> list[tuple[str, str]]:
        """The (suite, test id) pairs one --shard --dry-run prints; a suite line with no ids runs the whole suite."""
        units = []
        for ln in stdout.splitlines():
            if not ln.startswith("== lint-controls: python3 "):
                continue
            suite, *args = ln.split("python3 ", 1)[1].split()
            ids, it = [], iter(args)
            for a in it:
                if a in ("-j", "--durations"):
                    next(it)
                else:
                    ids.append(a)
            units += [(suite, i) for i in (ids or every[suite])]
        return units

    def partition_errors(self, shards: list[list[tuple[str, str]]], every: dict[str, list[str]]) -> list[str]:
        want = {(s, i) for s, ids in every.items() for i in ids}
        got = [u for shard in shards for u in shard]
        errs = [f"doubled {u}" for u in sorted(set(got)) if got.count(u) > 1]
        errs += [f"dropped {u}" for u in sorted(want - set(got))]
        errs += [f"unknown {u}" for u in sorted(set(got) - want)]
        return errs

    def test_shards_run_every_test_exactly_once(self):
        suites = [f.split()[0] for f in self.FULL]
        every = {s: listed_once(s) for s in suites}
        for s, ids in every.items():
            self.assertTrue(ids, f"{s} lists no tests")
        lint = subprocess.run(["python3", str(HERE / "test_lint.py"), "--list"], capture_output=True, text=True,
                              check=True, timeout=120).stdout.split()
        self.assertEqual(sorted(every["coral/tools/test_lint.py"]), sorted(lint))  # the lister matches test_lint's
        self.assertGreater(len(lint), 100)
        for n in (2, 3, 4):
            with self.subTest(n=n):
                shards = []
                for k in range(1, n + 1):
                    out = self.shard_runs(k, n)
                    self.assertEqual(out.returncode, 0, out.stderr)
                    if (k, n) == (2, 3):  # what is asked in this process is what the program says
                        self.assertEqual(self.shard_runs(k, n, anew=True).stdout, out.stdout)
                    shards.append(self.shard_units(out.stdout, every))
                self.assertEqual(self.partition_errors(shards, every), [])
                if n == 4:
                    # negative controls: the check sees a test dropped from a shard or run by two shards
                    dropped = [shards[0][1:], *shards[1:]]
                    self.assertEqual(self.partition_errors(dropped, every), [f"dropped {shards[0][0]}"])
                    doubled = [shards[0], shards[1] + [shards[0][0]], *shards[2:]]
                    self.assertEqual(self.partition_errors(doubled, every), [f"doubled {shards[0][0]}"])
                    # a bare suite line runs the whole suite, so a suite split by id and also printed bare doubles
                    bare = self.shard_units("== lint-controls: python3 ci/test_fresh_main_check.py", every)
                    self.assertTrue(self.partition_errors([*shards, bare], every))

    def test_shards_stay_balanced(self):
        # The slowest shard at most 1.3 times the fastest by the recorded seconds, on the real list and table.
        suites = [f.split()[0] for f in self.FULL]
        ids = {s: control_shards.suite_ids(s) for s in suites}
        table = control_shards.read_table()
        units = control_shards.units(suites, ids, table)

        def ratio(shards):
            loads = [sum(u[0] for u in s) for s in shards]
            return max(loads) / min(loads)

        self.assertLessEqual(ratio(control_shards.assign(units, 4)), 1.3)
        # negative control: a naive deal (test_lint by id stride, every other suite whole, suite i in shard i mod 4 + 1)
        # puts test_bar.py whole in one shard and fails the same bound
        old = [[] for _ in range(4)]
        for i, s in enumerate(suites):
            for j, u in enumerate(u for u in units if u[1] == s):
                old[j % 4 if s == "coral/tools/test_lint.py" else i % 4].append(u)
        self.assertGreater(ratio(old), 1.3)
        # negative control: one test heavier than a balanced shard cannot be dealt evenly, and the bound sees it
        heavy = [*units, (sum(u[0] for u in units) / 2, "coral/tools/test_bar.py", "Planted.test_heavy")]
        self.assertGreater(ratio(control_shards.assign(heavy, 4)), 1.3)

    def test_shard_runs_beside_test_lint_and_a_failed_part_fails_it(self):
        # A real (not --dry-run) shard on a stub tree: the other suites run in parts beside test_lint.py (its stub
        # waits for a part's marker file, so a serial run would fail it), and a part whose suite fails fails the
        # shard with that part's log printed.
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        tools = tmp / "coral" / "tools"
        (tmp / "ci").mkdir(parents=True)
        tools.mkdir(parents=True)
        shutil.copy(HERE / "lint_controls.sh", tools / "lint_controls.sh")
        shutil.copy(self.ROOT / "ci" / "suite_ran.py", tmp / "ci" / "suite_ran.py")
        ran = "print('Ran 1 test in 0.0s')"  # what lint_controls.sh asks of a passing suite
        suites = [f.split()[0] for f in self.FULL]
        (tools / "known_red.py").write_text(  # check passes; judge keeps the suite's own exit code
            "import sys\nsys.exit(int(sys.argv[sys.argv.index('--rc') + 1]) if 'judge' in sys.argv else 0)\n")
        (tools / "control_shards.py").write_text(  # --shard: every suite whole; --deal P: line i to part i mod P + 1
            "import sys\n"
            "if sys.argv[1] == '--shard':\n    print('\\n'.join(sys.argv[3:]))\n"
            "else:\n    for i, ln in enumerate(sys.stdin.read().splitlines()):\n"
            "        print(f'{i % int(sys.argv[2]) + 1}\\t{ln}')\n")
        marker = tmp / "part-started"
        for s in suites:
            if s == "coral/tools/test_lint.py":
                body = ("import pathlib, sys, time\nfor _ in range(200):\n"
                        f"    if pathlib.Path({str(marker)!r}).exists(): {ran}; sys.exit(0)\n    time.sleep(0.05)\n"
                        "print('test_lint stub: no part ran beside it'); sys.exit(1)\n")
            elif s == "coral/tools/test_bar.py":
                body = ("import os, pathlib, sys\n"
                        f"pathlib.Path({str(marker)!r}).touch()\n"
                        "if os.environ.get('PLANT_FAIL'): print('planted failure in test_bar stub'); sys.exit(1)\n"
                        f"{ran}\n")
            else:
                body = f"{ran}\n"
            (tmp / s).write_text(body)

        def shard(args=("--shard", "1/1"), **env):
            marker.unlink(missing_ok=True)
            return subprocess.run(["bash", "coral/tools/lint_controls.sh", *args], cwd=tmp,
                                  capture_output=True, text=True, timeout=60, env=clean_env(**env))

        out = shard()
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("lint-controls: part 2 of the entries beside test_lint.py:", out.stdout)
        self.assertNotIn("part 3 of", out.stdout)  # a shard deals over 2 parts
        # an unsplit run (the bar) deals over 4 parts, over 8 on a slot of 12 cores or more, and runs every suite once either way
        for jobs, parts, controls in (("6", 4, 6), ("16", 8, 12)):  # and so many lint controls at once
            out = shard((), CARGO_BUILD_JOBS=jobs)
            self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
            self.assertEqual(re.findall(r"part (\d+) of the entries", out.stdout), [str(k + 1) for k in range(parts)])
            self.assertIn(f"python3 coral/tools/test_lint.py -j {controls}\n", out.stdout)
            self.assertEqual(sorted(re.findall(r"rc 0 after \d+ s: python3 (\S+\.py)(?: -j \d+)?$", out.stdout, re.M)),
                             sorted(suites))
        # negative control: a failing suite in a part fails the shard, and its part's log is printed
        out = shard(PLANT_FAIL="1")
        self.assertEqual(out.returncode, 1, out.stdout + out.stderr)
        self.assertIn("planted failure in test_bar stub", out.stdout)
        self.assertRegex(out.stdout, r"lint-controls: rc 1 after \d+ s: python3 coral/tools/test_bar.py")

    def test_unlisted_suite_is_one_whole_unit(self):
        # A suite whose ids cannot be listed (missing, import error) still runs, whole, in exactly one shard.
        units = control_shards.units(["a.py", "b.py"], {"a.py": ["T.t1", "T.t2", "T.t3"], "b.py": None},
                                     {("a.py", "T.t1"): 5.0, ("b.py", "T.x"): 2.0, ("b.py", "T.y"): 3.0})
        # unknown a.py ids weigh a.py's median row; the unlisted b.py weighs the sum of its rows
        self.assertEqual(sorted(units, key=str), [(5.0, "a.py", "T.t1"), (5.0, "a.py", "T.t2"), (5.0, "a.py", "T.t3"),
                                                  (5.0, "b.py", None)])
        shards = control_shards.assign(units, 3)
        lines = [control_shards.plan_lines(s, ["a.py", "b.py"]) for s in shards]
        self.assertEqual(sum(ln == ["b.py"] or "b.py" in ln for ln in lines), 1)
        self.assertEqual(sorted(i for ln in lines for x in ln if x.startswith("a.py") for i in x.split("\t")[1:]),
                         ["T.t1", "T.t2", "T.t3"])
        self.assertIsNone(control_shards.suite_ids("coral/tools/no_such_suite.py"))  # a missing file is unlisted

    def test_record_reads_both_log_forms(self):
        lint, bar = control_shards.suite_ids("coral/tools/test_lint.py")[0], control_shards.suite_ids(
            "coral/tools/test_bar.py")[0]
        log = Path(tempfile.mkdtemp()) / "shard.log"
        self.addCleanup(shutil.rmtree, log.parent)
        log.write_text(f"2026-01-01T00:00:00Z == lint-controls: python3 coral/tools/test_lint.py -j 4 {lint}\n"
                       f"2026-01-01T00:00:00Z {lint} [case 0] ... ok (6.0 s)\n"
                       f"2026-01-01T00:00:00Z {lint} [case 1] ... ok (2.0 s)\n"
                       "2026-01-01T00:00:00Z lint-controls: rc 0 after 8 s: python3 coral/tools/test_lint.py -j 4\n"
                       "2026-01-01T00:00:00Z == lint-controls: python3 coral/tools/test_bar.py --durations 0\n"
                       f"2026-01-01T00:00:00Z 3.250s     {bar.split('.')[1]} (__main__.{bar})\n"
                       "2026-01-01T00:00:00Z 9.000s     test_gone (__main__.NoSuchClass.test_gone)\n")
        table = control_shards.record([str(log)], ["coral/tools/test_lint.py", "coral/tools/test_bar.py"])
        self.assertEqual(table[("coral/tools/test_lint.py", lint)], 2.0)  # (6 + 2) s over -j 4
        self.assertEqual(table[("coral/tools/test_bar.py", bar)], 3.25)
        self.assertNotIn(("coral/tools/test_bar.py", "NoSuchClass.test_gone"), table)  # deleted tests are dropped

    def test_record_takes_each_tests_median_over_runs(self):
        # Rows are medians over the job logs, not the sum of every run (which would weigh test_lint.py by the number of
        # logs) or the last run's value. A lint_controls.sh line printed by a suite's own fixtures (a suite that runs
        # it) does not take over the suite's later timings.
        bar = control_shards.suite_ids("coral/tools/test_bar.py")[0]
        fmc = control_shards.suite_ids("ci/test_fresh_main_check.py")[0]
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        logs = []
        for n, secs in enumerate((2.0, 9.0, 4.0)):
            log = tmp / f"run{n}.log"
            log.write_text("== lint-controls: python3 ci/test_fresh_main_check.py --durations 0\n"
                           "== lint-controls: python3 coral/tools/test_consumers.py\n"
                           "lint-controls: rc 0 after 0 s: python3 coral/tools/test_consumers.py\n"
                           f"{secs:.3f}s     {fmc.split('.')[1]} (__main__.{fmc})\n"
                           "lint-controls: rc 0 after 9 s: python3 ci/test_fresh_main_check.py --durations 0\n"
                           "== lint-controls: python3 coral/tools/test_bar.py --durations 0\n"
                           f"{secs:.3f}s     {bar.split('.')[1]} (__main__.{bar})\n")
            logs.append(str(log))
        table = control_shards.record(logs, ["coral/tools/test_bar.py", "ci/test_fresh_main_check.py"])
        self.assertEqual(table[("coral/tools/test_bar.py", bar)], 4.0)
        self.assertEqual(table[("ci/test_fresh_main_check.py", fmc)], 4.0)
        # negative control: the fixture's own section is closed, so the suite's timing is not credited to it
        self.assertNotIn(fmc, [t for (s, t) in control_shards.log_seconds(logs[0]) if s.endswith("test_consumers.py")])
        self.assertEqual(control_shards.log_seconds(logs[0])[("ci/test_fresh_main_check.py", fmc)], 2.0)

    def test_workflow_matrix_matches_the_shard_count(self):
        for name in ("lint-controls", "lint-controls-all"):
            job = wf_job(name, "coral-main-tests.yml")
            self.assertIn(f'lint_controls.sh --shard "$SHARD/$SHARDS"\n', job)
            n = int(re.search(r"(?m)^      SHARDS: '(\d+)'$", job).group(1))
            full = re.search(r"(?m)^        shard: \[([0-9, ]+)\]$", job)
            self.assertIsNotNone(full)
            self.assertEqual([int(x) for x in full.group(1).split(",")], list(range(1, n + 1)))

    def test_mutate_shards_check_every_package_once(self):
        spec = importlib.util.spec_from_file_location("mutate_shard", HERE / "mutate_shard.py")
        mutate_shard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mutate_shard)
        controls_of = {"coral-clean-serve": 2, "coral-clean-boot": 36, "coral-clean-iface": 90, "rules": 27, "plan": 19,
                       "a": 1, "b": 1, "c": 1}
        counts = {p: mutate_shard.COST_S.get(p, mutate_shard.OTHER_S) for p in controls_of}  # cost, not controls
        controls = [{"package": p} for p, c in controls_of.items() for _ in range(c)]
        for n in range(1, 6):
            with self.subTest(n=n):
                shards = [subprocess.run(["python3", str(HERE / "mutate_shard.py"), f"{k}/{n}"],
                                         input=json.dumps(controls), capture_output=True, text=True, check=True,
                                         timeout=60).stdout.split() for k in range(1, n + 1)]
                self.assertEqual(shards, mutate_shard.assign(counts, n))
                self.assertEqual(sorted(p for s in shards for p in s), sorted(counts))  # no package dropped or doubled
                loads = [sum(counts[p] for p in s) for s in shards]
                if n <= 2:
                    self.assertLessEqual(max(loads) - min(loads), max(counts.values()), loads)
        # The costliest package leads its shard whatever its control count: here it is alone, the rest are 3 s.
        self.assertEqual(mutate_shard.assign({"big": 32, "a": 1, "b": 1, "c": 1}, 2)[0], ["big"])
        # Negative control for the partition check above: a shard set that drops or doubles a package fails it.
        good = mutate_shard.assign(counts, 2)
        for bad in ([good[0], good[1][1:]], [good[0], good[1] + good[0][:1]]):
            self.assertNotEqual(sorted(p for s in bad for p in s), sorted(counts))

    def test_manual_shards_check_every_named_package_once(self):
        # lint.sh's manual gate: --packages names its packages; one with no mutant listed still lands in one shard.
        spec = importlib.util.spec_from_file_location("mutate_shard", HERE / "mutate_shard.py")
        mutate_shard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mutate_shard)
        named = ["ffi", "http", "server", "cpu", "none"]
        listed = [{"package": p} for p, c in (("ffi", 18), ("http", 1), ("server", 4), ("cpu", 2), ("other", 9))
                  for _ in range(c)]
        for n in range(1, 7):
            with self.subTest(n=n):
                shards = [subprocess.run(["python3", str(HERE / "mutate_shard.py"), "--packages", ",".join(named),
                                          f"{k}/{n}"], input=json.dumps(listed), capture_output=True, text=True,
                                         check=True, timeout=60).stdout.split() for k in range(1, n + 1)]
                self.assertEqual(sorted(p for s in shards for p in s), sorted(named))  # "other" is not named
        self.assertEqual(mutate_shard.manual_shard_packages(listed, named, 1, 3), ["ffi"])
        # by seconds, not by count alone: three mutants that each build a large crate again are the second largest shard
        rows = (HERE / "lint.sh").read_text().split("manual_rows=(", 1)[1].split("\n)", 1)[0]
        named = re.findall(r'(?m)^  "(\S+) ', rows)
        self.assertEqual(sorted(named), sorted(mutate_shard.MANUAL_S))  # each package of the gate has its seconds, and no other
        listed = [{"package": p} for p, c in (("coral-backend-gpu", 4), ("coral-driver-ffi", 38)) for _ in range(c)]
        parts = [mutate_shard.manual_shard_packages(listed, ["coral-driver-ffi", "coral-oracle", "coral-backend-gpu", "coral-driver-hip"], k, 4) for k in (1, 2, 3, 4)]
        self.assertEqual(parts[:3], [["coral-driver-ffi"], ["coral-oracle"], ["coral-backend-gpu"]])
        # one package too long for a job comes in parts that hold each of its mutants once, never more parts than shards or mutants
        long = max(mutate_shard.MANUAL_S, key=mutate_shard.MANUAL_S.get)
        self.assertGreater(mutate_shard.MANUAL_S[long], mutate_shard.MANUAL_PART_S)
        for n, count, of in ((1, 61, 1), (2, 61, 2), (3, 61, 3), (13, 61, 3), (3, 2, 2), (3, 0, 1)):
            with self.subTest(n=n, count=count):
                listed = [{"package": p, "id": f"{p}-{i}"} for p, c in ((long, count), ("coral-driver-ffi", 38)) for i in range(c)]
                dealt = [p for k in range(1, n + 1) for p in mutate_shard.manual_shard_packages(listed, named, k, n)]
                mine = [p for p in dealt if p.split("#")[0] == long]
                self.assertEqual(sorted(mine), [f"{long}#{i}/{of}" for i in range(1, of + 1)] if of > 1 else [long])
                self.assertEqual(sorted({p.split("#")[0] for p in dealt}), sorted(named))
                if of > 1:
                    ids = [i for p in mine for i in mutate_shard.part_mutants(listed, p)]
                    self.assertEqual(sorted(ids), sorted(m["id"] for m in listed if m["package"] == long))
        for part, says in ((f"{long}#4/3", "a shard is K/N"), (long, "a shard is K/N"), ("none#1/3", "no mutant is in part")):  # negative controls
            r = subprocess.run(["python3", str(HERE / "mutate_shard.py"), "--part", part], input=json.dumps(listed + [{"package": long, "id": "x"}]),
                               capture_output=True, text=True, timeout=60)
            self.assertEqual((r.returncode, r.stdout), (2, ""), part)
            self.assertIn(says, r.stderr)
        r = subprocess.run(["python3", str(HERE / "mutate_shard.py"), "--packages", "", "1/2"], input="[]",
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 2, r.stderr)  # negative control: an empty list is a usage error
