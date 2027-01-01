#!/usr/bin/env python3
"""write_comparison.py --form beside: two stand-in servers played at once by the real client.py, each on its half of a made-up machine, become comparisons that fair.py calls FAIR, and what the halves lack is refused by its name. By turns: test_client_level.py. CPU only, under half a minute."""
# bar-reads: coral/tools/hardware/speed-comparison/write_comparison.py coral/tools/hardware/speed-comparison/client_level.py coral/tools/hardware/speed-comparison/fair.py coral/tools/hardware/speed-comparison/readings.py
# bar-reads: coral/tools/hardware/speed-comparison/test_client_level.py coral/tools/hardware/speed-comparison/test_readings.py
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import client_level
import fair
import readings
import test_client_level as sweep
import test_readings as made

HALF = ((range(4), "0-15"), (range(4, 8), "45-60"))


def at_work(root, now, *servers):
    """A reading of the machine while these play: (side, folder of its load, process, half)."""
    for side, load, number, half in servers:
        chips, cpus = HALF[half]
        made.process(root, number, number, now, "server", (), (cpus,))
        made.process(root, number + 50, number, now, "engine", chips, (cpus,))
        made.process(root, number + 60, 5, now, "python3", (), (cpus,), ["python3", "client.py", "--out", f"/r/{side}/{load}"])
    said = readings.reading(root, now)
    for _, _, number, _ in servers:
        for n in (0, 50, 60):
            shutil.rmtree(f"{root}/proc/{number + n}")
    return said


class Beside(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        d = cls.dir.name
        sweep.write_pool(d + "/pool.jsonl")
        made.machine(d + "/machine")
        made.put(d + "/machine/proc/cpuinfo", "".join(f"processor\t: {n}\n" for n in range(180)))
        made.put(d + "/machine/sys/fs/cgroup/cpu.max", "3200000 100000\n")
        made.put(d + "/line", sweep.LINE + "\n")
        import hashlib

        made.put(d + "/offered", "\n".join(["row\tr\t" + hashlib.sha256((sweep.LINE + "\n").encode()).hexdigest()] + [f"{x}\tv\t2026-12-31\ta\tv\tline\t" for x in fair.SETTINGS]) + "\n")
        said = []
        for n, (users, k) in enumerate(((3, 1), (3, 2), (2, 1), (2, 2))):
            two = [("vllm", f"c{users}/start{k}", 1000 + 200 * n, k - 1), ("coral", f"c{users}/start{k}", 1100 + 200 * n, 2 - k)]
            begun = int(time.time())
            said.append(at_work(d + "/machine", begun, *two))
            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                list(pool.map(lambda x: sweep.play(d + "/runs", d + "/pool.jsonl", x[0], users, k, x[2], 4), two))
            said.append(at_work(d + "/machine", int(time.time()) + 1, *two))
            time.sleep(1.1)
        # the starts alone: the pair's own once more at another hour, so that no busy machine moves a time here
        for n, (side, k) in enumerate((s, k) for k in (1, 2) for s in ("vllm", "coral")):
            of, to, number, later = f"{d}/runs/{side}/c3/start{k}", f"{d}/runs/{side}/c3/alone{k}", 3000 + 100 * n, 1000 * (n + 1)
            shutil.copytree(of, to)
            R = [dict(r, sent=r["sent"] + later, end=r["end"] + later) for r in sweep.lines(of + "/requests.jsonl")]
            made.put(to + "/requests.jsonl", "".join(json.dumps(r) + "\n" for r in R))
            os.remove(to + "/start.json")
            summary = json.load(open(of + "/summary.json"))
            old = summary["about"]["server_pid"]
            summary["about"]["server_pid"] = str(number)
            made.put(to + "/summary.json", json.dumps(summary, indent=1))
            made.put(to + "/server.log", open(of + "/server.log").read().replace(f"pid={old}", f"pid={number}").replace(f"pid={int(old) + 50}", f"pid={number + 50}"))
            for hour in (min(r["sent"] for r in R), max(r["end"] for r in R) + 1):
                said.append(at_work(d + "/machine", int(hour), (side, f"c3/alone{k}", number, k - 1 if side == "vllm" else 2 - k)))
        made.put(d + "/readings", "\n".join(said) + "\n")

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = t.name + "/sweep"
        shutil.copytree(self.dir.name, self.d, ignore=shutil.ignore_patterns("machine", "start.json"))

    def judge(self, form="beside"):
        d = self.d
        r = subprocess.run([sys.executable, HERE + "/write_comparison.py", d + "/runs", "--pool", d + "/pool.jsonl", "--ends", "7,8", "--readings", d + "/readings", "--offered", d + "/offered", "--line", d + "/line", "--out", d + "/out", "--levels", "3,2", "--form", form], capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout + r.stderr

    def refused(self, *words, form="beside"):
        rc, said = self.judge(form)
        self.assertEqual(rc, 1, said)
        for word in words:
            self.assertRegex(said, r"(?m)^LACKS .*" + word)

    def replace(self, path, a, b):
        with open(path) as f:
            t = f.read()
        self.assertIn(a, t)
        made.put(path, t.replace(a, b))

    def test_two_halves_at_once_are_fair(self):
        rc, said = self.judge()
        self.assertEqual(rc, 0, said)
        self.assertIn("SWEEP: 2 of 2 levels FAIR by their own files, 0 lacks of the sweep\n", said)
        self.assertEqual(len(re.findall(r"(?m)^told neighbour, (?:ours|vllm): .* by the means of 2: ", said)), 2)
        self.assertEqual(said.count("told at 3 users: neighbour, "), 2)
        self.assertEqual(json.load(open(self.d + "/out/c2/COMPARISON.json"))["neighbour"], ["../c3/COMPARISON.json"])
        cards = [(s["side"], s["pair"], "".join(s["cards"])) for s in json.load(open(self.d + "/out/c3/COMPARISON.json"))["starts"]]
        self.assertEqual(sorted(set(cards)), [("ours", 1, "4567"), ("ours", 2, "0123"), ("vllm", 1, "0123"), ("vllm", 2, "4567")])

    def test_the_four_numbers_are_those_of_the_bench(self):
        sys.path.insert(0, sweep.LIB)
        import score

        for side in ("vllm", "coral"):
            folder = f"{self.d}/runs/{side}/c3/start1"
            theirs, ours = score.four([sweep.lines(folder + "/requests.jsonl")]), fair.four(client_level.level(folder, self.d + "/pool.jsonl", sweep.ENDS)[0])
            for x, y, unit in (("tokens_per_s", "tokens a second", 1), ("first_token_s_p50", "first token p50", 1000), ("token_s_p50", "a token p50", 1000), ("token_s_p90", "a token p90", 1000)):
                self.assertAlmostEqual(theirs[x] * unit / ours[y], 1, 5, (side, x))

    def test_by_turns_it_is_not(self):
        self.refused("HELD: another process held a chip", "ORDER: not on the same cards", "ORDER: both ran at once", form="alternate")

    def test_no_start_alone(self):
        shutil.rmtree(self.d + "/runs/coral/c3/alone2")
        self.refused("NEIGHBOUR: ours was played alone 1 times, two are asked", "NEIGHBOUR: the comparison that has the starts alone is not fair itself")
        for x in ("coral/c3/alone1", "vllm/c3/alone1", "vllm/c3/alone2"):
            shutil.rmtree(f"{self.d}/runs/{x}")
        self.refused("NEIGHBOUR: vllm was played alone 0 times")

    def test_a_neighbour_that_costs_three_in_a_hundred(self):
        for k in (1, 2):
            path = f"{self.d}/runs/coral/c3/alone{k}/requests.jsonl"
            made.put(path, "".join(json.dumps(dict(r, packets=[[t * 0.97, n] for t, n in r["packets"]])) + "\n" for r in sweep.lines(path)))
        self.refused("NEIGHBOUR: the other half moves ours: .*first token p50 by \\+3.1 %")

    def test_a_client_that_is_free_to_run_anywhere(self):
        self.replace(self.d + "/readings", "coral/c3/start1:45-60", "coral/c3/start1:0-179")
        self.refused("pair 1: PROCESSORS: both sides may run on 16 of them", "pair 1: PROCESSORS: not half each: ours has 180, vLLM 16")

    def test_other_chips_than_said(self):
        self.replace(self.d + "/runs/coral/c3/start1/summary.json", '"gpus": 4', '"gpus": 8')
        self.refused("CARDS: 3 users, pair 1, ours: start.json says 8 chips, and its server held 4")


if __name__ == "__main__":
    unittest.main()
