#!/usr/bin/env python3
"""client_level.py and write_comparison.py: the repository's own client.py plays two levels by turns against stand-in servers, the records become comparisons, fair.py calls them FAIR, and each planted fault is refused by its name. CPU only, under half a minute."""
# bar-reads: coral/tools/hardware/speed-comparison/client_level.py coral/tools/hardware/speed-comparison/write_comparison.py coral/tools/hardware/speed-comparison/fair.py coral/tools/hardware/speed-comparison/readings.py
# bar-reads: coral/tests/hardware/bench/repro/lib/client.py coral/tests/hardware/bench/repro/lib/sums.py
import hashlib
import http.server
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import client_level
import fair
import readings
import test_readings as made

LIB = os.path.join(HERE, "../../../tests/hardware/bench/repro/lib")
END, CONTEXT, ENDS = 7, 4000, {7, 8}
LINE = 'env SMALLEST=8 BUCKETS=1,4,8 /env/bin/vllm serve /m --max-model-len 4096 --additional-config {"steps": 10}'


def write_pool(path, first=0):
    draw, P = random.Random("pool"), []
    for k in range(9):
        ids, turns = [draw.randrange(1000, 30000) for _ in range(60)], []
        for n in (9, 14, 11)[: 1 + k % 3]:
            turns.append([len(ids), n])
            ids += [draw.randrange(1000, 30000) for _ in range(n + 16)]
        P.append(dict(name=f"s{k}", ids=ids[: turns[-1][0]], turns=turns))
    with open(path, "w") as f:
        f.writelines(json.dumps(s) + "\n" for s in P[first:] + P[:first])


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        s = self.server
        rooms = [b["max_tokens"] for b in s.ended]
        text = (f'coral:prompt_tokens{{model_name="m"}} {s.asked}\ncoral:prompt_tokens_cached{{model_name="m"}} 0\n' if s.side == "coral" else
                f'vllm:prompt_tokens_total{{engine="0"}} {s.asked}.0\nvllm:request_params_max_tokens_count{{engine="0"}} {len(rooms)}.0\nvllm:request_params_max_tokens_sum{{engine="0"}} {sum(rooms)}.0\n')
        self.send_response(200)
        self.end_headers()
        self.wfile.write((text if self.path == "/metrics" else json.dumps(dict(data=[dict(id="m-" + s.side)]))).encode())

    def do_POST(self):
        s, body = self.server, json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        draw = random.Random(sum(body["prompt"]))
        stop = draw.randrange(4, 9) if draw.random() < 0.4 else None  # the model's own end, the same for both servers
        with s.lock:
            s.asked += len(body["prompt"])
            s.bodies.append(body)
            if stop:
                s.ended.append(body)
        self.send_response(200)
        self.end_headers()
        try:
            for i in range(1, 60):
                time.sleep(0.012)  # slow enough that the last user finds a session left
                token = END if i == stop else draw.randrange(1000, 30000)
                self.wfile.write(b"data: " + json.dumps(dict(choices=[dict(token_ids=[token], finish_reason="stop" if i == stop else None)])).encode() + b"\n\n")
                self.wfile.flush()
                if i == stop:
                    return
        except OSError:
            pass


def play(run, pool, side, users, k, number, gpus=8):
    """One start: a stand-in server, the real client, and the files that a run keeps. The bodies that the server heard."""
    d, own = f"{run}/{side}/c{users}/start{k}", f"{run}/{side}-now"
    os.makedirs(os.path.dirname(d), exist_ok=True), os.makedirs(own)
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    s.daemon_threads, s.side, s.asked, s.bodies, s.ended, s.lock = True, side, 0, [], [], threading.Lock()
    threading.Thread(target=s.serve_forever, daemon=True).start()
    made.put(own + "/deployment.json", json.dumps(dict(model=dict(name="m"), versions=dict(vllm="0.35.0"), gpu=dict(kind="TPU", max_active_requests=32))))
    line = LINE if side == "vllm" else "coral serve"
    subprocess.run([sys.executable, f"{LIB}/sums.py", "about", own + "/deployment.json", own + "/start.json", pool, "side=" + side, f"users={users}", f"start={k}", f"gpus={gpus}", "coral_commit=c0", "harness_commit=h", "start_line=" + line, f"server_pid={number}"], check=True, timeout=60)
    r = subprocess.run([sys.executable, f"{LIB}/client.py", "--at", f"127.0.0.1:{s.server_port}", "--pool", pool, "--users", str(users), "--context", str(CONTEXT), "--ends", "7,8", "--gpus", str(gpus), "--about", own + "/start.json", "--out", d, "--answers", own + "/answers"], capture_output=True, text=True, timeout=60)
    s.shutdown(), s.server_close()
    assert r.returncode == 0, r.stderr
    os.rename(own + "/start.json", d + "/start.json"), os.rename(own + "/answers", d + "/answers.jsonl")
    shutil.rmtree(own)
    made.put(d + "/warm.log", "warm\n")
    made.put(d + "/server.log", f"(APIServer pid={number}) version 0.35.0\n(EngineCore pid={number + 50}) TPU KV cache size: 806,144 tokens\n" if side == "vllm" else "tpu: 16 plans for 1 GPUs, 5632 pages of 128 rows\n")
    return s.bodies


def lines(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


class Sweep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        d = cls.dir.name
        cls.pool, cls.other = d + "/pool.jsonl", d + "/other.jsonl"
        write_pool(cls.pool), write_pool(cls.other, 2)
        made.machine(d + "/machine")
        cls.heard, said = {}, []
        order = [(u, k, side) for u in (3, 2) for k in (1, 2) for side in (("vllm", "coral") if k == 1 else ("coral", "vllm"))]
        for n, (users, k, side) in enumerate(order):
            number, begun = 100 * n + 1000, int(time.time())
            made.process(d + "/machine", number + 50, number, begun, "server", range(8))
            said.append(readings.reading(d + "/machine", begun))
            cls.heard[users, k, side] = play(d + "/runs", cls.pool, side, users, k, number)
            said.append(readings.reading(d + "/machine", int(time.time()) + 1))
            shutil.rmtree(f"{d}/machine/proc/{number + 50}")
            time.sleep(1.1)  # the readings go by whole seconds
        made.put(d + "/readings", "\n".join(said) + "\n")
        made.put(d + "/line", LINE + "\n")
        made.put(d + "/offered", "\n".join(["row\tr\t" + hashlib.sha256((LINE + "\n").encode()).hexdigest()] + [f"{x}\tv\t2026-12-31\ta\tv\tline\t" for x in fair.SETTINGS]) + "\n")
        play(d + "/turned", cls.other, "coral", 3, 1, 7)

    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = t.name + "/sweep"
        shutil.copytree(self.dir.name, self.d, ignore=shutil.ignore_patterns("machine"))
        for u, k, side in self.heard:  # the words in summary.json are those that count; a start.json beside them has a test of its own
            os.remove(f"{self.d}/runs/{side}/c{u}/start{k}/start.json")
        self.ours = self.d + "/runs/coral/c3/start1"
        self.vllm = self.d + "/runs/vllm/c3/start1"

    def judge(self, *more):
        d = self.d
        r = subprocess.run([sys.executable, HERE + "/write_comparison.py", d + "/runs", "--pool", d + "/pool.jsonl", "--ends", "7,8", "--readings", d + "/readings", "--offered", d + "/offered", "--line", d + "/line", "--out", d + "/out", "--levels", "3,2", *more], capture_output=True, text=True, timeout=60)
        return r.returncode, r.stdout + r.stderr

    def refused(self, *words):
        rc, said = self.judge()
        self.assertEqual(rc, 1, said)
        for word in words:
            self.assertRegex(said, r"(?m)^LACKS .*" + word)
        return said

    def edit(self, path, change):
        """Changes the file's lines, each read as JSON; None takes one away."""
        L = [y for i, x in enumerate(lines(path)) if (y := change(i, x)) is not None]
        made.put(path, "".join(json.dumps(x) + "\n" for x in L))

    def replace(self, path, a, b):
        with open(path) as f:
            t = f.read()
        self.assertIn(a, t)
        made.put(path, t.replace(a, b))

    def test_a_whole_sweep_is_fair_and_says_what_nobody_knows(self):
        rc, said = self.judge()
        self.assertEqual(rc, 0, said)
        self.assertIn("SWEEP: 2 of 2 levels FAIR by their own files, 0 lacks of the sweep\n", said)
        self.assertEqual(said.count("NOT READABLE on this machine"), 8)
        self.assertEqual(said.count("FAIR: 4 starts, every condition there, but for what is told as NOT READABLE or NOT KNOWN\n"), 2)
        for word in ("NOT KNOWN: the requests' bodies", "NOT KNOWN: how far apart", "NOT KNOWN: which max_tokens a server heard: it has no such counter", "room for kept words 806,144", "room for kept words 720,896", "called c0,", "called 0.35.0", "blank ones not looked for"):
            self.assertIn(word, said)

    def test_the_bodies_are_those_that_a_server_hears(self):
        for (users, k, side), heard in self.heard.items():
            rows, _, _ = client_level.level(f"{self.d}/runs/{side}/c{users}/start{k}", self.pool, ENDS)
            form = lambda n, body: (n, json.dumps(body, sort_keys=True))
            self.assertEqual(sorted(form(r["outcome"]["asked"]["prompt"], r["outcome"]["asked"]["body"]) for r in rows), sorted(form(len(b["prompt"]), {x: y for x, y in b.items() if x != "prompt"}) for b in heard))
            self.assertEqual({r["outcome"]["finish_reason"] for r in rows}, {"stop", "hung_up"})

    def test_another_prompt(self):
        self.edit(self.ours + "/requests.jsonl", lambda i, x: dict(x, prompt_sha256="0" * 64) if i == 4 else x)
        self.refused("PROMPT")

    def test_another_pool(self):
        self.replace(self.ours + "/summary.json", hashlib.sha256(open(self.pool, "rb").read()).hexdigest(), "0" * 64)
        self.refused("POOL")

    def test_a_request_too_many_or_missing(self):
        path, whole = self.ours + "/requests.jsonl", lines(self.ours + "/requests.jsonl")
        made.put(path, "".join(json.dumps(x) + "\n" for x in whole + whole[:1]))
        self.refused("REQUESTS: 0 .* missing, 1 are too many")
        made.put(path, "".join(json.dumps(x) + "\n" for x in whole[1:]))
        self.refused("REQUESTS: 1 .* missing, 0 are too many")

    def test_a_request_of_somebody_else(self):
        n = client_level.total(open(self.ours + "/metrics.1").read(), "coral:prompt_tokens")
        self.replace(self.ours + "/metrics.1", f" {n:.0f}\n", f" {n + 40:.0f}\n")
        self.refused("SERVER")

    def test_a_length_told(self):
        text = open(self.vllm + "/metrics.1").read()
        n = client_level.total(text, "vllm:request_params_max_tokens_sum")
        self.assertGreater(n, 0)
        self.replace(self.vllm + "/metrics.1", f" {n:.1f}\n", f" {n - 3000:.1f}\n")
        self.refused("ours|LENGTH", "LENGTH: the server was asked")

    def test_a_length_in_the_body_is_for_fair_py(self):
        self.assertEqual(self.judge()[0], 0)
        def told(i, x):
            x["outcome"]["asked"]["body"]["max_tokens"] = x["source"]["data"]["output_len_target"]
            return x
        self.edit(self.d + "/out/c3/ours-start1.jsonl", told)
        self.assertIn("LENGTH", self.names())

    def names(self):
        path = self.d + "/out/c3/"
        bad, _ = fair.judge(json.load(open(path + "COMPARISON.json")), lambda f: os.path.join(path, f))
        return " ".join(bad)

    def test_an_answer_cut_short(self):
        whole = lines(self.ours + "/answers.jsonl")
        short = next(i for i, x in enumerate(whole) if x[2][-1] != END)
        self.edit(self.ours + "/answers.jsonl", lambda i, x: [*x[:2], x[2][:-3]] if i == short else x)
        self.refused("ANSWERS: .* tokens kept")
        def cut(i, x):  # the client's own lines say it too: the answer is short, and nothing ended it
            return dict(x, answer_tokens=x["answer_tokens"] - 3, packets=x["packets"][:-3]) if [x["session"], x["turn"]] == whole[short][:2] else x
        self.edit(self.ours + "/requests.jsonl", cut)
        self.refused("ANSWERS: 1 of .* not whole")

    def test_an_end_that_the_tokens_do_not_show(self):
        self.edit(self.ours + "/requests.jsonl", lambda i, x: dict(x, how="ended"))
        self.refused("ANSWERS: .* it ended")

    def test_other_sessions_first(self):
        self.edit(self.ours + "/requests.jsonl", lambda i, x: dict(x, sent=x["sent"] - 5, end=x["end"] - 5) if x["session"] == "s4" else x)
        self.refused("ORDER: s0 is number 1")

    def test_one_side_with_another_order_of_the_pool(self):
        turned = self.d + "/turned/coral/c3/start1"
        with self.assertRaisesRegex(client_level.Refused, "POOL"):
            client_level.level(turned, self.pool, ENDS)
        self.assertEqual(self.judge()[0], 0)
        rows, _, _ = client_level.level(turned, self.other, ENDS)
        by = {r["outcome"]["request_id"]: r["source"] for r in rows}
        self.edit(self.d + "/out/c3/ours-start1.jsonl", lambda i, x: dict(x, source=by[x["outcome"]["request_id"]]))
        self.assertIn("QUESTIONS", self.names())

    def test_another_number_of_users(self):
        for x in ("coral/c3/start1", "coral/c2/start1"):
            shutil.move(f"{self.d}/runs/{x}", f"{self.d}/{x[6:8]}")
        shutil.move(self.d + "/c2", self.ours)
        self.refused("LEVEL: 2 users played")
        about = json.load(open(self.ours + "/summary.json"))
        made.put(self.ours + "/summary.json", json.dumps(dict(about, about=dict(about["about"], users=3))))
        self.refused("LEVEL: 2 users played, the start's words say 3")

    def test_two_numbers_of_users_side_by_side(self):
        self.assertEqual(self.judge()[0], 0)
        shutil.copy(self.d + "/out/c2/ours-start1.jsonl", self.d + "/out/c3/ours-start1.jsonl")
        self.assertIn("QUESTIONS", self.names())

    def test_what_one_levels_file_cannot_show(self):
        self.edit(self.d + "/runs/coral/c2/start2/requests.jsonl", lambda i, x: dict(x, sent=x["sent"] - 5000, end=x["end"] - 5000))
        self.refused("BETWEEN")
        shutil.rmtree(self.d + "/runs/coral/c2/start2")
        self.refused("MISSING: 2 users, pair 2, ours", "pair 2: PAIRS")

    def test_a_trial_is_fair_for_an_unverified_build_alone(self):
        name = '"build": "unverified-test-build: a trial, unproved, claimed by nobody"'
        self.replace(self.ours + "/summary.json", '"build": "served"', name)
        self.refused("BUILD: a verified and an unverified one")
        for start in ("c3/start2", "c2/start1", "c2/start2"):
            self.replace(f"{self.d}/runs/coral/{start}/summary.json", '"build": "served"', name)
        rc, said = self.judge()
        self.assertEqual(rc, 0, said)
        self.assertEqual(said.count("FAIR, FOR AN UNVERIFIED BUILD: 4 starts"), 2)
        self.assertNotRegex(said, r"(?m)^FAIR:")
        self.assertIn("SWEEP: 2 of 2 levels FAIR, FOR AN UNVERIFIED BUILD, by their own files, 0 lacks", said.splitlines()[-1])
        for u in ("c3", "c2"):
            for f in sorted(os.listdir(f"{self.d}/out/{u}")):
                self.assertEqual("UNVERIFIED BUILD" in open(f"{self.d}/out/{u}/{f}").read(), not f.startswith("vllm"), f)
        self.replace(self.ours + "/summary.json", name, '"build": "a new one"')
        self.refused("ours: BUILD: neither")
        self.replace(self.ours + "/server.log", "tpu: 16", "UNVERIFIED TEST BUILD: nothing served is verified\ntpu: 16")
        self.replace(self.ours + "/summary.json", "a new one", "served")
        self.refused("ours: BUILD: called served, and its log")

    def test_proofs_that_were_counted_after_the_run(self):
        then, now = "unverified: the served build of this commit, its proofs not counted when it played", dict(build="served", counted="counted by somebody, log so-and-so")
        starts = [f"{self.d}/runs/coral/{x}" for x in ("c3/start1", "c3/start2", "c2/start1", "c2/start2")]
        def later(**more):
            for start in starts:
                about = json.load(open(start + "/summary.json"))["about"]
                made.put(start + "/start.json", json.dumps(dict(about, build_when_played=then, **now) | more))
        for start in starts:
            self.replace(start + "/summary.json", '"build": "served"', f'"build": "{then}"')
        self.assertIn("2 of 2 levels FAIR, FOR AN UNVERIFIED BUILD,", self.judge()[1])
        later()
        rc, said = self.judge()
        self.assertEqual((rc, said.count("UNVERIFIED")), (0, 0), said)
        self.assertEqual(said.count("called c0, its proofs counted since: counted by somebody"), 4)
        for more in (dict(counted=""), dict(build_when_played="another word"), dict(version="c1"), dict(users=4)):
            later(**more)
            self.refused("ours: LEVEL: start.json is not what the client was given")
        later()
        for start in starts:
            self.replace(start + "/server.log", "tpu: 16", "UNVERIFIED TEST BUILD: nothing served is verified\ntpu: 16")
        self.refused("ours: BUILD: called served, and its log")

    def test_a_trial_never_becomes_the_served_build(self):
        trial = "unverified-test-build: a trial, unproved, claimed by nobody"
        for u, k in ((3, 1), (3, 2), (2, 1), (2, 2)):  # their logs say nothing of it
            start = f"{self.d}/runs/coral/c{u}/start{k}"
            self.replace(start + "/summary.json", '"build": "served"', f'"build": "{trial}"')
            about = json.load(open(start + "/summary.json"))["about"]
            made.put(start + "/start.json", json.dumps(dict(about, build="served", build_when_played=trial, counted="counted by somebody, log so-and-so")))
        self.refused("ours: LEVEL: start.json calls it 'served' since, and it was played by another build")
        for u, k in ((3, 1), (3, 2), (2, 1), (2, 2)):  # the word alone, with no count beside it
            start = f"{self.d}/runs/coral/c{u}/start{k}"
            made.put(start + "/start.json", json.dumps(dict(json.load(open(start + "/summary.json"))["about"], build="served")))
        self.refused("ours: LEVEL: start.json is not what the client was given.*build")

    def test_two_builds_another_line_and_other_chips(self):
        for path, a, b, word in ((self.ours, '"coral": "c0"', '"coral": "c1"', None), (self.ours, '"version": "c0"', '"version": "c1"', "BUILD"), (self.vllm, "4096", "8192", "LINE"), (self.vllm, '"gpus": 8', '"gpus": 4', "CARDS")):
            with self.subTest(word=word):
                self.replace(path + "/summary.json", a, b)
                if word:
                    self.refused(word)

    def test_a_variable_that_one_start_did_not_have(self):
        self.replace(self.vllm + "/summary.json", "env SMALLEST=8 BUCKETS=1,4,8 ", "")
        self.refused("LINE: 3 users, pair 1, vllm")
        self.replace(self.d + "/line", "env SMALLEST=8 BUCKETS=1,4,8 ", "")
        rc, said = self.judge()
        self.assertEqual((rc, said.count("LACKS LINE")), (1, 3), said)

    def test_the_readings_go_all_the_way(self):
        said = open(self.d + "/readings").read()
        for a, b, word in ((" load", ";0@9/9/9/python3 load", "HELD"), ("builds none", "builds rustc*4", "BUILDS"), ("0-1021", "0-1022", None), ("@1050/1000/", "@1050/1001/", None)):
            with self.subTest(b=b):
                made.put(self.d + "/readings", said.replace(a, b))
                self.assertNotEqual(said, open(self.d + "/readings").read())
                if word:
                    self.refused(word)
        os.remove(self.vllm + "/warm.log")
        self.refused("WARM: 3 users, pair 1, vllm")
        self.replace(self.ours + "/summary.json", '"server_pid"', '"no_pid"')
        self.refused("ours: HELD: the start's own server is not named")


if __name__ == "__main__":
    unittest.main()
