#!/usr/bin/env python3
"""CPU test of client.py against stand-in servers (a few seconds)."""
import http.server
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import client

HERE = os.path.dirname(os.path.abspath(__file__))
END, CONTEXT = 7, 1000


def pool(sessions=6):
    """Session k begins with a token of its own; its answers are 5, 9 and 2 tokens long."""
    out = []
    for k in range(sessions):
        ids, turns = [100 + k] * 20, []
        for n in (5, 9, 2):
            turns.append([len(ids), n])
            ids = ids + [200 + k] * (n + 11)
        out.append(dict(name=f"s{k}", ids=ids[: turns[-1][0]], turns=turns))
    return out


class Server(http.server.ThreadingHTTPServer):
    """Sends `first` tokens in its first packet, then one every `step` s. `ends_at`: it ends each answer itself with the
    end token as its so-manieth token. `dies_at`: from that request on the stream breaks off. `refuses`: HTTP 400."""

    daemon_threads, request_queue_size = True, 256

    def __init__(self, first=1, step=0.002, ends_at=None, dies_at=None, refuses=False, names_the_end=True, circle=False):
        self.o = dict(first=first, step=step, ends_at=ends_at, dies_at=dies_at, refuses=refuses, names_the_end=names_the_end, circle=circle)
        self.bodies, self.hung_up, self.lock, self.now = [], 0, threading.Lock(), 0
        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()
        self.at = f"127.0.0.1:{self.server_port}"

    def handle_error(self, *_):
        pass


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        s = self.server
        asked = sum(len(b["prompt"]) for b in s.bodies)
        text = json.dumps(dict(data=[dict(id="stand-in")])) if self.path == "/v1/models" else f'vllm:prompt_tokens_total{{engine="0"}} {asked}.0\nvllm:prompt_tokens_by_source_total{{engine="0",source="local_compute"}} {asked - 16 * len(s.bodies)}.0\n'
        self.send_response(200)
        self.end_headers()
        self.wfile.write(text.encode())

    def do_POST(self):
        s, o = self.server, self.server.o
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with s.lock:
            s.bodies.append(body)
            number = len(s.bodies)
            s.now += 1
        try:
            self.answer(body, number, o)
        except OSError:
            with s.lock:
                s.hung_up += 1
        finally:
            with s.lock:
                s.now -= 1

    def answer(self, body, number, o):
        self.send_response(400 if o["refuses"] else 200)
        self.end_headers()
        if o["refuses"]:
            return self.wfile.write(b'{"error":"no"}')
        said = 0
        while said < body["max_tokens"]:
            n = o["first"] if not said else 1
            tokens = [40 if o["circle"] else 1000 + said + i for i in range(n)]
            said += n
            finish = None
            if o["ends_at"] and said >= o["ends_at"]:
                finish = "stop"
                tokens = tokens[:-1] + ([END] if o["names_the_end"] else [])
            if o["dies_at"] and number >= o["dies_at"] and said >= 3:
                return None
            choice = dict(index=0, text="x", token_ids=tokens, finish_reason=finish)
            self.wfile.write(b"data: " + json.dumps(dict(choices=[choice])).encode() + b"\n\n")
            self.wfile.flush()
            if finish:
                return self.wfile.write(b"data: [DONE]\n\n")
            time.sleep(o["step"])


class Client(unittest.TestCase):
    def play(self, server, users=3, more=(), sessions=None):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        d = self.dir.name
        with open(f"{d}/pool.jsonl", "w") as f:
            f.writelines(json.dumps(s) + "\n" for s in sessions or pool())
        r = subprocess.run([sys.executable, f"{HERE}/client.py", "--at", server.at, "--pool", f"{d}/pool.jsonl", "--users", str(users), "--context", str(CONTEXT), "--ends", f"{END},8", "--gpus", "2", "--out", f"{d}/out", "--apart-s", "0.01", *more], capture_output=True, text=True, timeout=60)
        read = lambda name: pathlib.Path(name).read_text() if os.path.exists(name) else ""
        lines = [json.loads(x) for x in read(f"{d}/out/requests.jsonl").splitlines()]
        return r, lines, json.loads(read(f"{d}/out/summary.json")) if lines else None

    def test_every_session_is_played_whole_and_in_its_order(self):
        s = Server()
        r, lines, summary = self.play(s)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual({(x["session"], x["turn"]) for x in lines}, {(f"s{k}", i) for k in range(6) for i in range(3)})
        self.assertEqual([x["answer_tokens"] for x in lines], [x["recorded_tokens"] for x in lines])
        self.assertTrue(summary["whole"])
        self.assertEqual((summary["sessions"], summary["requests"], summary["answer_tokens"]), (6, 18, 6 * 16))
        self.assertEqual({x["user"] for x in lines}, {0, 1, 2})
        for user in range(3):
            mine = sorted((x for x in lines if x["user"] == user), key=lambda x: x["sent"])
            for a, b in zip(mine, mine[1:]):
                self.assertLessEqual(a["end"], b["sent"] + 0.001)
        self.assertEqual(summary["prompt_tokens_by_the_server"], dict(asked=summary["prompt_tokens"], found_in_the_cache=16 * 18))

    def test_no_request_says_a_length_or_a_switch(self):
        s = Server()
        self.play(s)
        for b in s.bodies:
            self.assertEqual(set(b), {"model", "prompt", "max_tokens", "temperature", "stream", "return_token_ids"})
            self.assertEqual(b["max_tokens"], CONTEXT - len(b["prompt"]))
        self.assertEqual(sorted(len(b["prompt"]) for b in s.bodies), sorted(t[0] for p in pool() for t in p["turns"]))

    def test_it_hangs_up_and_the_server_hears_of_it(self):
        s = Server()
        self.play(s)
        end = time.monotonic() + 30
        while (s.hung_up, s.now) != (18, 0) and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual((s.hung_up, s.now), (18, 0))

    def test_a_first_packet_of_three_tokens(self):
        r, lines, summary = self.play(Server(first=3, step=0.02))
        self.assertEqual(r.returncode, 0, r.stderr)
        # Counted by tokens, cut where the recorded answer is over: 5 = 3 + 1 + 1, 9 = 3 + 6 times 1, 2 = 2 of the 3.
        self.assertEqual({tuple(n for _, n in x["packets"]) for x in lines}, {(3, 1, 1), (3, 1, 1, 1, 1, 1, 1), (2,)})
        self.assertTrue(summary["whole"])

    def test_the_first_packet_is_not_timed(self):
        # Written times: on a busy machine a client reads its first packet late, and the one behind it at once.
        def one_user(*answers):
            lines = [dict(user=0, session="s", sent=float(k), prompt_tokens=5, answer_tokens=sum(n for _, n in packets), recorded_tokens=9, repeated_tokens=0, packets=packets, first_token_s=packets[0][0] / 1e3, end=k + packets[-1][0] / 1e3) for k, packets in enumerate(answers)]
            return client.summary(lines, 1, 1)["one_user"]

        one = one_user([[10.0, 3], [30.0, 1], [50.0, 1]], [[10.0, 3], [30.0, 1]], [[10.0, 2]])
        self.assertAlmostEqual(one["tokens_in_the_first_packet"], (3 + 3 + 2) / 3)
        self.assertEqual(one["requests_without_a_token_behind_the_first_packet"], 1)
        # A token behind the first packet takes 20 ms; were the first packet's three counted, it would read less.
        self.assertAlmostEqual(one["seconds_a_token_by_request"]["median"], 0.02)
        self.assertAlmostEqual(one["tokens_per_s"], 50)
        # What comes within 2 ms of the first packet came with it; what comes later did not.
        self.assertEqual(one_user([[10.0, 3], [12.0, 1], [32.0, 1]])["tokens_in_the_first_packet"], 4)
        self.assertEqual(one_user([[10.0, 3], [12.01, 1], [32.0, 1]])["tokens_in_the_first_packet"], 3)

    def test_an_answer_that_ends_by_itself_is_whole(self):
        for names in (True, False):
            r, lines, summary = self.play(Server(ends_at=4, names_the_end=names))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(sorted({(x["recorded_tokens"], x["answer_tokens"], x["how"]) for x in lines}), [(2, 2, "hung up"), (5, 4, "ended"), (9, 4, "ended")])
            self.assertEqual((summary["answers_the_server_ended_sooner"], summary["answer_tokens"], summary["recorded_answer_tokens"]), (12, 60, 96))

    def test_a_server_that_dies_in_a_level(self):
        r, lines, summary = self.play(Server(dies_at=9))
        self.assertEqual(r.returncode, 1)
        self.assertIn("NOT WHOLE", r.stderr)
        self.assertIn("broke off after 2 tokens", r.stderr)
        self.assertFalse(summary["whole"])
        self.assertNotIn("one_user", summary)

    def test_a_server_that_refuses(self):
        r, _, summary = self.play(Server(refuses=True))
        self.assertEqual(r.returncode, 1)
        self.assertIn("HTTP 400", r.stderr)
        self.assertFalse(summary["whole"])

    def test_a_pool_that_the_context_cannot_hold(self):
        r, lines, _ = self.play(Server(), sessions=[dict(name="long", ids=[1] * 998, turns=[[998, 3]])])
        self.assertEqual((r.returncode, lines), (2, []))
        self.assertIn("more than the context", r.stderr)

    def test_a_rehearsal_is_no_level(self):
        r, lines, summary = self.play(Server(), more=["--sessions", "2"])
        self.assertEqual((r.returncode, len(lines), summary["whole"]), (0, 6, False))

    def test_an_answer_in_a_circle_is_counted(self):
        _, _, summary = self.play(Server(circle=True), sessions=[dict(name="s", ids=[1, 2], turns=[[2, 109]])])
        self.assertEqual(summary["repeated_token_share"], 100 / 109)
        self.assertEqual(self.play(Server())[2]["repeated_token_share"], 0)

    def test_the_busy_window_ends_when_the_pool_is_empty(self):
        # One session is ten times as long as the others: the last seconds are its alone.
        s = [dict(name=f"s{k}", ids=[k, 1], turns=[[2, 200 if k == 3 else 20]]) for k in range(4)]
        _, lines, summary = self.play(Server(step=0.005), users=2, sessions=s)
        self.assertLess(summary["busy_share"], 0.5)
        self.assertLess(summary["all_users_busy"]["answer_tokens"], 260)
        self.assertEqual(summary["whole_level"]["answer_tokens"], 260)

    def test_tokens_go_only_where_they_are_asked_for(self):
        with tempfile.TemporaryDirectory() as d:
            _, lines, _ = self.play(Server(), more=["--answers", f"{d}/a.jsonl"])
            with open(f"{d}/a.jsonl") as f:
                self.assertEqual(len(f.readlines()), 18)
            self.assertFalse({"token_ids", "ids", "answer", "text"} & set().union(*lines))


if __name__ == "__main__":
    unittest.main()
