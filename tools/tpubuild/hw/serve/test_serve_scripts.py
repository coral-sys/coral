#!/usr/bin/env python3
"""ask.py and speed.py against a server of the test: a right one passes, and each fault that once passed, or could, is a FAIL with a count that says why. python3 test_serve_scripts.py"""
import http.server, json, pathlib, subprocess, sys, tempfile, threading, unittest

HERE = pathlib.Path(__file__).resolve().parent


def row(ids, first):
    n = 64
    return {"text": "", "ids": ids, "words": [first + i for i in range(n)], "ahead_by": [2.0] * n, "next_best": [1] * n, "says": ""}


SHORT = [row([1, 10 + i], 1000 * (i + 1)) for i in range(4)]
LONG = SHORT + [row([1] + [7] * 599, 9000)]


class Server(http.server.BaseHTTPRequestHandler):
    refs, fault = LONG, None

    def log_message(self, *_):
        pass

    def send(self, code, body, kind="application/json"):
        self.send_response(code), self.send_header("Content-Type", kind), self.send_header("Content-Length", str(len(body))), self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        r = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        ids, n = r["prompt"], r["max_tokens"]
        if self.fault == "down" or (self.fault == "long down" and len(ids) > 512 and n > 1):
            return self.send(500, b"{}")
        if len(ids) + n > 8192 and self.fault != "no limit":
            return self.send(400, b'{"error": "too long"}')
        ref = next((x for x in self.refs if x["ids"] == ids), None)
        out = (ref["words"] if ref else list(range(n)))[:n]
        if self.fault == "word":
            out = out[:5] + [3] + out[6:]
        if self.fault == "short":
            out = out[:-1]
        if r.get("stream"):
            return self.send(200, b"".join(b"data: " + json.dumps({"choices": [{"token_ids": [t]}]}).encode() + b"\n\n" for t in out) + b"data: [DONE]\n\n", "text/event-stream")
        self.send(200, json.dumps({"choices": [{"token_ids": out, "prompt_token_ids": ids, "text": "said"}]} if self.fault != "empty" else {"choices": []}).encode())


class ServeScripts(unittest.TestCase):
    def run_it(self, script, refs, fault, *more):
        handler = type("Of", (Server,), {"refs": refs, "fault": fault})
        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server, tempfile.TemporaryDirectory() as d:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            at = pathlib.Path(d) / "reference.json"
            at.write_text(json.dumps(refs))
            p = subprocess.run([sys.executable, str(HERE / script), f"http://127.0.0.1:{server.server_port}", str(at), *more], capture_output=True, text=True, timeout=60)
            server.shutdown()
        return p.returncode, (p.stdout.strip().splitlines() or [""])[-1], p.stdout + p.stderr

    def ask(self, *a):
        return self.run_it("ask.py", *a)

    def test_a_right_server_passes_with_its_count(self):
        self.assertEqual(self.ask(LONG, None)[:2], (0, "PASS: 10 of 10 asked, 0 wrong"))
        self.assertEqual(self.ask(LONG, None, "--only", "all")[:2], (0, "PASS: 5 of 5 asked, 0 wrong"))

    def test_an_unknown_part_is_no_pass(self):
        rc, _, said = self.ask(LONG, None, "--only", "six")
        self.assertEqual(rc, 2)
        self.assertIn("no part is called 'six'", said)
        self.assertNotIn("PASS", said)
        self.assertEqual(self.ask(LONG, None, "--only", "one,six")[0], 2)
        self.assertEqual(self.ask(LONG, None, "--only", "")[0], 2)

    def test_nothing_to_ask_is_a_fail(self):
        self.assertEqual(self.ask([], None)[:2], (1, "FAIL: 0 of 4 asked, 0 wrong"))
        self.assertEqual(self.ask([{**SHORT[0], "words": []}], None)[0], 1)
        self.assertEqual(self.ask(SHORT[:2], None, "--only", "one")[:2], (1, "FAIL: 2 of 3 asked, 0 wrong"))

    def test_a_server_that_answers_nothing_is_a_fail(self):
        for fault in ("down", "empty", "short"):
            self.assertEqual(self.ask(LONG, fault)[:2], (1, "FAIL: 0 of 10 asked, 0 wrong"), fault)
        self.assertEqual(self.ask(LONG, "long down", "--only", "one,long")[:2], (1, "FAIL: 3 of 4 asked, 0 wrong"))

    def test_a_wrong_word_and_a_missing_limit_are_fails(self):
        self.assertEqual(self.ask(LONG, "word")[:2], (1, "FAIL: 10 of 10 asked, 9 wrong"))
        self.assertEqual(self.ask(LONG, "no limit")[:2], (1, "FAIL: 10 of 10 asked, 1 wrong"))

    def test_a_long_prompt_without_words_is_not_judged_and_not_counted(self):
        self.assertEqual(self.ask(SHORT, None)[:2], (0, "PASS: 8 of 8 asked, 0 wrong; not judged, and not counted: long"))
        self.assertEqual(self.ask(SHORT, None, "--only", "long")[:2], (1, "FAIL: 0 of 0 asked, 0 wrong; not judged, and not counted: long"))

    def test_speed_counts_whole_answers(self):
        self.assertEqual(self.run_it("speed.py", LONG, None)[:2], (0, "WHOLE: 9 of 9 answers timed"))
        for refs, fault, last in ((LONG, "down", "FAIL: 0 of 9 answers timed"), (LONG, "short", "FAIL: 0 of 9 answers timed"), ([], None, "FAIL: 0 of 4 answers timed")):
            self.assertEqual(self.run_it("speed.py", refs, fault)[:2], (1, last))



class ServeWords(unittest.TestCase):
    """serve_words.sh starts `coral` as a user does. A made-up program writes down how it was called."""

    def start(self, name, says, **env):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            for x in ("b/programs", "links", "model"):
                (d / x).mkdir(parents=True)
            for x in ("b/DIGESTS", "b/programs/program-files", "links/coral.pins", "libtpu.so"):
                (d / x).write_text("")
            (d / "b/reference-llama31-8b.json").write_text("[]")
            (d / "b" / name).write_text(f'#!/bin/bash\necho "$@" > "{d}/called"\necho "{says}"\nexit 0\n')
            asked = dict(PATH="/usr/bin:/bin", L55=str(d / "libtpu.so"), PY=sys.executable, MODEL_LINKS=str(d / "links"), PORT="18541", **env)
            r = subprocess.run(["bash", str(HERE / "serve_words.sh"), str(d / "b"), str(d / "model"), str(d / "out")], env=asked, capture_output=True, text=True, timeout=60)
            called = d / "called"
            return r.returncode, r.stdout.strip().splitlines()[-1], called.read_text().split() if called.exists() else []

    def test_it_starts_as_a_user_starts_it(self):
        rc, last, called = self.start("coral", "no start")
        self.assertEqual((rc, last), (2, "VERDICT FAIL: the server did not get ready"))
        self.assertEqual(called[:2], ["serve", "tpu"])
        self.assertNotIn("--unverified-test-build", called)

    def test_a_program_that_calls_itself_unverified_is_a_fail(self):
        rc, last, _ = self.start("coral", "UNVERIFIED TEST BUILD: nothing served is verified; ready, listening")
        self.assertEqual((rc, last), (2, "VERDICT FAIL: the served program calls itself unverified"))

    WEIGHTS = "tpu: weights on the chips before the first launch: 4600 arrays, 80.52 GB; the host still holds 1.39 GB"
    STAYED = "VERDICT FAIL: the start's sum of the host's memory does not hold, a long copy stayed or nothing was said of it"

    def test_a_long_copy_that_stayed_on_the_host_is_a_fail(self):
        for more in ("; a copy of 4194304 bytes stayed: two programs take it as different arrays", "; a copy of 100 bytes stayed: a; a copy of 9000000 bytes stayed: b", "; one of 9000000 bytes stayed"):
            self.assertEqual(self.start("coral", self.WEIGHTS + more + "\nready, listening")[:2], (2, self.STAYED), more)

    def test_a_start_that_says_nothing_of_the_copies_is_a_fail(self):
        self.assertEqual(self.start("coral", "ready, listening")[:2], (2, self.STAYED))

    def test_no_long_copy_and_the_words_are_asked(self):
        for more in ("", "; a copy of 4194303 bytes stayed: short"):
            rc, last, _ = self.start("coral", self.WEIGHTS + more + "\nready, listening")
            self.assertTrue(rc == 2 and last.startswith("VERDICT FAIL: the words were not judged to the end"), last)


if __name__ == "__main__":
    unittest.main()
