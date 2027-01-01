#!/usr/bin/env python3
"""CPU-only self-test of bench_openai.py against a local mock OpenAI SSE server (no GPU, no network).

Run: python3 -m unittest coral/tests/hardware/bench/test_bench.py
Timing assertions use only lower bounds the mock guarantees by sleeping, or exact synthetic clocks.
"""

# bar-reads: coral/tests/hardware/bench/bench_openai.py coral/tests/hardware/bench/traces coral/tests/hardware/bench/scenarios.json coral/tests/hardware/bench/results/draft-model-h100.md
import ast
import contextlib
import hashlib
import http.server
import io
import json
import os
import random
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_openai as B  # noqa: E402

FIRST_DELAY = 0.03   # s before the first token event
TOKEN_DELAY = 0.005  # s between token events


def mock_tokens(prompt, n):
    h = hashlib.sha256(json.dumps(prompt).encode()).digest()
    return [(h[i % len(h)] * 7 + i) % 50000 for i in range(n)]


def mock_greedy(prompt, n):
    """The mock's non-streamed greedy output: each token is the mock's next token for the prompt so far, as an
    autoregressive model's would be (so its prompt_logprobs top-1 at a position is its own greedy token there)."""
    out = []
    for _ in range(n):
        out.append(mock_tokens(list(prompt) + out, 1)[0])
    return out


def mock_tokenize(text):
    return [1] + [sum(map(ord, w)) % 30000 for w in text.split()]


class Mock(http.server.BaseHTTPRequestHandler):
    """POST /v1/completions with stream: one SSE event per token (OpenAI framing), a usage event, [DONE].

    POST /tokenize answers {"tokens": [1] + one id per whitespace-separated word} (vLLM's shape).

    Server knobs (class attributes set per test): diverge (prompt substring -> flip token 2), no_usage, no_done,
    reject_model (model name answered with 404), abort_after (stop after N tokens with finish_reason "abort"),
    noise ((sigma, seed): a one-token streamed reply takes the argmax of the candidates' logprobs, the ones the
    prompt_logprobs reply lists, plus seeded Gaussian noise of that sigma in nats, as a server with perturbed
    logits would), seen (request bodies), seen_at (perf_counter time each body arrived).
    """
    diverge = None
    noise = None
    no_usage = False
    no_done = False
    reject_model = None
    abort_after = None
    seen = []
    seen_at = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            out = json.dumps({"tokens": mock_tokenize(body["prompt"])}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        Mock.seen_at.append(time.perf_counter())
        Mock.seen.append(body)
        if self.path != "/v1/completions" or (Mock.reject_model and body.get("model") == Mock.reject_model):
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"no such model"}}')
            return
        toks = mock_tokens(body["prompt"], body["max_tokens"])
        if not body.get("stream"):
            toks = mock_greedy(body["prompt"], body["max_tokens"]) if isinstance(body["prompt"], list) else toks
            # vLLM's non-streamed reply; with prompt_logprobs, the last prompt position's candidates are the mock's
            # greedy token for the prompt before it and the next ids, 0.5 nats apart, plus the prompt's last token.
            ch = {"index": 0, "text": "", "token_ids": toks, "finish_reason": "length"}
            if body.get("prompt_logprobs"):
                g = mock_tokens(body["prompt"][:-1], 1)[0]
                last = {"token_id:%d" % (g + i): {"logprob": -0.5 * i, "rank": i + 1}
                        for i in range(body["prompt_logprobs"])}
                last.setdefault("token_id:%d" % body["prompt"][-1], {"logprob": -1.234, "rank": 99})
                ch["prompt_logprobs"] = [None] * (len(body["prompt"]) - 1) + [last]
            out = json.dumps({"id": "cmpl-1", "choices": [ch]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        if Mock.noise and body["max_tokens"] == 1 and isinstance(body["prompt"], list):
            sigma, seed = Mock.noise
            g = mock_tokens(body["prompt"], 1)[0]  # the candidates g + i at -0.5 i nats, as prompt_logprobs lists
            rng = random.Random("%d:%s" % (seed, json.dumps(body["prompt"])))
            toks = [g + max(range(20), key=lambda i: -0.5 * i + rng.gauss(0.0, sigma))]
        if Mock.abort_after is not None:
            toks = toks[:Mock.abort_after]
        if Mock.diverge and Mock.diverge in json.dumps(body["prompt"]):
            toks[2] += 1
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        pre = {"id": "cmpl-1", "object": "text_completion", "model": body.get("model")}

        def ev(obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()
        threading.Event().wait(FIRST_DELAY)
        for i, t in enumerate(toks):
            if i:
                threading.Event().wait(TOKEN_DELAY)
            last = i == len(toks) - 1
            fin = ("abort" if Mock.abort_after is not None else "length") if last else None
            ch = {"index": 0, "text": " w%d" % t, "finish_reason": fin}
            if body.get("return_token_ids"):
                ch["token_ids"] = [t]
            ev(dict(pre, choices=[ch]))
        if not Mock.no_usage and body.get("stream_options", {}).get("include_usage"):
            plen = len(body["prompt"]) if isinstance(body["prompt"], list) else len(body["prompt"].split())
            ev(dict(pre, choices=[], usage={"prompt_tokens": plen, "completion_tokens": len(toks),
                                            "total_tokens": plen + len(toks)}))
        if not Mock.no_done:
            self.wfile.write(b"data: [DONE]\n\n")


class Args:
    def __init__(self, url, c=1, **kw):
        self.base_url, self.concurrency, self.model, self.timeout = url, c, "m", 30.0
        self.ignore_eos, self.token_ids = True, True
        self.__dict__.update(kw)


def token_workload(n=4):
    """n single-turn requests with token-id prompts (length plans of 40 tokens), as an s8-style trace has."""
    plans = [{"id": "t%d" % i, "session": "t%d" % i, "turn": 0, "input_len": 40, "max_tokens": 4} for i in range(n)]
    return B.apply_prompt_mode(plans, "auto", B.Units(0))


def defined_twice(source):
    """The functions and classes of a module, and the methods of its classes, whose name an earlier one beside them has."""
    tree, found = ast.parse(source), []
    for scope in [tree] + [n for n in tree.body if isinstance(n, ast.ClassDef)]:
        at = scope.name + "." if isinstance(scope, ast.ClassDef) else ""
        names = [n.name for n in scope.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                 and not n.decorator_list]
        found += sorted({at + n for n in names if names.count(n) > 1})
    return found


def tiny_workload():
    return B.synth_workload({"seed": 7, "sessions": 4, "turns": [2, 3], "shared_prefix_words": 10,
                             "user_words": [3, 6], "max_tokens": [4, 8]})


class WithServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Mock)
        cls.url = "http://127.0.0.1:%d" % cls.srv.server_address[1]
        cls.th = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.th.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        Mock.diverge, Mock.no_usage, Mock.no_done, Mock.reject_model, Mock.seen = None, False, False, None, []
        Mock.abort_after, Mock.seen_at, Mock.noise = None, [], None


class PureTests(unittest.TestCase):
    def test_percentile_matches_linear_interpolation(self):
        xs = [5, 1, 4, 2, 3]
        self.assertEqual(B.percentile(xs, 50), 3)
        self.assertEqual(B.percentile(xs, 0), 1)
        self.assertEqual(B.percentile(xs, 100), 5)
        self.assertAlmostEqual(B.percentile(xs, 95), 4.8)
        self.assertAlmostEqual(B.percentile(list(range(1, 101)), 99), 99.01)
        self.assertIsNone(B.percentile([], 50))

    def test_sse_parse_and_timing_on_an_exact_clock(self):
        lines = [
            (0.0, ": keepalive\n"),
            (0.10, 'data: {"choices":[{"index":0,"text":"Hel","token_ids":[11]}]}\n'), (0.10, "\n"),
            (0.12, 'data: {"choices":[{"index":0,"text":"lo","token_ids":[12,13]}]}\n'), (0.12, "\n"),
            (0.15, 'data: {"choices":[{"index":0,"text":"!","token_ids":[14],"finish_reason":"length"}]}\n'),
            (0.16, 'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":4,"total_tokens":9}}\n'),
            (0.16, "data: [DONE]\n"),
            (0.17, 'data: {"choices":[{"text":"after done is ignored"}]}\n'),
        ]
        rec = B.timing(B.parse_sse(lines), 0.0, 0.20)
        self.assertEqual(rec["text"], "Hello!")
        self.assertEqual(rec["token_ids"], [11, 12, 13, 14])
        self.assertEqual(rec["finish_reason"], "length")
        self.assertTrue(rec["done"])
        self.assertEqual(rec["output_tokens"], 4)
        self.assertEqual(rec["prompt_tokens"], 5)
        self.assertAlmostEqual(rec["ttft_s"], 0.10)
        self.assertAlmostEqual(rec["latency_s"], 0.20)
        self.assertAlmostEqual(rec["tpot_s"], (0.20 - 0.10) / 3)
        self.assertEqual([round(x, 6) for x in rec["itl_s"]], [0.02, 0.03])

    def test_without_usage_or_ids_counts_text_events(self):
        lines = [(0.05, 'data: {"choices":[{"text":"a"}]}'), (0.07, 'data: {"choices":[{"text":""}]}'),
                 (0.09, 'data: {"choices":[{"text":"b"}]}'), (0.1, "data: [DONE]")]
        rec = B.timing(B.parse_sse(lines), 0.0, 0.1)
        self.assertIsNone(rec["token_ids"])
        self.assertEqual(rec["output_tokens"], 2)
        self.assertAlmostEqual(rec["tpot_s"], 0.05)

    def test_streamed_error_and_garbage_are_reported(self):
        rec = B.parse_sse([(0, 'data: {"error":{"message":"boom"}}'), (0, "data: {not json")])
        self.assertEqual(rec["error"]["message"], "boom")
        self.assertFalse(rec["done"])

    def test_parity_reports_first_mismatch_and_length(self):
        recs = [{"id": "a", "error": None, "token_ids": [1, 2, 3], "text": ""},
                {"id": "b", "error": None, "token_ids": [1, 9, 3], "text": ""},
                {"id": "c", "error": None, "token_ids": [1, 2], "text": ""},
                {"id": "d", "error": None, "token_ids": [1], "text": ""}]
        p = B.parity(recs, {"a": [1, 2, 3], "b": [1, 2, 3], "c": [1, 2, 3]})
        self.assertEqual((p["compared"], p["exact"], p["missing_ref"]), (3, 1, 1))
        self.assertEqual((p["equal_positions"], p["positions"]), (7, 9))
        self.assertEqual(p["mismatches"][0], {"id": "b", "position": 1, "got": [9, 3], "want": [2, 3],
                                              "got_len": 3, "want_len": 3})
        self.assertEqual(p["mismatches"][1]["position"], 2)

    def test_synthetic_workload_is_deterministic_and_shares_prefixes(self):
        a, b = tiny_workload(), tiny_workload()
        self.assertEqual(B.workload_digest(a), B.workload_digest(b))
        by = {}
        for r in a:
            by.setdefault(r["session"], []).append(r)
        firsts = [s[0]["prompt"] for s in by.values()]
        shared = os.path.commonprefix(firsts)
        self.assertGreaterEqual(len(shared.split()), 10)
        for turns in by.values():
            for x, y in zip(turns, turns[1:]):
                self.assertTrue(y["prompt"].startswith(x["prompt"]), "turn k+1 extends turn k")

    def test_the_recorded_text_workload_is_the_one_that_the_scenario_gives(self):
        """`results/draft-model-h100.md` records scenario 10 with 105 requests. The text of a scenario is made of `WORDS`: a second
        function of the generator's name once took its place, and gave 87 requests of random letters."""
        d = B.load_scenarios()
        with open(os.path.join(HERE, "results", "draft-model-h100.md")) as f:
            recorded = int(re.search(r"synthetic multi-turn sessions, (\d+)\nrequests", f.read()).group(1))
        spec, _ = B.scenario_config(d, "s10-draft-model")
        self.assertEqual(len(B.synth_workload(spec["workload"])), recorded)
        texts = [x for x in d["scenarios"] if x["workload"]["kind"] == "multi_turn"]
        self.assertEqual(len(texts), 6)
        for x in texts:
            said = {w for r in B.synth_workload(x["workload"]) for w in r["prompt"].split()}
            self.assertEqual(said, set(B.WORDS) | {"User:", "Assistant:"}, x["id"])

    def test_no_name_of_the_harness_is_defined_twice(self):
        """Python takes the later of two functions with one name and says nothing."""
        for name in sorted(os.listdir(HERE)):
            if name.endswith(".py"):
                with open(os.path.join(HERE, name)) as f:
                    self.assertEqual(defined_twice(f.read()), [], name)
        self.assertEqual(defined_twice("def a(): 1\ndef b(): 2\ndef a(): 3\n"), ["a"])
        self.assertEqual(defined_twice("class C:\n    def m(self): 1\n    def m(self): 2\n"), ["C.m"])

    def test_trace_loader_maps_request_factory_fields(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps({"conversation_id": 3, "round": 1, "input": [1, 2], "output_len": 9,
                                "think_time_s": 0.5, "model": "lora-1"}) + "\n\n")
            f.write(json.dumps({"request_id": "x", "prompt": "hi"}) + "\n")
        try:
            r = B.load_trace(f.name)
        finally:
            os.unlink(f.name)
        self.assertEqual(r[0], {"session": "3", "turn": 1, "prompt": [1, 2], "max_tokens": 9, "id": "3-t01",
                                "delay_s": 0.5, "model": "lora-1"})
        self.assertEqual((r[1]["id"], r[1]["max_tokens"]), ("x", 128))

    def test_scenarios_cover_1_to_10_with_concurrencies(self):
        d = B.load_scenarios()
        ids = [s["id"] for s in d["scenarios"]]
        self.assertEqual([i.split("-")[0] for i in ids], ["s%d" % k for k in range(1, 11)])
        for s in d["scenarios"]:
            self.assertTrue(B.synth_workload(s["workload"]))
            for c in s["configs"]:
                self.assertTrue(c["concurrency"] and all(isinstance(x, int) for x in c["concurrency"]))
        _, c = B.scenario_config(d, "s2-qwen36-fp8-mtp", "qwen36-fp8-h100-mtp3")
        self.assertEqual((c["mtp_k"], c["concurrency"]), (3, [1, 4, 8]))


def plan(session, turn, prefix, inp, out, **kw):
    return dict({"id": "%s-t%02d" % (session, turn), "session": session, "turn": turn, "prefix_len": prefix,
                 "input_len": inp, "max_tokens": out}, **kw)


def write(d, name, text):
    path = os.path.join(d, name)
    with open(path, "w") as f:
        f.write(text)
    return path


class PromptModeTests(unittest.TestCase):
    PLANS = [plan("a", 0, 8, 5, 4), plan("a", 1, 17, 3, 4), plan("b", 0, 8, 6, 4)]

    def test_length_plans_give_exact_token_ids_and_matching_text(self):
        ids = B.apply_prompt_mode(self.PLANS, "token_ids", B.Units(0))
        again = B.apply_prompt_mode(self.PLANS, "token_ids", B.Units(0))
        self.assertEqual(ids, again, "deterministic for a seed")
        a0, a1, b0 = (r["prompt"] for r in ids)
        self.assertEqual([len(a0), len(a1), len(b0)], [13, 20, 14])
        self.assertTrue(all(1000 <= t < 30000 for t in a0 + a1 + b0))
        self.assertEqual(a1[:13], a0, "turn 1 reuses turn 0's prompt")
        self.assertEqual(len(a1[:17]), 17)  # prompt, 4 reply units, then 3 fresh
        self.assertEqual(a0[:8], b0[:8], "sessions share the system prefix")
        self.assertNotEqual(a0[8:], b0[8:13])
        text = B.apply_prompt_mode(self.PLANS, "text", B.Units(0))
        t0, t1, _ = (r["prompt"] for r in text)
        self.assertEqual([len(t0.split()), len(t1.split())], [13, 20])
        self.assertTrue(t1.startswith(t0))
        self.assertEqual(B.apply_prompt_mode(self.PLANS, "auto", B.Units(0))[0]["prompt"], a0)

    def test_token_pool_and_range(self):
        r = B.apply_prompt_mode(self.PLANS[:1], "token_ids", B.Units(0, (5, 7)))[0]["prompt"]
        self.assertTrue(set(r) <= {5, 6})
        r = B.apply_prompt_mode(self.PLANS[:1], "token_ids", B.Units(0, pool=[40, 41, 42]))[0]["prompt"]
        self.assertTrue(set(r) <= {40, 41, 42})

    def test_mode_mismatch_is_refused_or_tokenized(self):
        with self.assertRaises(SystemExit):
            B.apply_prompt_mode([{"id": "x", "session": "x", "turn": 0, "prompt": [1, 2], "max_tokens": 2}], "text")
        txt = [{"id": "x", "session": "x", "turn": 0, "prompt": "a b", "max_tokens": 2}]
        with self.assertRaises(SystemExit):
            B.apply_prompt_mode(txt, "token_ids")
        calls = []
        out = B.apply_prompt_mode(txt * 2, "token_ids", tokenize_url="u", model="m",
                                  tok=lambda u, t, m: calls.append((u, t, m)) or [7, 8])
        self.assertEqual([r["prompt"] for r in out], [[7, 8], [7, 8]])
        self.assertEqual(calls, [("u", "a b", "m")], "one tokenize call per distinct prompt")

    def test_build_body_sends_token_id_prompt_as_a_list(self):
        r = B.apply_prompt_mode(self.PLANS[:1], "token_ids", B.Units(0))[0]
        body = B.build_body(r, Args("http://x"), {})
        self.assertIsInstance(body["prompt"], list)
        self.assertEqual(json.loads(json.dumps(body))["prompt"], r["prompt"])


class CodingAgentWorkloadTests(unittest.TestCase):
    SPEC = {"kind": "coding_agent", "seed": 3, "sessions": 8, "turns": [3, 8], "system_prefix_tokens": 512,
            "first_input_tokens": [1024, 4096], "turn_input_tokens": [64, 1024], "max_tokens": [32, 256],
            "max_context_tokens": 16384, "arrival_rate": 2.0, "think_time_s": [0.1, 0.5]}

    def test_long_context_sessions_share_the_system_prefix(self):
        plans = B.synth_workload(self.SPEC)
        reqs = B.apply_prompt_mode(plans, "token_ids", B.Units(1))
        by = {}
        for r in reqs:
            by.setdefault(r["session"], []).append(r)
        self.assertEqual(len(by), 8)
        firsts = [t[0]["prompt"] for t in by.values()]
        self.assertTrue(all(f[:512] == firsts[0][:512] for f in firsts))
        self.assertGreater(len({tuple(f[512:520]) for f in firsts}), 1, "fresh text after the shared prefix")
        for r in reqs:
            self.assertEqual(len(r["prompt"]), r["prefix_len"] + r["input_len"])
            self.assertLessEqual(len(r["prompt"]) + r["max_tokens"], 16384)
        self.assertGreater(max(len(r["prompt"]) for r in reqs), 6000, "long contexts are reached")
        for turns in by.values():
            for x, y in zip(turns, turns[1:]):
                self.assertEqual(y["prompt"][:len(x["prompt"])], x["prompt"], "turn k+1 extends turn k")
                self.assertEqual(y["prefix_len"], len(x["prompt"]) + x["max_tokens"])
                self.assertTrue(0.1 <= y["delay_s"] <= 0.5)
        arr = [t[0]["arrival_s"] for t in by.values()]
        self.assertEqual(arr[0], 0.0)
        self.assertEqual(arr, sorted(arr))
        self.assertGreater(arr[-1], 0.0, "staggered, not all at once")
        self.assertEqual(B.workload_digest(plans), B.workload_digest(B.synth_workload(self.SPEC)))

    def test_cap_context_ends_sessions_at_the_first_long_turn(self):
        reqs = [plan("a", 0, 0, 10, 5), plan("a", 1, 15, 10, 5), plan("a", 2, 30, 1, 1), plan("b", 0, 0, 3, 2)]
        kept, dropped = B.cap_context(reqs, 20)
        self.assertEqual([r["id"] for r in kept], ["a-t00", "b-t00"])
        self.assertEqual(dropped, 2)

    def test_poisson_arrivals_are_seeded(self):
        a = B.poisson_arrivals(2000, 4.0, seed=1)
        self.assertEqual(a, B.poisson_arrivals(2000, 4.0, seed=1))
        self.assertNotEqual(a, B.poisson_arrivals(2000, 4.0, seed=2))
        self.assertEqual(a[0], 0.0)
        self.assertAlmostEqual(a[-1] / 1999, 0.25, delta=0.03)


class TraceFormatTests(unittest.TestCase):
    def test_request_factory_session_execution_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p = write(d, "t.csv", "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,"
                                  "output_len,tool_wait_after_ms\n"
                                  "s0r0,0,0,0.000000,0,1400,15,2672.000000\n"
                                  "s0r1,0,1,0.000000,1410,170,9,50.000000\n"
                                  "s1r0,1,0,1500.000000,0,300,20,0.000000\n")
            r = B.load_trace(p)
        self.assertEqual([x["id"] for x in r], ["s0r0", "s0r1", "s1r0"])
        self.assertEqual(r[0], {"session": "0", "turn": 0, "prefix_len": 0, "input_len": 1400, "max_tokens": 15,
                                "id": "s0r0", "arrival_s": 0.0})
        self.assertEqual((r[1]["prefix_len"], r[1]["delay_s"]), (1410, 2.672), "tool wait moves to the next turn")
        self.assertEqual(r[2]["arrival_s"], 1.5)
        self.assertNotIn("delay_s", r[2])

    def test_request_factory_rounds_independent_and_plan_json(self):
        with tempfile.TemporaryDirectory() as d:
            rounds = B.load_trace(write(d, "r.csv", "session_id,round_idx,input_len,output_len,prefix_len,"
                                                    "tool_wait_after_ms\n1,1,128,64,576,0\n1,0,512,64,0,100\n"))
            indep = B.load_trace(write(d, "i.csv", "id,arrival_time,input_len,output_len\nq1,250.0,30,8\n"))
            pj = B.load_trace(write(d, "p.json", json.dumps([
                {"request_id": "x0", "session_id": "7", "round_idx": 0, "session_arrival_time_ms": "2000.0",
                 "predecessor_request_id": None, "prefix_len": 0, "input_len": 9, "output_len": 3,
                 "tool_wait_after_ms": "10.0"}])))
        self.assertEqual([x["turn"] for x in rounds], [0, 1], "turns sorted within a session")
        self.assertEqual((rounds[1]["id"], rounds[1]["delay_s"]), ("1-t01", 0.1))
        self.assertNotIn("arrival_s", rounds[0])
        self.assertEqual(indep, [{"session": "q1", "turn": 0, "prefix_len": 0, "input_len": 30, "max_tokens": 8,
                                  "id": "q1", "arrival_s": 0.25}])
        self.assertEqual((pj[0]["id"], pj[0]["arrival_s"], pj[0]["input_len"]), ("x0", 2.0, 9))

    def test_tracelab_round_jsonl(self):
        def row(rnd, prefix, new, out, start, tools):
            return {"provider": "claude", "session_id": "claude:s1", "round_index": rnd, "input_tokens_total":
                    prefix + new, "prefix_tokens": prefix, "newly_append_tokens": new, "output_tokens": out,
                    "timing_events": [{"event_type": "user_message", "timestamp": start}],
                    "tools": [{"tool_wall_latency_ms": t, "tool_internal_latency_ms": None} for t in tools]}
        rows = [row(0, 2000, 500, 90, "2026-06-01T05:40:20.000Z", [800, 200]),
                row(1, 2500, 0, 0, "2026-06-01T05:40:31.000Z", []),
                dict(row(0, 0, 40, 5, "2026-06-01T05:40:25.500Z", []), session_id="claude:s2")]
        with tempfile.TemporaryDirectory() as d:
            p = write(d, "tl.jsonl", "".join(json.dumps(x) + "\n" for x in rows))
            plain = B.load_trace(p)
            timed = B.load_trace(p, tracelab_arrivals=True)
        self.assertEqual([(x["session"], x["turn"]) for x in plain], [("claude:s1", 0), ("claude:s1", 1),
                                                                     ("claude:s2", 0)])
        self.assertEqual((plain[0]["prefix_len"], plain[0]["input_len"], plain[0]["max_tokens"]), (2000, 500, 90))
        self.assertEqual((plain[1]["input_len"], plain[1]["max_tokens"]), (1, 1), "floors of TraceLab's exporter")
        self.assertEqual(plain[1]["delay_s"], 1.0, "summed tool latency after round 0")
        self.assertTrue(all("arrival_s" not in x for x in plain), "TraceLab has no arrival timeline by default")
        self.assertEqual([x["arrival_s"] for x in timed], [0.0, 0.0, 5.5])
        reqs = B.apply_prompt_mode(plain, "token_ids", B.Units(0))
        self.assertEqual([len(x["prompt"]) for x in reqs], [2500, 2501, 40])
        self.assertEqual(reqs[1]["prompt"][:2500], reqs[0]["prompt"], "round 1 reuses round 0's prompt")
        self.assertEqual(reqs[0]["prompt"][:5], B.Units(0).shared(5), "a round-0 prefix is the shared prefix")

    def test_warmup_prompts_are_seeded_and_share_no_prefix_with_the_trace(self):
        reqs = token_workload()
        w = B.warmup_requests(4, 0, (1000, 30000))
        self.assertEqual(w, B.warmup_requests(4, 0, (1000, 30000)), "seeded")
        self.assertNotEqual(w, B.warmup_requests(4, 1, (1000, 30000)))
        self.assertLess(B.check_warmup(w, reqs), B.WARMUP_PREFIX_LIMIT)

    def test_a_warmup_taken_from_the_trace_is_refused(self):
        """Negative control: a warm-up made of the first requests of the measured trace shares whole prompts with
        the measured run, so the guard refuses it, naming the pair. Text prompts are compared by their words."""
        reqs = token_workload()
        with self.assertRaises(SystemExit) as e:
            B.check_warmup(reqs[:1], reqs)
        self.assertIn("shares a %d-unit prefix with measured request %s" % (len(reqs[0]["prompt"]), reqs[0]["id"]),
                      str(e.exception))
        near = [dict(reqs[0], id="w", prompt=reqs[0]["prompt"][:B.WARMUP_PREFIX_LIMIT - 1] + [7])]
        self.assertEqual(B.check_warmup(near, reqs[:1]), B.WARMUP_PREFIX_LIMIT - 1, "15 shared tokens pass")
        # Text prompts are compared by words: a text trace's own request is refused, a seeded text warm-up passes.
        text = [{"id": "t", "prompt": " ".join("word%d" % i for i in range(40)), "max_tokens": 4}]
        with self.assertRaises(SystemExit) as e:
            B.check_warmup(text, text)
        self.assertIn("shares a 40-unit prefix with measured request t", str(e.exception))
        self.assertLess(B.check_warmup(B.warmup_requests(2, 0, (1000, 30000), like=text), text), 2)

    def test_warmup_requests_take_the_measured_shapes(self):
        """Each warm-up request has a measured request's prompt length (token ids, or words for text) and max_tokens,
        cycling through the measured requests, so the warm-up visits the measured batch shapes."""
        reqs = token_workload(3)
        reqs[1] = dict(reqs[1], prompt=reqs[1]["prompt"][:25], max_tokens=9)
        text = {"id": "x", "prompt": "a b c d e f g", "max_tokens": 5}
        w = B.warmup_requests(5, 0, (1000, 30000), like=reqs + [text])
        self.assertEqual([len(B._units(r["prompt"])) for r in w], [40, 25, 40, 7, 40])
        self.assertEqual([r["max_tokens"] for r in w], [4, 9, 4, 5, 4])
        self.assertIsInstance(w[3]["prompt"], str)

    def test_the_warmup_pass_runs_at_the_measured_concurrency(self):
        """By default the warm-up is a pass of two requests per slot at the measured c (so a server that compiles per
        batch shape compiles before the measured window); `--warmup N` sets the count, 0 turns it off. Negative
        control: a one-at-a-time warm-up (c=1) is what this test refuses."""
        reqs, seen = token_workload(), []

        def fake_run(warm, wargs, extra):
            seen.append((len(warm), wargs.concurrency, wargs.saturate))
            return [{"error": None} for _ in warm], 0.0

        def parse(*more):
            return B.build_parser().parse_args(["run", "--trace", "-", "--base-url", "http://x", "--label", "x",
                                                "--out", "-", *more])

        real, B.run = B.run, fake_run
        try:
            for c in (1, 8, 32):
                args = parse("-c", str(c))
                w = B.warm_up(reqs, args, {})
                self.assertEqual((w["requests"], w["concurrency"]), (2 * c, c))
            self.assertEqual(seen, [(2, 1, True), (16, 8, True), (64, 32, True)])
            args = parse("-c", "4", "--warmup", "3")
            self.assertEqual(B.warm_up(reqs, args, {})["concurrency"], 4)
            self.assertEqual(seen[-1], (3, 4, True))
            args = parse("-c", "4", "--warmup", "0")
            self.assertIsNone(B.warm_up(reqs, args, {}))
            self.assertEqual(len(seen), 4)
        finally:
            B.run = real

    def test_gen_output_round_trips_to_the_same_digest(self):
        with tempfile.TemporaryDirectory() as d:
            src = write(d, "r.csv", "session_id,round_idx,input_len,output_len,prefix_len,tool_wait_after_ms\n"
                                    "0,0,40,8,0,100\n0,1,10,8,48,0\n")
            out = os.path.join(d, "w.jsonl")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                B.main(["gen", "--trace", src, "--out", out])
            back = B.load_trace(out)
            direct = B.apply_prompt_mode(B.load_trace(src), "auto", B.Units(0))
        self.assertEqual(B.workload_digest(back), B.workload_digest(direct))
        self.assertIn("digest " + B.workload_digest(direct), err.getvalue())
        self.assertEqual(len(back[1]["prompt"]), 58)


def fake_run(label, c, ttft, tpot, tok_s, errors=0, parity=None):
    d = lambda v: {"p50": v, "p95": v * 1.5, "p99": v * 2, "mean": v, "n": 10}
    return {"label": label, "concurrency": c, "workload_digest": "w", "parity": parity,
            "summary": {"output_tok_s": tok_s, "request_s": tok_s / 100, "ttft_ms": d(ttft), "tpot_ms": d(tpot),
                        "e2e_ms": d(ttft + 100 * tpot), "errors": errors, "requests": 10, "cancelled": 0,
                        "short_outputs": 0}}


PIN_CSV = ("request_id,arrival_time_ms,session_id,round_idx,input_len,output_len,prefix_len,tool_wait_after_ms\n"
           "a0,0,0,0,300,20,0,100\na1,0,0,1,50,10,320,0\nb0,0,1,0,200,30,0,0\n")


def pin_for(trace, corpus=None, **over):
    """A pin of `trace` (and `corpus`) with its true sha256, size and counts, then `over` replacing trace fields."""
    t = {"bytes": os.path.getsize(trace), "sha256": B.sha256_file(trace), **B.trace_stats(B.load_trace(trace))}
    t.update(over)
    pin = {"name": "t", "trace": t}
    if corpus:
        pin["corpus"] = {"bytes": os.path.getsize(corpus), "sha256": B.sha256_file(corpus)}
    return pin


class PinnedTraceTests(unittest.TestCase):
    """A pinned trace loads only as the pinned file; the planted controls are a one-byte change (same counts) and
    a pin whose counts differ from what the loader reads."""

    def pin_cli(self, *argv):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()) as out:
            rc = B.main(list(argv))
        return rc, out.getvalue() + err.getvalue()

    def test_the_pinned_file_loads_and_prints_its_counts(self):
        with tempfile.TemporaryDirectory() as d:
            trace, corpus = write(d, "t.csv", PIN_CSV), write(d, "pool.txt", "def f(): pass\n" * 50)
            pin = write(d, "t.pin.json", json.dumps(pin_for(trace, corpus)))
            rc, text = self.pin_cli("pin", "--pin", pin, "--trace", trace, "--corpus", corpus)
        self.assertEqual(rc, 0, text)
        self.assertIn("2 sessions / 3 rounds / 60 output tokens / 36.8% reusable prefix", text)  # 320 / 870

    def test_negctl_a_wrong_sha_is_refused_before_any_request(self):
        with tempfile.TemporaryDirectory() as d:
            trace = write(d, "t.csv", PIN_CSV)
            pin = write(d, "t.pin.json", json.dumps(pin_for(trace)))
            # Same counts, one byte different (a tool wait 100 -> 900): refused for its sha256, not its counts.
            other = write(d, "u.csv", PIN_CSV.replace("a0,0,0,0,300,20,0,100", "a0,0,0,0,300,20,0,900"))
            self.assertEqual(B.trace_stats(B.load_trace(other)), B.trace_stats(B.load_trace(trace)))
            rc, text = self.pin_cli("pin", "--pin", pin, "--trace", other)
            self.assertEqual(rc, 2, text)
            self.assertRegex(text, r"refused: trace .*u.csv is sha256 [0-9a-f]{64} .*pinned " + B.sha256_file(trace))
            # run refuses the same way, before sending anything (the server URL is never contacted).
            rc, text = self.pin_cli("run", "--trace", other, "--trace-pin", pin, "--base-url", "http://127.0.0.1:9",
                                    "--label", "x", "--out", os.path.join(d, "run.json"))
            self.assertEqual(rc, 2, text)
            self.assertIn("refused: trace", text)
            self.assertFalse(os.path.exists(os.path.join(d, "run.json")))
            rc, text = self.pin_cli("pin", "--pin", pin, "--trace", os.path.join(d, "absent.csv"))
            self.assertEqual(rc, 2, text)
            self.assertIn("is not a file", text)

    def test_negctl_counts_and_corpus_that_differ_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            trace, corpus = write(d, "t.csv", PIN_CSV), write(d, "pool.txt", "x" * 100)
            lying = write(d, "l.pin.json", json.dumps(pin_for(trace, output_tokens=61)))
            rc, text = self.pin_cli("pin", "--pin", lying, "--trace", trace)
            self.assertEqual(rc, 2, text)
            self.assertIn("loads as", text)
            pin = write(d, "t.pin.json", json.dumps(pin_for(trace, corpus)))
            rc, text = self.pin_cli("pin", "--pin", pin, "--trace", trace, "--corpus", write(d, "q.txt", "y" * 100))
            self.assertEqual(rc, 2, text)
            self.assertIn("refused: text pool", text)

    def test_negctl_a_pinned_run_takes_the_whole_trace(self):
        with tempfile.TemporaryDirectory() as d:
            trace = write(d, "t.csv", PIN_CSV)
            pin = write(d, "t.pin.json", json.dumps(pin_for(trace)))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                B.main(["gen", "--trace", trace, "--trace-pin", pin, "--limit", "2"])
            rc, text = self.pin_cli("gen", "--trace", trace, "--trace-pin", pin, "--max-context-tokens", "200",
                                    "--out", os.path.join(d, "w.jsonl"))
            self.assertEqual(rc, 2, text)
            self.assertIn("drops", text)

    def test_the_committed_tracelab_pin_has_the_papers_counts(self):
        with open(os.path.join(HERE, "traces", "tracelab.pin.json")) as f:
            t = json.load(f)["trace"]
        self.assertEqual((t["sessions"], t["rounds"], t["output_tokens"]), (48, 303, 58678))
        self.assertEqual(round(100 * t["prefix_tokens"] / t["prompt_tokens"]), 82)
        self.assertRegex(t["sha256"], r"^[0-9a-f]{64}$")


class SideBySideTests(unittest.TestCase):
    def test_side_by_side_has_every_percentile_and_ratios(self):
        p = {"exact": 9, "compared": 10, "equal_positions": 990, "positions": 1000, "mismatches": [{}]}
        runs = [fake_run("vllm", 8, 50.0, 10.0, 1000.0), fake_run("coral", 8, 100.0, 5.0, 2000.0, 1, p)]
        md = B.side_by_side(runs, "vllm")
        self.assertIn("#### c = 8", md)
        self.assertIn("| Metric | vllm | coral | coral / vllm |", md)
        self.assertIn("| Output tok/s | 1,000.0 | 2,000.0 | 2.000x |", md)
        for name in ("TTFT p50", "TTFT p95", "TTFT p99", "TPOT p50", "TPOT p95", "TPOT p99", "E2E p50", "E2E p99"):
            self.assertIn("| %s (ms) |" % name, md)
        self.assertIn("| TTFT p99 (ms) | 100.0 | 200.0 | 2.000x |", md)
        self.assertIn("| TPOT p50 (ms) | 10.00 | 5.00 | 0.500x |", md)
        self.assertIn("| Errors | 0/10 | 1/10 |", md)
        self.assertIn("9/10 req, 990/1000 pos", md)
        self.assertEqual(B.side_by_side(runs[:1], "vllm"), "", "nothing to compare with one server")

    def test_summary_counts_prefix_hits_and_misses_without_the_field(self):
        rec = lambda pid, cached: {"id": pid, "error": None, "output_tokens": 4, "prompt_tokens": 100,
                                   "cached_prompt_tokens": cached, "ttft_s": 0.1, "tpot_s": 0.01, "itl_s": [],
                                   "latency_s": 0.2, "max_tokens": 4}
        s = B.summarize([rec("a", 64), rec("b", None), rec("c", 32), rec("d", None)], 1.0)
        self.assertEqual((s["prefix_hit_requests"], s["cached_prompt_tokens"], s["ok"]), (2, 96, 4))
        self.assertEqual(B._hits_str(s), "2/4 req, 24% of prompt positions")

    def test_the_result_row_ends_with_the_cached_prompt_tokens(self):
        runs = [fake_run("vllm", 8, 50.0, 10.0, 1000.0), fake_run("coral", 8, 100.0, 5.0, 2000.0)]
        runs[0]["summary"].update(prompt_tokens=4000, cached_prompt_tokens=1000)
        head, _, hit, none = B.markdown(B.table_rows(runs)).splitlines()
        self.assertTrue(head.endswith("| cached / prompt tokens |"), head)
        self.assertTrue(hit.endswith("| 1000 / 4000 |"), hit)
        self.assertTrue(none.endswith("| - |"), none)
        self.assertEqual(len({x.count("|") for x in (head, hit, none)}), 1)

    def test_prefix_hits_row_reads_cached_prompt_tokens(self):
        runs = [fake_run("vllm", 8, 50.0, 10.0, 1000.0), fake_run("coral", 8, 100.0, 5.0, 2000.0)]
        runs[0]["summary"].update(ok=10, prompt_tokens=4000, cached_prompt_tokens=1000, prefix_hit_requests=6)
        runs[1]["summary"].update(ok=10)
        md = B.side_by_side(runs, "vllm")
        self.assertIn("| Prefix hits | 6/10 req, 25% of prompt positions | - |", md)


class ServerTests(WithServer):
    def test_one_stream_end_to_end(self):
        body = {"model": "m", "prompt": "hello there", "max_tokens": 6, "stream": True,
                "stream_options": {"include_usage": True}, "return_token_ids": True}
        rec = B.stream_completion(self.url, body)
        self.assertIsNone(rec["error"])
        self.assertEqual(rec["status"], 200)
        self.assertEqual(rec["token_ids"], mock_tokens("hello there", 6))
        self.assertEqual(rec["usage"]["completion_tokens"], 6)
        self.assertEqual(rec["output_tokens"], 6)
        self.assertGreaterEqual(rec["ttft_s"], FIRST_DELAY)
        # TPOT has no lower bound when the client reads the first event late, but the stream cannot end before the
        # mock's last send, and TPOT is the rest of the latency spread over 5 tokens.
        self.assertGreaterEqual(rec["latency_s"], (FIRST_DELAY + 5 * TOKEN_DELAY) * 0.99)
        self.assertAlmostEqual(rec["tpot_s"], (rec["latency_s"] - rec["ttft_s"]) / 5)
        self.assertEqual(len(rec["itl_s"]), 5)

    def test_missing_done_is_an_error_and_missing_usage_falls_back(self):
        Mock.no_done, Mock.no_usage = True, True
        rec = B.stream_completion(self.url, {"prompt": "x", "max_tokens": 3, "stream": True,
                                             "return_token_ids": True})
        self.assertIn("[DONE]", rec["error"]["message"])
        self.assertIsNone(rec["usage"])
        self.assertEqual(rec["output_tokens"], 3)

    def test_http_refusal_is_counted_not_dropped(self):
        Mock.reject_model = "lora-9"
        reqs = [{"id": "a", "session": "a", "turn": 0, "prompt": "p", "max_tokens": 2},
                {"id": "b", "session": "b", "turn": 0, "prompt": "q", "max_tokens": 2, "model": "lora-9"}]
        recs, wall = B.run(reqs, Args(self.url, c=2))
        s = B.summarize(recs, wall)
        self.assertEqual((s["requests"], s["ok"], s["errors"]), (2, 1, 1))
        self.assertEqual(recs[1]["error"]["status"], 404)

    def test_run_at_concurrency_keeps_session_order_and_body_shape(self):
        reqs = tiny_workload()
        recs, wall = B.run(reqs, Args(self.url, c=3), extra={"x_extra": 1})
        self.assertEqual(len(recs), len(reqs))
        self.assertTrue(all(r["error"] is None for r in recs))
        done = {r["id"]: r["t_done"] for r in recs}
        for x, y in zip(reqs, reqs[1:]):
            if x["session"] == y["session"]:
                self.assertLess(done[x["id"]], done[y["id"]])
        b = Mock.seen[0]
        self.assertEqual((b["stream"], b["temperature"], b["ignore_eos"], b["return_token_ids"], b["x_extra"]),
                         (True, 0, True, True, 1))
        self.assertEqual(b["stream_options"], {"include_usage": True})
        s = B.summarize(recs, wall)
        self.assertEqual(s["output_tokens"], sum(r["max_tokens"] for r in reqs))
        self.assertAlmostEqual(s["output_tok_s"], s["output_tokens"] / wall)
        self.assertGreaterEqual(s["ttft_ms"]["p50"], FIRST_DELAY * 1e3)
        self.assertLessEqual(s["ttft_ms"]["p50"], s["ttft_ms"]["p95"])
        self.assertLessEqual(s["ttft_ms"]["p95"], s["ttft_ms"]["p99"])

    def test_open_sessions_take_turns_and_let_the_next_one_in(self):
        """Five sessions of 3, 1, 2, 2 and 1 turns, three of them open at a time. With one sender the order is counted by hand."""
        plans = [{"id": "%s%d" % (s, k), "session": s, "turn": k, "prompt": "%s %d" % (s, k), "max_tokens": 2}
                 for s, n in (("a", 3), ("b", 1), ("c", 2), ("d", 2), ("e", 1)) for k in range(n)]
        recs, _ = B.run(plans, Args(self.url, c=1, open_sessions=3))
        self.assertEqual([b["prompt"] for b in Mock.seen], ["a 0", "b 0", "c 0", "a 1", "d 0", "c 1", "a 2", "d 1", "e 0"])
        self.assertEqual(sorted(r["id"] for r in recs), sorted(p["id"] for p in plans))
        for c, held in ((2, 3), (3, 3), (3, 99)):
            Mock.seen = []
            recs, _ = B.run(plans, Args(self.url, c=c, open_sessions=held))
            self.assertEqual((len(recs), len(Mock.seen)), (9, 9))
            spans = [(r["start_s"], r["start_s"] + r["latency_s"]) for r in recs]
            most = max(sum(1 for x in spans if x[0] <= t < x[1]) for t, _ in spans)
            self.assertLessEqual(most, c)
            by = {r["id"]: r for r in recs}
            for x, y in zip(plans, plans[1:]):
                if x["session"] == y["session"]:
                    self.assertLessEqual(by[x["id"]]["start_s"] + by[x["id"]]["latency_s"], by[y["id"]]["start_s"])

    def test_open_sessions_refuse_what_they_cannot_keep(self):
        reqs = tiny_workload()
        for kw in ({"c": 3, "open_sessions": 2}, {"c": 1, "open_sessions": 2, "arrival_rate": 1.0, "arrival_seed": 0}):
            with self.assertRaises(ValueError):
                B.run(reqs, Args(self.url, **kw))
        with self.assertRaises(ValueError):
            B.run([dict(r, delay_s=0.1) for r in reqs], Args(self.url, c=1, open_sessions=4))

    def test_a_pinned_run_records_the_pin_in_its_run_file(self):
        with tempfile.TemporaryDirectory() as d:
            trace, out_path = write(d, "t.csv", PIN_CSV), os.path.join(d, "run.json")
            pin = write(d, "t.pin.json", json.dumps(pin_for(trace)))
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = B.main(["run", "--trace", trace, "--trace-pin", pin, "--base-url", self.url, "-c", "2",
                             "--label", "x", "--warmup", "0", "--time-scale", "0", "--out", out_path])
            self.assertEqual(rc, 0, err.getvalue())
            self.assertIn("trace t sha256 %s: 2 sessions / 3 rounds" % B.sha256_file(trace), err.getvalue())
            with open(out_path) as f:
                doc = json.load(f)
            sha = B.sha256_file(trace)
        self.assertEqual(doc["trace"], {"name": "t", "sha256": sha, "sessions": 2, "rounds": 3,
                                        "output_tokens": 60, "prefix_tokens": 320, "prompt_tokens": 870})
        self.assertEqual(len(doc["records"]), 3)

    def test_cli_warmup_runs_first_at_the_measured_concurrency_and_is_recorded(self):
        """`run -c 2 --warmup 3`: the 3 warm-up prompts reach the server before any measured request; the run file
        keeps only the measured records and states the warm-up, with its concurrency, in its header."""
        with tempfile.TemporaryDirectory() as d:
            reqs = token_workload()
            trace, out_path = os.path.join(d, "trace.jsonl"), os.path.join(d, "run.json")
            with open(trace, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in reqs)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = B.main(["run", "--trace", trace, "--base-url", self.url, "-c", "2", "--label", "x",
                             "--warmup", "3", "--out", out_path])
            self.assertEqual(rc, 0)
            warm = B.warmup_requests(3, 0, (1000, 30000), like=reqs)
            self.assertEqual(sorted(b["prompt"] for b in Mock.seen[:3]), sorted(w["prompt"] for w in warm))
            self.assertEqual(len(Mock.seen), 3 + len(reqs))
            with open(out_path) as f:
                doc = json.load(f)
            self.assertEqual(len(doc["records"]), len(reqs))
            self.assertEqual((doc["warmup"]["requests"], doc["warmup"]["concurrency"]), (3, 2))
            self.assertLess(doc["warmup"]["max_shared_prefix"], B.WARMUP_PREFIX_LIMIT)
            self.assertIn("warm-up: 3 requests at c=2, seed 0, max shared prefix with the measured workload",
                          out.getvalue())

    def test_cli_two_servers_parity_and_comparison_table(self):
        """`run` twice (base, then a 'server' that flips one token of one session) and `compare`."""
        with tempfile.TemporaryDirectory() as d:
            base, cand = os.path.join(d, "vllm.json"), os.path.join(d, "coral.json")
            reqs = tiny_workload()[:6]
            trace = os.path.join(d, "trace.jsonl")
            with open(trace, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in reqs)
            common = ["run", "--trace", trace, "--base-url", self.url, "-c", "2"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(B.main(common + ["--label", "vllm", "--out", base]), 0)
            Mock.diverge = reqs[0]["prompt"][-40:]  # the first request (and its session's later turns) diverge
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = B.main(common + ["--label", "coral", "--ref", base, "--strict", "--out", cand])
            self.assertEqual(rc, 1, "strict run exits 1 on a parity mismatch")
            with open(cand) as f:
                p = json.load(f)["parity"]
            self.assertEqual(p["compared"], 6)
            self.assertGreaterEqual(len(p["mismatches"]), 1)
            self.assertEqual(p["mismatches"][0]["position"], 2)
            self.assertIn("first mismatch", out.getvalue())
            md, js = os.path.join(d, "t.md"), os.path.join(d, "t.json")
            with contextlib.redirect_stdout(io.StringIO()):
                B.main(["compare", cand, base, "--md", md, "--json", js])  # the reference sorts first
            with open(js) as f:
                rows = json.load(f)["rows"]
            self.assertEqual([r["label"] for r in rows], ["vllm", "coral"])
            self.assertAlmostEqual(rows[0]["ratio"], 1.0)
            with open(md) as f:
                text = f.read()
            self.assertIn("| vllm | 2 |", text)
            self.assertIn("TTFT p50/p95/p99", text)
            self.assertNotIn("WARNING", text)

    def test_token_id_prompts_reach_the_server_unchanged(self):
        reqs = B.apply_prompt_mode(PromptModeTests.PLANS, "token_ids", B.Units(0))
        recs, wall = B.run(reqs, Args(self.url, c=2))
        sent = {json.dumps(b["prompt"]) for b in Mock.seen}
        self.assertEqual(sent, {json.dumps(r["prompt"]) for r in reqs})
        by = {r["id"]: r for r in recs}
        for r in reqs:
            self.assertEqual(by[r["id"]]["prompt_tokens"], len(r["prompt"]))
            self.assertEqual(by[r["id"]]["token_ids"], mock_tokens(r["prompt"], r["max_tokens"]))

    def test_text_prompts_tokenized_through_the_server(self):
        txt = [{"id": "x", "session": "x", "turn": 0, "prompt": "fix the bug", "max_tokens": 2}]
        out = B.apply_prompt_mode(txt, "token_ids", tokenize_url=self.url, model="m")
        self.assertEqual(out[0]["prompt"], mock_tokenize("fix the bug"))

    def test_staggered_arrivals_open_loop(self):
        reqs = [{"id": "a", "session": "a", "turn": 0, "prompt": "p", "max_tokens": 3, "arrival_s": 10.0},
                {"id": "b0", "session": "b", "turn": 0, "prompt": "q", "max_tokens": 3, "arrival_s": 10.12},
                {"id": "b1", "session": "b", "turn": 1, "prompt": "q r", "max_tokens": 3, "delay_s": 0.05},
                {"id": "c", "session": "c", "turn": 0, "prompt": "s", "max_tokens": 3, "arrival_s": 10.24}]
        recs, wall = B.run(reqs, Args(self.url, c=0))
        by = {r["id"]: r for r in recs}
        self.assertEqual(sorted(by), ["a", "b0", "b1", "c"])
        self.assertTrue(all(r["error"] is None for r in recs))
        for rid, planned in (("a", 0.0), ("b0", 0.12), ("c", 0.24)):
            self.assertAlmostEqual(by[rid]["arrival_s"], planned)
            self.assertGreaterEqual(by[rid]["start_s"], planned)
        self.assertGreaterEqual(by["b1"]["start_s"], by["b0"]["start_s"] + by["b0"]["latency_s"] + 0.05)
        self.assertNotIn("arrival_s", by["b1"])
        self.assertGreaterEqual(wall, 0.24 + FIRST_DELAY)
        half, _ = B.run(reqs, Args(self.url, c=0, time_scale=0.5))
        self.assertAlmostEqual({r["id"]: r for r in half}["c"]["arrival_s"], 0.12)

    def test_open_loop_concurrency_cap_queues_sessions(self):
        reqs = [{"id": s, "session": s, "turn": 0, "prompt": s, "max_tokens": 4, "arrival_s": 0.0} for s in "ab"]
        recs, wall = B.run(reqs, Args(self.url, c=1))
        waits = sorted(r["admit_wait_s"] for r in recs)
        self.assertGreaterEqual(waits[1], FIRST_DELAY, "the second session waits for the only slot")
        self.assertEqual(B.summarize(recs, wall)["admit_wait_ms"]["n"], 2)
        rate, _ = B.run(reqs, Args(self.url, c=0, arrival_rate=1000.0))
        self.assertEqual(sorted(r["arrival_s"] for r in rate)[0], 0.0)
        sat, _ = B.run(reqs, Args(self.url, c=2, saturate=True))
        self.assertTrue(all("admit_wait_s" not in r for r in sat), "saturate ignores arrival times")

    def test_per_token_timestamps_give_ttft_tpot_itl(self):
        reqs = [{"id": "x", "session": "x", "turn": 0, "prompt": "hello", "max_tokens": 6}]
        recs, wall = B.run(reqs, Args(self.url))
        r = recs[0]
        ev = r["events_ms"]
        self.assertEqual([k for _, k in ev], [1] * 6, "one timestamped event per token")
        self.assertEqual([t for t, _ in ev], sorted(t for t, _ in ev))
        self.assertAlmostEqual(ev[0][0], r["ttft_s"] * 1e3, places=2)
        self.assertGreaterEqual(ev[0][0], FIRST_DELAY * 1e3)
        # The mock sends token i no sooner than FIRST_DELAY + i * TOKEN_DELAY after the request, and the client reads
        # it no sooner than that. Gaps between reads have no lower bound: a client that falls behind reads two
        # events back to back.
        self.assertTrue(all(t >= (FIRST_DELAY + i * TOKEN_DELAY) * 1e3 * 0.99 for i, (t, _) in enumerate(ev)))
        self.assertAlmostEqual(r["tpot_s"], (r["latency_s"] - r["ttft_s"]) / 5)
        s = B.summarize(recs, wall)
        self.assertGreaterEqual(s["e2e_ms"]["p99"], s["ttft_ms"]["p99"])
        self.assertGreaterEqual(r["latency_s"], (FIRST_DELAY + 5 * TOKEN_DELAY) * 0.99)
        self.assertEqual(s["itl_ms"]["n"], 5)
        quiet, _ = B.run(reqs, Args(self.url, events=False))
        self.assertNotIn("events_ms", quiet[0])

    def test_abort_counts_as_cancelled_and_short(self):
        Mock.abort_after = 2
        recs, wall = B.run([{"id": "x", "session": "x", "turn": 0, "prompt": "p", "max_tokens": 5}],
                           Args(self.url))
        s = B.summarize(recs, wall)
        self.assertEqual((s["cancelled"], s["short_outputs"], s["errors"]), (1, 1, 0))
        Mock.abort_after, Mock.no_done = None, True
        recs, wall = B.run([{"id": "y", "session": "y", "turn": 0, "prompt": "p", "max_tokens": 2}],
                           Args(self.url))
        self.assertEqual(B.summarize(recs, wall)["error_kinds"], {"incomplete": 1})

    def test_cli_trace_open_loop_two_servers_side_by_side(self):
        """gen from a request-factory CSV, run 'vllm' then 'coral' on arrivals, compare side by side."""
        with tempfile.TemporaryDirectory() as d:
            src = write(d, "t.csv", "request_id,session_id,round_idx,arrival_time_ms,prefix_len,input_len,"
                                    "output_len,tool_wait_after_ms\n"
                                    "a0,0,0,0.0,0,300,6,500.0\na1,0,1,0.0,306,40,5,0.0\n"
                                    "b0,1,0,800.0,0,200,4,0.0\n")
            w = os.path.join(d, "w.jsonl")
            with contextlib.redirect_stderr(io.StringIO()):
                B.main(["gen", "--trace", src, "--prompt-mode", "token_ids", "--out", w])
            common = ["run", "--trace", w, "--base-url", self.url, "-c", "0", "--time-scale", "0.1"]
            base, cand = os.path.join(d, "vllm.json"), os.path.join(d, "coral.json")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(B.main(common + ["--label", "vllm", "--out", base]), 0)
                self.assertEqual(B.main(common + ["--label", "coral", "--ref", base, "--strict", "--out", cand]), 0)
            with open(cand) as f:
                run = json.load(f)
            self.assertEqual(run["parity"]["exact"], 3)
            recs = {r["id"]: r for r in run["records"]}
            self.assertEqual(recs["a1"]["prompt_tokens"], 346)
            self.assertGreaterEqual(recs["b0"]["start_s"], 0.08)
            self.assertGreaterEqual(recs["a1"]["start_s"], 0.05)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                B.main(["compare", cand, base])
            text = out.getvalue()
            self.assertIn("### Side by side (base: vllm)", text)
            self.assertIn("| TTFT p99 (ms) |", text)
            self.assertIn("| Token parity vs base | - | 3/3 req,", text)
            self.assertNotIn("WARNING", text)


class TripwireTests(WithServer):
    def entry(self, top, excluded=None):
        e = {"id": "r", "position": 3, "tokens": [1, 2, 3], "top": top}
        if excluded:
            e["excluded"] = excluded
        return e

    def test_first_divergence(self):
        self.assertIsNone(B.first_divergence([1, 2], [1, 2]))
        self.assertEqual(B.first_divergence([1, 2, 3], [1, 5, 3]), 1)
        self.assertEqual(B.first_divergence([1, 2], [1, 2, 3]), 2)

    def test_logprob_keys_in_both_vllm_forms(self):
        r = {"choices": [{"prompt_logprobs": [None, {"token_id:7": {"logprob": -0.5}, "9": {"logprob": -1.0}}]}]}
        self.assertEqual(B.last_prompt_logprobs(r), {7: -0.5, 9: -1.0})

    def test_x_is_the_worst_live_gap_rounded_up(self):
        a = B.tripwire_entry("a", [1], 0, 5, {4: -0.1, 5: -0.333, 6: -9.0}, ref_token=4)
        b = B.tripwire_entry("b", [1], 0, 8, {8: -0.2, 7: -0.9, 9: -9.0}, ref_token=8)
        loop = B.tripwire_entry("c", [1], 0, 3, {2: -0.1, 3: -5.0, 1: -9.0}, excluded="in a repetition loop")
        self.assertAlmostEqual(a["run_gap"], 0.233)
        self.assertEqual(b["run_gap"], 0.0)
        self.assertAlmostEqual(a["top1_margin"], 0.233)
        self.assertEqual(B.tripwire_x([a, b, loop], 3), (0.24, 0.24, 0.0))  # the excluded position's 4.9 is not counted

    def test_x_covers_the_gap_of_vllms_own_token(self):
        # At b the run picks vLLM's top-1, but vLLM itself generated a token 0.156 nats below it: the reference has to
        # pass its own tripwire, so X rises to cover it; no position is dropped.
        a = B.tripwire_entry("a", [1], 0, 5, {4: -0.1, 5: -0.2, 6: -9.0}, ref_token=4)
        b = B.tripwire_entry("b", [1], 0, 8, {8: -0.1, 7: -0.256, 9: -9.0}, ref_token=7)
        self.assertEqual(B.tripwire_x([a, b], 3), (0.16, 0.1, 0.16))
        self.assertFalse(any(e.get("excluded") for e in (a, b)))
        # Negative control: a checked token past the raised X still fails the verdict.
        self.assertEqual(B.tripwire_verdict(b, 0.16, 7), (True, 0.156))
        e = self.entry([[8, -0.1], [7, -0.256], [5, -0.3], [9, -9.0]])
        self.assertEqual(B.tripwire_verdict(e, 0.16, 5)[0], False)
        with self.assertRaises(ValueError):  # no recorded vLLM token
            B.tripwire_x([B.tripwire_entry("c", [1], 0, 5, {4: -0.1, 5: -0.6, 6: -9.0})], 3)

    def test_x_refuses_past_the_cap(self):
        # vLLM generated 9 at b, 8.9 nats below its own top-1 (its decode and prefill disagree): covering it would
        # make X pass almost any token, so the cap refuses, naming vLLM's token and the position.
        a = B.tripwire_entry("a", [1], 0, 5, {4: -0.1, 5: -0.6, 6: -9.5}, ref_token=4)
        b = B.tripwire_entry("b", [1], 0, 8, {8: -0.1, 7: -0.3, 9: -9.0}, ref_token=9)
        with self.assertRaises(ValueError) as cm:
            B.tripwire_x([a, b], 3)
        self.assertIn("vLLM's own token at b position 0", str(cm.exception))
        b["excluded"] = "vLLM's decode and prefill disagree here"
        self.assertEqual(B.tripwire_x([a, b], 3), (0.5, 0.5, 0.0))
        # The run's own token past the cap refuses too, naming the run.
        c = B.tripwire_entry("c", [1], 0, 5, {4: -0.1, 6: -0.9, 5: -1.45, 7: -9.0}, ref_token=4)
        with self.assertRaises(ValueError) as cm:
            B.tripwire_x([c], 4)
        self.assertIn("the run's token at c position 0", str(cm.exception))
        self.assertEqual(B.tripwire_x([c], 4, max_x=1.5), (1.35, 1.35, 0.0))

    def test_gap_noise_under_a_thousandth_does_not_round_up_past_the_cap(self):
        # A run token 10 bf16 logit steps (1.25 nats) below top-1, plus float32 log-softmax noise (3e-7): X is 1.25,
        # under the cap, and the verdict passes it; a real 1.251-nat gap still rounds up to 1.26 and is refused.
        noisy = B.tripwire_entry("a", [1], 0, 5, {4: -0.1, 5: -1.3500003, 6: -9.0}, ref_token=4)
        self.assertEqual(B.tripwire_x([noisy], 3), (1.25, 1.25, 0.0))
        self.assertEqual(B.tripwire_verdict(noisy, 1.25, 5)[0], True)
        real = B.tripwire_entry("b", [1], 0, 5, {4: -0.1, 5: -1.351, 6: -9.0}, ref_token=4)
        with self.assertRaises(ValueError):
            B.tripwire_x([real], 3)
        self.assertEqual(B.tripwire_x([real], 3, max_x=1.5), (1.26, 1.26, 0.0))
        self.assertEqual(B.tripwire_verdict(real, 1.25, 5)[0], False)

    def test_x_refuses_a_top_k_that_does_not_reach_x(self):
        # The run's token is the third candidate, 0.3 nats down, and the third is all the file keeps: a token just
        # inside X could be missing.
        a = B.tripwire_entry("a", [1], 0, 5, {4: -0.1, 6: -0.3, 5: -0.4}, ref_token=4)
        with self.assertRaises(ValueError):
            B.tripwire_x([a], 3)
        self.assertEqual(B.tripwire_x([a], 4), (0.3, 0.3, 0.0))

    def test_x_refuses_a_missing_run_token(self):
        with self.assertRaises(ValueError):
            B.tripwire_x([B.tripwire_entry("a", [1], 0, 5, {4: -0.1, 6: -0.7}, ref_token=4)], 3)

    def test_verdict(self):
        e = self.entry([[4, -0.1], [5, -0.6], [6, -2.0]])
        self.assertEqual(B.tripwire_verdict(e, 0.5, 5), (True, 0.5))
        self.assertEqual(B.tripwire_verdict(e, 0.5, 6)[0], False)
        self.assertEqual(B.tripwire_verdict(e, 0.5, 99), (False, None))

    def test_ref_then_check_against_the_mock(self):
        reqs = [{"id": "r%d" % i, "prompt": [11 + i, 12, 13], "max_tokens": 6} for i in range(3)]
        with tempfile.TemporaryDirectory() as d:
            trace = os.path.join(d, "t.jsonl")
            with open(trace, "w") as f:
                f.write("".join(json.dumps(r) + "\n" for r in reqs))
            # The checked run diverges from the mock's greedy output at position 2 of every request.
            run = {"records": []}
            for r in reqs:
                t = mock_greedy(r["prompt"], 6)
                t[2] += 1
                run["records"].append({"id": r["id"], "token_ids": t})
            with open(os.path.join(d, "run.json"), "w") as f:
                json.dump(run, f)
            out = os.path.join(d, "trip.json")
            with open(os.path.join(d, "other.json"), "w") as f:
                json.dump(dict(run, workload_digest="0" * 16), f)
            with self.assertRaises(SystemExit):  # a run of another workload
                B.main(["tripwire-ref", "--trace", trace, "--base-url", self.url, "--model", "m", "--run",
                        os.path.join(d, "other.json"), "--out", out])
            cond = os.path.join(d, "cond.json")
            with open(cond, "w") as f:
                json.dump({"model": "m", "trace": trace, "summary": {"first_gap_max": 0.125}}, f)
            with contextlib.redirect_stderr(io.StringIO()):
                B.main(["tripwire-ref", "--trace", trace, "--base-url", self.url, "--model", "m", "--run",
                        os.path.join(d, "run.json"), "--exclude", "r1=in a repetition loop", "--logprobs", "5",
                        "--conditioning", cond, "--out", out])
            with open(out) as f:
                doc = json.load(f)
            self.assertEqual([e["position"] for e in doc["entries"]], [2, 2, 2])
            self.assertEqual(doc["entries"][1]["excluded"], "in a repetition loop")
            self.assertEqual(doc["x_nats"], 0.5)  # the run's token is the mock's second candidate
            self.assertEqual((doc["x_run_nats"], doc["x_ref_nats"]), (0.5, 0.0))
            self.assertEqual(doc["max_x_nats"], B.MAX_X, "the cap the file was made under is recorded")
            self.assertIs(doc["gate"], True)
            self.assertEqual(doc["conditioning"]["summary"]["first_gap_max"], 0.125)
            self.assertEqual(doc["conditioning"]["trace"], "t.jsonl", "only the file name, never a private path")
            self.assertEqual(doc["entries"][0]["tokens"], reqs[0]["prompt"] + mock_greedy(reqs[0]["prompt"], 2))
            self.assertEqual([e["ref_gap"] for e in doc["entries"]], [0.0, 0.0, 0.0])  # vLLM passes its own check
            self.assertEqual((doc["entries"][0]["prompt_len"], doc["entries"][0]["max_tokens"]), (3, 6))
            Mock.seen = []
            with contextlib.redirect_stdout(io.StringIO()) as o:
                self.assertEqual(B.main(["tripwire", "--ref", out, "--base-url", self.url]), 0)
            self.assertIn("0 of 2 positions outside X", o.getvalue())
            self.assertEqual(len(Mock.seen), 2)  # the excluded position is never sent
            self.assertEqual({b["max_tokens"] for b in Mock.seen}, {1})
            # The server's token falls 2.5 nats below top-1, past X: the check fails.
            e = doc["entries"][0]
            e["top"] = [[e["top"][0][0] + 1000, e["top"][0][1] + 2.5]] + e["top"]
            with open(out, "w") as f:
                json.dump(doc, f)
            with contextlib.redirect_stdout(io.StringIO()) as o:
                self.assertEqual(B.main(["tripwire", "--ref", out, "--base-url", self.url]), 1)
            self.assertIn("FAIL: 2.500 nats below top-1", o.getvalue())


class RealTextTripwireTests(WithServer):
    """The real-text prompt set the tripwire gate uses, and the gate's negative control."""
    REAL64 = os.path.join(HERE, "prompts", "real64.jsonl")

    def test_real64_is_64_distinct_text_prompts(self):
        rows = [json.loads(l) for l in open(self.REAL64, encoding="utf-8") if l.strip()]
        self.assertEqual(len(rows), 64)
        self.assertEqual(len({r["id"] for r in rows}), 64)
        self.assertEqual(len({r["prompt"] for r in rows}), 64)
        for r in rows:
            self.assertIsInstance(r["prompt"], str)
            self.assertEqual(r["prompt"], r["prompt"].strip(), "%s: no leading or trailing whitespace" % r["id"])
            self.assertEqual(r["max_tokens"], 128)

    def test_real64_goes_out_as_token_ids_with_bos(self):
        # Sent as token ids through the server's /tokenize with special tokens, so every server gets the same ids
        # and each starts with BOS (the mock's /tokenize puts 1 first, as a BOS tokenizer does).
        reqs = B.apply_prompt_mode(B.load_trace(self.REAL64), "token_ids", tokenize_url=self.url, model="m",
                                   tok=lambda url, text, model: mock_tokenize(text))
        self.assertEqual(len(reqs), 64)
        self.assertTrue(all(isinstance(r["prompt"], list) and r["prompt"][0] == 1 for r in reqs))

    def make_ref(self, d, n=6, spread=0.125):
        """A tripwire file over n mock requests whose checked run diverges at position 2 (X = 0.5 nats), made with
        conditioning evidence of bf16-vs-fp32 spread `spread` (None: none given)."""
        reqs = [{"id": "r%d" % i, "prompt": [21 + i, 12, 13], "max_tokens": 6} for i in range(n)]
        trace = os.path.join(d, "t.jsonl")
        with open(trace, "w") as f:
            f.write("".join(json.dumps(r) + "\n" for r in reqs))
        run = {"records": []}
        for r in reqs:
            t = mock_greedy(r["prompt"], 6)
            t[2] += 1
            run["records"].append({"id": r["id"], "token_ids": t})
        with open(os.path.join(d, "run.json"), "w") as f:
            json.dump(run, f)
        out = os.path.join(d, "trip.json")
        cond = []
        if spread is not None:
            with open(os.path.join(d, "cond.json"), "w") as f:
                json.dump({"model": "m", "trace": trace, "summary": {"first_gap_max": spread}}, f)
            cond = ["--conditioning", os.path.join(d, "cond.json")]
        with contextlib.redirect_stderr(io.StringIO()):
            B.main(["tripwire-ref", "--trace", trace, "--base-url", self.url, "--model", "m", "--run",
                    os.path.join(d, "run.json"), "--logprobs", "20", "--out", out] + cond)
        return out

    def check(self, ref, *extra):
        with contextlib.redirect_stdout(io.StringIO()) as o:
            rc = B.main(["tripwire", "--ref", ref, "--base-url", self.url] + list(extra))
        return rc, o.getvalue()

    def test_gate_status_is_per_model_from_its_conditioning(self):
        # A model whose bf16-vs-fp32 spread is clearly under the cap gets a pass/fail file; one past MAX_GATE_SPREAD,
        # or with no evidence (s8's existing files), gets a report-only one: the same failures print, exit 0.
        Mock.noise = (2.0, 1)
        for spread, gate in ((0.125, True), (B.MAX_GATE_SPREAD, True), (2.7, False), (None, False)):
            with tempfile.TemporaryDirectory() as d:
                ref = self.make_ref(d, spread=spread)
                self.assertIs(json.load(open(ref))["gate"], gate, spread)
                rc, out = self.check(ref)
                self.assertIn("FAIL", out)
                self.assertEqual(rc, 1 if gate else 0, (spread, out))
                if not gate:
                    self.assertIn("report only", out)
        with open(os.path.join(HERE, "tripwire", "qwen36_s8.json")) as f:
            self.assertNotIn("gate", json.load(f), "the s8 file predates gates, so it is checked report only")

    def test_perturbed_logits_fail_the_gate(self):
        with tempfile.TemporaryDirectory() as d:
            ref = self.make_ref(d)
            self.assertEqual(json.load(open(ref))["x_nats"], 0.5)
            self.assertIs(json.load(open(ref))["gate"], True)
            # The same server unperturbed, and with noise far under X, passes.
            for noise in (None, (0.05, 1)):
                Mock.noise = noise
                rc, out = self.check(ref)
                self.assertEqual(rc, 0, out)
                self.assertIn("0 of 6 positions outside X", out)
            # Negative control: logits perturbed by 2 nats of noise move the greedy token past X, and the gate fails.
            Mock.noise = (2.0, 1)
            rc, out = self.check(ref)
            self.assertEqual(rc, 1)
            self.assertIn("FAIL", out)
            # --report-only prints the same failures but is not a gate.
            rc, out = self.check(ref, "--report-only")
            self.assertEqual(rc, 0)
            self.assertIn("FAIL", out)
            self.assertIn("report only", out)


class PreflightTests(unittest.TestCase):
    """bench_openai.py refuses to start without its siblings, naming the missing file, before any request: a node
    run would else lose its GPU time to an import that fails after the servers have booted."""

    def staged(self, d, skip=()):
        for f in ("bench_openai.py",) + B.SIBLINGS:
            if f not in skip:
                with open(os.path.join(HERE, f), "rb") as src, open(os.path.join(d, f), "wb") as dst:
                    dst.write(src.read())
        return os.path.join(d, "bench_openai.py")

    def run_copy(self, script, *args):
        import subprocess
        return subprocess.run([sys.executable, "-I", script] + list(args), capture_output=True, text=True, timeout=60)

    def test_whole_directory_passes_preflight(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.run_copy(self.staged(d), "preflight")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("preflight ok", r.stdout)

    def test_a_copy_without_a_sibling_fails_preflight_and_every_command(self):
        for missing in B.SIBLINGS:
            with tempfile.TemporaryDirectory() as d:
                script = self.staged(d, skip=(missing,))
                r = self.run_copy(script, "preflight")
                self.assertEqual(r.returncode, 2)
                self.assertIn("missing %s" % missing, r.stderr)
                self.assertNotIn("Traceback", r.stderr)
                # Any other command refuses the same way before it reads a workload or sends a request.
                r = self.run_copy(script, "tripwire", "--ref", "none.json", "--base-url", "http://127.0.0.1:9")
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("missing %s" % missing, r.stderr)
                self.assertNotIn("Traceback", r.stderr)


class NaturalTraceTests(unittest.TestCase):
    def test_first_user_turns_become_prompts(self):
        import json, os, subprocess, sys, tempfile
        here = os.path.dirname(os.path.abspath(__file__))
        with tempfile.TemporaryDirectory() as d:
            sg = os.path.join(d, "sg.json")
            with open(sg, "w") as f:
                json.dump([{"conversations": [{"from": "gpt", "value": "x"}, {"from": "human", "value": "Hi"}]},
                           {"conversations": []},
                           {"messages": [{"role": "user", "content": "Sum 2 and 2."}]}], f)
            out = os.path.join(d, "t.jsonl")
            subprocess.run([sys.executable, "-I", os.path.join(here, "draft_model", "natural_trace.py"), sg, out,
                            "--max-tokens", "64"], check=True, capture_output=True)
            rows = [json.loads(l) for l in open(out)]
            self.assertEqual([r["prompt"] for r in rows], ["Hi", "Sum 2 and 2."])
            self.assertEqual({r["max_tokens"] for r in rows}, {64})
            self.assertEqual([B.normalize_row(r, i)["prompt"] for i, r in enumerate(rows)], ["Hi", "Sum 2 and 2."])


# What draft_model/run_vllm.sh starts in the place of vLLM's Python. Like vLLM it listens on every address unless --host names one. At each
# reading of its counters it writes down whether another address of this machine than the script's 127.0.0.1 gets a connection.
STAND_IN_VLLM = """#!%(python)s
import http.server, signal, socket, sys
sys.path.insert(0, %(here)r)
import test_bench as T
words = dict(zip(sys.argv, sys.argv[1:]))
host, port = words.get("--host", ""), int(words["--port"])

class Server(T.Mock):
    def do_GET(self):
        if self.path == "/metrics":
            try:
                socket.create_connection(("127.0.0.2", port), 5).close()
                said = "open"
            except ConnectionRefusedError:
                said = "refused"
            with open(%(said)r, "a") as f:
                f.write(said + chr(10))
        self.send_response(200)
        self.end_headers()

signal.signal(signal.SIGINT, signal.default_int_handler)
http.server.ThreadingHTTPServer((host, port), Server).serve_forever()
"""


@unittest.skipUnless(sys.platform == "linux", "127.0.0.2 is an address of this machine on Linux alone")
class DraftModelScriptTests(unittest.TestCase):
    def play(self, edit=lambda text: text):
        """Runs the script, its text put through `edit`, over the stand-in: what the other address got at each reading of the counters."""
        with tempfile.TemporaryDirectory() as d:
            bench, said, trace, python = (os.path.join(d, n) for n in ("bench", "said", "trace.jsonl", "python"))
            os.makedirs(os.path.join(bench, "draft_model"))
            for name in os.listdir(HERE):
                if name != "draft_model":
                    os.symlink(os.path.join(HERE, name), os.path.join(bench, name))
            script = os.path.join(bench, "draft_model", "run_vllm.sh")
            with open(os.path.join(HERE, "draft_model", "run_vllm.sh")) as f, open(script, "w") as g:
                g.write(edit(f.read()))
            with open(python, "w") as f:
                f.write(STAND_IN_VLLM % dict(python=sys.executable, here=HERE, said=said))
            os.chmod(python, 0o755)
            with open(trace, "w") as f:
                f.write(json.dumps({"id": "a", "session": "a", "turn": 0, "prompt": "one two", "max_tokens": 4}) + "\n")
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            out = os.path.join(d, "out")
            env = dict(os.environ, VLLM_PY=python, TARGET="target", DRAFT="draft", PORT=str(port), TRACE=trace, CS="1", STRICT="1")
            r = subprocess.run(["bash", script, "4", out], env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            for mode in ("greedy", "sampled"):  # its client found the server
                with open(os.path.join(out, mode, "llama31-8b-h100-draft1b-k4-vllm-%s-c1.json" % mode)) as f:
                    self.assertEqual(json.load(f)["label"], "vllm-" + mode)
            with open(said) as f:
                return f.read().split()

    def test_vllm_answers_this_machine_alone(self):
        self.assertEqual(self.play(), ["refused"] * 4)
        # Control: without --host the same run is open to the other address.
        self.assertEqual(self.play(lambda text: text.replace(" --host 127.0.0.1", "")), ["open"] * 4)


if __name__ == "__main__":
    unittest.main()
