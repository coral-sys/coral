#!/usr/bin/env python3
"""Without a chip: the requests, the counters, the comparisons and the table, against a made-up server and made-up judged words. Each fault has to turn its own line. python3 test_evidence.py (numpy)"""
import hashlib, io, json, os, pathlib, struct, sys, tempfile, threading, time, unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import numpy as np

import answers, placed, server, verdict

WORDS = 1000


class Text:
    """A text and the word that follows from all of it."""

    def __init__(self, ids):
        self.h = hashlib.sha256(np.array(ids, np.int64).tobytes())

    def add(self, w):
        self.h.update(np.int64(w).tobytes())

    def next(self):
        return int(self.h.hexdigest(), 16) % WORDS


START = "tpu: 9 plans for 1 GPUs, {pages} pages of 128 rows\ntpu: 32 requests run at once, and the others wait\ncoral-server: a request takes up to 8192 tokens, its prompt and its answer together\n"


class Made:
    """A server whose next word follows from the whole text before. It keeps full pages, has 32 places, and the last of 32 long requests waits once."""

    def __init__(self, fault=None, port=0, pages=1984):
        self.fault, self.lock, self.kept, self.n, self.long = fault, threading.Lock(), set(), dict(prompt_tokens_cached=0, requests_set_aside=0, records_short_of_pages=0, requests_lost=0, requests_unserved=0, pages=pages, pages_without_a_request_now=pages - 1, num_requests_running=0, pages_held_most=1), 0
        self.can, self.blocked = pages < 2048, 0
        made = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.send_response(200), self.end_headers()
                with made.lock:
                    self.wfile.write("".join(f"# TYPE x gauge\ncoral:{k}{{model_name=\"m\"}} {v}\n" for k, v in made.n.items()).encode() + f'coral:head_of_line_blocked{{model_name="m",why="Pages"}} {made.blocked}\ncoral:head_of_line_blocked{{model_name="m",why="Slots"}} 7\n'.encode())

            def do_POST(self):
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                p = q["prompt"] if isinstance(q["prompt"], list) else [128000] + [ord(c) % WORDS for c in q["prompt"]]
                if len(p) + q["max_tokens"] > 8192:
                    self.send_response(400), self.end_headers()
                    return self.wfile.write(b"too long")
                self.send_response(200), self.end_headers()
                if not q.get("stream"):
                    time.sleep(6 if q["max_tokens"] > 1000 else 0)  # the request that runs at the stop
                    return self.wfile.write(b"{}")
                pages, long, last = [str(p[: i + 128]) for i in range(0, len(p) - 127, 128)], len(p) > 7000 or len(p) > 3000 and q["max_tokens"] > 500, False
                with made.lock:
                    hit = 0
                    while hit < len(pages) and pages[hit] in made.kept:
                        hit += 1
                    made.n["prompt_tokens_cached"] += 0 if made.fault == "no reuse" else 128 * hit
                    made.kept |= set(pages)
                    if long:
                        made.long += 1
                        last = made.long == 32 and made.can and made.fault != "never put off"
                        if made.long == 32 and made.fault != "never put off":
                            made.n["requests_set_aside"] += made.can
                            made.n["pages_without_a_request_now"], made.n["pages_held_most"] = 0, made.n["pages"]
                        if made.long == 33 and made.fault != "never waits":
                            made.blocked += 12
                with made.lock:
                    made.live = getattr(made, "live", 0) + (made.fault != "one by one")
                    made.n["num_requests_running"] = max(made.n["num_requests_running"], made.live)
                text, shown = list(p), dict(prompt_token_ids=p)
                if made.fault == "wrong page" and hit:
                    text[5] += 1
                text = Text(text)
                for i in range(q["max_tokens"]):
                    if last and i == 5:
                        time.sleep(2.3)
                        if made.fault == "one off":
                            text.add(text.next())
                    w = text.next()
                    text.add(w)
                    try:
                        self.wfile.write(b"data: " + json.dumps(dict(choices=[dict(text="x", token_ids=[w], **shown)])).encode() + b"\n\n")
                    except OSError:
                        return
                    shown = {}
                    if not long:
                        time.sleep(float(os.environ.get("MADE_STEP") or 0.004))
                with made.lock:
                    made.live -= made.fault != "one by one"
                self.wfile.write(b"data: [DONE]\n\n")
        ThreadingHTTPServer.request_queue_size = 1024  # all clients of a test come at once
        self.http = ThreadingHTTPServer(("127.0.0.1", port), H)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_port}"


def judged(out):
    """What the judge would say of this model: the word that follows from the text is the best, and leads by 3; any other lies 2 behind."""
    answers.main("join", out)
    judge(out)
    answers.main("split", out)


def judge(out):
    with open(f"{out}/all-judged.jsonl", "w") as to:
        for o in map(json.loads, open(f"{out}/all.jsonl")):
            text = Text(o["ids"])
            o["behind"], o["lead"] = [], [3.0] * len(o["words"])
            for w in o["words"]:
                o["behind"].append(0.0 if w == text.next() else 2.0)
                text.add(w)
            to.write(json.dumps(o) + "\n")


def play(fault=None, only="server,together,prefix,leave,put-off,many", pages=1984):
    """The table's lines by their first word, and the exit code."""
    out = play.out = tempfile.mkdtemp()
    r = np.random.default_rng(3)
    json.dump([dict(ids=[128000] + r.integers(0, WORDS, 9).tolist(), words=r.integers(0, WORDS, 64).tolist()) for _ in range(6)], open(f"{out}/ref.json", "w"))
    json.dump([dict(text="".join(chr(65 + c) for c in r.integers(0, 50, 250)), words=8) for _ in range(200)], open(f"{out}/texts.json", "w"))
    os.environ.setdefault("MANY", "1600")
    with open(f"{out}/log", "w") as to:
        to.write(START.format(pages=pages))
    lines = io.StringIO()
    with redirect_stdout(lines):
        for what in ("main", "alone"):
            made = Made(fault, pages=pages)
            args = ["server.py", what, made.url] + ([f"{out}/ref.json", f"{out}/texts.json"] if what == "main" else []) + [out, "--log", f"{out}/log"]
            with mock.patch.object(sys, "argv", args):
                server.main()
            made.http.shutdown()
        answers.main("plant", out)
        judged(out)
        json.dump(dict(main=1 if fault == "bad stop" else 0, held=0), open(f"{out}/stops.json", "w"))
        table = io.StringIO()
        with redirect_stdout(table), mock.patch.object(sys, "argv", ["verdict.py", out, "--only", only, "--controls"]):
            try:
                verdict.main()
            except SystemExit as e:
                code = e.code
    return {l[:22].strip(): l[23:] for l in table.getvalue().splitlines()}, code, table.getvalue()


class Table(unittest.TestCase):
    def reds(self, fault, pages=1984):
        rows, code, text = play(fault, pages=pages)
        self.assertEqual(code, 1, text)
        return {k for k, v in rows.items() if v.startswith(("WRONG", "NOT RUN"))}, text

    def test_a_right_server(self):
        rows, _, text = play()
        self.assertRegex(text, "the server +right +13 of 13")
        self.assertRegex(text, "all places at once +right +33 of 33")
        self.assertEqual({k for k, v in rows.items() if v.startswith(("WRONG", "NOT RUN"))}, {"control: exchanged"}, text)  # no exchanged weights were served here: not run is red
        self.assertIn("reused tokens: 640 after, 640 after, 640 while, 640 while", text)

    def test_too_few_words(self):
        """More words are wanted than the texts have: red."""
        with mock.patch.dict(os.environ, MANY="1601"):
            self.fault(None, "many words")

    def test_the_bar(self):
        with mock.patch.dict(os.environ, BAR="50"):
            self.assertEqual(verdict.words([dict(name="t", behind=[2.0, 0, 0, 0], lead=[3.0] * 4)])[2], 2)
            self.assertIn("50 %", verdict.bar())
        with mock.patch.dict(os.environ, BAR="0"):
            self.assertEqual(verdict.words([dict(name="t", behind=[0.6] * 200, lead=[0.6] * 200)])[2], 0)

    def fault(self, fault, *due, pages=1984):
        reds, text = self.reds(fault, pages)
        self.assertEqual(reds - {"control: exchanged"}, set(due), text)

    def test_no_reuse(self):
        self.fault("no reuse", "prefix reuse")

    def test_never_put_off(self):
        self.fault("never put off", "a client leaves", "put off", "control: one off")

    def test_a_pool_that_holds_all(self):
        """Nobody can be put off: that line is not counted, and the one that waits for pages is."""
        rows, _, text = play(pages=2048)
        self.assertEqual({k for k, v in rows.items() if v.startswith(("WRONG", "NOT RUN"))}, {"control: exchanged"}, text)
        self.assertIn("CANNOT HAPPEN: 32 x 64 = 2048 pages, the pool has 2048", text)
        self.assertRegex(text, "waits for pages +right +36 of 36")

    def test_a_pool_that_holds_all_and_nobody_waits(self):
        self.fault("never waits", "waits for pages", pages=2048)

    def test_wrong_page(self):
        self.fault("wrong page", "prefix reuse", "many words")  # the short texts of `together` are among the many here, so these find kept pages too

    def test_one_off(self):
        self.fault("one off", "put off")

    def test_one_by_one(self):
        self.fault("one by one", "all places at once")

    def test_no_long_prompt(self):
        """A server that is not asked the long prompt, or answers it with too few words."""
        rows, _, _ = play()
        with open(f"{play.out}/answers-main.jsonl") as h:
            lines = [json.loads(l) for l in h]
        with open(f"{play.out}/answers-main.jsonl", "w") as h:
            h.writelines(json.dumps(o) + "\n" for o in lines if o["name"] != "short long")
        judged(play.out)
        with redirect_stdout(io.StringIO()) as t, mock.patch.object(sys, "argv", ["verdict.py", play.out, "--only", "server"]), self.assertRaises(SystemExit) as e:
            verdict.main()
        self.assertEqual((e.exception.code, "NO LONG PROMPT" in t.getvalue()), (1, True), t.getvalue())

    def test_bad_stop(self):
        self.fault("bad stop", "the server")

    def test_nothing_ran(self):
        with redirect_stdout(io.StringIO()) as t, mock.patch.object(sys, "argv", ["verdict.py", tempfile.mkdtemp(), "--controls"]), self.assertRaises(SystemExit) as e:
            verdict.main()
        self.assertEqual((e.exception.code, t.getvalue().count("NOT RUN")), (1, 6))

    def test_the_words_limit(self):
        o = lambda behind, lead: [dict(name="t", behind=behind, lead=lead)]
        right = lambda w: w[1] - w[0] <= w[2]
        self.assertTrue(right(verdict.words(o([0, 0.5], [1, 0.5]))))
        self.assertFalse(right(verdict.words(o([0, 0.51], [1, 0.51]))))
        self.assertTrue(right(verdict.words(o([0.6] + [0] * 199, [0.6] * 200))))
        self.assertFalse(right(verdict.words(o([0.6] * 3 + [0] * 197, [0.6] * 200))))
        self.assertFalse(right(verdict.words(o([float("nan")], [1.0]))))


class Placed(unittest.TestCase):
    """placed.py on a small checkpoint of the true names and made-up read-outs."""

    def lay(self):
        r, self.d, self.m = np.random.default_rng(6), pathlib.Path(tempfile.mkdtemp()), tempfile.mkdtemp()
        n = "model.layers.0."
        shapes = {"model.embed_tokens.weight": (64, 32), "model.norm.weight": (32,), "lm_head.weight": (64, 32), n + "input_layernorm.weight": (32,), n + "self_attn.k_proj.weight": (1024, 32), n + "self_attn.v_proj.weight": (1024, 32), n + "self_attn.o_proj.weight": (32, 64)}
        head, data, at = {}, b"", 0
        self.w = {k: placed.bf16(np.ones(s) if "norm" in k else r.normal(size=s)) for k, s in shapes.items()}
        for k, x in self.w.items():
            head[k] = dict(dtype="BF16", shape=x.shape, data_offsets=[len(data), len(data) + x.nbytes])
            data += x.tobytes()
        h = json.dumps(head).encode()
        h += b" " * (-len(h) % 8)
        pathlib.Path(self.m, "model-1.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + data)
        self.w[placed.ROPE] = placed.rope(131072, 64)
        sha = lambda x: hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        self.lines = [dict(what="weight", program="p", chip=c, element="bf16", shape=placed.part(k, x, c).shape, sha256=sha(placed.part(k, x, c))) for k, x in self.w.items() for c in range(8)]
        tokens, positions = [5, 9, 11], [0, 1, 2]
        key, value = placed.reference(self.w, tokens, positions)
        slots = [7 * 128, 7 * 128 + 1, 7 * 128 + 2, -1]
        for c in range(8):
            k, v = (np.concatenate([placed.bf16(x[:, c]), np.full((1, 128), 9, "u2")]) for x in (key, value))
            for page in (7, 8):
                before = np.resize(np.arange(65536, dtype="u2"), (128, 2, 128))
                after = before.copy()
                if page == 7:
                    after[:3, 0], after[:3, 1] = k[:3], v[:3]
                names = {}
                for what, x in (("before", before), ("after", after), ("k", k), ("v", v)):
                    names[what] = f"{what}-{c}-{page}"
                    x.tofile(self.d / names[what])
                self.lines.append(dict(what="keep", layer=0, chip=c, page=page, written=page == 7, slots=slots, **names))
        self.end = dict(what="end", weights=len(self.w) * 8, keeps=16, tokens=tokens, positions=positions)

    def say(self, *more):
        with open(self.d / "placed.jsonl", "w") as to:
            to.writelines(json.dumps(l) + "\n" for l in self.lines + ([self.end] if self.end else []))
        with redirect_stdout(io.StringIO()) as t, mock.patch.object(sys, "argv", ["placed.py", self.m, str(self.d), *more]), self.assertRaises(SystemExit) as e:
            placed.main()
        return e.exception.code, t.getvalue()

    def test_the_store(self):
        before = np.resize(np.arange(65536, dtype=np.uint16), (4, 128, 2, 1, 128))
        k, v = (np.random.default_rng(i).integers(0, 65536, (3, 128)).astype(np.uint16) for i in (1, 2))
        slots = np.array([130, -1, 7])
        after = before.copy()
        for s, t in ((130, 0), (7, 2)):
            after[s // 128, s % 128, 0, 0], after[s // 128, s % 128, 1, 0] = k[t], v[t]
        self.assertEqual(placed.keep(before, after, k, v, slots), (2, ""))
        after[3, 9, 1, 0, 4] ^= 1
        self.assertIn("first position 393 ", placed.keep(before, after, k, v, slots)[1])
        self.assertIn("does not hold row 0's", placed.keep(before, before, k, v, slots)[1])

    def test_the_angles(self):
        t = placed.num(placed.rope(9, 64))
        self.assertTrue(np.allclose(t[8, 0], np.cos(8), atol=0.004) and np.allclose(t[8, 64], np.sin(8), atol=0.004))

    def test_placed(self):
        self.lay()
        code, said = self.say()
        self.assertEqual(code, 0, said)
        self.assertIn("64 of 64 weights times chips", said)
        self.assertIn("16 of 16 pages right", said)
        self.assertEqual(said.count("SEEN, by that weight and chip alone"), 3, said)
        self.assertIn("rank 4's slice is taken for rank 3's of lm_head.weight: SEEN, by that weight and chip alone: it has rank 3's part, rank 4's is due", said)

        def table():
            with redirect_stdout(io.StringIO()) as t, mock.patch.object(sys, "argv", ["verdict.py", str(self.d), "--only", "bytes"]), self.assertRaises(SystemExit) as e:
                verdict.main()
            return e.exception.code, t.getvalue()
        self.say("--out", str(self.d / "placed.json"))
        code, said = table()
        self.assertEqual(code, 0, said)
        self.assertRegex(said, "control: next slice +right +3 of 3")
        f = json.load(open(self.d / "placed.json"))
        f["plants"][1]["seen"] = False
        json.dump(f, open(self.d / "placed.json", "w"))
        self.assertEqual(table()[0], 1)

    def test_placed_wrong(self):
        def exchange():
            a, b = ([l for l in self.lines if l.get("shape") == (128, 32) and l["chip"] == c][0] for c in (2, 5))  # k_proj comes before v_proj
            a["sha256"], b["sha256"] = b["sha256"], a["sha256"]

        def strange():
            self.lines[0]["sha256"] = "0" * 64

        def called():
            self.lines[-20].update(tensor="lm_head.weight") if self.lines[-20]["what"] == "weight" else self.lines[0].update(tensor="model.norm.weight")

        def unread():
            self.lines.append(dict(what="weight", tensor="x", rank=3, chip=None, read=False))
        def byte():
            x = np.fromfile(self.d / "after-4-8", "u2")
            x[77] ^= 1
            x.tofile(self.d / "after-4-8")
        def heads():  # the keys of chips 1 and 6 exchanged all through: each store is right by itself
            for what in ("k", "after"):
                for page in ("7", "8"):
                    a, b = (self.d / f"{what}-{c}-{page}" for c in (1, 6))
                    x, y = a.read_bytes(), b.read_bytes()
                    a.write_bytes(y), b.write_bytes(x)
            for c in (1, 6):  # the values stay where they were
                x, v = np.fromfile(self.d / f"after-{c}-7", "u2").reshape(128, 2, 128), np.fromfile(self.d / f"v-{c}-7", "u2").reshape(-1, 128)
                x[:3, 1] = v[:3]
                x.tofile(self.d / f"after-{c}-7")
        for change, code, said in ((exchange, 1, "k_proj.weight on chip 2: it has rank 5's part, rank 2's is due"), (strange, 1, "with the bytes of no part of any weight"), (called, 1, "and its line calls it"), (unread, 1, "x of rank 3 was laid on no chip"), (byte, 1, "layer 0 chip 4 page 8: 1 positions"), (heads, 1, "layer 0 chip 1 page 7: the keys of row 0 are those of head 6"),
                                   (lambda: self.lines.pop(0), 2, "cut off"), (lambda: setattr(self, "end", None), 2, "cut off"), (lambda: self.lines.clear(), 2, "cut off"),
                                   (lambda: self.lines.__setitem__(1, self.lines[0]), 1, "embed_tokens.weight on chip 1: it is not there")):
            self.lay()
            change()
            got, text = self.say()
            self.assertEqual(got, code, text)
            self.assertIn(said, text)


if __name__ == "__main__":
    unittest.main(failfast=False)
