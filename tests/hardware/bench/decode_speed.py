#!/usr/bin/env python3
"""Decode speed and returned token ids of an OpenAI-compatible server (vLLM's or Coral's `coral serve`), in one pass,
so the same requests give both servers' rows. Python 3 standard library only.

    decode_speed.py URL MODEL IDS OUT.json [--max-tokens=32] [--conc=1,32] [--rounds=22,4]
                    [--server-args="<the server's flags>"] [--label=<free text>] [--timeout=600]
    decode_speed.py --selftest      (a stand-in streaming server on 127.0.0.1; no GPU, no network)

IDS holds one prompt per line as `prompt ids|reference ids` (only the prompt ids are read), for example the 21 short
prompts of reference/llama31_hf21_fp32.ids. Each request sends one prompt as token ids to `POST /v1/completions`:
greedy (temperature 0), exactly --max-tokens new tokens with EOS ignored (`ignore_eos`), streamed with a usage
chunk, and `return_token_ids` so every streamed chunk carries its token ids. A chunk with an empty `token_ids` list (the
finish chunk Coral sends after the last token, or the text it held back, such as the bytes of a character the last
token did not complete) is not a token.

Per concurrency c: its rounds, the first a warm-up that is not counted. In each round c requests start together,
prompts taken in order across rounds and cycling through the file, so c=1 with 22 rounds sends each of 21 prompts
once after the warm-up, and at c=32 every step after the prefills decodes 32 rows. Reported per c:
- per-token time: the gaps between a request's consecutive token chunks, median, p10, p90 and p99 (every gap is
  saved with its request);
- steady step: the median of the gaps where every one of the c requests had its first token and none had finished,
  so the step decoded exactly c rows;
- TTFT: time from the round's start to a request's first token, median and p99;
- tokens/s: output tokens of the counted rounds over their summed wall time;
- cached prompt tokens over prompt tokens of the counted rounds, by the server's own count
  (`usage.prompt_tokens_details.cached_tokens`; README.md says how each server is started for it). `-`: no request reported it;
- the server's own histograms from /metrics (vLLM: inter-token latency, time per output token, decode time per
  request), as the difference of the counted rounds' before and after scrapes; a server without /metrics has none;
- every counted request's prompt (its line in IDS), TTFT and returned token ids.
OUT.json starts with a `settings` block: URL, model, the ids file and its sha256, the request body, the counts,
--server-args and --label as given, this script's sha256 and the start time.

Exits 1, naming the request, when a request fails (an HTTP error with the body's start), returns other than
--max-tokens tokens, ends a stream without `[DONE]`, streams a chunk with text and no `token_ids` field (a server that ignored
`return_token_ids`), or streams a chunk with more than one token id (a
server that merges tokens when the client reads slowly; that chunk's one time would cover several decode steps). It stops by itself after the last round; Ctrl-C
stops it at once and writes nothing.
"""
import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

WANT = ("inter_token_latency", "time_per_output_token", "request_decode_time")


def read_prompts(path):
    return [[int(x) for x in line.split("|")[0].split(",")] for line in open(path) if line.strip()]


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def request_body(model, prompt, n):
    return {"model": model, "prompt": prompt, "max_tokens": n, "temperature": 0, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True}, "return_token_ids": True}


def stream_one(url, model, prompt, n, t0, timeout, cancel_after=None):
    """(arrival time of each token chunk in seconds after t0, the token ids in order, the usage, how the
    stream ended: "done" ([DONE] came), "closed" (the server closed it without [DONE]) or "cancelled" (the client closed
    it)). `timeout` bounds each wait on the socket (no token for that long fails); with `cancel_after`, the client
    closes the connection once it holds that many ids (a cancel), and returns what it has."""
    req = urllib.request.Request(url.rstrip("/") + "/v1/completions",
                                 data=json.dumps(request_body(model, prompt, n)).encode(),
                                 headers={"Content-Type": "application/json"})
    times, ids, usage = [], [], None
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}") from None
    with r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return times, ids, usage, "done"
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                got = ch.get("token_ids")
                if got and len(got) > 1:
                    raise RuntimeError(f"a chunk carried {len(got)} token ids; per-token times need one token per chunk")
                if got:
                    times.append(time.perf_counter() - t0)
                    ids.extend(got)
                    if cancel_after is not None and len(ids) >= cancel_after:
                        return times, ids, usage, "cancelled"
                elif got is None and ch.get("text"):
                    raise RuntimeError("a chunk carried text and no token_ids field (the server ignored return_token_ids)")
    return times, ids, usage, "closed"


def scrape(url):
    """{metric name: {le: cumulative count}, plus '_sum'/'_count'} for every histogram on /metrics."""
    out = {}
    try:
        text = urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=30).read().decode()
    except Exception:  # noqa: BLE001 (a server without /metrics has no histograms)
        return out
    for line in text.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        key, val = line.rsplit(" ", 1)
        name = key.split("{", 1)[0]
        for suf in ("_bucket", "_sum", "_count"):
            if name.endswith(suf):
                d = out.setdefault(name[: -len(suf)], {})
                if suf == "_bucket":
                    le = key.split('le="', 1)[1].split('"', 1)[0]
                    d[le] = d.get(le, 0.0) + float(val)
                else:
                    d[suf] = d.get(suf, 0.0) + float(val)
    return out


def hist_delta(before, after):
    rep = {}
    for name, a in after.items():
        if not any(w in name for w in WANT):
            continue
        b = before.get(name, {})
        cnt = a.get("_count", 0) - b.get("_count", 0)
        if cnt <= 0:
            continue
        s = a.get("_sum", 0) - b.get("_sum", 0)
        les = sorted((float(k), a[k] - b.get(k, 0)) for k in a if not k.startswith("_") and k != "+Inf")
        med = next((le for le, c in les if c >= cnt / 2), float("inf"))
        rep[name] = {"count": cnt, "mean_ms": 1000 * s / cnt, "median_bucket_le_ms": 1000 * med}
    return rep


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def measure(url, model, prompts, n, c, rounds, timeout):
    gaps, steady, ttft, records, before = [], [], [], [], None
    wall, tokens, asked, cached = 0.0, 0, 0, []
    for rnd in range(rounds):
        if rnd == 1:
            before = scrape(url)
        res, errs = [None] * c, []
        which = [(rnd * c + i) % len(prompts) for i in range(c)]
        t0 = time.perf_counter()

        def work(i):
            try:
                res[i] = stream_one(url, model, prompts[which[i]], n, t0, timeout)
            except Exception as e:  # noqa: BLE001 (reported below with the request's prompt)
                errs.append(f"c={c} round {rnd} prompt {which[i]}: {e}")

        th = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(c)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        took = time.perf_counter() - t0
        if errs:
            raise RuntimeError("; ".join(errs[:3]))
        for (times, ids, usage, end), p in zip(res, which):
            said = (usage or {}).get("completion_tokens")
            if len(ids) != n or (said is not None and said != n):
                raise RuntimeError(f"c={c} round {rnd} prompt {p}: {len(ids)} token ids (usage {said}), not {n}")
            if end != "done":
                raise RuntimeError(f"c={c} round {rnd} prompt {p}: the stream ended without [DONE] ({end})")
        if rnd == 0:
            continue
        wall += took
        lo = max(t[0] for t, _, _, _ in res)    # every request has its first token
        hi = min(t[-1] for t, _, _, _ in res)   # no request has finished
        for (times, ids, usage, _), p in zip(res, which):
            tokens += len(ids)
            asked += len(prompts[p])
            hit = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
            cached += [] if hit is None else [hit]
            ttft.append(times[0])
            records.append({"round": rnd, "prompt": p, "ttft_ms": round(1000 * times[0], 3), "token_ids": ids,
                            "gaps_ms": [round(1000 * (b - a), 3) for a, b in zip(times, times[1:])]})
            for a, b in zip(times, times[1:]):
                gaps.append(b - a)
                if a >= lo and b <= hi:
                    steady.append(b - a)
    after = scrape(url)
    ms = lambda x: round(1000 * x, 3)  # noqa: E731
    return {"conc": c, "rounds_counted": rounds - 1, "tokens_per_request": n, "output_tokens": tokens,
            "wall_s": round(wall, 4), "tokens_per_s": round(tokens / wall, 2), "gaps": len(gaps),
            "prompt_tokens": asked, "cached_prompt_tokens": sum(cached) if cached else None,
            "per_token_ms_median": ms(statistics.median(gaps)), "per_token_ms_p10": ms(pct(gaps, 0.1)),
            "per_token_ms_p90": ms(pct(gaps, 0.9)), "per_token_ms_p99": ms(pct(gaps, 0.99)), "steady_gaps": len(steady),
            "steady_step_ms_median": ms(statistics.median(steady)) if steady else None,
            "ttft_ms_median": ms(statistics.median(ttft)), "ttft_ms_p99": ms(pct(ttft, 0.99)),
            "server_histograms": hist_delta(before or {}, after),
            "requests": records}


def parse(argv):
    p = argparse.ArgumentParser(description="decode speed and token ids of an OpenAI-compatible server")
    p.add_argument("url")
    p.add_argument("model")
    p.add_argument("ids")
    p.add_argument("out")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--conc", default="1,32")
    p.add_argument("--rounds", default="22,4")
    p.add_argument("--server-args", default="", help="the server's flags, recorded verbatim in settings")
    p.add_argument("--label", default="", help="free text recorded in settings")
    p.add_argument("--timeout", type=float, default=600, help="seconds per request")
    a = p.parse_args(argv)
    a.conc = [int(x) for x in a.conc.split(",")]
    a.rounds = [int(x) for x in a.rounds.split(",")]
    if len(a.rounds) != len(a.conc) or min(a.rounds) < 2:
        p.error("one --rounds value (at least 2: a warm-up and a counted round) per --conc value")
    return a


def main(argv):
    a = parse(argv)
    prompts = read_prompts(a.ids)
    settings = {"url": a.url, "model": a.model, "ids_file": os.path.basename(a.ids), "ids_sha256": sha256(a.ids),
                "prompts": len(prompts), "max_tokens": a.max_tokens, "conc": a.conc, "rounds": a.rounds,
                "warmup_rounds": 1, "request": request_body(a.model, "<prompt ids>", a.max_tokens),
                "timeout_s": a.timeout, "server_args": a.server_args, "label": a.label,
                "client": "decode_speed.py", "client_sha256": sha256(os.path.abspath(__file__)),
                "python": platform.python_version(), "started_utc": datetime.now(timezone.utc).isoformat()}
    rows = [measure(a.url, a.model, prompts, a.max_tokens, c, r, a.timeout) for c, r in zip(a.conc, a.rounds)]
    with open(a.out, "w") as f:
        json.dump({"settings": settings, "rows": rows}, f, indent=1)
    for r in rows:
        hs = "; ".join(f"{k.split(':')[-1]} mean {v['mean_ms']:.2f} ms (median bucket <= {v['median_bucket_le_ms']:g})"
                       for k, v in sorted(r["server_histograms"].items()))
        print(f"DECODE c={r['conc']}: per-token median {r['per_token_ms_median']} ms (p10 {r['per_token_ms_p10']}, "
              f"p90 {r['per_token_ms_p90']}, p99 {r['per_token_ms_p99']}), steady step median "
              f"{r['steady_step_ms_median']} ms over {r['steady_gaps']} gaps, ttft median {r['ttft_ms_median']} ms "
              f"(p99 {r['ttft_ms_p99']}), {r['tokens_per_s']} tok/s over {r['wall_s']} s, cached prompt tokens "
              f"{'-' if r['cached_prompt_tokens'] is None else r['cached_prompt_tokens']}/{r['prompt_tokens']} "
              f"| server: {hs or 'no histograms'}")
    print(f"DECODE wrote {a.out} (settings, and each request's token ids and gaps)")
    return 0


def selftest():
    """A stand-in server: one chunk per token with its id, then Coral's finish-only chunk (or, for prompts starting
    with 5, vLLM's shape: the finish on the last token's chunk), a usage chunk and [DONE]. Planted refusals: prompt
    [9, 9] returns one token short, [8, 8] streams text without a token_ids field, [7, 7] gets an HTTP 400, [6, 6]
    streams its first two tokens in one chunk, [3, 3] closes without [DONE]. Accepted: prompts starting with 4 end with a chunk of held-back text and
    an empty token_ids list, as Coral releases a character the last token did not complete. Prompts starting with 5 have
    one cached token by the usage, those starting with 1 none, and the others' usage says nothing of it.

    The times are made here, so a crowded machine cannot move them: the clock that measure() reads gives each request one
    STEP a token, and the requests of a round start one STEP apart. The server sends a token only when the client has read
    the clock for the one before, so a client that read it later than on arrival would fail."""
    import http.server
    import tempfile
    from unittest import mock

    STEP = 1 / 256  # seconds; its multiples are exact in floating point
    seen, turn, clock = [], threading.Lock(), threading.Condition()
    now, sent, read, steps = 0.0, 0, 0, {}  # `steps`: how far each request of this round is

    def perf_counter():
        nonlocal now, base, read
        me = threading.current_thread()
        with clock:
            if me is threading.main_thread():  # a round starts, or its last request has ended
                base = now
                steps.clear()
                return now
            steps[me] = steps.get(me, len(steps)) + 1
            now, read = max(now, base + STEP * steps[me]), read + 1
            clock.notify_all()
            return base + STEP * steps[me]

    base = now

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = ("# HELP x\nvllm:inter_token_latency_seconds_bucket{le=\"0.001\"} 0\n"
                    "vllm:inter_token_latency_seconds_bucket{le=\"0.01\"} 5\n"
                    "vllm:inter_token_latency_seconds_bucket{le=\"+Inf\"} 5\n"
                    "vllm:inter_token_latency_seconds_sum 0.02\nvllm:inter_token_latency_seconds_count 5\n").encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(req)
            pr = req["prompt"]
            if pr == [7, 7]:
                err = b'{"error":{"message":"unknown key","type":"invalid_request_error","param":"x"}}'
                self.send_response(400)
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            try:
                self.stream(pr, req["max_tokens"] - (1 if pr == [9, 9] else 0))
            except (BrokenPipeError, ConnectionResetError):  # the client hung up after refusing a chunk
                pass

        def stream(self, pr, n):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for k in range(n):
                if pr == [6, 6] and k == 1:
                    continue  # sent with token 0
                ch = {"index": 0, "text": "x", "finish_reason": None}
                if pr != [8, 8]:
                    ch["token_ids"] = [100 * pr[0] + k] + ([100 * pr[0] + 1] if pr == [6, 6] and k == 0 else [])
                if pr[0] == 5 and k == n - 1:
                    ch["finish_reason"] = "length"
                self.token(b"data: " + json.dumps({"choices": [ch]}).encode() + b"\n\n", pr not in ([6, 6], [8, 8]))
            if pr[0] != 5:
                held = "\u00e9" if pr[0] == 4 else ""  # prompts starting with 4: text held back to the end
                fin = {"index": 0, "text": held, "token_ids": [], "finish_reason": "length"}
                self.wfile.write(b"data: " + json.dumps({"choices": [fin]}).encode() + b"\n\n")
            usage = {"completion_tokens": n}
            if pr[0] in (1, 5):
                usage["prompt_tokens_details"] = {"cached_tokens": int(pr[0] == 5)}
            self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
            if pr != [3, 3]:  # [3, 3]: every token, then a close without [DONE]
                self.wfile.write(b"data: [DONE]\n\n")

        def token(self, chunk, taken):
            """Send a token and, if the client takes it, wait until it has read the clock for it: one token at a time over all requests."""
            nonlocal sent
            with turn:
                self.wfile.write(chunk)
                self.wfile.flush()
                if taken:
                    sent += 1
                    with clock:
                        assert clock.wait_for(lambda: read == sent, timeout=20), "the client did not read the clock on a token's arrival"

    class S(http.server.ThreadingHTTPServer):
        daemon_threads = True

    def refused(url, d, line, want):
        with open(f"{d}/bad.ids", "w") as f:
            f.write(line)
        try:
            main([url, "m", f"{d}/bad.ids", f"{d}/o2.json", "--max-tokens=8", "--conc=1", "--rounds=2"])
        except RuntimeError as e:
            assert want in str(e), e
            return
        raise AssertionError(f"{line.strip()} was not refused")

    srv = S(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    with tempfile.TemporaryDirectory() as d, mock.patch.object(time, "perf_counter", perf_counter):
        with open(f"{d}/p.ids", "w") as f:
            f.write("1,2,3|4\n5,6|7\n")
        assert main([url, "m", f"{d}/p.ids", f"{d}/o.json", "--max-tokens=8", "--conc=1,4", "--rounds=3,2",
                     "--server-args=--max-num-seqs 4", "--label=selftest"]) == 0
        rep = json.load(open(f"{d}/o.json"))
        st, (r1, r4) = rep["settings"], rep["rows"]
        assert st["ids_sha256"] == sha256(f"{d}/p.ids") and st["server_args"] == "--max-num-seqs 4", st
        assert st["request"]["return_token_ids"] and st["request"]["ignore_eos"], st
        assert all(q == request_body("m", q["prompt"], 8) for q in seen), seen[0]
        assert r1["gaps"] == 14 and r4["gaps"] == 28, (r1["gaps"], r4["gaps"])  # finish-only chunks not counted
        step = round(1000 * STEP, 3)
        assert set(r1["requests"][0]["gaps_ms"]) == {step} and r1["per_token_ms_median"] == step, r1
        assert r1["steady_gaps"] == 14 and r1["ttft_ms_p99"] == step, r1  # alone, a request is steady from its first token
        # Four requests, one STEP apart, 8 tokens each: all four are at work from step 4 to step 8, so 4 of each one's 7 gaps count.
        assert r4["steady_gaps"] == 16 and r4["steady_step_ms_median"] == step and r4["ttft_ms_p99"] == 1000 * 4 * STEP, r4
        assert r1["output_tokens"] == 16 and r1["tokens_per_s"] == 1 / STEP, r1
        assert r4["output_tokens"] == 32 and r4["tokens_per_s"] == round(32 / (11 * STEP), 2), r4  # the last one ends at step 11
        # The warm-up is not counted: prompts [5, 6] and [1, 2, 3] once at c=1, twice each at c=4.
        assert [(r["cached_prompt_tokens"], r["prompt_tokens"]) for r in (r1, r4)] == [(1, 5), (2, 10)], (r1, r4)
        assert len(r1["requests"][0]["gaps_ms"]) == 7 and r1["per_token_ms_p99"] >= r1["per_token_ms_median"], r1
        assert [q["prompt"] for q in r1["requests"]] == [1, 0], r1["requests"]
        assert r1["requests"][0]["token_ids"] == list(range(500, 508)), r1["requests"][0]  # vLLM's shape
        assert r1["requests"][1]["token_ids"] == list(range(100, 108)), r1["requests"][1]  # Coral's shape
        assert "vllm:inter_token_latency_seconds" not in r1["server_histograms"]  # unchanged counters: no row
        refused(url, d, "9,9|4\n", "7 token ids (usage 7), not 8")
        refused(url, d, "8,8|4\n", "no token_ids field")
        refused(url, d, "3,3|4\n", "ended without [DONE] (closed)")
        with open(f"{d}/held.ids", "w") as f:
            f.write("4,1|\n")
        assert main([url, "m", f"{d}/held.ids", f"{d}/o3.json", "--max-tokens=8", "--conc=1", "--rounds=2"]) == 0
        held = json.load(open(f"{d}/o3.json"))["rows"][0]
        assert (held["cached_prompt_tokens"], held["prompt_tokens"]) == (None, 2), held  # a server that does not report it
        assert held["output_tokens"] == 8 and held["requests"][0]["token_ids"] == list(range(400, 408)), held
        refused(url, d, "7,7|4\n", "HTTP 400: {\"error\"")
        refused(url, d, "6,6|4\n", "a chunk carried 2 token ids")
    srv.shutdown()
    print("SELFTEST PASS")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    else:
        try:
            sys.exit(main(sys.argv[1:]))
        except RuntimeError as e:
            print(f"DECODE FAIL: {e}")
            sys.exit(1)
