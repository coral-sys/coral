#!/usr/bin/env python3
"""Benchmark any OpenAI-compatible `POST /v1/completions` server over server-sent events (SSE).

The same client, workload and settings drive Coral's coral-serve and tuned vLLM, so their numbers compare
directly. Python 3 standard library only.

Subcommands:
  gen      write a workload (JSON Lines, one request per line with its full prompt) from a scenario in
           scenarios.json or from a request-factory / TraceLab trace
  run      replay a workload against BASE_URL (closed loop at concurrency c, or open loop on arrival times);
           write per-request records with per-event timestamps, a summary and, with --ref, exact token parity
  compare  one markdown/JSON table over several run files, plus a side-by-side table per concurrency
  tripwire-ref  from a vLLM server: at each request's first divergence between vLLM's greedy output and a run
           file's, vLLM's top log-probabilities given vLLM's prefix, plus the run's token's; writes a tripwire file
  tripwire against BASE_URL: one token at each tripwire position (prompt + vLLM's prefix, max_tokens 1); fails
           unless the token is within the file's X nats of vLLM's top-1 there
  pin      exit 0 when a trace (and request-factory's text pool) is the file a pin (traces/*.pin.json) names, else
           2; `gen` and `run` with `--trace-pin` refuse the same way before sending anything
  preflight  exit 0 when the sibling files this script reads (scenarios.json) are present, else 2 with
           one line naming them; wrappers run it before booting a server

Metrics (the definitions vLLM's benchmark_serving uses):
  TTFT    time from sending the request to the first event that carries a token
  TPOT    (latency - TTFT) / (output tokens - 1), per request with at least 2 output tokens
  ITL     gap between consecutive token-carrying events
  E2E     time from sending the request to the end of its stream
  tok/s   total output tokens / wall time of the run
Output tokens are `usage.completion_tokens` when the server sends usage, else the streamed `token_ids`, else the
number of non-empty text events.

Prompts are either text or token ids (`--prompt-mode`). Traces that give only lengths (request-factory, TraceLab)
are turned into prompts once, deterministically, before any request is sent, so every server gets the same bytes.
"""

import argparse
import csv
import hashlib
import http.client
import json
import math
import os
import queue
import random
import socket
import sys
import threading
import time
import urllib.parse
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# The files this script reads from its own directory. Stage the whole tests/hardware/bench directory as one unit:
# `main` refuses to start, naming the missing file, before any request is sent, and `preflight` checks the same for
# a wrapper to run before it boots a server.
SIBLINGS = ("scenarios.json",)
SCENARIOS = os.path.join(HERE, "scenarios.json")


def preflight(here=HERE):
    """The sibling files missing from `here` (empty when the bench directory is staged whole)."""
    return [f for f in SIBLINGS if not os.path.isfile(os.path.join(here, f))]


def preflight_line(missing, here=HERE):
    return ("bench_openai.py: missing %s in %s; stage the whole tests/hardware/bench directory (bench_openai.py "
            "reads its siblings)" % (", ".join(missing), here))


# ---------------------------------------------------------------- statistics

def percentile(xs, p):
    """The p-th percentile (0..100) by linear interpolation between ranks (numpy's default); None if empty."""
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def dist(xs):
    return {"mean": (sum(xs) / len(xs)) if xs else None, "p50": percentile(xs, 50), "p90": percentile(xs, 90),
            "p95": percentile(xs, 95), "p99": percentile(xs, 99), "n": len(xs)}


# ---------------------------------------------------------------- SSE parsing

def parse_sse(timed_lines):
    """Fold (time_s, line) pairs of one SSE response into a record (times are absolute, from the caller's clock).

    Returns dict: text, token_ids (None if the server sent none), usage, finish_reason, done (saw `data: [DONE]`),
    events (list of [time, tokens in that event]), error (an `error` object the server streamed, if any).
    """
    text, ids, usage, finish, done, error = [], None, None, None, False, None
    events = []
    for t, line in timed_lines:
        line = line.rstrip("\r\n")
        if not line.startswith("data:"):
            continue  # blank separators, comments (":"), "event:" and "id:" fields
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            break
        try:
            obj = json.loads(payload)
        except ValueError:
            error = error or {"message": "unparsable event: " + payload[:200]}
            continue
        if obj.get("error"):
            error = obj["error"]
        if obj.get("usage"):
            usage = obj["usage"]
        n = 0
        for ch in obj.get("choices") or []:
            piece = ch.get("text") or ""
            text.append(piece)
            tids = ch.get("token_ids")
            if tids:
                ids = (ids or []) + list(tids)
                n += len(tids)
            elif piece:
                n += 1
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
        if n:
            events.append([t, n])
    return {"text": "".join(text), "token_ids": ids, "usage": usage, "finish_reason": finish,
            "done": done, "events": events, "error": error}


def timing(rec, t_send, t_end):
    """Add ttft_s, latency_s, output_tokens, tpot_s, itl_s and events_ms (per-event [ms after send, tokens])."""
    ev = rec["events"]
    u = rec["usage"] or {}
    if u.get("completion_tokens") is not None:
        n = int(u["completion_tokens"])
    elif rec["token_ids"] is not None:
        n = len(rec["token_ids"])
    else:
        n = sum(k for _, k in ev)
    rec["output_tokens"] = n
    rec["prompt_tokens"] = u.get("prompt_tokens")
    rec["cached_prompt_tokens"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    rec["latency_s"] = t_end - t_send
    rec["ttft_s"] = (ev[0][0] - t_send) if ev else None
    rec["tpot_s"] = ((rec["latency_s"] - rec["ttft_s"]) / (n - 1)) if ev and n > 1 else None
    rec["itl_s"] = [b[0] - a[0] for a, b in zip(ev, ev[1:])]
    rec["events_ms"] = [[round((t - t_send) * 1e3, 3), k] for t, k in ev]
    return rec


CANCELLED_FINISH = ("abort", "aborted", "cancelled", "canceled")


def error_kind(rec):
    """None for a good stream, else one of http, stream, incomplete, timeout, transport."""
    e = rec.get("error")
    if not e:
        return None
    return e.get("kind") or ("http" if e.get("status") else "stream")


# ---------------------------------------------------------------- HTTP client

def _connect(base_url, timeout):
    u = urllib.parse.urlsplit(base_url)
    conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    return conn_cls(u.hostname, u.port, timeout=timeout), u.path.rstrip("/")


def _headers(accept):
    h = {"Content-Type": "application/json", "Accept": accept}
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        h["Authorization"] = "Bearer " + key
    return h


def stream_completion(base_url, body, timeout=600.0, clock=time.perf_counter):
    """POST body to BASE_URL/v1/completions with stream on; return the parsed, timed record."""
    data = json.dumps(body).encode()
    t_send = clock()
    status = None
    try:
        conn, prefix = _connect(base_url, timeout)
        conn.request("POST", prefix + "/v1/completions", body=data, headers=_headers("text/event-stream"))
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            raw = resp.read().decode("utf-8", "replace")
            conn.close()
            rec = parse_sse([])
            rec["error"] = {"kind": "http", "status": status, "body": raw[:500]}
        else:
            def lines():
                while True:
                    ln = resp.readline()
                    if not ln:
                        return
                    yield clock(), ln.decode("utf-8", "replace")
            rec = parse_sse(lines())
            conn.close()
            if rec["error"]:
                rec["error"].setdefault("kind", "stream")
            elif not rec["done"]:
                rec["error"] = {"kind": "incomplete", "message": "stream ended without data: [DONE]"}
    except (socket.timeout, TimeoutError) as e:
        rec = parse_sse([])
        rec["error"] = {"kind": "timeout", "message": "%s: %s" % (type(e).__name__, e)}
    except (OSError, http.client.HTTPException) as e:
        rec = parse_sse([])
        rec["error"] = {"kind": "transport", "message": "%s: %s" % (type(e).__name__, e)}
    rec["status"] = status
    return timing(rec, t_send, clock())


def tokenize(base_url, text, model=None, timeout=60.0):
    """Token ids of `text` from a vLLM-style `POST BASE_URL/tokenize` (special tokens added, as /v1/completions
    does for a text prompt)."""
    body = {"prompt": text, "add_special_tokens": True}
    if model:
        body["model"] = model
    conn, prefix = _connect(base_url, timeout)
    try:
        conn.request("POST", prefix + "/tokenize", body=json.dumps(body).encode(), headers=_headers("application/json"))
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            raise SystemExit("tokenize at %s failed: HTTP %d %s" % (base_url, resp.status, raw[:200]))
        return [int(t) for t in json.loads(raw)["tokens"]]
    finally:
        conn.close()


# ---------------------------------------------------------------- synthetic workloads

WORDS = ("alpha beta gamma delta kernel tensor proof verify serve token batch cache prefix block layer "
         "graph stream device memory rank shard plan route model weight decode prefill sample check").split()

# Words that are one token, with a leading space, in the Llama 3, Qwen, Gemma and DeepSeek tokenizers: text-mode
# prompts built from lengths come out close to the planned token count. Token-id mode is exact.
UNIT_WORDS = ("the of and to in is for on that with as it at by from this be are or an was not but all can "
              "file code test line run type value return function class error data list name path build make "
              "use new set get add check call time state read write open close first last next each other "
              "change update result output input number string field method object server client request").split()


def _words(rng, n):
    return " ".join(rng.choice(WORDS) for _ in range(n))


def synth_workload(spec):
    """Deterministic multi-turn sessions from a scenario's `workload` spec (no randomness outside `seed`).

    Every request carries its full prompt: turn k's prompt is turn k-1's prompt, a fixed synthetic assistant reply
    and the new user text. Prompts therefore do not depend on any server's output (parity is per request), and all
    sessions share the `shared_prefix_words` system prompt, so prefix caching gets the reuse the scenario names.
    """
    if spec.get("kind") == "coding_agent":
        return synth_coding_agent(spec)
    rng = random.Random(spec.get("seed", 0))
    shared = _words(rng, spec.get("shared_prefix_words", 0))
    reqs = []
    for s in range(spec["sessions"]):
        turns = rng.randint(*spec.get("turns", [1, 1]))
        prompt = shared
        for k in range(turns):
            prompt = (prompt + " " if prompt else "") + "User: " + _words(rng, rng.randint(*spec["user_words"]))
            mt = rng.randint(*spec["max_tokens"])
            r = {"id": "s%03d-t%02d" % (s, k), "session": "s%03d" % s, "turn": k, "prompt": prompt + " Assistant:",
                 "max_tokens": mt}
            if k > 0 and spec.get("think_time_s"):
                r["delay_s"] = spec["think_time_s"]
            reqs.append(r)
            prompt = r["prompt"] + " " + _words(rng, mt)
    adapters = spec.get("adapters")
    if adapters:
        for r in reqs:  # one adapter per session, round robin, so sessions keep their prefix on one adapter
            r["model"] = adapters[int(r["session"][1:]) % len(adapters)]
    return reqs


def _rng_range(rng, v):
    return rng.randint(*v) if isinstance(v, (list, tuple)) else int(v)


def synth_coding_agent(spec):
    """Coding-agent sessions as length plans (the request-factory shape): a shared system prompt, a large first
    turn (repository context), short later turns (diffs, tool output), full reuse of the previous turn's context,
    Poisson session arrivals and a think time before each later turn. A session ends at its turn count or when the
    next turn would exceed `max_context_tokens`.

    Spec keys: seed, sessions, turns [lo, hi], system_prefix_tokens, first_input_tokens [lo, hi],
    turn_input_tokens [lo, hi], max_tokens [lo, hi], max_context_tokens, arrival_rate (sessions/s, 0 = all at
    t = 0), think_time_s [lo, hi] or a number.
    """
    rng = random.Random(spec.get("seed", 0))
    sys_toks = int(spec.get("system_prefix_tokens", 0))
    cap = int(spec.get("max_context_tokens", 1 << 30))
    rate = float(spec.get("arrival_rate", 0) or 0)
    think = spec.get("think_time_s", 0)
    t, reqs = 0.0, []
    for s in range(spec["sessions"]):
        if s and rate:
            t += rng.expovariate(rate)
        sid = "s%03d" % s
        ctx = sys_toks
        for k in range(rng.randint(*spec.get("turns", [1, 1]))):
            inp = _rng_range(rng, spec["first_input_tokens"] if k == 0 else spec["turn_input_tokens"])
            out = _rng_range(rng, spec["max_tokens"])
            if k == 0:
                inp = max(1, min(inp, cap - ctx - out))
            elif ctx + inp + out > cap:
                break
            r = {"id": "%s-t%02d" % (sid, k), "session": sid, "turn": k, "prefix_len": ctx, "input_len": inp,
                 "max_tokens": out, "arrival_s": round(t, 6)}
            if k:
                d = rng.uniform(*think) if isinstance(think, (list, tuple)) else float(think or 0)
                if d:
                    r["delay_s"] = round(d, 3)
            reqs.append(r)
            ctx += inp + out
    return reqs


# ---------------------------------------------------------------- prompts from length plans

class Units:
    """Deterministic, unbounded streams of prompt units (token ids), keyed by name.

    Without a pool, each stream draws ids uniformly from [lo, hi) with a generator seeded by (seed, key). With a
    pool (e.g. a tokenized text corpus), each stream walks the pool from an offset seeded the same way.
    """

    def __init__(self, seed=0, token_range=(1000, 30000), pool=None):
        self.seed, self.lo, self.hi, self.pool = seed, token_range[0], token_range[1], pool
        self.streams, self.shared_buf = {}, []

    def take(self, key, n):
        if key not in self.streams:
            rng = random.Random("%s:%s" % (self.seed, key))
            self.streams[key] = [rng, rng.randrange(len(self.pool)) if self.pool else 0]
        st = self.streams[key]
        if not self.pool:
            return [st[0].randrange(self.lo, self.hi) for _ in range(n)]
        cur, st[1] = st[1], st[1] + n
        return [self.pool[(cur + i) % len(self.pool)] for i in range(n)]

    def shared(self, n):
        """The first n units of the stream every session shares (system prompt, tool definitions)."""
        if len(self.shared_buf) < n:
            self.shared_buf.extend(self.take("shared", n - len(self.shared_buf)))
        return self.shared_buf[:n]


def render_units(units, mode):
    if mode == "token_ids":
        return list(units)
    return " ".join(UNIT_WORDS[u % len(UNIT_WORDS)] for u in units)


def materialize(reqs, mode="token_ids", units=None):
    """Turn length-planned requests (prefix_len, input_len) into full prompts; explicit prompts pass through.

    Per session: the context starts as the shared stream; a turn's prompt is the first prefix_len units of the
    context then input_len fresh units; the context becomes that prompt plus max_tokens fresh units standing in for
    the reply. The reply is synthetic, not the server's output, so prompts never depend on which server ran first
    and token parity stays per request. A prefix longer than the context is filled with fresh units, as
    request-factory does.
    """
    units = units or Units()
    ctx, out = {}, []
    for r in reqs:
        if r.get("prompt") is not None:
            out.append(r)
            continue
        sid = r["session"]
        p, n = int(r.get("prefix_len") or 0), int(r["input_len"])
        c = ctx.get(sid)
        if c is None:
            c = units.shared(p)
        pre = c[:p]
        if len(pre) < p:
            pre = pre + units.take("session:" + sid, p - len(pre))
        prompt = pre + units.take("session:" + sid, n)
        ctx[sid] = prompt + units.take("session:" + sid, int(r["max_tokens"]))
        q = dict(r)
        q["prompt"] = render_units(prompt, mode)
        out.append(q)
    return out


def apply_prompt_mode(reqs, mode, units=None, tokenize_url=None, model=None, tok=tokenize):
    """Resolve every request to a prompt of the requested kind.

    mode auto: explicit prompts as given; length plans become token ids (exact lengths).
    mode token_ids: text prompts are tokenized through `tokenize_url` (a vLLM /tokenize), so every server gets the
    same ids; mode text: token-id prompts are refused (detokenizing would not round-trip).
    """
    plan_mode = "text" if mode == "text" else "token_ids"
    reqs = materialize(reqs, plan_mode, units)
    if mode == "auto":
        return reqs
    out, cache = [], {}
    for r in reqs:
        pr = r["prompt"]
        if mode == "text" and isinstance(pr, list):
            raise SystemExit("request %s has a token-id prompt; --prompt-mode text cannot send it" % r["id"])
        if mode == "token_ids" and isinstance(pr, str):
            if not tokenize_url:
                raise SystemExit("request %s has a text prompt; --prompt-mode token_ids needs --tokenize-url "
                                 "(a vLLM server with the same tokenizer)" % r["id"])
            if pr not in cache:
                cache[pr] = tok(tokenize_url, pr, model)
            r = dict(r, prompt=cache[pr])
        out.append(r)
    return out


def prompt_len(r):
    if isinstance(r.get("prompt"), list):
        return len(r["prompt"])
    if r.get("prompt") is None:
        return int(r.get("prefix_len") or 0) + int(r["input_len"])
    return None


def cap_context(reqs, max_context):
    """Drop each session's turns from the first whose prompt + max_tokens exceeds max_context (lengths known only
    for length plans and token-id prompts). Returns (kept, dropped count)."""
    if not max_context:
        return reqs, 0
    stopped, kept = set(), []
    for r in reqs:
        n = prompt_len(r)
        if r["session"] in stopped or (n is not None and n + r["max_tokens"] > max_context):
            stopped.add(r["session"])
            continue
        kept.append(r)
    return kept, len(reqs) - len(kept)


# ---------------------------------------------------------------- traces

def _pick(d, *names, default=None):
    for n in names:
        v = d.get(n)
        if v is not None and v != "":
            return v
    return default


def _num(v, cast=float):
    return cast(float(v)) if isinstance(v, str) else cast(v)


def _iso_s(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def normalize_row(d, i):
    """One trace row (any accepted format) -> a request record, plus `_wait_after_s` (tool wait before the
    session's next turn) and `_t0` (absolute session start, for traces with wall-clock timestamps)."""
    is_tracelab = "newly_append_tokens" in d
    sess = _pick(d, "session", "session_id", "conversation_id")
    turn = int(_num(_pick(d, "turn", "round", "round_idx", "round_index", "turn_id", default=0), int))
    rid = _pick(d, "id", "request_id")
    if sess is None:
        sess = rid if rid is not None else "r%06d" % i  # an independent request is a one-turn session
    r = {"session": str(sess), "turn": turn}
    prompt = _pick(d, "prompt", "text")
    inp = d.get("input")
    if prompt is None and isinstance(inp, (str, list)):
        prompt = inp
    if prompt is not None:
        r["prompt"] = prompt
        for k in ("prefix_len", "input_len"):  # planned lengths kept as metadata by `gen`
            if d.get(k) is not None:
                r[k] = _num(d[k], int)
    else:
        n_in = _pick(d, "input_len", "newly_append_tokens", "input_tokens")
        if n_in is None:
            raise ValueError("row %d: no prompt and no input_len" % (i + 1))
        r["prefix_len"] = max(0, _num(_pick(d, "prefix_len", "prefix_tokens", default=0), int))
        r["input_len"] = max(1 if is_tracelab else 0, _num(n_in, int))
    mt = _num(_pick(d, "max_tokens", "output_len", "output_tokens", default=128), int)
    r["max_tokens"] = max(1, mt)
    r["id"] = str(rid if rid is not None else "%s-t%02d" % (r["session"], turn))
    arr_ms = _pick(d, "arrival_time_ms", "session_arrival_time_ms", "arrival_time")
    if d.get("arrival_s") is not None:
        r["arrival_s"] = _num(d["arrival_s"])
    elif arr_ms is not None:  # request-factory times are milliseconds (arrival_time too, in independent files)
        r["arrival_s"] = _num(arr_ms) / 1e3
    for src in ("delay_s", "think_time_s"):
        if d.get(src) is not None:
            r["delay_s"] = _num(d[src])
            break
    for k in ("model", "extra"):
        if d.get(k) is not None:
            r[k] = d[k]
    if d.get("tool_wait_after_ms") not in (None, ""):
        r["_wait_after_s"] = _num(d["tool_wait_after_ms"]) / 1e3
    elif is_tracelab:  # TraceLab's CSV exporter: summed tool wall latency after the round
        r["_wait_after_s"] = sum(_num(_pick(t, "tool_wall_latency_ms", "tool_internal_latency_ms", default=0))
                                 for t in d.get("tools") or []) / 1e3
    if is_tracelab and d.get("timing_events"):
        r["_t0"] = _iso_s(d["timing_events"][0]["timestamp"])
    return r


def _rows(path):
    with open(path, newline="") as f:
        if path.endswith(".csv"):
            yield from csv.DictReader(f)
            return
        head = f.read(1)
        while head and head.isspace():
            head = f.read(1)
        rest = f.read()
    if head == "[":  # a JSON array, e.g. request-factory's plan.json
        yield from json.loads(head + rest)
        return
    for line in (head + rest).splitlines():
        if line.strip():
            yield json.loads(line)


def load_trace(path, tracelab_arrivals=False):
    """Read a trace into request records, sessions contiguous and turns in order.

    Accepted: our JSON Lines; request-factory CSV (session-execution-v2, session-rounds-v2, independent) or its
    plan.json; TraceLab per-round JSONL (prefix_tokens, newly_append_tokens, output_tokens, tools). Field names:
    id|request_id; session|session_id|conversation_id; turn|round|round_idx|round_index; prompt|text|input (text
    or token ids) or prefix_len|prefix_tokens + input_len|newly_append_tokens; max_tokens|output_len|output_tokens;
    arrival_s, or arrival_time_ms|session_arrival_time_ms|arrival_time in ms; delay_s|think_time_s (before this
    turn); tool_wait_after_ms (after this turn, so before the next); model; extra (merged into the body).
    TraceLab has no arrival timeline (its exporter says so); with tracelab_arrivals the sessions' recorded start
    times are used, otherwise sessions have no arrival time and --arrival-rate or the closed loop decides.
    """
    order, sessions = [], {}
    for i, d in enumerate(_rows(path)):
        try:
            r = normalize_row(d, i)
        except (ValueError, TypeError, KeyError) as e:
            raise ValueError("%s:%d: %s" % (path, i + 1, e))
        if r["session"] not in sessions:
            order.append(r["session"])
            sessions[r["session"]] = []
        sessions[r["session"]].append(r)
    t0s = [g[0]["_t0"] for g in sessions.values() if "_t0" in g[0]]
    base = min(t0s) if t0s else 0.0
    reqs = []
    for sid in order:
        turns = sorted(sessions[sid], key=lambda r: r["turn"])
        start = turns[0].get("_t0")
        wait = None
        for r in turns:
            if wait and "delay_s" not in r:
                r["delay_s"] = round(wait, 6)
            wait = r.pop("_wait_after_s", None)
            r.pop("_t0", None)
            if tracelab_arrivals and start is not None:
                r["arrival_s"] = round(start - base, 6)
        reqs.extend(turns)
    return reqs


# ---------------------------------------------------------------- pinned traces

class PinRefused(Exception):
    """A trace (or text pool) that is not the file its pin names."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def trace_stats(reqs):
    """What a pin records of a loaded trace: sessions, rounds, output tokens, prefix and prompt tokens."""
    prefix = sum(r.get("prefix_len", 0) for r in reqs)
    return {"sessions": len({r["session"] for r in reqs}), "rounds": len(reqs),
            "output_tokens": sum(r["max_tokens"] for r in reqs), "prefix_tokens": prefix,
            "prompt_tokens": prefix + sum(r.get("input_len", 0) for r in reqs)}


def _check_file(what, path, want):
    if not path or not os.path.isfile(path):
        raise PinRefused("%s %r is not a file" % (what, path))
    size, sha = os.path.getsize(path), sha256_file(path)
    if (sha, size) != (want["sha256"], want["bytes"]):
        raise PinRefused("%s %s is sha256 %s (%d bytes), pinned %s (%d bytes)" % (
            what, path, sha, size, want["sha256"], want["bytes"]))


def load_pinned(pin_path, trace, corpus=None):
    """Load `trace` only if it is the file the pin names: its sha256 and size, then the loaded sessions, rounds and
    token counts (so a loader change that reads the same bytes differently is refused too). With `corpus`, the text
    pool request-factory's session_runner takes is checked the same way. Returns (requests, pin, header line);
    raises PinRefused naming the first difference."""
    with open(pin_path) as f:
        pin = json.load(f)
    _check_file("trace", trace, pin["trace"])
    if corpus is not None:
        _check_file("text pool", corpus, pin["corpus"])
    reqs = load_trace(trace)
    have = trace_stats(reqs)
    want = {k: pin["trace"][k] for k in have}
    if have != want:
        raise PinRefused("trace %s loads as %s, pinned %s" % (trace, have, want))
    header = "trace %s sha256 %s: %d sessions / %d rounds / %s output tokens / %.1f%% reusable prefix" % (
        pin["name"], pin["trace"]["sha256"], have["sessions"], have["rounds"], format(have["output_tokens"], ","),
        100.0 * have["prefix_tokens"] / max(1, have["prompt_tokens"]))
    return reqs, pin, header


def load_scenarios(path=SCENARIOS):
    with open(path) as f:
        return json.load(f)


def scenario_config(scen, scenario_id, config=None):
    s = next((x for x in scen["scenarios"] if x["id"] == scenario_id), None)
    if s is None:
        raise SystemExit("unknown scenario %r (have %s)" % (scenario_id, [x["id"] for x in scen["scenarios"]]))
    c = None
    if config:
        c = next((x for x in s["configs"] if x["name"] == config), None)
        if c is None:
            raise SystemExit("unknown config %r in %s (have %s)" % (config, scenario_id,
                                                                     [x["name"] for x in s["configs"]]))
    return s, c


def workload_digest(reqs):
    return hashlib.sha256(json.dumps(reqs, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- running

BODY_KEYS = ("id", "session", "turn", "prompt", "max_tokens", "model", "extra", "delay_s", "arrival_s",
             "prefix_len", "input_len")


def build_body(r, args, defaults):
    body = {"model": r.get("model") or args.model, "prompt": r["prompt"], "max_tokens": r["max_tokens"],
            "stream": True, "stream_options": {"include_usage": True}, "temperature": 0}
    if args.ignore_eos:
        body["ignore_eos"] = True
    if args.token_ids:
        body["return_token_ids"] = True
    body.update(defaults)
    body.update(r.get("extra") or {})
    if body["model"] is None:
        del body["model"]
    return body


def poisson_arrivals(n, rate, seed=0):
    """n session start times (s): first at 0, then exponential gaps at `rate` per second."""
    rng, t, out = random.Random("arrivals:%s" % seed), 0.0, []
    for i in range(n):
        if i:
            t += rng.expovariate(rate)
        out.append(t)
    return out


def session_arrivals(groups, args):
    """Planned start (s after run start) per session, or None for the closed loop."""
    if getattr(args, "saturate", False):
        return None
    scale = getattr(args, "time_scale", 1.0) or 1.0
    rate = getattr(args, "arrival_rate", 0) or 0
    if rate:
        return [a * scale for a in poisson_arrivals(len(groups), rate, getattr(args, "arrival_seed", 0))]
    arr = [g[0].get("arrival_s") for g in groups]
    if all(a is None for a in arr):
        return None
    base = min(a for a in arr if a is not None)
    return [((a - base) if a is not None else 0.0) * scale for a in arr]


def run(reqs, args, extra=None, sender=stream_completion, clock=time.perf_counter):
    """Replay sessions; each sends its turns in order, waiting `delay_s` (times --time-scale) before a later turn.

    Closed loop (no arrival times): `args.concurrency` workers, each takes the next session and plays it to its end.
    With `args.open_sessions` over the concurrency that many sessions are open and take turns: a worker sends one turn
    of the session that waited longest, which then goes to the back of the line; a session that ends lets the next in.
    Open loop (trace arrival times or --arrival-rate): each session starts at its arrival time and holds one of
    `args.concurrency` slots (0 = unlimited) across all its turns, as request-factory does; a session that finds no
    free slot waits, and that wait is recorded as `admit_wait_s` on its first turn.
    """
    groups, idx = [], {}
    for r in reqs:
        if r["session"] not in idx:
            idx[r["session"]] = len(groups)
            groups.append([])
        groups[idx[r["session"]]].append(r)
    groups = [sorted(g, key=lambda r: r["turn"]) for g in groups]
    scale = getattr(args, "time_scale", 1.0) or 1.0
    keep_events = getattr(args, "events", True)
    arrivals = session_arrivals(groups, args)
    out, lock = [], threading.Lock()
    t0 = clock()

    def play(turns, planned=None, first=0):
        for k, r in enumerate(turns, first):
            if k and r.get("delay_s"):
                time.sleep(r["delay_s"] * scale)
            start = clock() - t0
            rec = sender(args.base_url, build_body(r, args, extra or {}), args.timeout)
            rec.update({"id": r["id"], "session": r["session"], "turn": r["turn"], "max_tokens": r["max_tokens"],
                        "start_s": start, "t_done": clock()})
            if k == 0 and planned is not None:
                rec["arrival_s"] = planned
                rec["admit_wait_s"] = max(0.0, start - planned)
            rec["error_kind"] = error_kind(rec)
            rec.pop("events", None)
            if not keep_events:
                rec.pop("events_ms", None)
            with lock:
                out.append(rec)

    open_sessions = getattr(args, "open_sessions", 0) or 0
    if open_sessions:
        if arrivals is not None or open_sessions < max(1, args.concurrency) or any(r.get("delay_s") for r in reqs):
            raise ValueError("--open-sessions: at least the concurrency, for a closed loop without waits between turns")
        line = [(g, 0) for g in groups[:open_sessions]]
        later, failed = groups[open_sessions:], []

        def take_turns():
            while not failed:
                with lock:
                    if not line:
                        return  # who still sends puts its own session back and goes on with it
                    g, k = line.pop(0)
                try:
                    play(g[k:k + 1], first=k)
                except BaseException as e:
                    failed.append(e)
                    raise
                with lock:
                    if k + 1 < len(g):
                        line.append((g, k + 1))
                    elif later:
                        line.append((later.pop(0), 0))
        ws = [threading.Thread(target=take_turns, daemon=True) for _ in range(max(1, args.concurrency))]
        for w in ws:
            w.start()
    elif arrivals is None:
        q = queue.Queue()
        for g in groups:  # insertion order = trace order: deterministic schedule for a given c
            q.put(g)

        def worker():
            while True:
                try:
                    g = q.get_nowait()
                except queue.Empty:
                    return
                play(g)
        ws = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, args.concurrency))]
        for w in ws:
            w.start()
    else:
        sem = threading.BoundedSemaphore(args.concurrency) if args.concurrency > 0 else None
        ws = []

        def session(g, planned):
            try:
                play(g, planned)
            finally:
                if sem:
                    sem.release()
        for a, g in sorted(zip(arrivals, groups), key=lambda x: x[0]):  # FIFO admission in arrival order
            delay = t0 + a - clock()
            if delay > 0:
                time.sleep(delay)
            if sem:
                sem.acquire()
            w = threading.Thread(target=session, args=(g, a), daemon=True)
            w.start()
            ws.append(w)
    for w in ws:
        w.join()
    if open_sessions and failed:
        raise failed[0]
    wall = clock() - t0
    out.sort(key=lambda r: r["id"])
    return out, wall


def summarize(recs, wall):
    ok = [r for r in recs if not r["error"]]
    toks = sum(r["output_tokens"] for r in ok)
    ptoks = sum(r["prompt_tokens"] or 0 for r in ok)
    kinds = {}
    for r in recs:
        k = error_kind(r)
        if k:
            kinds[k] = kinds.get(k, 0) + 1
    cached = [r.get("cached_prompt_tokens") for r in ok if r.get("cached_prompt_tokens") is not None]
    return {"requests": len(recs), "ok": len(ok), "errors": len(recs) - len(ok), "error_kinds": kinds,
            "cancelled": sum(1 for r in recs if (r.get("finish_reason") or "") in CANCELLED_FINISH),
            "short_outputs": sum(1 for r in ok if r.get("max_tokens") and r["output_tokens"] < r["max_tokens"]),
            "wall_s": wall, "output_tokens": toks, "prompt_tokens": ptoks,
            "cached_prompt_tokens": sum(cached) if cached else None,
            "prefix_hit_requests": sum(1 for x in cached if x > 0) if cached else None,
            "output_tok_s": (toks / wall) if wall > 0 else None,
            "prompt_tok_s": (ptoks / wall) if wall > 0 else None,
            "request_s": (len(ok) / wall) if wall > 0 else None,
            "ttft_ms": dist([r["ttft_s"] * 1e3 for r in ok if r["ttft_s"] is not None]),
            "tpot_ms": dist([r["tpot_s"] * 1e3 for r in ok if r["tpot_s"] is not None]),
            "itl_ms": dist([x * 1e3 for r in ok for x in r["itl_s"]]),
            "e2e_ms": dist([r["latency_s"] * 1e3 for r in ok]),
            "admit_wait_ms": dist([r["admit_wait_s"] * 1e3 for r in recs if r.get("admit_wait_s") is not None])}


def load_reference(path):
    """id -> token ids (or text) from a run file, or a plain {id: [ids]} map."""
    with open(path) as f:
        d = json.load(f)
    if isinstance(d, dict) and "records" in d:
        return {r["id"]: (r["token_ids"] if r.get("token_ids") is not None else r.get("text"))
                for r in d["records"] if not r.get("error")}
    return d


def parity(recs, ref):
    """Exact token parity: per request, every position equal and the same length. Reports the first mismatch."""
    res = {"compared": 0, "exact": 0, "positions": 0, "equal_positions": 0, "missing_ref": 0, "mismatches": []}
    for r in recs:
        if r["error"]:
            continue
        want = ref.get(r["id"])
        if want is None:
            res["missing_ref"] += 1
            continue
        got = r["token_ids"] if (r["token_ids"] is not None and isinstance(want, list)) else r["text"]
        if isinstance(want, list) != isinstance(got, list):
            got, want = r["text"], (want if isinstance(want, str) else None)
            if want is None:
                res["missing_ref"] += 1
                continue
        res["compared"] += 1
        n = max(len(got), len(want))
        eq = sum(1 for a, b in zip(got, want) if a == b)
        res["positions"] += n
        res["equal_positions"] += eq
        if eq == n:
            res["exact"] += 1
        else:
            pos = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            res["mismatches"].append({"id": r["id"], "position": pos, "got": got[pos:pos + 4],
                                      "want": want[pos:pos + 4], "got_len": len(got), "want_len": len(want)})
    return res


# ---------------------------------------------------------------- tripwire

def post_json(base_url, path, body, timeout=600.0):
    """POST body (no streaming) to BASE_URL + path; return the decoded JSON reply, raising on a non-200 status."""
    conn, prefix = _connect(base_url, timeout)
    conn.request("POST", prefix + path, body=json.dumps(body).encode(), headers=_headers("application/json"))
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", "replace")
    conn.close()
    if resp.status != 200:
        raise RuntimeError("%s%s answered %d: %s" % (base_url, path, resp.status, raw[:500]))
    return json.loads(raw)


def first_divergence(a, b):
    """The first position where token lists a and b differ (a length difference counts), or None if equal."""
    k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if k is None and len(a) != len(b):
        k = min(len(a), len(b))
    return k


def _token_key(k):
    """A logprobs key as a token id: vLLM writes "123", or "token_id:123" with return_tokens_as_token_ids."""
    return int(str(k).rsplit(":", 1)[-1])


def last_prompt_logprobs(reply):
    """{token id: logprob} at the last prompt position of a vLLM reply sent with prompt_logprobs: the top-k
    candidates there plus the prompt's own last token, which vLLM always includes."""
    entry = reply["choices"][0]["prompt_logprobs"][-1]
    return {_token_key(k): (v["logprob"] if isinstance(v, dict) else v) for k, v in entry.items()}


def tripwire_entry(rid, tokens, pos, chosen, lps, excluded=None, ref_token=None):
    """One tripwire position: the context (prompt + vLLM's prefix), vLLM's candidates there sorted by logprob (its top
    k, plus the run's token and vLLM's own greedy token if outside them), the top-1 margin over the second, and the
    gaps below vLLM's top-1 (nats) of the checked run's token and of the token vLLM itself generated there."""
    top = sorted(([t, lp] for t, lp in lps.items()), key=lambda x: (-x[1], x[0]))
    gap = lambda t: (top[0][1] - lps[t]) if t in lps else None
    e = {"id": rid, "position": pos, "tokens": list(tokens), "top": top,
         "top1_margin": (top[0][1] - top[1][1]) if len(top) > 1 else None,
         "run_token": chosen, "run_gap": gap(chosen), "ref_token": ref_token, "ref_gap": gap(ref_token)}
    if excluded:
        e["excluded"] = excluded
    return e


# The largest X a tripwire file may carry (nats): past it a check passes nearly any token, so a reference that needs
# more (vLLM's own decode and prefill disagreeing by many nats, say) is refused until the position is excluded by name.
MAX_X = 1.25

# The largest bf16-vs-fp32 spread (nats; `tripwire/conditioning.py`'s first_gap_max for this model on this file's
# prompts) at which a tripwire file is a pass/fail gate. Past it precision alone moves the model's token by a sizable
# fraction of the cap, so the file is checked report-only. Gate status is a property of each model's file.
MAX_GATE_SPREAD = 0.5


def gap_nats(g):
    """A gap below top-1 to 0.001 nats, as X and the verdict compare it: a gap that is a whole number of bf16 logit
    steps (1.25 = 10 x 0.125) carries float noise far under 0.001 from the log-softmax, which must not round it up
    past the cap."""
    return round(g, 3)


def tripwire_x(entries, k, max_x=MAX_X):
    """X (nats) and its two parts over the entries not excluded: x_run, the largest gap below vLLM's top-1 of the
    checked run's token, and x_ref, the largest gap of the token vLLM itself generated there (the reference must pass
    its own tripwire, so X covers it). X = max(x_run, x_ref), rounded up to 0.01. Refuses when a run token's or
    vLLM's own token's logprob is missing; when X is over `max_x`, naming the part and the position that set it; or
    when the k candidates kept at some position do not reach X below its top-1 (a token inside X could then be
    missing from the file)."""
    live = [e for e in entries if not e.get("excluded")]
    if not live:
        raise ValueError("no tripwire position left after the exclusions")
    for e in live:
        if e["run_gap"] is None:
            raise ValueError("%s position %d: no logprob for the run's token" % (e["id"], e["position"]))
        if e.get("ref_gap") is None:
            raise ValueError("%s position %d: no logprob for vLLM's own token" % (e["id"], e["position"]))
    up = lambda g: math.ceil(round(gap_nats(g) * 100, 6)) / 100
    x_run = up(max(e["run_gap"] for e in live))
    x_ref = up(max(e["ref_gap"] for e in live))
    x = max(x_run, x_ref)
    if x > max_x + 1e-9:
        part, key = ("the run's token", "run_gap") if x_run >= x_ref else ("vLLM's own token", "ref_gap")
        e = max(live, key=lambda e: e[key])
        raise ValueError("X = %.2f nats is over the cap %.2f: set by %s at %s position %d (%.3f nats below vLLM's "
                         "top-1)" % (x, max_x, part, e["id"], e["position"], e[key]))
    for e in live:
        if len(e["top"]) >= k and e["top"][0][1] - e["top"][k - 1][1] <= x + 1e-9:
            raise ValueError("%s position %d: vLLM's top %d spans only %.3f nats, under X = %.2f; raise the "
                             "logprobs count" % (e["id"], e["position"], k, e["top"][0][1] - e["top"][k - 1][1], x))
    return x, x_run, x_ref


def tripwire_verdict(entry, x, token):
    """Whether `token` is within x nats of vLLM's top-1 at this entry, and its gap (None if outside the file's top)."""
    lps = dict((t, lp) for t, lp in entry["top"])
    gap = (entry["top"][0][1] - lps[token]) if token in lps else None
    return gap is not None and gap_nats(gap) <= x, gap


def tripwire_json(doc):
    """The tripwire file: header fields one per line, then one line per entry (diffs stay readable)."""
    head = ",\n".join(" %s: %s" % (json.dumps(k), json.dumps(v)) for k, v in doc.items() if k != "entries")
    ents = ",\n".join("  " + json.dumps(e) for e in doc["entries"])
    return "{\n%s,\n \"entries\": [\n%s\n ]\n}\n" % (head, ents)


def gate_status(path, max_spread=MAX_GATE_SPREAD):
    """Whether a tripwire file is a pass/fail gate, from `tripwire/conditioning.py`'s output for its model and prompts:
    a gate only when the largest bf16-vs-fp32 gap at a first difference is at most `max_spread`. Without that evidence
    the file is report only. Returns (gate, the record kept in the file)."""
    if not path:
        return False, {"why": "no conditioning evidence (tripwire/conditioning.py) for this model and prompts"}
    with open(path) as f:
        c = json.load(f)
    spread = c["summary"]["first_gap_max"]
    gate = spread <= max_spread + 1e-9
    why = "bf16 vs fp32 spread %.3f nats %s %.2f" % (spread, "<=" if gate else ">", max_spread)
    name = lambda p: os.path.basename(os.path.normpath(p)) if p else p  # never a host's private path in a file
    return gate, {"model": name(c.get("model")), "trace": name(c.get("trace")), "summary": c["summary"],
                  "max_spread_nats": max_spread, "why": why}


def cmd_tripwire_ref(args):
    reqs = workload_from_args(args)
    if any(not isinstance(r["prompt"], list) for r in reqs):
        raise SystemExit("tripwire-ref needs token-id prompts (the file stores token contexts)")
    with open(args.run) as f:
        run_file = json.load(f)
    if isinstance(run_file, dict) and run_file.get("workload_digest") not in (None, workload_digest(reqs)):
        raise SystemExit("the run file's workload (digest %s) is not this one (%s)" % (
            run_file["workload_digest"], workload_digest(reqs)))
    run_toks = load_reference(args.run)
    excl = dict(x.split("=", 1) if "=" in x else (x, "excluded") for x in args.exclude)
    entries = []
    for r in reqs:
        want = run_toks.get(r["id"])
        if not isinstance(want, list):
            continue
        g = post_json(args.base_url, "/v1/completions", {
            "model": args.model, "prompt": r["prompt"], "max_tokens": r["max_tokens"], "temperature": 0,
            "ignore_eos": True, "return_token_ids": True}, args.timeout)["choices"][0]
        v = g.get("token_ids") or g.get("output_token_ids")
        k = first_divergence(v, want)
        if k is None or k >= len(want) or k >= len(v):
            print("%s: no divergence inside both outputs" % r["id"], file=sys.stderr)
            continue
        ctx = list(r["prompt"]) + v[:k]
        lps = {}
        for t in (v[k], want[k]):  # each reply holds vLLM's top k there plus the prompt's last token
            lps.update(last_prompt_logprobs(post_json(args.base_url, "/v1/completions", {
                "model": args.model, "prompt": ctx + [t], "max_tokens": 1, "temperature": 0,
                "prompt_logprobs": args.logprobs, "return_tokens_as_token_ids": True}, args.timeout)))
        e = tripwire_entry(r["id"], ctx, k, want[k], lps, excl.get(r["id"]), ref_token=v[k])
        e["prompt_len"], e["max_tokens"] = len(r["prompt"]), r["max_tokens"]  # the workload is recoverable
        entries.append(e)
        print("%s: position %d, run token %d %s nats below vLLM's top-1 %d (margin %s); vLLM generated %d, %s "
              "below%s" % (r["id"], k, want[k], _f(e["run_gap"], 3), e["top"][0][0], _f(e["top1_margin"], 3), v[k],
                           _f(e["ref_gap"], 3),
            " [excluded: %s]" % e["excluded"] if e.get("excluded") else ""), file=sys.stderr)
    try:
        x, x_run, x_ref = tripwire_x(entries, args.logprobs, args.max_x)
    except ValueError as e:
        raise SystemExit("tripwire-ref: %s" % e)
    gate, cond = gate_status(args.conditioning)
    doc = {"model": args.model, "reference": args.engine, "logprobs": args.logprobs, "x_nats": x,
           "x_run_nats": x_run, "x_ref_nats": x_ref, "max_x_nats": args.max_x, "gate": gate, "conditioning": cond,
           "rule": "the checked server's greedy token at each position not excluded is within x_nats of vLLM's "
                   "top-1 logprob there", "workload_digest": workload_digest(reqs), "entries": entries}
    with open(args.out, "w") as f:
        f.write(tripwire_json(doc))
    print("X = %.2f nats (run %.2f, vLLM's own %.2f) over %d positions (%d excluded) -> %s" % (
        x, x_run, x_ref, len(entries), sum(1 for e in entries if e.get("excluded")), args.out), file=sys.stderr)
    print("gate: %s (%s)" % ("pass/fail" if gate else "report only", cond["why"]), file=sys.stderr)


def cmd_tripwire(args):
    with open(args.ref) as f:
        doc = json.load(f)
    x, bad = doc["x_nats"], 0
    rows = []
    for e in doc["entries"]:
        if e.get("excluded"):
            rows.append("| %s | %d | - | excluded: %s |" % (e["id"], e["position"], e["excluded"]))
            continue
        body = {"model": args.model or doc.get("model"), "prompt": e["tokens"], "max_tokens": 1, "temperature": 0,
                "ignore_eos": True, "return_token_ids": True, "stream": True}
        rec = stream_completion(args.base_url, body, args.timeout)
        tok = (rec["token_ids"] or [None])[0] if not rec["error"] else None
        ok, gap = tripwire_verdict(e, x, tok)
        bad += not ok
        rows.append("| %s | %d | %s | %s |" % (
            e["id"], e["position"], tok, ("ok, %.3f nats below top-1" % gap) if ok else
            ("FAIL: " + (str(rec["error"]) if rec["error"] else
                         "outside vLLM's top %d" % len(e["top"]) if gap is None else "%.3f nats below top-1" % gap))))
    print("| request | position | token | verdict (X = %.2f nats) |\n|---|---|---|---|" % x)
    print("\n".join(rows))
    print("%d of %d positions outside X" % (bad, sum(1 for e in doc["entries"] if not e.get("excluded"))))
    if args.report_only or doc.get("gate") is not True:
        why = "--report-only" if args.report_only else (doc.get("conditioning") or {}).get(
            "why", "the file records no gate status (made before per-model gates)")
        print("report only (%s): not a pass/fail gate, exit 0 whatever the count" % why)
        return 0
    return 1 if bad else 0


# ---------------------------------------------------------------- tables

def _f(x, nd=1):
    return "-" if x is None else ("{:,.%df}" % nd).format(x)


def _parity_str(p):
    return ("%d/%d req, %d/%d pos" % (p["exact"], p["compared"], p["equal_positions"], p["positions"])
            if p else "-")


def table_rows(runs):
    """One row per run; ratio = tok/s over the first run with the same concurrency (the baseline label)."""
    base = {}
    rows = []
    for d in runs:
        s, c = d["summary"], d["concurrency"]
        base.setdefault(c, s["output_tok_s"])
        e2e = s.get("e2e_ms") or {}
        rows.append({
            "label": d["label"], "c": c, "tok_s": s["output_tok_s"],
            "ratio": (s["output_tok_s"] / base[c]) if base[c] and s["output_tok_s"] else None,
            "ttft_p50": s["ttft_ms"]["p50"], "ttft_p95": s["ttft_ms"]["p95"], "ttft_p99": s["ttft_ms"]["p99"],
            "tpot_p50": s["tpot_ms"]["p50"], "tpot_p95": s["tpot_ms"]["p95"], "tpot_p99": s["tpot_ms"]["p99"],
            "e2e_p50": e2e.get("p50"), "e2e_p99": e2e.get("p99"),
            "errors": s["errors"], "requests": s["requests"], "parity": _parity_str(d.get("parity")),
            "cached_prompt_tokens": s.get("cached_prompt_tokens"), "prompt_tokens": s.get("prompt_tokens")})
    return rows


def markdown(rows):
    head = ("| Server | c | tok/s | vs base | TTFT p50/p95/p99 (ms) | TPOT p50/p95/p99 (ms) | errors | parity "
            "| cached / prompt tokens |\n|---|---:|---:|---:|---:|---:|---:|---|---:|\n")
    body = "".join(
        "| %s | %d | %s | %s | %s / %s / %s | %s / %s / %s | %d/%d | %s | %s |\n" % (
            r["label"], r["c"], _f(r["tok_s"]), _f(r["ratio"], 3) + "x" if r["ratio"] else "-",
            _f(r["ttft_p50"], 0), _f(r["ttft_p95"], 0), _f(r["ttft_p99"], 0),
            _f(r["tpot_p50"], 2), _f(r["tpot_p95"], 2), _f(r["tpot_p99"], 2),
            r["errors"], r["requests"], r["parity"],
            "-" if r["cached_prompt_tokens"] is None else "%d / %d" % (r["cached_prompt_tokens"], r["prompt_tokens"]))
        for r in rows)
    return head + body


SIDE_METRICS = [  # (row name, getter on a run, digits, ratio shown)
    ("Output tok/s", lambda d: d["summary"]["output_tok_s"], 1, True),
    ("Requests/s", lambda d: d["summary"]["request_s"], 2, True),
] + [("TTFT p%d (ms)" % p, (lambda p: lambda d: d["summary"]["ttft_ms"]["p%d" % p])(p), 1, True)
     for p in (50, 95, 99)] + [
    ("TPOT p%d (ms)" % p, (lambda p: lambda d: d["summary"]["tpot_ms"]["p%d" % p])(p), 2, True)
    for p in (50, 95, 99)] + [
    ("E2E p%d (ms)" % p, (lambda p: lambda d: (d["summary"].get("e2e_ms") or {}).get("p%d" % p))(p), 0, True)
    for p in (50, 99)] + [
    ("Errors", lambda d: "%d/%d" % (d["summary"]["errors"], d["summary"]["requests"]), None, False),
    ("Cancelled", lambda d: d["summary"].get("cancelled", 0), None, False),
    ("Short outputs", lambda d: d["summary"].get("short_outputs", 0), None, False),
    ("Token parity vs base", lambda d: _parity_str(d.get("parity")), None, False),
    ("Prefix hits", lambda d: _hits_str(d["summary"]), None, False),
]


def _hits_str(s):
    """Requests whose prompt began with cached positions, and cached over prompt positions (the server's
    `usage.prompt_tokens_details.cached_tokens`); `-` when the server reports none."""
    if s.get("cached_prompt_tokens") is None:
        return "-"
    share = s["cached_prompt_tokens"] / s["prompt_tokens"] if s.get("prompt_tokens") else 0.0
    return "%d/%d req, %.0f%% of prompt positions" % (s.get("prefix_hit_requests") or 0, s["ok"], 100 * share)


def side_by_side(runs, base):
    """Per concurrency: one row per metric, the base server's column, then each other server and its ratio to
    the base (higher is better for tok/s and req/s, lower for latencies)."""
    out = []
    for c in sorted({d["concurrency"] for d in runs}):
        at = [d for d in runs if d["concurrency"] == c]
        b = next((d for d in at if d["label"] == base), None)
        if b is None or len(at) < 2:
            continue
        others = [d for d in at if d is not b]
        head = "| Metric | %s |" % b["label"] + "".join(" %s | %s / %s |" % (o["label"], o["label"], b["label"])
                                                     for o in others)
        out.append("\n#### c = %d\n\n%s\n|---|---:|%s\n" % (c, head, "---:|---:|" * len(others)))
        for name, get, nd, ratio in SIDE_METRICS:
            bv = get(b)
            line = "| %s | %s |" % (name, _f(bv, nd) if nd is not None else bv)
            for o in others:
                ov = get(o)
                r = (ov / bv) if ratio and isinstance(ov, (int, float)) and bv else None
                line += " %s | %s |" % (_f(ov, nd) if nd is not None else ov, (_f(r, 3) + "x") if r else "")
            out.append(line + "\n")
    return "".join(out)


# ---------------------------------------------------------------- CLI

def _units_from_args(args):
    lo, hi = (int(x) for x in args.token_range.split(":"))
    pool = None
    if args.token_pool:
        with open(args.token_pool) as f:
            pool = [int(t) for t in json.load(f)]
    return Units(args.pool_seed, (lo, hi), pool)


def workload_from_args(args):
    mode = args.prompt_mode
    if getattr(args, "trace_pin", None):
        reqs, pin, header = load_pinned(args.trace_pin, args.trace)
        print(header, file=sys.stderr)
        args.pinned = {"name": pin["name"], "sha256": pin["trace"]["sha256"], **trace_stats(reqs)}
    elif args.trace:
        reqs = load_trace(args.trace, tracelab_arrivals=args.tracelab_arrivals)
    else:
        s, _ = scenario_config(load_scenarios(args.scenarios), args.scenario)
        reqs = synth_workload(s["workload"])
        if mode == "auto":
            mode = s.get("prompt_mode", "auto")
    reqs, dropped = cap_context(reqs, args.max_context_tokens)
    if dropped and getattr(args, "trace_pin", None):
        raise PinRefused("--max-context-tokens %d drops %d requests of the pinned trace" % (
            args.max_context_tokens, dropped))
    if dropped:
        print("dropped %d requests past --max-context-tokens %d" % (dropped, args.max_context_tokens),
              file=sys.stderr)
    if args.limit:
        reqs = reqs[:args.limit]
    return apply_prompt_mode(reqs, mode, _units_from_args(args), args.tokenize_url, getattr(args, "model", None))


def cmd_gen(args):
    reqs = workload_from_args(args)
    with open(args.out, "w") if args.out != "-" else sys.stdout as f:
        for r in reqs:
            f.write(json.dumps({k: r[k] for k in BODY_KEYS if k in r}) + "\n")
    lens = [n for n in (prompt_len(r) for r in reqs) if n is not None]
    print("%d requests, %d sessions, digest %s%s" % (
        len(reqs), len({r["session"] for r in reqs}), workload_digest(reqs),
        ", prompt tokens p50 %d max %d" % (percentile(lens, 50), max(lens)) if lens else ""), file=sys.stderr)


def _extra_from_args(args):
    extra = json.loads(args.extra_json) if args.extra_json else {}
    if args.scenario:  # its request_extra applies even when the workload comes from a generated file
        s, _ = scenario_config(load_scenarios(args.scenarios), args.scenario)
        extra = dict(s.get("request_extra") or {}, **extra)
    return extra


# ---------------------------------------------------------------- warm-up

# A warm-up request that shares this many leading units or more with a measured one is refused. A server that reuses
# a cached prefix (vLLM's prefix cache, Coral's) would otherwise serve that measured request from the warm-up's cache:
# no prefill in its TTFT, and its tokens dependent on the warm-up's batching and timing.
WARMUP_PREFIX_LIMIT = 16


def _random_letters(rng, n):
    """n words of random letters: a text warm-up shares no words with a measured prompt, which is made of `WORDS` or of real text."""
    return " ".join("".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randrange(3, 9)))
                    for _ in range(n))


def warmup_requests(n, seed, token_range, like=None):
    """n warm-up requests from a seeded generator, never from the measured workload. Request i has the shape of
    measured request `like[i % len(like)]` (its prompt's length, in token ids or in words for a text prompt, and its
    max_tokens), so the warm-up exercises the batch shapes the measured run will; with no `like`, 128 token ids and
    16 tokens each."""
    rng, (lo, hi) = random.Random("warmup:%s" % seed), token_range
    like = like or [{"prompt": [0] * 128, "max_tokens": 16}]
    out = []
    for i in range(n):
        t = like[i % len(like)]
        if isinstance(t.get("prompt"), str):
            prompt = _random_letters(rng, max(1, len(t["prompt"].split())))
        else:
            prompt = [rng.randrange(lo, hi) for _ in range(max(1, prompt_len(t) or 128))]
        out.append({"id": "warmup-%d" % i, "session": "warmup-%d" % i, "turn": 0, "prompt": prompt,
                    "max_tokens": int(t.get("max_tokens") or 16)})
    return out


def shared_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _units(prompt):
    """A prompt as the units the prefix guard compares: token ids, or the words of a text prompt."""
    return prompt if isinstance(prompt, list) else prompt.split()


def check_warmup(warm, reqs, limit=WARMUP_PREFIX_LIMIT):
    """The longest prefix any warm-up prompt shares with any measured prompt, in token ids (words when either prompt
    is text). Refuses a warm-up that shares `limit` or more with a measured request, naming the pair."""
    best = 0
    for r in reqs:
        for w in warm:
            k = shared_prefix(_units(w["prompt"]), _units(r["prompt"]))
            if k >= limit:
                raise SystemExit("warm-up %s shares a %d-unit prefix with measured request %s (limit %d): the "
                                 "measured request would reuse the warm-up's cache" % (w["id"], k, r["id"], limit))
            best = max(best, k)
    return best


def warmup_count(args):
    """`--warmup`: N requests, 0 for none, or (the default, -1) two per slot of the measured concurrency."""
    n = getattr(args, "warmup", 0)
    return 2 * max(1, args.concurrency) if n < 0 else n


def warm_up(reqs, args, extra):
    """A discarded pass before measuring, at the measured concurrency (a server that compiles kernels per batch shape,
    as vLLM's fused_moe does, then compiles them here and not inside the measured window), on seeded prompts of the
    measured requests' shapes that share no prefix with them; their records are dropped. Returns what the run file
    and header record."""
    n = warmup_count(args)
    if not n:
        return None
    lo, hi = (int(x) for x in args.token_range.split(":"))
    warm = warmup_requests(n, args.warmup_seed, (lo, hi), like=reqs)
    shared = check_warmup(warm, reqs)
    c = args.concurrency if args.concurrency > 0 else n
    wargs = argparse.Namespace(**dict(vars(args), concurrency=c, saturate=True, events=False))
    recs, _ = run(warm, wargs, extra)
    failed = sum(1 for r in recs if r["error"])
    if failed:
        raise SystemExit("%d of %d warm-up requests failed; first: %s" % (
            failed, len(recs), next(r["error"] for r in recs if r["error"])))
    return {"requests": n, "concurrency": c, "seed": args.warmup_seed, "digest": workload_digest(warm),
            "max_shared_prefix": shared, "prefix_limit": WARMUP_PREFIX_LIMIT}


def warmup_header(w):
    if not w:
        return "warm-up: none\n"
    return ("warm-up: %d requests at c=%d, seed %d, max shared prefix with the measured workload %d (limit %d)\n"
            % (w["requests"], w["concurrency"], w["seed"], w["max_shared_prefix"], w["prefix_limit"]))


def run_doc(reqs, args, extra, warm=None):
    recs, wall = run(reqs, args, extra)
    d = {"label": args.label, "base_url": args.base_url, "scenario": args.scenario, "concurrency": args.concurrency,
         "model": args.model, "workload_digest": workload_digest(reqs), "request_extra": extra,
         "arrivals": {"rate": args.arrival_rate, "time_scale": args.time_scale, "saturate": args.saturate,
                      "open_sessions": args.open_sessions},
         "summary": summarize(recs, wall), "records": recs}
    if warm:
        d["warmup"] = warm
    if getattr(args, "pinned", None):
        d["trace"] = args.pinned
    if getattr(args, "num_gpus", None):
        d["num_gpus"] = args.num_gpus
    if getattr(args, "hardware", None):
        d["hardware"] = args.hardware
    if args.ref:
        d["parity"] = parity(recs, load_reference(args.ref))
    return d


def cmd_run(args):
    reqs, extra = workload_from_args(args), _extra_from_args(args)
    warm = warm_up(reqs, args, extra)
    d = run_doc(reqs, args, extra, warm)
    with open(args.out, "w") as f:
        json.dump(d, f, indent=1)
    print(warmup_header(warm), end="")
    print(markdown(table_rows([d])), end="")
    if d.get("parity") and d["parity"]["mismatches"]:
        m = d["parity"]["mismatches"][0]
        print("first mismatch: %s at position %d: got %s want %s" % (m["id"], m["position"], m["got"], m["want"]))
    return 1 if (args.strict and (d["summary"]["errors"] or (d.get("parity") and d["parity"]["mismatches"]))) else 0


def cmd_pin(args):
    """Check a trace (and the session_runner text pool) against its pin; print the header line."""
    _, _, header = load_pinned(args.pin, args.trace, args.corpus)
    print(header + (", text pool sha256 %s" % sha256_file(args.corpus) if args.corpus else ""))
    return 0


def cmd_compare(args):
    runs = []
    for p in args.runs:
        with open(p) as f:
            runs.append(json.load(f))
    digests = {r["workload_digest"] for r in runs}
    # The baseline row of each c comes first: --base, else a label whose runs carry no parity (the reference).
    labels = list(dict.fromkeys(d["label"] for d in runs))
    refs = [lab for lab in labels if not any(d.get("parity") for d in runs if d["label"] == lab)]
    base = args.base or (refs[0] if refs else labels[0])
    order = {lab: (lab != base, i) for i, lab in enumerate(labels)}
    runs.sort(key=lambda d: (d["concurrency"], order[d["label"]]))
    rows = table_rows(runs)
    md = markdown(rows)
    sbs = side_by_side(runs, base)
    if sbs:
        md += "\n### Side by side (base: %s)\n%s" % (base, sbs)
    if len(digests) > 1:
        md += "\nWARNING: runs used %d different workloads (digests %s); rows are not comparable.\n" % (
            len(digests), sorted(digests))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"rows": rows, "base": base, "workload_digests": sorted(digests)}, f, indent=1)
    if args.md:
        with open(args.md, "w") as f:
            f.write(md)
    print(md, end="")


def build_parser():
    """The command-line parser of every subcommand."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "run"):
        p = sub.add_parser(name)
        p.add_argument("--scenarios", default=SCENARIOS)
        p.add_argument("--scenario", help="scenario id in scenarios.json (synthetic workload unless --trace)")
        p.add_argument("--trace", help="trace instead of the synthetic workload: our JSONL, request-factory CSV or "
                                       "plan.json, or TraceLab round JSONL")
        p.add_argument("--tracelab-arrivals", action="store_true",
                       help="use TraceLab sessions' recorded start times as arrivals (default: none)")
        p.add_argument("--trace-pin", help="pin file (traces/*.pin.json): refuse, exit 2, unless --trace is the "
                                           "pinned file and loads as its counts; the run file records the pin")
        p.add_argument("--limit", type=int, default=0, help="first N requests only (smoke runs)")
        p.add_argument("--out", required=(name == "run"), default="-")
        p.add_argument("--prompt-mode", choices=("auto", "text", "token_ids"), default="auto",
                       help="auto: prompts as given, length plans as token ids; text; token_ids")
        p.add_argument("--tokenize-url", help="vLLM server whose /tokenize turns text prompts into token ids")
        p.add_argument("--token-range", default="1000:30000",
                       help="LO:HI, token ids drawn for length-planned prompts (below every target vocab size)")
        p.add_argument("--token-pool", help="JSON list of token ids to draw prompts from instead (e.g. a "
                                            "tokenized corpus)")
        p.add_argument("--pool-seed", type=int, default=0)
        p.add_argument("--model", help="served model name sent in each request (and to --tokenize-url)")
        p.add_argument("--max-context-tokens", type=int, default=0,
                       help="end each session before its first turn with prompt + max_tokens above this")
        if name == "run":
            p.add_argument("--num-gpus", type=int, default=1, help="GPUs the server uses (recorded in the run file)")
            p.add_argument("--hardware", help="e.g. H100, MI210 (recorded in the run file)")
            p.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8000")
            p.add_argument("--label", required=True, help="row name, e.g. coral or vllm")
            p.add_argument("-c", "--concurrency", type=int, default=1,
                           help="closed loop: workers; open loop: max active sessions (0 = unlimited)")
            p.add_argument("--arrival-rate", type=float, default=0.0,
                           help="Poisson session arrivals per second (overrides trace arrival times)")
            p.add_argument("--arrival-seed", type=int, default=0)
            p.add_argument("--time-scale", type=float, default=1.0,
                           help="multiply arrival times and think/tool waits (0.5 = twice as fast)")
            p.add_argument("--open-sessions", type=int, default=0,
                           help="closed loop: this many sessions are open at once and take turns, a turn each (0: a "
                                "session is played to its end)")
            p.add_argument("--saturate", action="store_true", help="ignore arrival times: closed loop at c")
            p.add_argument("--no-events", dest="events", action="store_false",
                           help="do not keep per-event timestamps in the run file")
            p.add_argument("--ref", help="reference run (or {id: token_ids} map) for exact token parity")
            p.add_argument("--extra-json", help="JSON object merged into every request body")
            p.add_argument("--no-ignore-eos", dest="ignore_eos", action="store_false")
            p.add_argument("--no-token-ids", dest="token_ids", action="store_false",
                           help="do not send return_token_ids (parity then compares text)")
            p.add_argument("--timeout", type=float, default=600.0)
            p.add_argument("--strict", action="store_true", help="exit 1 on any error or parity mismatch")
            p.add_argument("--warmup", type=int, default=-1,
                           help="warm-up requests sent first, at the measured concurrency, from a seeded generator "
                                "with the measured requests' shapes (never from the measured workload): N, 0 for "
                                "none, default two per slot; refused if one shares a prefix of %d or more tokens "
                                "with a measured request" % WARMUP_PREFIX_LIMIT)
            p.add_argument("--warmup-seed", type=int, default=0)
    p = sub.add_parser("tripwire-ref")
    p.add_argument("--scenarios", default=SCENARIOS)
    p.add_argument("--scenario")
    p.add_argument("--trace", help="the workload the run file was made from")
    p.add_argument("--tracelab-arrivals", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--prompt-mode", choices=("auto", "text", "token_ids"), default="auto")
    p.add_argument("--tokenize-url")
    p.add_argument("--token-range", default="1000:30000")
    p.add_argument("--token-pool")
    p.add_argument("--pool-seed", type=int, default=0)
    p.add_argument("--max-context-tokens", type=int, default=0)
    p.add_argument("--base-url", required=True, help="the vLLM server (needs --max-logprobs >= --logprobs)")
    p.add_argument("--model", required=True)
    p.add_argument("--engine", default="vllm", help="the reference engine and version, recorded in the file")
    p.add_argument("--run", required=True, help="run file of the server to check, on the same workload")
    p.add_argument("--exclude", action="append", default=[], help="ID=reason: keep the position, never check it")
    p.add_argument("--max-x", type=float, default=MAX_X, help="refuse a tripwire file whose X is over this (nats)")
    p.add_argument("--conditioning", help="tripwire/conditioning.py output for this model and prompts: the file is a "
                                          "pass/fail gate only when its bf16-vs-fp32 spread is at most %.2f nats "
                                          "(else, or without it, report only)" % MAX_GATE_SPREAD)
    p.add_argument("--logprobs", type=int, default=20)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("tripwire")
    p.add_argument("--ref", required=True, help="tripwire file written by tripwire-ref")
    p.add_argument("--report-only", action="store_true",
                   help="print the table and exit 0 even for a gate file (one without gate status always does)")
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", help="served model name (default: the file's)")
    p.add_argument("--timeout", type=float, default=600.0)
    p = sub.add_parser("pin", help="exit 0 when --trace (and --corpus) are the files the pin names, else 2")
    p.add_argument("--pin", required=True, help="pin file, e.g. traces/tracelab.pin.json")
    p.add_argument("--trace", required=True)
    p.add_argument("--corpus", help="the text pool request-factory's session_runner reads (--text-file)")
    sub.add_parser("preflight", help="exit 0 when this script's sibling files are present, else 2 naming them: run "
                                     "it before booting a server")
    p = sub.add_parser("compare")
    p.add_argument("runs", nargs="+")
    p.add_argument("--base", help="baseline label for the ratio column (default: the reference runs' label)")
    p.add_argument("--md")
    p.add_argument("--json")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    missing = preflight()
    if args.cmd == "preflight":
        ok = "bench_openai.py: preflight ok (%s present)" % ", ".join(SIBLINGS)
        print(preflight_line(missing) if missing else ok, file=sys.stderr if missing else sys.stdout)
        return 2 if missing else 0
    if missing:
        raise SystemExit(preflight_line(missing))
    if args.cmd in ("gen", "run", "tripwire-ref") and not (args.scenario or args.trace):
        ap.error("give --scenario or --trace")
    if getattr(args, "trace_pin", None) and (not args.trace or args.limit or args.tracelab_arrivals):
        ap.error("--trace-pin replays the whole pinned --trace as pinned (no --limit, no --tracelab-arrivals)")
    try:
        return {"gen": cmd_gen, "run": cmd_run, "compare": cmd_compare, "pin": cmd_pin,
                "tripwire-ref": cmd_tripwire_ref, "tripwire": cmd_tripwire}[args.cmd](args) or 0
    except PinRefused as e:
        print("bench_openai.py: refused: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
