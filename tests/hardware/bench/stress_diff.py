#!/usr/bin/env python3
"""Randomized differential stress of an OpenAI-compatible server against vLLM, from MC's seeded workloads.

A workload dump holds one JSON line per (program, seed); the generator of such dumps is not in this tree. A line is
`{program, seed, shape: {slots, max_ctx, pool_tokens, chunk}, reqs: [{prompt: [ids], max_new,
ignore_eos, eos}], acts: [{"submit": k} | {"cancel": k} | "step"]}`. This tool replays one such line against a server
over server-sent events and diffs two servers' replays.

- `run`: replay one seed's acts in order against `--base-url`. `{"submit": k}` starts request k (its token-id prompt,
  `max_tokens = max_new`, greedy, `ignore_eos` true: the generator's EOS id is the simulator's, not the model's).
  `{"cancel": k}` drops request k's connection if it is running, or never sends it if it is not yet sent.
  A run of `"step"` acts is a pause of `--step-ms` per step. Every request's streamed token ids are kept. A watchdog
  fails the run when no running request receives a token for `--watchdog-s` (30) seconds (a deadlock or livelock).
  After the last request, the server must still answer `/health`, and its `/metrics` gauges
  `*_num_requests_running` and `*_num_requests_waiting`, when it has them, must return to 0 (cancels released).
  `--logprobs N` asks for the top-N log-probabilities (vLLM; coral-serve refuses the key, so leave it off there).
  Writes a run file (JSON). Exit 1 on a watchdog trip, an error other than a cancel, or an unhealthy server.
- `diff`: compare a candidate run (coral) with a reference run (vLLM) of the same seed. For every request neither run
  cancelled, the token ids must be equal. At the first divergence, the drop in the reference's log-probability from
  its own top-1 token to the token the candidate chose is computed from the reference's top log-probabilities (keyed
  by token id). A drop of at most `--bound` nats is a NOTE (a near-tie, printed with its drop); a larger drop, a
  candidate token outside the reference's recorded top log-probabilities, or none recorded there, is a FAIL with the
  seed, request and position. Exit 1 on any FAIL.

Each verdict is one line: `stress_diff: <program> seed <s>: PASS|NOTE|FAIL <reason>`; a failed `run` adds the command
that replays the seed. Python 3 standard library only.
"""

import argparse
import http.client
import json
import socket
import sys
import threading
import time
import urllib.parse


def load_seed(path, seed, program=None):
    """The dump line of `seed` (and `program`, when the dump holds several)."""
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if int(d["seed"]) == seed and (program is None or d.get("program") == program):
                return d
    raise SystemExit("stress_diff: %s has no seed %d%s" % (path, seed, " for %s" % program if program else ""))


class Stream(threading.Thread):
    """One streamed completion: token ids as they arrive; `cancel()` drops the connection."""

    def __init__(self, url, model, k, req, logprobs, timeout):
        super().__init__(daemon=True)
        self.k, self.req, self.url, self.model, self.logprobs, self.timeout = k, req, url, model, logprobs, timeout
        self.ids, self.top, self.error, self.finish, self.done = [], [], None, None, False
        self.cancelled, self.last = False, time.monotonic()
        self.conn, self.sock = None, None

    def run(self):
        u = urllib.parse.urlparse(self.url)
        body = {"model": self.model, "prompt": self.req["prompt"], "max_tokens": int(self.req["max_new"]),
                "temperature": 0, "stream": True, "ignore_eos": True, "return_token_ids": True,
                "stream_options": {"include_usage": True}}
        if self.logprobs:
            # Key the top-N by token id ("token_id:N"), not by text: byte tokens that decode to the same string
            # (DeepSeek's ids under 256 all decode to U+FFFD) would collide and leave one entry.
            body["logprobs"], body["return_tokens_as_token_ids"] = self.logprobs, True
        try:
            self.conn = http.client.HTTPConnection(u.hostname, u.port, timeout=self.timeout)
            self.conn.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
            self.sock = self.conn.sock  # kept: the response may detach it from the connection
            if self.cancelled:
                self.cancel()
            r = self.conn.getresponse()
            if r.status != 200:
                self.error = "http %d: %s" % (r.status, r.read(300).decode(errors="replace"))
                return
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    self.done = True
                    break
                obj = json.loads(payload)
                if obj.get("error"):
                    self.error = str(obj["error"])
                for ch in obj.get("choices") or []:
                    tids = ch.get("token_ids") or []
                    if tids:
                        self.ids.extend(int(t) for t in tids)
                        self.last = time.monotonic()
                        lp = ch.get("logprobs") or {}
                        for tl in (lp.get("top_logprobs") or [])[:len(tids)]:
                            self.top.append(top_ids(tl))
                    if ch.get("finish_reason"):
                        self.finish = ch["finish_reason"]
        except (OSError, http.client.HTTPException, ValueError) as e:
            if not self.cancelled:
                self.error = "%s: %s" % (type(e).__name__, e)

    def cancel(self):
        self.cancelled = True
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


def get(url, path, timeout=10):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    return r.status, r.read().decode(errors="replace")


def gauges(text):
    """The `*_num_requests_running` / `*_num_requests_waiting` gauges of a Prometheus text page."""
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name, _, val = line.rpartition(" ")
        name = name.split("{")[0]
        for key in ("num_requests_running", "num_requests_waiting"):
            if name.endswith(key):
                try:
                    out[key] = out.get(key, 0.0) + float(val)
                except ValueError:
                    pass
    return out


def replay(d, url, model, step_ms, watchdog_s, logprobs, timeout):
    """Replay a dump line; returns the run document."""
    streams, never_sent, trips = {}, set(), []
    cancelled = set()
    t0 = time.monotonic()

    def watch():
        live = [s for s in streams.values() if s.is_alive() and not s.cancelled]
        if live and time.monotonic() - max(s.last for s in live) > watchdog_s:
            trips.append("no token from any of %d running request(s) for %.0f s" % (len(live), watchdog_s))
            return True
        return False

    for act in d["acts"]:
        if act == "step":
            time.sleep(step_ms / 1e3)
            if watch():
                break
        elif "submit" in act:
            k = int(act["submit"])
            if k in cancelled:
                continue
            s = Stream(url, model, k, d["reqs"][k], logprobs, timeout)
            streams[k] = s
            s.start()
        elif "cancel" in act:
            k = int(act["cancel"])
            cancelled.add(k)
            if k in streams:
                streams[k].cancel()
            else:
                never_sent.add(k)
    while not trips and any(s.is_alive() for s in streams.values()):
        time.sleep(0.05)
        watch()
    for s in streams.values():
        s.join(timeout=1)
    health, idle = None, None
    try:
        health = get(url, "/health")[0]
        deadline = time.monotonic() + 10
        while True:
            st, text = get(url, "/metrics")
            idle = gauges(text) if st == 200 else {}
            if not any(idle.values()) or time.monotonic() > deadline:
                break
            time.sleep(0.5)
    except (OSError, http.client.HTTPException) as e:
        health = "unreachable: %s" % e
    reqs = {}
    for k, s in sorted(streams.items()):
        reqs[str(k)] = {"ids": s.ids, "top2": s.top, "cancelled": s.cancelled, "error": s.error,
                        "finish": s.finish, "done": s.done, "max_new": int(d["reqs"][k]["max_new"])}
    problems = list(trips)
    for k, r in reqs.items():
        if r["error"] and not r["cancelled"]:
            problems.append("request %s: %s" % (k, r["error"]))
        elif not r["cancelled"] and len(r["ids"]) != r["max_new"]:
            problems.append("request %s: %d of %d tokens" % (k, len(r["ids"]), r["max_new"]))
    if health != 200:
        problems.append("server unhealthy after the run (/health: %s)" % health)
    if idle and any(idle.values()):
        problems.append("requests left on the server after the run: %s" % idle)
    return {"program": d.get("program"), "seed": d["seed"], "shape": d.get("shape"), "base_url": url,
            "wall_s": round(time.monotonic() - t0, 3), "never_sent": sorted(never_sent), "health": health,
            "idle_gauges": idle, "problems": problems, "requests": reqs}


def top_ids(tl):
    """vLLM's top log-probabilities at one position as [token id, log-probability] pairs, best first. The keys are
    "token_id:N" (the run sets return_tokens_as_token_ids); a key that names no id keeps id None."""
    out = []
    for key, lp in (tl or {}).items():
        tid = None
        if isinstance(key, str) and key.startswith("token_id:") and key[9:].lstrip("-").isdigit():
            tid = int(key[9:])
        out.append([tid, lp])
    return sorted(out, key=lambda p: -p[1])


def drop_to(top, tok):
    """The reference's log-probability drop from its own top-1 token to token `tok`, or None when `tok` is not among
    its recorded top log-probabilities (or the record has no token ids)."""
    if not top or not all(isinstance(p, list) and len(p) == 2 for p in top):
        return None
    lp = next((p[1] for p in top if p[0] == tok), None)
    return None if lp is None else top[0][1] - lp


def compare(cand, ref, bound):
    """(verdict, reasons) of a candidate run against a reference run of the same seed."""
    if cand["seed"] != ref["seed"]:
        raise SystemExit("stress_diff: runs of seeds %s and %s" % (cand["seed"], ref["seed"]))
    fails, notes = list(cand["problems"]), []
    for k, c in cand["requests"].items():
        r = ref["requests"].get(k)
        if r is None or c["cancelled"] or r["cancelled"] or c["error"] or r["error"]:
            continue
        a, b = c["ids"], r["ids"]
        n = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), None)
        if n is None:
            if len(a) != len(b):
                fails.append("request %s: %d tokens, reference %d" % (k, len(a), len(b)))
            continue
        top = r["top2"][n] if n < len(r["top2"]) else None
        d = drop_to(top, a[n])
        if d is not None and d <= bound:
            notes.append("request %s: first divergence at position %d (the reference's drop from its top-1 to our token "
                         "%.3f <= %.3f nats)" % (k, n, d, bound))
        else:
            why = ("drop %.3f nats" % d) if d is not None else \
                "our token not among the reference's top log-probabilities" if top else "no reference log-probabilities"
            fails.append("request %s: first divergence at position %d, ours %d, reference %d (%s)"
                         % (k, n, a[n], b[n], why))
    return ("FAIL" if fails else "NOTE" if notes else "PASS"), fails + notes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="replay one seed against one server")
    r.add_argument("--dump", required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--program")
    r.add_argument("--base-url", required=True)
    r.add_argument("--model", required=True)
    r.add_argument("--step-ms", type=float, default=20.0)
    r.add_argument("--watchdog-s", type=float, default=30.0)
    r.add_argument("--logprobs", type=int, default=0)
    r.add_argument("--timeout", type=float, default=600.0)
    r.add_argument("--out", required=True)
    dd = sub.add_parser("diff", help="compare a candidate run with a reference run of the same seed")
    dd.add_argument("candidate")
    dd.add_argument("reference")
    dd.add_argument("--bound", type=float, default=0.25,
                    help="near-tie bound (nats): at the first differing token, the drop in the reference's "
                    "log-probability from its own top-1 token to the token the candidate chose must be at most this "
                    "for a NOTE; anything larger, a candidate token outside the reference's top log-probabilities, or "
                    "no log-probabilities there, is a FAIL (a disclosed choice, not derived)")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        d = load_seed(a.dump, a.seed, a.program)
        doc = replay(d, a.base_url, a.model, a.step_ms, a.watchdog_s, a.logprobs, a.timeout)
        with open(a.out, "w") as f:
            json.dump(doc, f)
        verdict = "FAIL" if doc["problems"] else "PASS"
        print("stress_diff: %s seed %s: %s %s" % (doc["program"], doc["seed"], verdict, "; ".join(doc["problems"])))
        if doc["problems"]:
            print("replay: stress_diff.py run --dump %s --seed %d%s --base-url URL --model %s --out RUN"
                  % (a.dump, a.seed, " --program %s" % a.program if a.program else "", a.model))
        return 1 if doc["problems"] else 0
    with open(a.candidate) as f:
        cand = json.load(f)
    with open(a.reference) as f:
        ref = json.load(f)
    verdict, reasons = compare(cand, ref, a.bound)
    print("stress_diff: %s seed %s: %s %s" % (cand["program"], cand["seed"], verdict, "; ".join(reasons)))
    return 1 if verdict == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
