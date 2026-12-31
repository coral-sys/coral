#!/usr/bin/env python3
"""Plays one level of the sweep against a server that is up: N users, one fixed pool of sessions.

    client.py --at HOST:PORT --pool POOL.jsonl --users N --context TOKENS --ends ID,ID --gpus G --out DIR [--about FILE.json] [--answers FILE]

Each user takes the next session of the pool, in the pool's order, and plays it whole: a request is sent the moment the
answer before it is over. Every level plays every session, so all levels and both servers read the same prompts: a later
request carries the RECORDED answer, never the server's own.

An answer is over when the client has as many tokens as the recorded answer (it hangs up), or when the server ended it
sooner. No request says a length: `max_tokens` is the room that the context leaves, the same number for every server.

POOL has a line a session, {"name", "ids", "turns": [[prompt's end in ids, recorded answer's tokens], ..]}; pool.py makes it.
A pool with pictures (pictures.py) has "messages", a list a turn, in the place of "ids"; its requests go to /v1/chat/completions,
and as nobody recorded an answer to them, the second number of a turn is the most tokens that the client waits for.
DIR gets requests.jsonl (a line a request: times and counts, no token and no text), summary.json, and the server's own
counters before and after, metrics.0 and metrics.1. --answers writes the answers' token ids, for a reader of accuracy: a
file with text in it, so it is asked for by name. --about is copied into summary.json: version, start line, cards, seats.

Exit 0: every request of the pool was answered. 1: the level is not whole; summary.json then says why. 2: a wrong call."""
import argparse
import array
import collections
import hashlib
import http.client
import json
import math
import os
import re
import socket
import statistics
import sys
import threading
import time
import urllib.request

ONE_PACKET_MS = 2.0  # what arrives so soon behind the first packet came with it
CIRCLE = 8  # a token counts as repeated when the eight tokens before it were followed by the same one earlier in the answer


class Circle:
    """Counts the tokens of an answer that repeat what the answer said before."""

    def __init__(self):
        self.last, self.next, self.repeated = collections.deque(maxlen=CIRCLE), {}, 0

    def add(self, token):
        if len(self.last) == CIRCLE:
            key = tuple(self.last)
            self.repeated += self.next.get(key) == token
            self.next[key] = token
        self.last.append(token)


def play(at, path, body, recorded, ends, limit):
    """One request. Returns what its line says, and the answer's tokens."""
    host, port = at.rsplit(":", 1)
    link = http.client.HTTPConnection(host, int(port), timeout=limit)
    link.connect()
    link.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    packets, answer, circle, how, error = [], [], Circle(), None, None
    sent = time.time()
    clock = time.perf_counter()
    try:
        link.request("POST", path, body, {"Content-Type": "application/json"})
        reply = link.getresponse()
        if reply.status != 200:
            raise ValueError(f"HTTP {reply.status}: {reply.read(300)!r}")
        while how is None:
            line = reply.readline()
            now = (time.perf_counter() - clock) * 1e3
            if not line:
                raise ValueError(f"the stream broke off after {len(answer)} tokens")
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise ValueError(f"the server said: {str(event['error'])[:300]}")
            choice = (event.get("choices") or [{}])[0]
            tokens = list(choice.get("token_ids") or ())
            finish = choice.get("finish_reason")
            # A server may name its end token in finish_reason alone.
            if finish == "stop" and (tokens or answer or [None])[-1] not in ends:
                tokens.append(choice["stop_reason"] if choice.get("stop_reason") in ends else min(ends))
            tokens = tokens[: recorded - len(answer)]
            if tokens:
                packets.append([round(now, 2), len(tokens)])
                answer += tokens
                for token in tokens:
                    circle.add(token)
            if answer and answer[-1] in ends:
                how = "ended"
            elif len(answer) == recorded:
                how = "hung up"
            elif finish:
                raise ValueError(f"the server ended the answer by '{finish}' after {len(answer)} of {recorded} tokens")
        try:
            # The server hears of it at once; a socket that is closed already is no fault.
            (link.sock or reply.fp.raw._sock).shutdown(socket.SHUT_RDWR)
        except (OSError, AttributeError):
            pass
    except (OSError, ValueError, http.client.HTTPException) as e:
        error = f"{type(e).__name__}: {e}"
    link.close()
    line = dict(sent=round(sent, 4), answer_tokens=len(answer), how=how, repeated_tokens=circle.repeated, packets=packets)
    if packets:
        line |= dict(first_token_s=round(packets[0][0] / 1e3, 5), end=round(sent + packets[-1][0] / 1e3, 4))
    return line | (dict(error=error) if error else {}), answer


def counters(at):
    try:
        with urllib.request.urlopen(f"http://{at}/metrics", timeout=20) as r:
            return r.read().decode()
    except OSError as e:
        return f"# no counters: {e}\n"


def cached(text):
    """(prompt tokens, those found in the prefix cache) so far, by either server's own counters; None where it has none."""

    def total(name, label=""):
        found = re.findall(rf"^{re.escape(name)}(\{{[^}}]*{label}[^}}]*\}})? ([0-9.e+]+)$", text, re.M)
        return sum(float(v) for _, v in found) if found else None

    if total("coral:prompt_tokens") is not None:
        return total("coral:prompt_tokens"), total("coral:prompt_tokens_cached")
    asked, computed = total("vllm:prompt_tokens_total"), total("vllm:prompt_tokens_by_source_total", 'source="local_compute"')
    return (asked, asked - computed) if asked is not None and computed is not None else None


def spread(values):
    """Mean, median and the 99th of 100 (nearest rank)."""
    v = sorted(values)
    return dict(mean=statistics.fmean(v), median=statistics.median(v), p99=v[math.ceil(0.99 * len(v)) - 1]) if v else None


def decode(packets):
    """(tokens in the first packet, tokens behind it, seconds those took)."""
    first = sum(n for t, n in packets if round(t - packets[0][0], 2) <= ONE_PACKET_MS)  # times have two places; their difference as a float can say 2.0000000000000004
    return first, sum(n for _, n in packets) - first, (packets[-1][0] - packets[0][0]) / 1e3


def summary(lines, users, gpus):
    """The level's numbers, out of the lines of requests.jsonl alone. All users are busy from the last one's first request until
    the first one is through: it found the pool empty behind its last answer."""
    first, last = (lambda x: x["sent"] + x["packets"][0][0] / 1e3), (lambda x: x["sent"] + x["packets"][-1][0] / 1e3)
    begun, done = {}, {}
    for x in lines:
        begun[x["user"]] = min(x["sent"], begun.get(x["user"], x["sent"]))
        done[x["user"]] = max(last(x), done.get(x["user"], 0))
    from_, to = max(begun.values()), min(done.values()) if len(done) == users else 0
    start, stop = min(begun.values()), max(map(last, lines))
    parts = [decode(x["packets"]) for x in lines]
    timed = [(n, s) for _, n, s in parts if n]
    each = spread([s / n for n, s in timed])

    def work(a, b):
        """What came out of the server between two times. A prompt counts when its first token arrives."""
        answers = sum(n for x in lines for t, n in x["packets"] if a <= x["sent"] + t / 1e3 <= b)
        prompts = sum(x["prompt_tokens"] for x in lines if a <= first(x) <= b)
        s = b - a
        return dict(seconds=s, answer_tokens=answers, prompt_tokens=prompts, answer_tokens_per_s_per_gpu=answers / s / gpus, all_tokens_per_s_per_gpu=(answers + prompts) / s / gpus) if s > 0 else None

    return dict(
        users=users,
        gpus=gpus,
        sessions=len({x["session"] for x in lines}),
        requests=len(lines),
        prompt_tokens=sum(x["prompt_tokens"] for x in lines),
        answer_tokens=sum(x["answer_tokens"] for x in lines),
        recorded_answer_tokens=sum(x["recorded_tokens"] for x in lines),
        answers_the_server_ended_sooner=sum(x["answer_tokens"] < x["recorded_tokens"] for x in lines),
        repeated_token_share=sum(x["repeated_tokens"] for x in lines) / sum(x["answer_tokens"] for x in lines),
        one_user=dict(
            tokens_per_s=sum(n for n, _ in timed) / sum(s for _, s in timed),
            seconds_a_token_by_request=each,
            tokens_per_s_by_request=dict(median=1 / each["median"], p99=1 / each["p99"], mean=1 / each["mean"]),
            requests_without_a_token_behind_the_first_packet=len(lines) - len(timed),
            first_token_s=spread([x["first_token_s"] for x in lines]),
            tokens_in_the_first_packet=statistics.fmean(f for f, _, _ in parts),
            request_s=spread([x["end"] - x["sent"] for x in lines]),
        ),
        all_users_busy=work(from_, to),
        whole_level=work(start, stop),
        busy_share=max(0, to - from_) / (stop - start),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--at", "--pool", "--ends", "--out"):
        p.add_argument(name, required=True)
    for name in ("--users", "--context", "--gpus"):
        p.add_argument(name, type=int, required=True)
    p.add_argument("--about")
    p.add_argument("--answers")
    p.add_argument("--sessions", type=int, help="the pool's first so many sessions alone: a rehearsal, no level")
    p.add_argument("--apart-s", type=float, default=0.2, help="seconds between the first requests of two users")
    p.add_argument("--limit-s", type=float, default=1800, help="seconds without a word from the server after which a request has failed")
    a = p.parse_args()
    if a.users < 1 or a.gpus < 1:
        p.error("at least one user and one GPU")
    ends = {int(x) for x in a.ends.split(",")}
    with open(a.pool, "rb") as f:
        raw = f.read()
    pool = [json.loads(x) for x in raw.splitlines()][: a.sessions]
    about = {}
    if a.about:
        with open(a.about) as f:
            about = json.load(f)
    with urllib.request.urlopen(f"http://{a.at}/v1/models", timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    # Every body is written before the first request: no user waits for another one's.
    bodies, prompts = {}, {}
    for s in pool:
        for i, (end, recorded) in enumerate(s["turns"]):
            room = a.context - end
            if room < recorded:
                p.error(f"{s['name']}, request {i}: {end} and {recorded} tokens are more than the context")
            if "messages" in s:
                asked, kept = dict(messages=s["messages"][i]), json.dumps(s["messages"][i], sort_keys=True).encode()
            else:
                asked, kept = dict(prompt=s["ids"][:end]), array.array("I", s["ids"][:end]).tobytes()
            bodies[s["name"], i] = json.dumps(dict(model=model, **asked, max_tokens=room, temperature=0, stream=True, return_token_ids=True), separators=(",", ":")).encode()
            prompts[s["name"], i] = hashlib.sha256(kept).hexdigest()
    path = "/v1/chat/completions" if "messages" in pool[0] else "/v1/completions"
    os.makedirs(a.out)
    lines, lock, left, failed = [], threading.Lock(), iter(pool), []
    answers = open(a.answers, "w") if a.answers else None
    out = open(f"{a.out}/requests.jsonl", "w")
    before = counters(a.at)
    began = time.time()

    def user(u):
        time.sleep(max(0, began + u * a.apart_s - time.time()))
        while not failed:
            with lock:
                s = next(left, None)
                if s is None:
                    return
            for i, (end, recorded) in enumerate(s["turns"]):
                line, answer = play(a.at, path, bodies[s["name"], i], recorded, ends, a.limit_s)
                line = dict(session=s["name"], turn=i, user=u, prompt_tokens=end, recorded_tokens=recorded, prompt_sha256=prompts[s["name"], i]) | line
                with lock:
                    out.write(json.dumps(line, separators=(",", ":")) + "\n")
                    lines.append(line)
                    if answers:
                        answers.write(json.dumps([s["name"], i, answer], separators=(",", ":")) + "\n")
                    if "error" in line:
                        failed.append(f"{s['name']}, request {i}: {line['error']}")
                        return

    threads = [threading.Thread(target=user, args=(u,)) for u in range(a.users)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    out.close()
    if answers:
        answers.close()
    after = counters(a.at)
    for n, text in enumerate((before, after)):
        with open(f"{a.out}/metrics.{n}", "w") as f:
            f.write(text)
    if len(lines) != sum(len(s["turns"]) for s in pool) and not failed:
        failed.append(f"{len(lines)} requests were played, the pool has {sum(len(s['turns']) for s in pool)}")
    c = [cached(before), cached(after)]
    read, sent = c[1][0] - c[0][0] if all(c) else None, sum(x["prompt_tokens"] for x in lines)
    # A picture's tokens are counted by the server alone.
    if read not in (None, sent) and not failed and "messages" not in pool[0]:
        failed.append(f"NOT THIS CLIENT ALONE: the server that answered read {read:.0f} prompt tokens in the level and this client sent {sent}")
    head = dict(whole=not failed and a.sessions is None, model=model, pool_sha256=hashlib.sha256(raw).hexdigest(), context=a.context, about=about)
    if failed:
        head["failed"] = failed
    else:
        head |= summary(lines, a.users, a.gpus)
        head["prompt_tokens_by_the_server"] = dict(asked=read, found_in_the_cache=c[1][1] - c[0][1]) if all(c) else None
    with open(f"{a.out}/summary.json", "w") as f:
        json.dump(head, f, indent=1)
        f.write("\n")
    if failed:
        sys.exit("NOT WHOLE: " + "; ".join(failed[:3]))
    one, busy = head["one_user"], head["all_users_busy"] or head["whole_level"]
    print(f"LEVEL {a.users}: whole, {len(lines)} requests, {head['answer_tokens']} answer tokens of {head['recorded_answer_tokens']} recorded, {one['tokens_per_s']:.1f} tokens/s a user, {busy['answer_tokens_per_s_per_gpu']:.1f} answer tokens/s a GPU, all busy {head['busy_share']:.0%} of {head['whole_level']['seconds']:.0f} s")


if __name__ == "__main__":
    main()
