#!/usr/bin/env python3
"""score.py RUN: the numbers of one deployment's run (RUN is OUT/<deployment>), written to RUN/scores.json and RUN/scores.md.

RUN/<server>/c<users>/start<k>/ holds what a start left (server: coral or vllm): start.json, which server this was;
requests.jsonl, a line a request with its times and counts and no text; summary.json, the client's own numbers;
metrics.0 and metrics.1, the server's counters before and after the level.

No number is written unless every condition holds. A refusal names its condition first (see CONDITIONS), and all
refusals are printed. Exit 0: written; 1: refused; 2: wrong call.
second_score.py, which shares no code with this file, then reads the same run and holds its numbers against scores.json.

What is counted, by the client's definitions:
  one user  the tokens behind the first packet over the seconds that they took, all requests together. The first
            packet's own tokens are not timed: a server that sends three tokens at once would look faster than it is.
            What comes within 2 ms of the first packet belongs to it. Beside it the time a token, request by request.
  one GPU   the tokens that came while all users were busy (from the last user's first request to the last answer of
            the user who is done first), over that time and over the GPUs. A prompt counts when its first token comes.
            The same over the whole level stands beside it. A prompt token is computed when the server's own counters do
            not name it as found in the prefix cache; they count a level, so its computed tokens go by the whole level.
  Coral beside vLLM, request by request, from the same token: k is the larger of the two first packets; first token is
            the time to token k, time a token runs from there to the last token that both servers sent.
  The bar   (docs/development.md#the-performance-bar) level by level and for each of Coral's starts: answer tokens a second over the whole level,
            the first token's p50, the time a token's p50 and p90, request by request. Each has to be at vLLM's or better, 1.00.
            As vLLM's own benchmark takes them: the time from the first packet to the last over the tokens less one, and
            percentiles with linear interpolation. The time a token behind the first packet stands beside it and judges nothing.
            vLLM's side is all requests of all its starts together; how far its single starts lie apart stands beside it.
  The waits that the bar does not see, beside it: medians and a p90 can rise while long prompts stand still. The first token's
            mean; the same over the long requests alone, and the longest wait among them; the level's seconds. A request is long
            by the load's own count, so on both servers alike: its prompt less the prompt before it in its session is over
            LONG tokens. The longest wait and the seconds are the mean of a server's starts. harm.py judges a change by them.
Python 3 standard library only.
"""

import argparse
import json
import math
import os
import re
import statistics
import sys

SCHEMA = "coral-repro-scores/3"
SERVERS = ("coral", "vllm")
VERIFIED = "served"  # start.json's word for a build that went through the verifier; every other word is a test build
CONDITIONS = {
    "run-incomplete": "a start lacks a file, a level lacks a server, or two levels have other starts",
    "request-failed": "a request ended with an error, as when its server died",
    "session-missing": "a level did not play every request of the pool, or played one twice",
    "prompt-differs": "one request had another prompt in another start",
    "order-broken": "a user asked before the answer before was whole, or a session's turns are out of order",
    "tokens-differ": "the packets do not hold the tokens that the request counts, or their times run backwards",
    "times-too-fine": "a time has more places than a tick of 0.01 ms, so another client wrote it",
    "length-wrong": "an answer passed the recorded length, or was hung up on before it",
    "first-packet-timed": "the client's summary times the tokens of the first packet",
    "summary-differs": "the client's summary does not follow from its requests",
    "start-differs": "the starts are not of one deployment: another start line, version, commit, pool or GPU among them",
}
# The bar's four metrics: the name in the scores, the words for a table.
BAR = (("tokens_per_s", "tokens a second"), ("first_token_s_p50", "first token p50"),
       ("token_s_p50", "time a token p50"), ("token_s_p90", "time a token p90"))
BESIDE = (("token_s_p50", "behind_s_p50", "p50"), ("token_s_p90", "behind_s_p90", "p90"))  # told where the two part by over 1 %
LONG = 8192  # new tokens
WAITS = (("first_token_s_mean", "first token, mean"), ("long_first_token_s_mean", "the same, long requests"),
         ("long_first_token_s_max", "longest wait, long requests"), ("level_s", "the level's seconds"))
CLOSE = 1e-6  # relative
# Times are reckoned in whole ticks of 0.01 ms, the last place that the client writes: tokens of one step reach many
# users at one instant, and a sum of doubles would put some of them behind the end of a window that they stand on.
TICKS_S, TICKS_MS = 100_000, 100
ONE_PACKET = 2 * TICKS_MS
CLOCK = 1 * TICKS_MS  # `sent` is rounded to 0.1 ms, and packets are timed by a second clock
# Where client.py's summary.json has each number.
SUMMARY = {
    "requests": ("requests",),
    "sessions": ("sessions",),
    "prompt_tokens": ("prompt_tokens",),
    "answer_tokens": ("answer_tokens",),
    "recorded_answer_tokens": ("recorded_answer_tokens",),
    "ended_sooner": ("answers_the_server_ended_sooner",),
    "repeated_token_share": ("repeated_token_share",),
    "cached_tokens": ("prompt_tokens_by_the_server", "found_in_the_cache"),
    "user_tokens_per_s": ("one_user", "tokens_per_s"),
    "first_packet_tokens_mean": ("one_user", "tokens_in_the_first_packet"),
    "requests_not_timed": ("one_user", "requests_without_a_token_behind_the_first_packet"),
    **{"token_s_" + k: ("one_user", "seconds_a_token_by_request", k) for k in ("mean", "median", "p99")},
    **{"first_token_s_" + k: ("one_user", "first_token_s", k) for k in ("mean", "median", "p99")},
    **{"request_s_" + k: ("one_user", "request_s", k) for k in ("mean", "median", "p99")},
    **{a + k: (b, v) for a, b in (("window_", "all_users_busy"), ("level_", "whole_level")) for k, v in (
        ("s", "seconds"), ("answer_tokens", "answer_tokens"), ("prompt_tokens", "prompt_tokens"),
        ("gpu_answer_tokens_per_s", "answer_tokens_per_s_per_gpu"), ("gpu_tokens_per_s", "all_tokens_per_s_per_gpu"))},
    "busy_share": ("busy_share",),
}


class Refused(Exception):
    """One or more conditions do not hold. `faults` is a list of (condition, words)."""

    def __init__(self, faults):
        super().__init__("; ".join("%s: %s" % f for f in faults))
        self.faults = faults


def close(a, b):
    if a is None or b is None:
        return a is b
    return math.isclose(a, b, rel_tol=CLOSE, abs_tol=1e-9)


# ---------------------------------------------------------------- one start


def load_start(folder):
    """(start.json, summary, requests, the server's two pages of counters) of one start."""
    try:
        with open(os.path.join(folder, "start.json")) as f:
            start = json.load(f)
        with open(os.path.join(folder, "summary.json")) as f:
            summary = json.load(f)
        with open(os.path.join(folder, "requests.jsonl")) as f:
            requests = [json.loads(line) for line in f if line.strip()]
        counters = []
        for n in (0, 1):
            with open(os.path.join(folder, "metrics.%d" % n)) as f:
                counters.append(f.read())
    except (OSError, ValueError) as e:
        raise Refused([("run-incomplete", "%s: %s" % (folder, e))]) from e
    if not requests:
        raise Refused([("run-incomplete", "%s: no request" % folder)])
    return start, summary, requests, counters


def key(request):
    return request["session"], request["turn"]


def request_faults(where, requests, users):
    """What a start's requests break among themselves."""
    out = []
    failed = [r for r in requests if r.get("error")]
    if failed:
        first = failed[0]
        return [("request-failed", "%s: %d of %d requests, first %s turn %s: %s" % (
            where, len(failed), len(requests), first["session"], first["turn"], str(first["error"])[:200]))]
    for r in requests:
        name = "%s: %s turn %s" % (where, r["session"], r["turn"])
        times = [0.0] + [t for t, _ in r["packets"]]
        counted = sum(n for _, n in r["packets"])
        if not r["packets"] or min(n for _, n in r["packets"]) < 1 or counted != r["answer_tokens"]:
            out.append(("tokens-differ", "%s: the packets hold %d tokens, the request says %s" % (
                name, counted, r["answer_tokens"])))
        elif times != sorted(times):
            out.append(("tokens-differ", "%s: its times run backwards" % name))
        elif any(abs(t * k - round(t * k)) > 1e-2 for t, k in [(r["sent"], TICKS_S), *((t, TICKS_MS) for t in times)]):
            out.append(("times-too-fine", "%s: sent %s, packets %s .." % (name, r["sent"], times[1:4])))
        if r["answer_tokens"] > r["recorded_tokens"] or (
                r["how"] != "ended" and r["answer_tokens"] != r["recorded_tokens"]):
            out.append(("length-wrong", "%s: %s tokens, %s, recorded length %s" % (
                name, r["answer_tokens"], r["how"], r["recorded_tokens"])))
    if out:
        return out
    if {r["user"] for r in requests} != set(range(users)):
        out.append(("order-broken", "%s: %d users ask, the level has %d" % (
            where, len({r["user"] for r in requests}), users)))
    for field, need_one_user in (("user", False), ("session", True)):
        lanes = {}
        for r in requests:
            lanes.setdefault(r[field], []).append(r)
        for name, lane in lanes.items():
            lane.sort(key=sent)
            for a, b in zip(lane, lane[1:]):
                late = sent(b) < last(a) - CLOCK
                turned = need_one_user and (b["turn"] <= a["turn"] or b["user"] != a["user"])
                if late or turned:
                    out.append(("order-broken", "%s: %s %s: turn %s does not follow turn %s" % (
                        where, field, name, b["turn"], a["turn"])))
                    break
    return out


def sent(request):
    return round(request["sent"] * TICKS_S)


def arrivals(request):
    """[(ticks from the sending, tokens), ..]"""
    return [(round(ms * TICKS_MS), n) for ms, n in request["packets"]]


def last(request):
    """When its last packet came, by the clock of `sent`."""
    return sent(request) + arrivals(request)[-1][0]


def spread(values):
    """Mean, median and the 99th of 100 by the nearest rank."""
    if not values:
        return {"mean": None, "median": None, "p99": None}
    v = sorted(values)
    return {"mean": statistics.fmean(v), "median": statistics.median(v), "p99": v[math.ceil(0.99 * len(v)) - 1]}


def first_packet(request, one_packet=ONE_PACKET):
    """The tokens that came in the first packet."""
    a = arrivals(request)
    return sum(n for t, n in a if t - a[0][0] <= one_packet)


def behind(request, one_packet=ONE_PACKET):
    """(tokens behind the first packet, the ticks that they took)."""
    a = arrivals(request)
    return request["answer_tokens"] - first_packet(request, one_packet), a[-1][0] - a[0][0]


def found_in_cache(counters):
    """The prompt tokens that the server found in its prefix cache during the level; None if it does not count them."""
    pages = []
    for page in counters:
        c = {}
        for m in re.finditer(r"^([a-z_:]+)(\{[^}]*\})? ([-+0-9.e]+)$", page, re.M):
            name = m[1] + ("/local_compute" if 'source="local_compute"' in (m[2] or "") else "")
            c[name] = c.get(name, 0.0) + float(m[3])
            if name != m[1]:
                c[m[1]] = c.get(m[1], 0.0)
        pages.append(c)

    def grew(name):
        return pages[1][name] - pages[0][name] if name in pages[0] and name in pages[1] else None

    if grew("coral:prompt_tokens") is not None:
        return grew("coral:prompt_tokens_cached")
    asked, computed = grew("vllm:prompt_tokens_total"), grew("vllm:prompt_tokens_by_source_total/local_compute")
    return None if asked is None or computed is None else asked - computed


def edges(requests):
    """((begin, end) of the time in which all users are busy, (begin, end) of the level)"""
    begun, done = {}, {}
    for r in requests:
        begun[r["user"]] = min(begun.get(r["user"], math.inf), sent(r))
        done[r["user"]] = max(done.get(r["user"], -math.inf), last(r))
    return (max(begun.values()), min(done.values())), (min(begun.values()), max(done.values()))


def came(requests, a, b):
    """(answer tokens that came from a to b, prompt tokens whose first answer token came then)"""
    answers = prompts = 0
    for r in requests:
        at, packets = sent(r), arrivals(r)
        answers += sum(n for t, n in packets if a <= at + t <= b)
        prompts += r["prompt_tokens"] * (a <= at + packets[0][0] <= b)
    return answers, prompts


def pace(requests, one_packet=ONE_PACKET):
    """What one user sees behind the first packet."""
    timed = [(n, t) for n, t in (behind(r, one_packet) for r in requests) if n]
    ticks = sum(t for _, t in timed)
    return {
        "first_packet_tokens_mean": statistics.fmean(first_packet(r, one_packet) for r in requests),
        "requests_not_timed": len(requests) - len(timed),
        "user_tokens_per_s": sum(n for n, _ in timed) * TICKS_S / ticks if ticks else None,
        **{"token_s_" + k: v for k, v in spread([t / n / TICKS_S for n, t in timed]).items()},
    }


def measure(requests, gpus, counters):
    """Every number of one start, flat: the names that second_score.py has too."""

    def work(prefix, a, b):
        if b <= a:
            return dict.fromkeys([prefix + k for k in ("s", "answer_tokens", "prompt_tokens",
                                                       "gpu_answer_tokens_per_s", "gpu_tokens_per_s")])
        answers, prompts = came(requests, a, b)
        return {prefix + "s": (b - a) / TICKS_S, prefix + "answer_tokens": answers, prefix + "prompt_tokens": prompts,
                prefix + "gpu_answer_tokens_per_s": answers * TICKS_S / (b - a) / gpus,
                prefix + "gpu_tokens_per_s": (answers + prompts) * TICKS_S / (b - a) / gpus}

    busy, level = edges(requests)
    answers = sum(r["answer_tokens"] for r in requests)
    prompts, found = sum(r["prompt_tokens"] for r in requests), found_in_cache(counters)
    computed = None if found is None else prompts - found
    spreads = {"first_token_s": [arrivals(r)[0][0] / TICKS_S for r in requests],
               "request_s": [arrivals(r)[-1][0] / TICKS_S for r in requests]}
    return {
        "requests": len(requests),
        "sessions": len({r["session"] for r in requests}),
        "prompt_tokens": prompts,
        "cached_tokens": found,
        "computed_prompt_tokens": computed,
        "computed_prompt_tokens_an_answer_token": None if computed is None else computed / answers,
        "answer_tokens": answers,
        "recorded_answer_tokens": sum(r["recorded_tokens"] for r in requests),
        "ended_sooner": sum(r["answer_tokens"] < r["recorded_tokens"] for r in requests),
        "repeated_token_share": sum(r["repeated_tokens"] for r in requests) / answers,
        **pace(requests),
        **{"%s_%s" % (name, k): v for name, values in spreads.items() for k, v in spread(values).items()},
        **work("window_", *busy),
        **work("level_", *level),
        "level_gpu_computed_prompt_tokens_per_s": None if computed is None else computed * TICKS_S / (
            level[1] - level[0]) / gpus,
        "busy_share": max(0, busy[1] - busy[0]) / (level[1] - level[0]),
    }


def room(requests):
    """{number: how far the client's may lie from ours}. It reckons in doubles of some 1.8e9 seconds, so an edge of a
    window moves by a microsecond, and the packets within a tick of that edge may stand on its other side. So may one that came 2.00 ms behind the first."""
    out = {"request_s_" + k: 1e-4 for k in ("mean", "median", "p99")}  # made of `end`, rounded to 0.1 ms
    for prefix, (a, b) in zip(("window_", "level_"), edges(requests)):
        if b <= a:
            continue
        answers, prompts = (sum(x) for x in zip(*(came(requests, edge - 1, edge + 1) for edge in (a, b))))
        out.update({prefix + "s": 2e-6, prefix + "answer_tokens": answers, prefix + "prompt_tokens": prompts})
        seconds = (b - a) / TICKS_S
        for name, some, all_ in (("answer_tokens", answers, came(requests, a, b)[0]),
                                 ("tokens", answers + prompts, sum(came(requests, a, b)))):
            out["%sgpu_%s_per_s" % (prefix, name)] = (some + all_ * 2e-6 / seconds) / seconds  # over one GPU or more
    inside, outside = pace(requests), pace(requests, ONE_PACKET - 1)
    out.update({k: abs(v - outside[k]) for k, v in inside.items() if None not in (v, outside[k])})
    level = edges(requests)[1]
    out["busy_share"] = 4e-6 * TICKS_S / (level[1] - level[0])
    return out


def said(summary, path):
    for name in path:
        summary = (summary or {}).get(name)
    return summary


def summary_faults(where, summary, requests, numbers):
    """Holds the client's own numbers against those of its requests."""
    if summary.get("whole") is not True:
        return [("run-incomplete", "%s: the client says that the level is not whole: %s" % (
            where, summary.get("failed")))]
    p = [(r["answer_tokens"] - 1, behind(r)[1]) for r in requests]
    ticks = sum(t for n, t in p if n)
    wrong = {"user_tokens_per_s": sum(n for n, _ in p) * TICKS_S / ticks if ticks else None,
             "token_s_mean": spread([t / n / TICKS_S for n, t in p if n])["mean"]}
    allowed, out = room(requests), []
    for name, path in SUMMARY.items():
        have, want = said(summary, path), numbers[name]
        if close(have, want):
            continue
        if have is not None and want is not None and abs(have - want) <= allowed.get(name, 0):
            continue
        timed_first = have is not None and close(have, wrong.get(name))
        out.append(("first-packet-timed" if timed_first else "summary-differs",
                    "%s: %s is %s, by its requests %s" % (where, name, have, want)))
    return out


# ---------------------------------------------------------------- the deployment


def find_starts(runs):
    """{(server, users, start): folder}; every level has both servers and the same starts."""
    found = {}
    for server in SERVERS:
        base = os.path.join(runs, server)
        for level in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            m = re.fullmatch(r"c(\d+)", level)
            for start in sorted(os.listdir(os.path.join(base, level))) if m else []:
                k = re.fullmatch(r"start(\d+)", start)
                if k:
                    found[server, int(m[1]), int(k[1])] = os.path.join(base, level, start)
    if not found:
        raise Refused([("run-incomplete", "%s holds no <server>/c<users>/start<k>" % runs)])
    levels = {u for _, u, _ in found}
    starts = {k for _, _, k in found}
    missing = ["%s/c%d/start%d" % (s, u, k) for s in SERVERS for u in sorted(levels) for k in sorted(starts)
               if (s, u, k) not in found]
    if missing:
        raise Refused([("run-incomplete", "not there: %s" % ", ".join(missing))])
    return found


def read_pool(path):
    """{(session, turn): (prompt tokens, recorded tokens)} of the file that the client played."""
    with open(path) as f:
        return {(s["name"], i): tuple(turn) for s in map(json.loads, f) for i, turn in enumerate(s["turns"])}


def pool_faults(loaded, pool):
    """Every start has the same requests with the same prompts: those of `pool`, where it is given."""
    out = []
    every = set(pool or ()).union(*({key(r) for r in q} for _, _, q, _ in loaded.values()))
    prompts = {}
    for (server, users, k), (_, _, requests, _) in loaded.items():
        where = "%s/c%d/start%d" % (server, users, k)
        keys = [key(r) for r in requests]
        lost = sorted(every - set(keys))
        if lost:
            out.append(("session-missing", "%s: %d requests, first %s turn %s" % (where, len(lost), *lost[0])))
        if len(set(keys)) != len(keys):
            out.append(("session-missing", "%s: a request is there twice" % where))
        for r in requests:
            if pool is not None and pool.get(key(r)) != (r["prompt_tokens"], r["recorded_tokens"]):
                out.append(("prompt-differs", "%s turn %s: %s has %s and %s tokens, the pool %s" % (
                    *key(r), where, r["prompt_tokens"], r["recorded_tokens"], pool.get(key(r), "has no such request"))))
                break
            mine = (r["prompt_sha256"], r["prompt_tokens"], r["recorded_tokens"])
            other = prompts.setdefault(key(r), (mine, where))
            if other[0] != mine:
                out.append(("prompt-differs", "%s turn %s: %s has %s tokens, %s has %s%s" % (
                    *key(r), where, mine[1], other[1], other[0][1], "" if mine[1] != other[0][1] else ", other sums")))
                break
    return out


def token_times(request):
    """Ticks from the sending to each token."""
    return [t for t, n in arrivals(request) for _ in range(n)]


def beside(coral, vllm):
    """vLLM's time over Coral's for the same requests, from the same token: over 1, Coral is faster. By the summed
    seconds (long answers carry it) and by the request (each counts alike); the two can say opposite things."""
    theirs = {key(r): r for r in vllm}
    start, pace, left_out = [], [], 0
    for r in coral:
        a, b = token_times(r), token_times(theirs[key(r)])
        k = max(first_packet(r), first_packet(theirs[key(r)]))
        n = min(len(a), len(b))
        if n < k:
            left_out += 1
            continue
        start.append((a[k - 1], b[k - 1]))
        if n > k and a[n - 1] > a[k - 1] and b[n - 1] > b[k - 1]:
            pace.append((a[n - 1] - a[k - 1], b[n - 1] - b[k - 1]))

    def ratios(pairs):
        if not pairs or min(min(p) for p in pairs) <= 0:
            return {"by_seconds": None, "by_request": None}
        return {"by_seconds": sum(b for _, b in pairs) / sum(a for a, _ in pairs),
                "by_request": math.exp(statistics.fmean(math.log(b / a) for a, b in pairs))}

    return {"first_token": ratios(start), "token": ratios(pace), "requests": len(start), "left_out": left_out}


def percentile(values, tenths):
    """As numpy.percentile takes it: between two ranks by the line between them."""
    if not values:
        return None
    v = sorted(values)
    low, over = divmod((len(v) - 1) * tenths, 10)
    return v[low] if not over else v[low] + (v[low + 1] - v[low]) * over / 10


def long_waits(requests):
    """The seconds to the first token of the requests that add over LONG tokens to their session."""
    before = {(r["session"], r["turn"] + 1): r["prompt_tokens"] for r in requests}
    return [arrivals(r)[0][0] / TICKS_S for r in requests if r["prompt_tokens"] - before.get(key(r), 0) > LONG]


def four(starts):
    """The bar's four metrics over all requests of these starts together, the time a token behind the first packet, and WAITS."""
    level = [edges(requests)[1] for requests in starts]
    every = [r for requests in starts for r in requests]
    tokens = [(arrivals(r)[-1][0] - arrivals(r)[0][0]) / (r["answer_tokens"] - 1) / TICKS_S for r in every if r["answer_tokens"] > 1]
    later = [t / n / TICKS_S for n, t in map(behind, every) if n]
    waits = [long_waits(requests) for requests in starts]
    return {"tokens_per_s": sum(r["answer_tokens"] for r in every) * TICKS_S / sum(b - a for a, b in level),
            "first_token_s_p50": percentile([arrivals(r)[0][0] / TICKS_S for r in every], 5),
            "token_s_p50": percentile(tokens, 5), "token_s_p90": percentile(tokens, 9),
            "behind_s_p50": percentile(later, 5), "behind_s_p90": percentile(later, 9),
            "first_token_s_mean": statistics.fmean(arrivals(r)[0][0] / TICKS_S for r in every),
            "long_first_token_s_mean": statistics.fmean(sum(waits, [])) if all(waits) else None,
            "long_first_token_s_max": statistics.fmean(map(max, waits)) if all(waits) else None,
            "level_s": statistics.fmean(b - a for a, b in level) / TICKS_S}


def bar(coral, vllm):
    """One level by the bar: each of Coral's starts beside all of vLLM's together. A start of vLLM's that was laid down twice counts once."""
    theirs = [q for i, q in enumerate(vllm) if q not in vllm[:i]]
    pooled, each = four(theirs), [four([q]) for q in theirs]
    starts = []
    for requests in coral:
        ours, over = four([requests]), {}
        for name in pooled:
            a, b = (ours[name], pooled[name]) if name == "tokens_per_s" else (pooled[name], ours[name])
            over[name] = a / b if a and b else None
        missed = [name for name, _ in BAR if over[name] is None or over[name] < 1]
        starts.append({"measured": ours, "over_vllm": over, "missed": missed, "passes": not missed})
    spans = {name: [f(v) for f in (min, max)] if None not in (v := [x[name] for x in each]) else [None, None] for name in pooled}
    return {"long_requests": len(long_waits(coral[0])), "vllm_starts": len(theirs), "vllm": pooled, "vllm_least_and_most": spans, "coral": starts}


def mean_of(starts):
    """The mean of the starts, number by number; None where a start has none."""
    return {name: None if None in (v := [s[name] for s in starts]) else statistics.fmean(v) for name in starts[0]}


def start_faults(loaded):
    """What all starts have to say alike, and what each server's starts have to say alike; and the head of the scores."""
    faults, head = [], {}
    for servers, fields in ((None, ("deployment", "model", "gpu_kind", "gpus", "pool_sha256")),
                            ("coral", ("version", "start_sha256", "build")),
                            ("vllm", ("version", "start_sha256"))):
        for field in fields:
            values = {}
            for (server, users, k), (start, _, _, _) in loaded.items():
                if servers in (None, server):
                    values.setdefault(start.get(field), "%s/c%d/start%d" % (server, users, k))
            if len(values) > 1 or None in values:
                faults.append(("start-differs", "%s: %s" % (field, "; ".join(
                    "%s has %s" % (where, value) for value, where in values.items()))))
            value = next(iter(values))
            if servers:
                head.setdefault(field, {})[servers] = value
            else:
                head[field] = value
    for (server, users, k), (start, summary, _, _) in loaded.items():
        where = "%s/c%d/start%d" % (server, users, k)
        if (start.get("side"), start.get("users"), start.get("start")) != (server, users, k):
            faults.append(("start-differs", "%s: its start.json is that of %s/c%s/start%s" % (
                where, start.get("side"), start.get("users"), start.get("start"))))
        for field, want in (("users", users), ("gpus", start.get("gpus")), ("pool_sha256", start.get("pool_sha256"))):
            if summary.get("whole") is True and summary.get(field) != want:
                faults.append(("summary-differs", "%s: %s is %s, by its folder and start.json %s" % (
                    where, field, summary.get(field), want)))
    head["dry_run"] = any(start.get("dry_run") for start, _, _, _ in loaded.values())
    head["note"] = next(start.get("note", "") for start, _, _, _ in loaded.values())  # the words of deployments/ for the figure
    rooms = {summary.get("context") for _, summary, _, _ in loaded.values()}
    if len(rooms) > 1:  # it is what every request says as max_tokens
        faults.append(("start-differs", "the client gave the servers other contexts: %s" % sorted(map(str, rooms))))
    return faults, head


def read(run, pool=None):
    """The scores of one deployment, or Refused."""
    found = find_starts(run)
    loaded = {at: load_start(folder) for at, folder in found.items()}
    faults = []
    for (server, users, k), (_, _, requests, _) in loaded.items():
        faults += request_faults("%s/c%d/start%d" % (server, users, k), requests, users)
    if faults:
        raise Refused(faults)
    faults, head = start_faults(loaded)
    faults += pool_faults(loaded, pool)
    if faults:
        raise Refused(faults)
    numbers = {}
    for at, (_, summary, requests, counters) in loaded.items():
        numbers[at] = measure(requests, head["gpus"], counters)
        faults += summary_faults("%s/c%d/start%d" % at, summary, requests, numbers[at])
    if faults:
        raise Refused(faults)
    levels = []
    for users in sorted({u for _, u, _ in found}):
        starts = sorted(k for s, u, k in found if (s, u) == ("coral", users))
        level = {"users": users}
        for server in SERVERS:
            each = [numbers[server, users, k] for k in starts]
            level[server] = {"starts": each, "mean": mean_of(each)}
        level["vllm_over_coral"] = [beside(loaded["coral", users, k][2], loaded["vllm", users, k][2]) for k in starts]
        level["bar"] = bar(*([loaded[server, users, k][2] for k in starts] for server in SERVERS))
        levels.append(level)
    return {"schema": SCHEMA, **head, "levels": levels}


# ---------------------------------------------------------------- the tables


def show(value, digits=1, scale=1):
    return "-" if value is None else "{:,.{}f}".format(value * scale, digits)


def ratio(value):
    """Three places, and as many more as a miss needs not to read as 1.000."""
    digits = 3
    while value is not None and value < 1 and digits < 9 and show(value, digits).startswith("1"):
        digits += 1
    return show(value, digits)


def bar_table(levels):
    """What the bar says, misses first: [(users, bar of the level)] as Markdown, a row a level and in each cell Coral's starts one behind the other."""
    words = dict(BAR)
    passed = [users for users, b in levels if all(x["passes"] for x in b["coral"])]
    missed = {}
    for users, b in levels:
        for name in words:
            values = [ratio(x["over_vllm"][name]) for x in b["coral"] if name in x["missed"]]
            if values:
                missed.setdefault(name, []).append("%s at %d" % (" and ".join(values), users))
    out = ["**%d of %d levels pass%s.** " % (len(passed), len(levels), " in every start" if any(len(b["coral"]) > 1 for _, b in levels) else ""),
           "Missed, by the number of users: %s.\n\n" % "; ".join("%s %s" % (words[n], ", ".join(v)) for n, v in missed.items()) if missed else "No metric is missed.\n\n",
           "| Users | the bar | %s | vLLM: starts; tokens a second; first token p50, s; time a token p50 and p90, ms |\n|---:|---|%s---|\n" % (
               " | ".join(words.values()), "---:|" * len(BAR))]
    for users, b in levels:
        spans = [("%s to %s" % (show(a, d, k), show(z, d, k)) if b["vllm_starts"] > 1 else show(a, d, k)) for (a, z), d, k in (
            (b["vllm_least_and_most"][name], 3 if name.startswith("first") else 1, 1e3 if name.startswith("token_s") else 1) for name in words)]
        cells = [", ".join(("**%s**" if name in x["missed"] else "%s") % ratio(x["over_vllm"][name]) for x in b["coral"]) for name in words]
        of, bad = len(b["coral"]), sum(not x["passes"] for x in b["coral"])
        verdict = "passes" if not bad else "**misses**" if bad == of else "**misses in %d of %d starts**" % (bad, of)
        out.append("| %d | %s | %s | %d; %s |\n" % (users, verdict, " | ".join(cells), b["vllm_starts"], "; ".join(spans)))
    parted = []
    for users, b in levels:
        for judged, other, said in BESIDE:
            pairs = [(x["over_vllm"][judged], x["over_vllm"][other]) for x in b["coral"]]
            if any(None in p or abs(p[1] / p[0] - 1) > 0.01 for p in pairs):
                parted.append("%s at %d: %s" % (said, users, ", ".join(show(p[1], 3) for p in pairs)))
    if parted:
        out.append("\nThe time a token behind the first packet alone, which judges nothing, where it parts from the table by over 1 %%: %s.\n" % "; ".join(parted))
    return "".join(out)


def waits_table(levels):
    """WAITS, a row a level: vLLM's value, and vLLM's over that of each of Coral's starts; what is under 1 is bold."""
    out = ["| Users | long requests | %s |\n|---:|---:|%s\n" % (" | ".join(words for _, words in WAITS), "---:|" * len(WAITS))]
    for users, b in levels:
        cells = ["%s s; %s" % (show(b["vllm"][name], 2), ", ".join(
            ("**%s**" if x["over_vllm"][name] and x["over_vllm"][name] < 1 else "%s") % ratio(x["over_vllm"][name]) for x in b["coral"])) for name, _ in WAITS]
        out.append("| %d | %d | %s |\n" % (users, b["long_requests"], " | ".join(cells)))
    return "".join(out)


def tables(r):
    out = ["# %s: %s on %s, %d GPU%s\n" % (r["deployment"], r["model"], r["gpu_kind"], r["gpus"],
                                          "" if r["gpus"] == 1 else "s"),
           "\nDRY RUN: stand-in servers, no number here says anything of a model or a GPU.\n" if r["dry_run"] else "",
           "\nCoral here is a verified build, %s.\n" % r["version"]["coral"] if r["build"]["coral"] == VERIFIED else
           "\n**Coral here is an unverified test build** (%s, %s): no proof covers it.\n" % (
               r["build"]["coral"], r["version"]["coral"]),
           "\nThe mean of %d starts a server. Tokens a second for one user: the tokens behind the first packet over "
           "the seconds they took. Tokens a second a GPU: while all users were busy; the whole level beside it.\n"
           % len(r["levels"][0]["coral"]["starts"]),
           "\n| Users | Server | tok/s, one user | time a token, ms, median / 99th of 100 | first token, s, mean / median / 99th of 100 | "
           "answer tok/s a GPU | computed prompt tok/s a GPU, whole level | all tok/s a GPU | whole level, answer tok/s a GPU | all busy, s of the level's s | "
           "answer tokens | ended sooner than recorded | prompt tokens cached |\n" + "|---:|---|" + "---:|" * 11 + "\n"]
    for level in r["levels"]:
        for server in SERVERS:
            m = level[server]["mean"]
            cached = None if m["cached_tokens"] is None else 100 * m["cached_tokens"] / m["prompt_tokens"]
            out.append("| %d | %s | %s | %s / %s | %s / %s / %s | %s | %s | %s | %s | %s of %s | %s | %s of %s | %s |\n" % (
                level["users"], {"coral": "Coral", "vllm": "vLLM"}[server], show(m["user_tokens_per_s"]),
                show(m["token_s_median"], 2, 1e3), show(m["token_s_p99"], 2, 1e3), show(m["first_token_s_mean"], 3),
                show(m["first_token_s_median"], 3), show(m["first_token_s_p99"], 3), show(m["window_gpu_answer_tokens_per_s"]),
                show(m["level_gpu_computed_prompt_tokens_per_s"], 0),
                show(m["window_gpu_tokens_per_s"]), show(m["level_gpu_answer_tokens_per_s"]), show(m["window_s"], 0),
                show(m["level_s"], 0), show(m["answer_tokens"], 0), show(m["ended_sooner"], 0),
                show(m["requests"], 0), "-" if cached is None else show(cached) + " %"))
    out.append("\n## The bar (docs/development.md#the-performance-bar): each of the four at 1.00 or more, over 1 Coral is ahead\n\n"
               + bar_table([(level["users"], level["bar"]) for level in r["levels"]]))
    out.append("\n## The waits that the bar does not see (told, no verdict): vLLM's seconds; vLLM's over Coral's, under 1 Coral waits longer\n\n"
               "Long: over %s new tokens. A change of the order of requests is judged by these with `lib/harm.py`.\n\n" % show(LONG, 0)
               + waits_table([(level["users"], level["bar"]) for level in r["levels"]]))
    out.append("\n## vLLM's time over Coral's, the same requests from the same token (over 1: Coral is faster)\n\n"
               "Each start apart. By seconds: the summed times. By request: every request counts alike.\n\n"
               "| Users | start | time a token, by seconds | by request | first token, by seconds | by request | "
               "requests compared | left out |\n|" + "---:|" * 8 + "\n")
    for level in r["levels"]:
        for k, b in enumerate(level["vllm_over_coral"], 1):
            out.append("| %d | %d | %s | %s | %s | %s | %d | %d |\n" % (
                level["users"], k, show(b["token"]["by_seconds"], 3), show(b["token"]["by_request"], 3),
                show(b["first_token"]["by_seconds"], 3), show(b["first_token"]["by_request"], 3), b["requests"],
                b["left_out"]))
    return "".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="OUT/<deployment>")
    ap.add_argument("--pool", help="the pool's file, held against its pinned sum: every request of it has to be there")
    args = ap.parse_args(argv)
    for name in ("scores.json", "scores.md", "accuracy.json"):  # of an earlier call: a refused run has none
        if os.path.exists(os.path.join(args.run, name)):
            os.remove(os.path.join(args.run, name))
    try:
        scores = read(args.run, read_pool(args.pool) if args.pool else None)
    except Refused as e:
        for condition, words in e.faults:
            print("REFUSED %s: %s" % (condition, words))
        return 1
    with open(os.path.join(args.run, "scores.json"), "w") as f:
        json.dump(scores, f, indent=1)
        f.write("\n")
    with open(os.path.join(args.run, "scores.md"), "w") as f:
        f.write(tables(scores))
    print("scored %d starts at %d levels" % (
        2 * sum(len(x["coral"]["starts"]) for x in scores["levels"]), len(scores["levels"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
