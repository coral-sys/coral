#!/usr/bin/env python3
"""second_score.py RUN: every number of RUN/scores.json once more, from the starts' own files. RUN is OUT/<deployment>.

It imports nothing from this folder. Where score.py adds floating numbers request by request, this file keeps exact
fractions and walks once through all events in the order of time. Exit 0: every number is found again; 1: READERS
DIFFER, with the first of them, or the scores hold another set of starts than the folder; 2: a wrong call.
Python 3 standard library only.
"""

import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from statistics import geometric_mean, median


def counted(path):
    """A page of counters: {(name, labels): value}."""
    page = {}
    with open(path) as f:
        for line in f:
            if line[:1] in "#\n":
                continue
            name, value = line.rsplit(None, 1)
            name, _, labels = name.partition("{")
            page[name, labels] = Fraction(value)
    return page


def cache_hits(folder):
    before, after = counted(folder + "/metrics.0"), counted(folder + "/metrics.1")

    def rise(name, label=""):
        rows = [k for k in after if k[0] == name and label in k[1]]
        return sum(after[k] - before.get(k, 0) for k in rows) if rows else None

    if rise("coral:prompt_tokens") is not None:
        return rise("coral:prompt_tokens_cached")
    asked = rise("vllm:prompt_tokens_total")
    computed = rise("vllm:prompt_tokens_by_source_total", 'source="local_compute"')
    return asked - computed if asked is not None and computed is not None else None


def recount(folder, gpus):
    """Every number of one start."""
    rows = lines(folder)

    # One list of events: (time, what comes first at one instant, what, user, answer tokens, prompt tokens).
    events = []
    for row in rows:
        events.append((Fraction(row["sent"]), 0, "asks", row["user"], 0, 0))
        prompt = row["prompt_tokens"]
        for ms, tokens in row["packets"]:
            events.append((Fraction(row["sent"]) + Fraction(ms) / 1000, 1, "answers", row["user"], tokens, prompt))
            prompt = 0
    events.sort(key=lambda e: e[:2])

    # All users are busy from the instant at which the last of them has asked until one of them has its last packet.
    remaining = {}
    for event in events:
        remaining[event[3]] = remaining.get(event[3], 0) + 1
    waiting = set(remaining)
    opened = closed = None
    window = [0, 0]
    for time, _, what, user, answer, prompt in events:
        remaining[user] -= 1
        if what == "asks":
            waiting.discard(user)
            if opened is None and not waiting:
                opened = time
        elif opened is not None and (closed is None or time == closed):
            window[0] += answer
            window[1] += prompt
        if closed is None and remaining[user] == 0:
            closed = time
    level = events[-1][0] - events[0][0]

    tails, heads, waits, whole = [], [], [], []
    for row in rows:
        arrivals = []
        for ms, tokens in row["packets"]:
            arrivals += [Fraction(ms) / 1000] * tokens
        tail = [t for t in arrivals if t - arrivals[0] > Fraction(2, 1000)]
        heads.append(len(arrivals) - len(tail))
        waits.append(arrivals[0])
        whole.append(arrivals[-1])
        if tail:
            tails.append((tail[-1] - arrivals[0], len(tail)))

    out = {}
    for name, values in (("token_s", [s / n for s, n in tails]), ("first_token_s", waits), ("request_s", whole)):
        ranked = sorted(values)
        out[name + "_mean"] = sum(ranked) / len(ranked) if ranked else None
        out[name + "_median"] = median(ranked) if ranked else None
        # The smallest value that at least 99 of 100 do not pass.
        out[name + "_p99"] = next((v for i, v in enumerate(ranked, 1) if 100 * i >= 99 * len(ranked)), None)

    prompts = sum(row["prompt_tokens"] for row in rows)
    answers = sum(tokens for row in rows for _, tokens in row["packets"])
    for name, seconds, answer, prompt in (("window", closed - opened if opened is not None else 0, *window),
                                          ("level", level, answers, prompts)):
        some = seconds > 0
        out[name + "_s"] = seconds if some else None
        out[name + "_answer_tokens"] = answer if some else None
        out[name + "_prompt_tokens"] = prompt if some else None
        out[name + "_gpu_answer_tokens_per_s"] = answer / Fraction(seconds) / gpus if some else None
        out[name + "_gpu_tokens_per_s"] = (answer + prompt) / Fraction(seconds) / gpus if some else None
    hits = cache_hits(folder)
    computed = None if hits is None else prompts - hits
    out.update({
        "requests": len(rows),
        "sessions": len(set(row["session"] for row in rows)),
        "prompt_tokens": prompts,
        "cached_tokens": hits,
        "answer_tokens": answers,
        "recorded_answer_tokens": sum(row["recorded_tokens"] for row in rows),
        "ended_sooner": len([1 for row in rows if sum(n for _, n in row["packets"]) != row["recorded_tokens"]]),
        "repeated_token_share": Fraction(sum(row["repeated_tokens"] for row in rows), answers),
        "first_packet_tokens_mean": Fraction(sum(heads), len(heads)),
        "requests_not_timed": len(rows) - len(tails),
        "user_tokens_per_s": sum(n for _, n in tails) / sum(s for s, _ in tails) if tails else None,
        "computed_prompt_tokens": computed,
        "computed_prompt_tokens_an_answer_token": None if computed is None else Fraction(computed) / answers,
        "level_gpu_computed_prompt_tokens_per_s": None if computed is None else Fraction(computed) / level / gpus,
        "busy_share": max(0, closed - opened) / level if opened is not None else 0,
    })
    return out


def compared(rows, vllm):
    """vLLM's time over Coral's from the same token to the same token."""
    def arrivals(row):
        flat = [Fraction(ms) for ms, tokens in row["packets"] for _ in range(tokens)]
        return flat, sum(t <= flat[0] + 2 for t in flat)

    others = {(row["session"], row["turn"]): arrivals(row) for row in vllm}
    waits, tails, left_out = [], [], 0
    for row in rows:
        (a, head_a), (b, head_b) = arrivals(row), others[row["session"], row["turn"]]
        head, common = max(head_a, head_b), min(len(a), len(b))
        if common < head:
            left_out += 1
            continue
        waits.append((a[head - 1], b[head - 1]))
        tail = a[common - 1] - a[head - 1], b[common - 1] - b[head - 1]
        if min(tail) > 0:
            tails.append(tail)
    out = {"requests": len(waits), "left_out": left_out}
    for name, pairs in (("first_token", waits), ("token", tails)):
        ours, theirs = (sum(p[i] for p in pairs) for i in (0, 1))
        good = pairs and all(x > 0 for p in pairs for x in p)
        out[name + ".by_seconds"] = theirs / ours if good else None
        out[name + ".by_request"] = geometric_mean([float(y / x) for x, y in pairs]) if good else None
    return out


def by_the_bar(ours, theirs):
    """The bar of docs/development.md#the-performance-bar, flat: each of our starts' files beside all of theirs together."""
    def part_way(values, share):
        """The value that this share of the way from the least to the greatest, counted by places, comes to."""
        ranked, place = sorted(values), share * (len(values) - 1)
        if not ranked:
            return None
        below = int(place)
        return ranked[below] + (place - below) * (ranked[min(below + 1, len(ranked) - 1)] - ranked[below])

    def read(folders):
        tokens = seconds = 0
        waits, paces, behind, long_, longest = [], [], [], [], []
        for folder in folders:
            rows = lines(folder)
            sessions = {}
            for row in rows:
                sessions.setdefault(row["session"], []).append((row["turn"], row["prompt_tokens"], Fraction(row["packets"][0][0]) / 1000))
            slow = []
            for turns in sessions.values():  # what a question adds to its session
                known_tokens = 0
                for _, prompt, wait in sorted(turns):
                    if prompt > known_tokens + 8192:
                        slow.append(wait)
                    known_tokens = prompt
            long_ += slow
            longest.append(max(slow, default=None))
            tokens += sum(row["answer_tokens"] for row in rows)
            ends = [Fraction(row["sent"]) + Fraction(row["packets"][-1][0]) / 1000 for row in rows]
            seconds += max(ends) - min(Fraction(row["sent"]) for row in rows)
            for row in rows:
                begin, end = (Fraction(row["packets"][i][0]) / 1000 for i in (0, -1))
                late = sum(n for ms, n in row["packets"] if Fraction(ms) / 1000 - begin > Fraction(2, 1000))
                waits.append(begin)
                if late:
                    behind.append((end - begin) / late)
                if row["answer_tokens"] > 1:
                    paces.append((end - begin) / (row["answer_tokens"] - 1))
        apart = None in longest
        return {"first_token_s_mean": sum(waits) / len(waits), "level_s": seconds / len(folders),
                "long_first_token_s_mean": None if apart else sum(long_) / len(long_),
                "long_first_token_s_max": None if apart else sum(longest) / len(longest), "long": len(long_),
                "tokens_per_s": Fraction(tokens) / seconds, "first_token_s_p50": part_way(waits, Fraction(1, 2)),
                **{"%s_p%d" % (name, share): part_way(values, Fraction(share, 100)) for name, values in (("token_s", paces), ("behind_s", behind)) for share in (50, 90)}}

    known = {}
    for folder in theirs:  # one that was copied is one start
        with open(folder + "/requests.jsonl", "rb") as f:
            known.setdefault(f.read(), folder)
    all_, each = read(known.values()), [read([folder]) for folder in known.values()]
    for x in (all_, *each):
        del x["long"]
    out = {"vllm_starts": len(known), **{"vllm." + k: v for k, v in all_.items()}}
    for k in all_:
        values = [x[k] for x in each]
        out["least." + k], out["most." + k] = (None, None) if None in values else (min(values), max(values))
    for i, folder in enumerate(ours):
        mine = read([folder])
        out.setdefault("long_requests", mine.pop("long"))
        mine.pop("long", None)
        out.update({"measured.%d.%s" % (i, k): v for k, v in mine.items()})
        ratios = {k: None if None in (v, all_[k]) or not v or not all_[k] else v / all_[k] if k == "tokens_per_s" else all_[k] / v for k, v in mine.items()}
        out.update({"coral.%d.%s" % (i, k): v for k, v in ratios.items()})
        out["coral.%d.passes" % i] = all(ratios[k] is not None and ratios[k] >= 1 for k in ("tokens_per_s", "first_token_s_p50", "token_s_p50", "token_s_p90"))
    return out


def lines(folder):
    with open(folder + "/requests.jsonl") as f:
        return [json.loads(line, parse_float=Fraction) for line in f if line.strip()]


def main(run):
    with open(run + "/scores.json") as f:
        scores = json.load(f)
    faults, checked, seen = [], 0, set()

    def hold(where, mine, theirs):
        nonlocal checked
        for name in sorted(set(mine) | set(theirs)):
            a, b = mine.get(name, "nothing"), theirs.get(name, "nothing")
            same = a == b if None in (a, b) or "nothing" in (a, b) else abs(a - b) <= Fraction(1, 10**9) * abs(a)
            checked += 1
            if not same:
                faults.append("%s: %s is %s in scores.json, %s here" % (
                    where, name, b, float(a) if isinstance(a, Fraction) else a))

    # Every start by itself, a few at a time.
    names = ["%s/c%d/start%d" % (server, level["users"], k) for level in scores["levels"] for server in ("coral", "vllm")
             for k in range(1, len(level[server]["starts"]) + 1)]
    with ProcessPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        counted_again = dict(zip(names, pool.map(recount, ["%s/%s" % (run, n) for n in names], [scores["gpus"]] * len(names))))

    for level in scores["levels"]:
        users = level["users"]
        for server in ("coral", "vllm"):
            again = []
            for k, theirs in enumerate(level[server]["starts"], 1):
                where = "%s/c%d/start%d" % (server, users, k)
                seen.add(where)
                again.append(counted_again[where])
                hold(where, again[-1], theirs)
            means = {name: None if any(x[name] is None for x in again) else Fraction(sum(
                Fraction(x[name]) for x in again), len(again)) for name in again[0]}
            hold("%s/c%d, the mean" % (server, users), means, level[server]["mean"])
        theirs = level["bar"]
        flat = {"long_requests": theirs["long_requests"], "vllm_starts": theirs["vllm_starts"], **{"vllm." + k: v for k, v in theirs["vllm"].items()}}
        for k, span in theirs["vllm_least_and_most"].items():
            flat["least." + k], flat["most." + k] = span
        for i, x in enumerate(theirs["coral"]):
            flat.update({"measured.%d.%s" % (i, k): v for k, v in x["measured"].items()})
            flat.update({"coral.%d.%s" % (i, k): v for k, v in x["over_vllm"].items()}, **{"coral.%d.passes" % i: x["passes"]})
        hold("c%d, the bar" % users, by_the_bar(*(["%s/%s/c%d/start%d" % (run, server, users, k + 1) for k in range(len(level[server]["starts"]))]
                                                 for server in ("coral", "vllm"))), flat)
        for k, theirs in enumerate(level["vllm_over_coral"], 1):
            flat = {name: v for name, v in theirs.items() if not isinstance(v, dict)}
            flat.update({"%s.%s" % (n, m): v for n, d in theirs.items() if isinstance(d, dict) for m, v in d.items()})
            hold("c%d/start%d, vLLM over Coral" % (users, k), compared(
                *(lines("%s/%s/c%d/start%d" % (run, server, users, k)) for server in ("coral", "vllm"))), flat)
    there = {os.path.relpath(p, run) for p in glob.glob(run + "/*/c*/start[0-9]*") if p.rsplit("start", 1)[1].isdigit()}
    if there != seen:
        faults.append("scores.json has %d starts, the folder %d: %s" % (len(seen), len(there), sorted(there ^ seen)[0]))
    if faults:
        print("READERS DIFFER in %d of %d numbers" % (len(faults), checked))
        for fault in faults[:20]:
            print("  " + fault)
        return 1
    print("second reader: %d numbers of %d starts found again" % (checked, len(seen)))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1].rstrip("/")))
