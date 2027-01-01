#!/usr/bin/env python3
"""load.py URL REFERENCE [--at-once 1,8,32,64] [--words 128] [--prompt 200] [--rounds 3] [--kept]   words a second under a steady load.
For each number: so many clients, each sends its next request when its answer is whole, `rounds` each. The prompts are the reference's words cut anew, each with a
beginning of its own, drawn anew in each call (--draw N: again the same), so that no kept page helps (--kept: all with one beginning). Words a second are counted between the first moment that all clients write and the last one, and over all.
rc 0: every request came back with all its words. It judges no word: ask.py and the judge do."""
import argparse, json, random, statistics, threading, time, urllib.request

a = argparse.ArgumentParser()
a.add_argument("url"), a.add_argument("reference"), a.add_argument("--at-once", default="1,8,32,64"), a.add_argument("--words", type=int, default=128)
a.add_argument("--prompt", type=int, default=200), a.add_argument("--rounds", type=int, default=3), a.add_argument("--kept", action="store_true"), a.add_argument("--draw", type=int, default=time.time_ns())
a = a.parse_args()
refs = json.load(open(a.reference))
fill, first, draw = [t for r in refs for t in r["ids"][1:] + r["words"]], refs[0]["ids"][:1], random.Random(a.draw)


def ask(ids, out):
    body = {"prompt": ids, "max_tokens": a.words, "temperature": 0, "ignore_eos": True, "stream": True, "return_token_ids": True}
    start, at = time.perf_counter(), []
    try:
        with urllib.request.urlopen(urllib.request.Request(a.url + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600) as r:
            for line in r:
                if line.startswith(b"data: {"):
                    n = sum(len(c.get("token_ids") or []) for c in json.loads(line[6:]).get("choices", []))
                    at += [time.perf_counter()] * n
    except (OSError, ValueError) as e:
        print(f"NO ANSWER: {e}", flush=True)
    out.append((start, at))


bad = asked = 0
for n in map(int, a.at_once.split(",")):
    got = [[] for _ in range(n)]
    long = fill * (a.prompt // len(fill) + 2)  # enough for any place to begin at
    prompts = [[first + (long[:a.prompt - 1] if a.kept else draw.sample(fill, 8) + long[(k := draw.randrange(len(fill))):k + a.prompt - 9]) for _ in range(a.rounds)] for _ in range(n)]
    assert all(len(p) == a.prompt for g in prompts for p in g)
    threads = [threading.Thread(target=lambda i=i: [ask(p, got[i]) for p in prompts[i]]) for i in range(n)]
    t0 = time.perf_counter()
    [t.start() for t in threads], [t.join() for t in threads]
    took, rows = time.perf_counter() - t0, [r for g in got for r in g]
    whole = [r for r in rows if len(r[1]) == a.words]
    asked, bad = asked + len(rows), bad + len(rows) - len(whole)
    if not whole:
        print(f"{n} at once: 0 of {len(rows)} whole", flush=True)
        continue
    lo, hi = max(g[0][1][0] for g in got if g[0][1]), min(g[-1][1][-1] for g in got if g[-1][1])
    mid = sum(lo < t <= hi for _, at in rows for t in at)
    gaps = sorted(y - x for _, at in whole for x, y in zip(at, at[1:]))
    firsts = sorted(at[0] - s for s, at in whole)
    print(f"{n} at once: {len(whole)} of {len(rows)} answers whole; {mid / (hi - lo) if hi > lo else 0:.1f} words a second while all write ({hi - lo:.1f} s), {len(whole) * a.words / took:.1f} over all; "
          f"a later word: median {statistics.median(gaps) * 1e3:.1f} ms, 9 of 10 under {gaps[int(.9 * len(gaps))] * 1e3:.1f}, longest {gaps[-1] * 1e3:.0f}; first word: median {statistics.median(firsts) * 1e3:.0f} ms, longest {firsts[-1] * 1e3:.0f}", flush=True)
print(f"LOAD {asked - bad} of {asked} answers whole, prompts of {a.prompt} tokens, {a.words} words each")
raise SystemExit(bool(bad or not asked))
