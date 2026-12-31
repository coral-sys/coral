#!/usr/bin/env python3
"""harm.py NEW MAIN: does a change of the order in which requests are read make somebody wait who did not wait before?

NEW and MAIN are two runs, OUT/<deployment>, each scored by score.py and found again by second_score.py: the build with the
change, and main's without it, on the same load. The bar's medians and p90 do not answer this: an order that lets the long
prompts stand can raise all four, for most requests are short.

At every level that both runs played, the mean of NEW's starts (of the logarithms) is held against MAIN's and vLLM's:
  the first token's mean, all requests          5 %
  the same, the long requests alone             6 %; not judged under 10 of them
  the longest wait among the long requests      5 %; not judged under 10 of them, nor where MAIN has one start:
                                                one request makes it, and it alone moves by half from start to start
  the level's seconds                           3 %
NO: NEW is over BOTH by more than these, or by more than MAIN's own starts lie apart where that is more. Over one of the
two is told by its name. Play it where nobody pauses as well as where users do: a crowd that never goes away is the
load on which an order does harm. This program reads the harness's runs, and in those nobody pauses.

Exit 0: no harm; 1: NO at some level; 2: nothing was compared, as when a run is not there or was scored in an older form. Python 3 standard library only.
"""

import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score  # noqa: E402

FEWEST_LONG = 10
MARKS = (("first_token_s_mean", "first token, mean", 0.05), ("long_first_token_s_mean", "the same, long requests", 0.06),
         ("long_first_token_s_max", "longest wait, long requests", 0.05), ("level_s", "the level's seconds", 0.03))


def middle(values):
    return math.exp(statistics.fmean(map(math.log, values)))


def judge(new, main):
    """One level's two bars, NEW's and MAIN's: [(verdict, words, NEW's seconds, MAIN's, vLLM's, what is allowed)]"""
    out = []
    for name, words, least in MARKS:
        ours, before, vllm = [x["measured"][name] for x in new["coral"]], [x["measured"][name] for x in main["coral"]], new["vllm"][name]
        if None in (*ours, *before, vllm):
            out.append(("none", words, None, None, None, None))
            continue
        allowed = max(least, max(before) / min(before) - 1)
        over = [who for who, seconds in (("main", middle(before)), ("vLLM", vllm)) if middle(ours) > seconds * (1 + allowed)]
        judged = (name != "long_first_token_s_max" or len(before) > 1) and (not name.startswith("long") or new["long_requests"] >= FEWEST_LONG)
        verdict = "told" if not judged else "**NO**" if len(over) == 2 else "over " + over[0] if over else "fine"
        out.append((verdict, words, middle(ours), middle(before), vllm, allowed))
    return out


def main(args):
    if len(args) != 2:
        print(__doc__)
        return 2
    runs = []
    for run in args:
        try:
            with open(os.path.join(run, "scores.json")) as f:
                runs.append(json.load(f))
        except (OSError, ValueError) as e:
            print("NOT COMPARED: %s has no scores that can be read: %s" % (run, e))
            return 2
        if runs[-1].get("schema") != score.SCHEMA:
            print("NOT COMPARED: %s holds scores of the form %s, asked is %s: score it anew" % (run, runs[-1].get("schema"), score.SCHEMA))
            return 2
    new, before = runs
    if any(new[k] != before[k] for k in ("deployment", "model", "gpu_kind", "gpus", "pool_sha256")):
        print("NOT COMPARED: the two runs are not of one deployment, load and kind of GPU")
        return 2
    levels = {x["users"]: x["bar"] for x in before["levels"]}
    both = [(x["users"], judge(x["bar"], levels[x["users"]])) for x in new["levels"] if x["users"] in levels]
    if not both:
        print("NOT COMPARED: no level was played by both")
        return 2
    bad = ["%s at %d" % (words, users) for users, rows in both for verdict, words, *_ in rows if verdict == "**NO**"]
    few = [str(x["users"]) for x in new["levels"] if x["users"] in levels and x["bar"]["long_requests"] < FEWEST_LONG]
    unasked = "; long requests **not judged** at %s, under %d of them" % (", ".join(few), FEWEST_LONG) if few else ""
    print("%s%s.\n\n| Users | what | verdict | new, s | main, s | vLLM, s | allowed |\n|---:|---|---|---:|---:|---:|---:|" % (
        "**HARM:** " + "; ".join(bad) if bad else "**No harm** at %s users" % ", ".join(str(users) for users, _ in both), unasked))
    for users, rows in both:
        for verdict, words, *seconds, allowed in rows:
            print("| %d | %s | %s | %s | %s |" % (users, words, verdict, " | ".join("-" if x is None else "%.2f" % x for x in seconds),
                                                "-" if allowed is None else "%.0f %%" % (100 * allowed)))
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
