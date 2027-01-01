#!/usr/bin/env python3
"""Asks a running server (`coral serve`) for the words of a model's reference, over HTTP. Python's own library alone. One script for every model; nobody edits a copy.

ask.py http://127.0.0.1:8080 <reference.json> [--only one,all,long,limit]
  one    the first three prompts, one after the other
  all    every prompt of the reference at once
  long   each prompt of the reference with over 512 tokens, alone: it takes more than one step. A reference without one: a made-up prompt is asked and printed as NOT JUDGED, and counts for nothing
  limit  a request of one token more than the 8,192 that a request may have, which has to be refused
Right: every word is the reference's, or at the first other word the reference led by 0.5 at most (rounding may do that).
The last line says how many were asked of how many the parts ask for. rc 0: all of them, at least one, and none wrong. rc 1: a wrong one, one without a whole answer, or none asked. rc 2: a wrong command line.
"""
import argparse, concurrent.futures, json, sys, time, urllib.error, urllib.request

LEAD = 0.5  # how far the reference may lead at the first other word: about the 99 % point of how far a lead moves between two right runs (../llama_step.py spread)
PARTS = ("one", "all", "long", "limit")
STEP = 512  # the longest piece of a prompt that one step takes


class NoReply(Exception):
    pass


def post(url, body, limit=900):
    req = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=limit) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise NoReply(f"no reply: {e}") from e


def words(url, ids, n):
    start = time.time()
    code, r = post(url, {"prompt": ids, "max_tokens": n, "temperature": 0, "ignore_eos": True, "return_token_ids": True})
    if code != 200:
        raise NoReply(f"HTTP {code}: {str(r)[:300]}")
    c = (r.get("choices") or [{}])[0] if isinstance(r, dict) else {}
    if c.get("prompt_token_ids") != ids or len(c.get("token_ids") or []) != n:
        raise NoReply(f"not {n} words of this prompt: {str(r)[:300]}")
    return c["token_ids"], c.get("text", ""), time.time() - start


def judge(ref, ours):
    """(passes, the words before the first other one, what to say of it)"""
    equal = next((i for i, (a, b) in enumerate(zip(ref["words"], ours)) if a != b), len(ours))
    if equal == len(ours):
        return True, equal, "all equal"
    lead, next_best = ref["ahead_by"][equal], ref["next_best"][equal] == ours[equal]
    return lead <= LEAD, equal, f"word {equal} is {ours[equal]}, not {ref['words'][equal]}, which led by {lead}; ours is {'' if next_best else 'NOT '}its next best"


def whole(ref):
    """Whether a row of the reference can judge an answer."""
    return bool(ref.get("ids")) and bool(ref.get("words")) and len(ref["words"]) == len(ref.get("ahead_by", [])) == len(ref.get("next_best", []))


class Count:
    """What the parts ask for, what was asked and answered whole, and what of it is wrong."""

    def __init__(self):
        self.due = self.asked = self.wrong = 0
        self.unjudged = []

    def tell(self, what, ok, says):
        self.asked += 1
        self.wrong += not ok
        print(f"{'right' if ok else 'WRONG'} {what}: {says}", flush=True)

    def words(self, what, ref, got):
        ours, text, took = got
        ok, equal, why = judge(ref, ours)
        self.tell(what, ok, f"{equal} of {len(ours)} words equal, {why}; {took:.2f} s: {text[:70]!r}")


def ask(url, refs, parts, count):
    long = [r for r in refs if len(r["ids"]) > STEP]
    count.due = 3 * ("one" in parts) + len(refs) * ("all" in parts) + len(long) * ("long" in parts) + ("limit" in parts)
    if not refs:
        raise NoReply("the reference has no prompt")
    if "one" in parts:
        for i, ref in enumerate(refs[:3]):
            count.words(f"one {i}", ref, words(url, ref["ids"], len(ref["words"])))
    if "all" in parts:
        with concurrent.futures.ThreadPoolExecutor(len(refs)) as pool:
            for i, (ref, got) in enumerate(zip(refs, pool.map(lambda r: words(url, r["ids"], len(r["words"])), refs))):
                count.words(f"all {i}, {len(refs)} at once", ref, got)
    if "long" in parts:
        for ref in long:
            count.words(f"long, {len(ref['ids'])} tokens", ref, words(url, ref["ids"], len(ref["words"])))
        if not long:
            fill = [t for ref in refs for t in ref["ids"][1:] + ref["words"]]
            ids = refs[0]["ids"][:1] + (fill * (1200 // max(1, len(fill)) + 1))[:1200] + refs[-1]["ids"][1:]
            _, text, took = words(url, ids, 16)
            count.unjudged.append("long")
            print(f"NOT JUDGED long: the reference has no words of a prompt over {STEP} tokens; {len(ids)} tokens, {took:.2f} s: {text[:80]!r}", flush=True)
    if "limit" in parts:
        code, r = post(url, {"prompt": (refs[0]["ids"] * 8192)[:8192], "max_tokens": 1, "temperature": 0})
        count.tell("limit", 400 <= code < 500, f"a request of 8,193 tokens gets HTTP {code}: {str(r)[:160]}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("url"), a.add_argument("reference")
    a.add_argument("--only", default=",".join(PARTS))
    a = a.parse_args()
    parts = a.only.split(",")
    unknown = [p for p in parts if p not in PARTS]
    if unknown:
        print(f"no part is called {', '.join(map(repr, unknown))}: there are {', '.join(PARTS)}; NOTHING was asked", file=sys.stderr)
        return 2
    with open(a.reference) as f:
        refs = json.load(f)
    count = Count()
    try:
        bad = [i for i, r in enumerate(refs) if not whole(r)]
        if bad:
            raise NoReply(f"the reference's prompts {bad} have no words to judge by")
        ask(a.url, refs, parts, count)
    except NoReply as e:
        print(f"STOPPED: {e}", flush=True)
    ok = count.asked == count.due > 0 and not count.wrong
    left = f"; not judged, and not counted: {', '.join(count.unjudged)}" if count.unjudged else ""
    print(f"{'PASS' if ok else 'FAIL'}: {count.asked} of {count.due} asked, {count.wrong} wrong{left}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
