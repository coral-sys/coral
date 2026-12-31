#!/usr/bin/env python3
"""words.py WORDS.json: asks the server at LIVE_AT the reference requests, one at a time in the file's order, and compares every token.

Greedy, 32 requests. It has to be the first client of a fresh server: a page of the prefix cache that another request wrote
differs by rounding and can turn a tie. The tokens are one GPU's, of the plans and kernels at the time the file was made: a
change of either may need a new file, so a differing token is first a question to the file. Exit 1 at one differing token.

A request with `varies_from` K gave other tokens in two starts of one commit from token K on (with draft tokens a token can be read in a step of another size,
which rounds differently): its tokens before K are compared, and the number of tokens that came. What came behind K is printed and is no fault.

The names `words.py`, `words` and `REFWORDS` stay: recorded logs and files hold them."""
import http.client
import json
import os
import sys
import time


def ask(at, body):
    host, port = at.rsplit(":", 1)
    c = http.client.HTTPConnection(host, int(port), timeout=60)
    c.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    a = c.getresponse()
    text = a.read()
    c.close()
    return json.loads(text)["choices"][0]["token_ids"] if a.status == 200 else f"{a.status} {text[:200]!r}"


def differ(came, want, varies_from=None):
    """What is wrong with an answer, in words; None when nothing is. From token `varies_from` on only the number of tokens counts."""
    if isinstance(came, list) and varies_from is not None and len(came) == len(want):
        came, want = came[:varies_from], want[:varies_from]
    if came == want:
        return None
    if not isinstance(came, list):
        return f"no answer: {came}"
    at = next((k for k, (x, y) in enumerate(zip(came, want)) if x != y), None)
    if at is None:
        return f"{len(came)} tokens came, not {len(want)}"
    return f"token {at} is {came[at]}, the list has {want[at]}"


def main(path):
    requests = json.load(open(path))["requests"]
    wrong, begin = 0, time.time()
    for i, r in enumerate(requests):
        body = {"prompt": r["prompt"], "max_tokens": len(r["words"]), "temperature": 0, "return_token_ids": True, "ignore_eos": True}
        came = ask(os.environ["LIVE_AT"], body)
        why = differ(came, r["words"], r.get("varies_from"))
        if why:
            wrong += 1
            print(f"WRONG: request {i} of {len(r['prompt'])} tokens: {why}", flush=True)
        elif came != r["words"]:
            print(f"VARIES: request {i} of {len(r['prompt'])} tokens: {differ(came, r['words'])}; two starts of one commit part there too", flush=True)
    words = sum(len(r["words"]) for r in requests)
    print(f"REFWORDS: {len(requests)} requests, {words} words, {wrong} requests with other words, {time.time() - begin:.1f} s")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
