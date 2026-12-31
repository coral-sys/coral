#!/usr/bin/env python3
"""warm.py HOST:PORT CONTEXT END,END [POOL.jsonl]: before a level, requests that are not counted and share no beginning with the pool's, so that every kind of step has
run once: lone prompts of 8 to 5,000 tokens, then 3, 8 and 32 at once. The tokens are drawn ones; a model may end the answer to such a prompt at once (Qwen3.6
six times in a row), then another is drawn.
Before a pool with pictures, pictures that are not the pool's follow: alone, then 3, 8 and 32 at once."""
import concurrent.futures
import json
import os
import random
import sys
import urllib.request

at, context, ends = sys.argv[1], int(sys.argv[2]), {int(x) for x in sys.argv[3].split(",")}
draw, DRAWS = random.Random("warm-up"), 60
with urllib.request.urlopen("http://%s/v1/models" % at, timeout=30) as r:
    model = json.load(r)["data"][0]["id"]


def ask(prompt, answer):
    ids = [t for t in (draw.randrange(1000, 100000) for _ in range(2 * prompt)) if t not in ends][:prompt]
    return send("completions", dict(prompt=ids, max_tokens=context - prompt), answer)


def send(way, asked, answer):
    """How many tokens came, `answer` at the most: then the client hangs up. `max_tokens` is the room that the context leaves, as in the level."""
    body = dict(model=model, **asked, temperature=0, stream=True, return_token_ids=True)
    request = urllib.request.Request("http://%s/v1/%s" % (at, way), json.dumps(body).encode(), {"Content-Type": "application/json"})
    got = 0
    with urllib.request.urlopen(request, timeout=300) as r:
        for line in r:
            if line.startswith(b"data: {"):
                got += sum(len(c.get("token_ids") or []) for c in json.loads(line[6:]).get("choices", []))
            if got >= answer:
                break
    return got


for prompt in (8, 16, 26, 40, 60, 100, 300, 1000, 2500, 5000):
    if not any(ask(prompt, 8) >= 8 for _ in range(DRAWS)):
        sys.exit("%d prompts of %d tokens had no answer of 8" % (DRAWS, prompt))
for users in (3, 8, 32):
    with concurrent.futures.ThreadPoolExecutor(users) as pool:
        if 0 in list(pool.map(lambda n: ask(n, 24), [draw.randrange(20, 700) for _ in range(users)])):
            sys.exit("a request of %d at once had no answer" % users)
with_pictures = False
if len(sys.argv) > 4:
    with open(sys.argv[4]) as f:
        with_pictures = "messages" in json.loads(f.readline())
if with_pictures:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pictures

    drawn = pictures.made_up("warm-up")
    for users in (1, 1, 1, 1, 3, 8, 32):
        asked = [dict(messages=[next(drawn)], max_tokens=context - 4096) for _ in range(users)]
        with concurrent.futures.ThreadPoolExecutor(users) as pool:
            if 0 in list(pool.map(lambda a: send("chat/completions", a, 24), asked)):
                sys.exit("a request with a picture, %d at once, had no answer" % users)
print("warm")
