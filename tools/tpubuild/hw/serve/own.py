#!/usr/bin/env python3
"""own.py URL REFERENCE: all prompts of the reference at once, and with them the long prompt of ask.py; prints the server's own words for the judge:
"request 3 prompt 3 ours [..]" and "request 7 long ids [..] ours [..]". The last line says N of M texts and words; rc 2 when one is missing."""
import json, sys, threading, urllib.request
url, ref = sys.argv[1], json.load(open(sys.argv[2]))
LONG = 16  # words asked for the long prompt
fill = [t for r in ref for t in r["ids"][1:] + r["words"]]
asked = [(f"request {i} prompt {i} ours", r["ids"], len(r["words"])) for i, r in enumerate(ref)]
long = ref[0]["ids"][:1] + (fill * 9)[:1200] + ref[3]["ids"][1:]  # as ask.py makes it: it ends in 1, 2, 3, 5, 8, 13,
asked.append((f"request {len(ref)} long ids {json.dumps(long)} ours", long, LONG))
out = [[] for _ in asked]


def one(i):
    b = json.dumps(dict(prompt=asked[i][1], max_tokens=asked[i][2], temperature=0, ignore_eos=True, return_token_ids=True)).encode()
    try:
        r = urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", b, {"content-type": "application/json"}), timeout=600).read()
        out[i] = json.loads(r)["choices"][0].get("token_ids") or []
    except Exception as e:
        print(f"no words for {asked[i][0].split(' ids')[0]}: {e}", file=sys.stderr)


ts = [threading.Thread(target=one, args=(i,)) for i in range(len(asked))]
[t.start() for t in ts], [t.join() for t in ts]
whole = [len(w) == n for w, (_, _, n) in zip(out, asked)]
for w, (name, _, _) in zip(out, asked):
    if w:
        print(name, json.dumps(w))
print(f"own: {sum(whole)} of {len(asked)} texts whole, {sum(map(len, out))} of {sum(n for _, _, n in asked)} words")
sys.exit(0 if all(whole) and len(ref) else 2)
