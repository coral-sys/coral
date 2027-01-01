#!/usr/bin/env python3
"""texts.py REPOSITORY OUT.json [N]: N pieces of text from the repository's own pages and sources, 200 to 6,000 letters, each with a number of words to ask for."""
import json, random, subprocess, sys
root, out, n = sys.argv[1], sys.argv[2], int((sys.argv[3:] or [640])[0])
files = subprocess.run(["git", "-C", root, "ls-files", "coral/docs/*.md", "coral/server/*.md", "coral/runtime/*.md", "coral/tools/*.py", "coral/server/*.rs"], capture_output=True, text=True, check=True).stdout.split()
r, texts, seen = random.Random(8), [], set()
files = r.sample(sorted(files), min(len(files), n))
for f in files * 9:
    body = open(f"{root}/{f}", encoding="utf-8").read()
    size = round(200 * 30 ** r.random())
    if len(body) < size + 300:
        continue
    at = body.find("\n", r.randrange(len(body) - size - 200)) + 1
    if body[at : at + 60] in seen:
        continue
    seen.add(body[at : at + 60])
    texts.append(dict(file=f, text=body[at : at + size], words=[64, 64, 96, 128, 256][len(texts) % 5]))
    if len(texts) == n:
        break
assert len(texts) == n
json.dump(texts, open(out, "w"), indent=0)
print(f"{n} texts of {len({t['file'] for t in texts})} files, {min(len(t['text']) for t in texts)} to {max(len(t['text']) for t in texts)} letters, {sum(t['words'] for t in texts)} words to ask for")
