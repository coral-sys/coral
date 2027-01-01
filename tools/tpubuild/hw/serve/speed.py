#!/usr/bin/env python3
"""speed.py http://127.0.0.1:8080 <reference.json>   how long an answer of 64 words takes, one request alone and all of the reference at once, read as a stream. Python's own library alone.
Alone, the first word is one step of 512 rows (every prompt goes there) with the way to the server and back, and each later word is one step of 32 rows.
The last line says how many answers came whole of how many were asked for. rc 0: all, and at least one. It judges no word: ask.py does."""
import json, statistics, sys, threading, time, urllib.request

WORDS = 64


def ask(url, ref, out):
    body = {"prompt": ref["ids"], "max_tokens": WORDS, "temperature": 0, "ignore_eos": True, "stream": True, "return_token_ids": True}
    start, at, ids = time.perf_counter(), [], []
    try:
        with urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900) as r:
            for line in r:
                if line.startswith(b"data: {"):
                    got = [t for c in json.loads(line[6:]).get("choices", []) for t in c.get("token_ids") or []]
                    at += [time.perf_counter() - start] * len(got)
                    ids += got
    except (OSError, ValueError) as e:
        out.append(f"NO ANSWER: {e}")
        return
    out.append((at, ids == ref["words"][:WORDS]) if len(ids) == WORDS else f"NO WHOLE ANSWER: {len(ids)} of {WORDS} words")


def tell(what, rows):
    """How many came whole, with their times."""
    good = [r for r in rows if not isinstance(r, str)]
    for bad in (r for r in rows if isinstance(r, str)):
        print(f"{what}: {bad}", flush=True)
    if good:
        gaps = sorted(b - a for at, _ in good for a, b in zip(at, at[1:]))
        print(f"{what}: whole answer {', '.join(f'{a[-1]:.2f}' for a, _ in good)} s; first word {', '.join(f'{a[0] * 1000:.0f}' for a, _ in good)} ms; a later word: median {statistics.median(gaps) * 1000:.1f} ms, "
              f"9 of 10 under {gaps[int(len(gaps) * .9)] * 1000:.1f}, longest {gaps[-1] * 1000:.1f}; all words the reference's: {[same for _, same in good]}", flush=True)
    return len(good)


def main():
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    url = sys.argv[1]
    with open(sys.argv[2]) as f:
        refs = json.load(f)
    alone = [i for i in (0, 1, 0, 1) if i < len(refs)]  # each twice: a second run shares its prompt with the first
    due, whole = 4 + len(refs), 0
    for i in alone:
        out = []
        ask(url, refs[i], out)
        whole += tell(f"one alone, prompt {i} of {len(refs[i]['ids'])} tokens", out)
    out = []
    threads = [threading.Thread(target=ask, args=(url, r, out)) for r in refs]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    took, n = time.perf_counter() - start, tell(f"{len(refs)} at once", out)
    if n:
        print(f"{len(refs)} at once: {took:.2f} s for all, {n * WORDS / took:.1f} words a second")
    whole += n
    print(f"{'WHOLE' if whole == due else 'FAIL'}: {whole} of {due} answers timed")
    return 0 if whole == due else 1


if __name__ == "__main__":
    sys.exit(main())
