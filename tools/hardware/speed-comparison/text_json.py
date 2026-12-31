#!/usr/bin/env python3
"""text_json.py LOAD "WHAT" real|made-up: counts the tokens of a load's largest trace and writes LOAD/TEXT.json, which a speed comparison's COMPARISON.json copies as its "text" (fair.py refuses a comparison without it).
text_json.py --check LOAD: counts again and says whether LOAD/TEXT.json is right. Beside the counts it may say source and licence, which the guard for texts that go to another machine asks for, part and calls_left_out; no other field. Exit 0 right or written, 1 refused, 2 not to be read.
text_json.py --test: its own cases.
A trace is a .jsonl whose lines have "input_ids", the tokens that a request sends new. WHAT is the source of the words and its licence. The largest trace is the one with the most tokens."""
import json, os, sys, tempfile
SAID = {"source": str, "licence": str, "part": str, "calls_left_out": dict}  # what a load may say beside the counts; the comparison's guard asks the first two of real text
LEAST = 500  # different tokens under which no text is real: DeepSeek's smallest load, 40 short questions, has 970; a table of digits has 27


def count(load):
    """(tokens, different, trace) of the largest trace under the load."""
    found = []
    for d, _, F in os.walk(load):
        for f in F:
            if not f.endswith(".jsonl"):
                continue
            n, seen = 0, set()
            for l in open(os.path.join(d, f)):
                r = json.loads(l) if l.strip() else {}
                ids = r.get("input_ids") if isinstance(r, dict) else None
                if ids is None:
                    break
                n += len(ids)
                seen.update(ids)
            else:
                if n:
                    found.append((n, len(seen), os.path.relpath(os.path.join(d, f), load)))
    return max(found) if found else None


def says(load, what, real):
    c = count(load)
    if not c:
        return None, 'no trace with "input_ids" under it'
    if len(what.strip()) < 10:
        return None, "WHAT does not say where the words come from"
    if real and c[1] < LEAST:
        return None, f"called real, and {c[1]} different tokens of {c[0]}: no real text has under {LEAST}"
    return dict(what=what, real=real, tokens=c[0], different=c[1], trace=c[2]), None


def main(a):
    if a == ["--test"]:
        return test()
    if len(a) == 2 and a[0] == "--check":
        path = os.path.join(a[1], "TEXT.json")
        try:
            old = json.load(open(path))
            new, bad = says(a[1], str(old["what"]), old["real"] is True)
        except (OSError, ValueError, KeyError, TypeError) as e:
            print(f"TEXT: NOT READ: {type(e).__name__}: {e}")
            return 2
        for k in sorted(set(old) - set(new or old)):
            if not isinstance(old[k], SAID.get(k, ())) or not old[k]:
                bad = bad or f"{k!r} is no field of it, or is empty"
        if bad or new != {k: old.get(k) for k in new}:
            print("TEXT: REFUSED:", bad or f"it says {old}, counted {new}")
            return 1
        print("TEXT: RIGHT:", json.dumps(new))
        return 0
    if len(a) != 3 or a[2] not in ("real", "made-up"):
        print(__doc__)
        return 2
    new, bad = says(a[0], a[1], a[2] == "real")
    if bad:
        print("TEXT: REFUSED:", bad)
        return 1
    with open(os.path.join(a[0], "TEXT.json"), "w") as f:
        json.dump(new, f, indent=1)
        f.write("\n")
    print("TEXT: WRITTEN:", json.dumps(new))
    return 0


def test():
    lines = lambda ids: "".join(json.dumps(dict(input_ids=ids[i : i + 100])) + "\n" for i in range(0, len(ids), 100))
    what, n = "a made-up source, no licence", 0
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(d + "/w1"), os.makedirs(d + "/w3")
        put = lambda f, x: open(f"{d}/{f}", "w").write(x)
        put("w1/rounds.jsonl", lines(list(range(700))))
        put("w3/trace.jsonl", lines([i % 900 for i in range(2000)]))
        put("w3/requests.jsonl", '{"outcome": 1}\n')
        text = lambda **k: put("TEXT.json", json.dumps(dict(json.load(open(d + "/TEXT.json")), **k)))
        assert main([d, what, "real"]) == 0
        assert json.load(open(d + "/TEXT.json")) == dict(what=what, real=True, tokens=2000, different=900, trace="w3/trace.jsonl")
        assert main(["--check", d]) == 0
        for plant in (dict(different=901), dict(tokens=1), dict(real=False, different=1), dict(what="")):
            assert main([d, what, "real"]) == 0
            text(**plant)
            assert main(["--check", d]) == 1, plant
            n += 1
        assert main([d, what, "real"]) == 0
        text(source="a place", licence="CC BY 4.0")
        assert main(["--check", d]) == 0
        for plant in (dict(source=""), dict(licence=7), dict(sauce="a place"), dict(source="a place", tokens=1)):
            assert main([d, what, "real"]) == 0
            text(**plant)
            assert main(["--check", d]) == 1, plant
            n += 1
        assert main([d, "short", "real"]) == 1
        put("w3/trace.jsonl", lines([i % 27 for i in range(2000)]))
        assert main([d, what, "real"]) == 1 and main([d, what, "made-up"]) == 0
        text(real=True)
        assert main(["--check", d]) == 1
        os.remove(d + "/TEXT.json")
        assert main(["--check", d]) == 2
        os.remove(d + "/w1/rounds.jsonl"), os.remove(d + "/w3/trace.jsonl")
        assert main([d, what, "real"]) == 1
        n += 5
    print(f"TEST: {n} faults refused, 4 honest texts taken")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
