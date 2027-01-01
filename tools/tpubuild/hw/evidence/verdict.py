#!/usr/bin/env python3
"""The table of llama.sh: verdict.py OUT [--controls] [--only ..]. A line a check, N of M. What did not run is a failure.

When is a word right? The best word of the plain forward is; so is one that lies at most LIMIT behind it. 0.5 is the 99 % point of how far the lead of the best word moves between two right runs of the reference
(llama_step.py spread, 576 places: 0.37 to 0.51; the largest move 1.57). So among many words some lie further behind in a right run too: at most 1 % of the places where the best word leads by 0.5 to 1.6,
the leads that a move can overcome. That many are ALLOWED, rounded down, and each word that lies further behind is printed. This was fixed before the first run on the chips; the exchanged layers have to be over it."""
import json, os, sys

LIMIT, MOVE = 0.5, 1.6
CHECKS = ("server", "together", "prefix", "leave", "put-off", "many")  # `refusals` and `bytes` only by their names: not every build refuses, or has a readout


class Out:
    def __init__(self, folder):
        self.d, self.rows, self.failed = folder, [], 0

    def read(self, name):
        try:
            return json.load(open(f"{self.d}/{name}"))
        except (OSError, ValueError):
            return None

    def answers(self, name):
        """The judged answers by name; None if the judge did not read all that the server gave."""
        try:
            given, judged = ([json.loads(l) for l in open(f"{self.d}/{x}-{name}.jsonl")] for x in ("answers", "judged"))
        except (OSError, ValueError):
            return None
        judged = {o["name"]: o for o in judged}
        return judged if {o["name"] for o in given if o["words"]} == set(judged) and all(len(o["behind"]) == len(o["words"]) for o in judged.values()) else None

    def row(self, check, good, of, ok, said):
        ok = bool(ok) and of > 0 and good == of
        self.failed += not ok
        self.rows.append((check, "right" if ok else "WRONG", f"{good} of {of}", said))

    def none(self, check):
        self.failed += 1
        self.rows.append((check, "NOT RUN", "0 of ?", "no result: a check that did not run is a failure"))


def bar():
    """How many words may lie more than LIMIT behind, as a rule in words. BAR in the environment: so many per cent of all words; not set: the rule in the head of this file."""
    p = os.environ.get("BAR")
    return f"at most {p} % of all words lie more than {LIMIT} behind the best one" if p else f"at most 1 % of the places where the best word leads by {LIMIT} to {MOVE}, rounded down, have a word more than {LIMIT} behind"


def words(those, many=False):
    """(right words, words, allowed, what to say). Where the judge read the plain BF16 forward too (`plain`), a part of few words allows as many as that forward itself has far off over the same text: the rule of one in
    a hundred comes to none there, and a word that 16-bit numbers alone turn would fail a right server. `many` is held to the rule alone."""
    every = [(o["name"], i, b, g) for o in those for i, (b, g) in enumerate(zip(o["behind"], o["lead"]))]
    far = [w for w in every if not w[2] <= LIMIT]
    allowed = int(float(os.environ["BAR"]) * len(every) / 100) if os.environ.get("BAR") else int(0.01 * sum(LIMIT < g <= MOVE for *_, g in every))
    plain = 0 if many else sum(not b <= LIMIT for o in those for b in o.get("plain", []))
    allowed = max(allowed, plain)
    most = max((b for _, _, b, _ in every), default=0)
    said = f"{len(every)} words: {sum(b != 0 for _, _, b, _ in every)} are not the best one, the farthest lies {most:.3f} behind; {len(far)} lie more than {LIMIT} behind, {allowed} allowed" + (f", {plain} of the plain BF16 forward's own" if plain else "")
    return len(every) - len(far), len(every), allowed, said + "".join(f"; {n} word {i}: {b:.3f}" for n, i, b, _ in far[:8])


def agree(a, b):
    """Whether two judged answers to one prompt say the same, or part where both words are right."""
    if a["ids"] != b["ids"]:
        return False, "other prompts"
    n = min(len(a["words"]), len(b["words"]))
    at = next((i for i in range(n) if a["words"][i] != b["words"][i]), None)
    if at is None:
        return n > 0, ""
    x, y = a["behind"][at], b["behind"][at]
    return x <= LIMIT and y <= LIMIT, f"{a['name']} parts at word {at} ({x:.3f} and {y:.3f} behind)"


def fresh(main, alone, front):
    """(agree, of, all words right, what to say) of the answers whose name starts so, against the same requests on a fresh server."""
    mine = [o for n, o in main.items() if n.startswith(front) and o.get("again")]
    got = [agree(o, alone[o["name"]]) if o["name"] in alone else (False, f"{o['name']}: not asked alone") for o in mine]
    good, n, allowed, said = words([o for o in main.values() if o["name"].startswith(front)])
    return sum(g for g, _ in got), len(mine), n - good <= allowed, "; ".join([w for _, w in got if w] + [said])


def main():
    argv = sys.argv[1:]
    if argv == ["--say-bar"]:
        return print(f"the bar, before any word is judged: {bar()}")
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else list(CHECKS)
    out, controls = Out(argv[0]), "--controls" in argv
    facts, main_, alone = out.read("facts-main.json") or {}, out.answers("main") or {}, out.answers("alone") or {}
    stops = out.read("stops.json") or {}
    part = lambda front: [o for n, o in main_.items() if n.startswith(front)]
    if "server" in only:
        f, those = facts.get("short"), part("short")
        if f and those:
            good, n, allowed, said = words(those)
            long = next((o for o in those if o["name"] == "short long"), None)
            said = (f"the prompt of {len(long['ids'])} tokens: {sum(b == 0 for b in long['behind'])} of {len(long['words'])} words are the best, the farthest {max(long['behind']):.3f} behind; " if long else "NO LONG PROMPT; ") + said
            stop = stops.get("main") == 0 and stops.get("held") == 0
            out.row("the server", len(those) + (400 <= f["too_long"] < 500) + f["serves_after"] + stop, f["asked"] + 3, n - good <= allowed and long and len(long["ids"]) > 512 and len(long["words"]) == 64,
                    f"prompts, one of them long, the request that is too long (HTTP {f['too_long']}), the one after it, the stop while a request ran (rc {stops.get('main')}, {stops.get('held')} files of chips open); {said}")
        else:
            out.none("the server")
    if "together" in only:
        f, those = facts.get("together"), part("together")
        if f and those:
            good, n, allowed, said = words(those)
            clean = sum(all(b <= LIMIT for b in o["behind"]) for o in those)
            fine = n - good <= allowed
            out.row("all places at once", (len(those) if fine else clean) + (f["ran_at_once"] >= 32), f["asked"] + 1, fine and f["asked"] == 32 and f["answered"] == 32,
                    f"requests, each judged whole, {clean} of {len(those)} without a word more than {LIMIT} behind, and that they ran at once ({f['ran_at_once']} the most); {said}" + "".join(f"; {w}" for w in f["why"]))
        else:
            out.none("all places at once")
    if "prefix" in only:
        f = facts.get("prefix")
        if f and alone:
            ok, n, right, said = fresh(main_, alone, "prefix")
            shared = [p for p in f["pairs"] if p["how"] != "at once"]
            pages = [p["reused"] >= p["due"] for p in shared if p["due"]]
            out.row("prefix reuse", ok + sum(pages), n + len(pages), right and n == len(f["pairs"]) and len(shared) == 4,
                    f"second answers as on a fresh server, and {'pairs that reused their 5 full pages' if pages else 'no reuse is asked of this model'} (reused tokens: {', '.join(str(p['reused']) + ' ' + p['how'] for p in f['pairs'])}); {said}")
        else:
            out.none("prefix reuse")
    if "leave" in only:
        f, later = facts.get("leave"), facts.get("put-off")
        if f and later and alone:
            ok, n, right, said = fresh(main_, alone, "leave")
            back = f["held_now"] <= 2 and f["small"] and not f["requests_lost"] and later["held_most"] >= later["pages"] - 1 and later["answered"] == later["asked"]
            out.row("a client leaves", ok + back, n + 1, right and n == 3 and all(8 <= b < 40 for b in f["left_behind"]),
                    f"the others' answers as on a fresh server, and the pages back: {f['held_now']} held behind it, and the later load held {later['held_most']} of {later['pages']}; the clients left behind {f['left_behind']} words; {said}")
        else:
            out.none("a client leaves")
    if "put-off" in only:
        f = facts.get("put-off")
        if f and alone:
            ok, n, right, said = fresh(main_, alone, "put off")
            fine = right and n > 0 and not f["requests_lost"] and not f["requests_unserved"] and f["pages"] == f["pages_told"]
            counts = f"requests_set_aside {f['requests_set_aside']}, short of pages {f['records_short_of_pages']} times, the pool {f['held_most']} of {f['pages']} held"
            if f["can"] is True and f["need"] > f["pages"]:
                happened = f["requests_set_aside"] > 0 and len(f["off"]) > 0
                out.row("put off", ok + f["answered"] + happened, n + f["asked"] + 1, fine, f"it can happen: {f['sum']}. Put-off answers as on a fresh server, long requests answered, and that it happened: {counts}, pauses "
                        + (", ".join(f"request {o['request']} {o['pause']} s behind word {o['words_before']}" for o in f["off"]) or "NONE") + f"; {said}" + "".join(f"; {w}" for w in f["why"]))
            else:
                out.rows.append(("put off", "-", "not counted", f"CANNOT HAPPEN: {f['sum']}, so no running request can lack one"))
                full, waited = f["held_most"] == f["pages"], f["waited_for_pages"] > 0
                out.row("waits for pages", ok + f["answered"] + full + waited, n + f["asked"] + 2, fine and f["asked"] == 33 and f["need"] <= f["pages"] and not f["requests_set_aside"],
                        f"the last one's answer as on a fresh server, long requests answered, every page held, and that one waited for pages while a place was free ({f['waited_for_pages']} steps went by): {counts}; {said}" + "".join(f"; {w}" for w in f["why"]))
        else:
            out.none("put off")
    if "many" in only:
        f, those = facts.get("many"), part("many")
        if f and those:
            good, n, allowed, said = words(those, True)
            out.row("many words", len(those), f["asked"], n - good <= allowed and f["asked"] >= 200 and n >= f["wanted"], f"texts, {n} words of {f['wanted']} wanted; {bar()}; {said}" + "".join(f"; {w}" for w in f["why"]))
        else:
            out.none("many words")
        if those and "plain" in those[0]:  # the judge of 32 bits read the plain BF16 forward too: a rule that it breaks judges nobody
            good, n, allowed, said = words([dict(o, behind=o["plain"]) for o in those], True)
            out.row("  yardstick: BF16", int(n - good <= allowed), 1, n > 0, f"the plain forward in BF16, held to the same rule by the same 32-bit scores: {said}")
    if "refusals" in only:
        f = out.read("refusals.json")
        if f:
            out.row("refusals", sum(x["refused"] for x in f), len(f), len(f) > 1, "starts with a foreign variable, or without one that the machine sets; each has to end before the library is opened and name it" + "".join(f"; {x['name']}: {x['said']}" for x in f if not x["refused"]))
        else:
            out.none("refusals")
    if "bytes" in only:
        f = out.read("placed.json")
        if f:
            out.row("weights on the chips", f["weights"][0], f["weights"][1], not f["strange"], f"weights times chips, read back from each chip by the server's own loader and held against the checkpoint; {f['strange']} arrays of no weight" + "".join(f"; {w}" for w in f["wrong"]))
            out.row("pages on the chips", f["pages"][0], f["pages"][1], f["both"], f"pages on the chips, written ones and ones beside them, layers {f['layers']}")
            p = f["plants"]
            out.row("  control: next slice", sum(x["seen"] for x in p), len(p), len(p) == 3, "comparisons given the next rank's slice, each has to fail by that weight and chip alone: " + ", ".join(f"{x['what']} ({x['tensor']}, chip {x['chip']}) {'seen' if x['seen'] else 'NOT SEEN'}" for x in p))
        else:
            out.none("weights on the chips")
    if controls and "put-off" in only:
        o = list((out.answers("resumed") or {}).values())
        good, n, allowed, said = words(o, True)
        out.row("  control: one off", int(n - good > allowed), 1, True, f"the request that was put off, or waited, one position off (laid into the words): {said if o else 'there was no such request, so nothing was planted'}")
    if controls and "many" in only:
        good, n, allowed, said = words(list((out.answers("exchanged") or {}).values()), True)
        out.row("  control: exchanged", int(n - good > allowed), 1, True, f"two layers' weights exchanged in the server: {said}")
    try:
        of = dict(l.split(" ", 1) for l in open(f"{argv[0]}/digests.txt").read().splitlines() if " " in l)
    except OSError:
        of = {}
    print("of " + ", ".join(f"{k} {of.get(k, 'NOT KNOWN')}" for k in ("coral", "program-files", "plan", "libtpu.so", "script")))
    for r in out.rows:
        print(f"{r[0]:22} {r[1]:8} {r[2]:>14}  {r[3]}")
    print(f"VERDICT {'FAIL' if out.failed else 'PASS'}" + ("" if set(only) == set(CHECKS) else f" of these parts alone: {', '.join(only)}") + ("" if controls else "; the controls did not run"))
    sys.exit(1 if out.failed else 0)


if __name__ == "__main__":
    main()
