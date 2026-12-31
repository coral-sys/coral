#!/usr/bin/env python3
"""fair.py COMPARISON.json: were both servers of a speed comparison asked under the same conditions? Reads files only, starts nothing, prints no speed. Exit 0 FAIR, 1 REFUSED (each lack by name), 2 the comparison's file is not to be read.
fair.py --test: a made-up comparison passes, and each condition taken out of it once is refused by its own name.

COMPARISON.json, written by the comparison's own judge; paths may be relative to it:
  form     "beside": both of a pair on one node, each load begun together (30 s), on cards of their own that change sides from pair to pair; "alternate": one after the other on the same cards, vLLM first in every other pair. Either has two pairs at the least; in each load both had as many chats at once, and every request went out when it could (1 s): behind its chat's last answer and the pause recorded there, a chat's first one at its own hour or when a place was free, one chat for each that ended
  context  the words that both servers take, prompt and answer together
  natural_end  true: the model's own word ends an answer (finish_reason "stop"), or the client at the file's number; if not said, only the client does
  gap_s    the longest time without a reading of a card (15 if not said)
  starts   for each start: side "ours" or "vllm", pair (a number), node (ONE LETTER, no host's name), driver, cards (their names in cards_log), requests (Request Factory's requests.jsonl, one a load), cards_log, server_log, and load_log if cards_log has no load of the host; place, the pair of cards as the
           job dealt it ("0,1"), where the cards' names are others on each node; asked, a file, where requests.jsonl has no column of that name;
           again, true: a pair that was cut and is played once more on the same cards, which counts for no side; one for a pair
  offered  the table of what vLLM was offered before the comparison (below), and line, the file that holds the line vLLM was started with
  text     what the questions are made of, as text_json.py writes it into the load's TEXT.json: what, in words; real, whether people or programs wrote it for a purpose; tokens, how many a load has, or the largest; different, how many different ones among them
  answers  behind_end, the share of the answers' tokens that stand behind the first end mark (0 to 1), and how, in words, that was counted; not asked where the client counted it in every start (first_end_token). Over a tenth no comparison. What the answers say fair.py asks by itself (output_preview, and output_token_ids where the client kept them): over a tenth of a side's tokens in answers that are
           blank, run in a circle or say what most others say, and there is no comparison: a server that guesses tokens is quick on those, and no user reads them
  by_token true: the time of a step may depend on which tokens it computes, since the model has experts or somebody guesses tokens. Such a comparison is judged on real text alone; if not said, false
offered, tabs between its fields. First "row", the scenario, the SHA-256 of vLLM's line. Then each setting of SETTINGS once, and any other:
  setting, value in the line, tried, against what, which won and by how much, log or page that shows it (a path), reason
  tried: a day or "2026-12-28 07:23Z", with " EDGE" behind it when the winner stands at the edge of what was tried; SAME BY FORM, when the harness gives both sides the same; NOT TRIED
  reason, for NOT TRIED and EDGE: "CANNOT MATTER: ..", "UNDER 1 %: .." or "OPEN: ..". With an OPEN one the page may say "the best of what was asked" and tells no lead over vLLM's best
asked: a line a request that went out, JSON with "prompt" (its number of words; null in a chat with pictures) and "body" (the request without its prompt). Both sides get the same bodies, but for the model's name
cards_log, either form:
  1798389826 3aa2ef5d497e6efe mC 44000 uW 41000000 sclk 1700Mhz mclk 1600Mhz used 61530000000 load 12.3
  2026/12/27 21:36:30.123, 3, 1980 MHz, 2619 MHz, 325.10 W, 77323 MiB, ..        (nvidia-smi: timestamp, index, clocks.sm, clocks.mem, power.draw, memory.used; UTC)
load_log: 2026-12-27T21:36:30Z 12.31 .."""
import calendar, collections, hashlib, json, os, re, sys, tempfile, time
MI = re.compile(r"^(\d{10}) (\S+) mC (\d+) uW (\d+) sclk (\d+)Mhz mclk (\d+)Mhz used (\d+)(?: load ([\d.]+))?$")
NV = re.compile(r"^(\d{4})/(\d\d)/(\d\d) (\d\d):(\d\d):(\d\d)[.\d]*, (\w+), (\d+) MHz, (\d+) MHz, ([\d.]+) W, (\d+) MiB")
LENGTHS = {"max_tokens", "max_completion_tokens", "max_new_tokens", "max_output_tokens", "min_tokens", "truncate_prompt_tokens", "output_len", "n_predict"}  # what can tell a server how long an answer is

SETTINGS = {  # what every comparison has to say of vLLM's line, and why it is asked
    "blocks": "the cache's blocks", "sums": "how the results of several cards are added up", "graphs": "the sizes of its recorded steps", "share": "its share of the card's memory",
    "host_cache": "what it keeps in the host's memory", "retention": "how long answers and windows are kept", "step_words": "the words of a step", "rows": "the requests of a step",
    "drafts": "how many words are guessed", "interception": "a profiler in its queues", "no_length": "no server is told an answer's length", "same_found": "both find the same in their caches",
    "says": "its log shows that it took the line", "place": "processors, memory node and cards of each side", "ours_alone": "what our server sets by itself, and vLLM's counterpart",
}
REASON = re.compile(r"(CANNOT MATTER|UNDER 1 %|OPEN): .{15,}")
TRIED = re.compile(r"\d{4}-\d\d-\d\d( \d\d:\d\dZ)?( EDGE)?")


def offered(table, line, at):
    """What the table of vLLM's settings lacks, and the settings that may matter and that nobody asked."""
    rows = [l.rstrip("\n").split("\t") for l in open(at(table)) if l.strip() and not l.startswith("#")]
    head, bad, seen, left = rows[0] if rows else [], [], [], []
    if len(head) != 3 or head[0] != "row" or head[2] != hashlib.sha256(open(at(line), "rb").read()).hexdigest():
        return ["OFFERED: the table's first line does not name the line that vLLM was started with"], []
    for r in rows[1:]:
        name, value, tried, _, won, shown, reason = ([x.strip() for x in r] + [""] * 6)[:7]
        seen.append(name)
        if not value:
            bad.append(f"OFFERED: {name}: its value is not said")
        if tried == "NOT TRIED" or tried.endswith(" EDGE"):
            if not REASON.match(reason):
                bad.append(f"OFFERED: {name}: {tried}, and no reason of the three")
            elif reason.startswith("OPEN"):
                left.append(name)
        if tried != "NOT TRIED":
            if tried != "SAME BY FORM" and not TRIED.fullmatch(tried):
                bad.append(f"OFFERED: {name}: when it was tried is not said: '{tried}'")
            if not won:
                bad.append(f"OFFERED: {name}: nothing says which won")
            if not shown or not os.path.isfile(at(os.path.expanduser(shown))):
                bad.append(f"OFFERED: {name}: no log or page at '{shown}'")
    bad += [f"OFFERED: {name}: is not in the table ({why})" for name, why in SETTINGS.items() if name not in seen]
    return bad + [f"OFFERED: {name}: is there twice" for name in sorted({x for x in seen if seen.count(x) > 1})], left


LEAST = 500  # different tokens under which no text is real, as in text_json.py


def wording(comparison):
    """What lacks in what the comparison says of its text."""
    x = comparison.get("text") or {}
    number = lambda v: isinstance(v, int) and not isinstance(v, bool)
    if len(str(x.get("what", "")).strip()) < 10 or not isinstance(x.get("real"), bool):
        return ["TEXT: what the questions are made of is not said"]
    if not (number(x.get("tokens")) and number(x.get("different")) and 0 < x["different"] <= x["tokens"]):
        return ["TEXT: how many tokens it has, and how many different ones, is not said"]
    if x["real"] and x["different"] < LEAST:
        return [f"TEXT: called real, and it has {x['different']} different tokens"]
    if comparison.get("by_token") and not x["real"]:
        return [f"TEXT: made up, {x['different']} different tokens, and the time of a step may depend on the token"]
    return []


MOST = 0.1  # the share of an answers' tokens that may repeat, be blank, or stand behind the end


def circle(ids):
    """Whether an answer runs in a circle: half or more of its tokens are the ones that came behind the same eight tokens the last time these stood in it."""
    last, hit = {}, 0
    for i in range(8, len(ids)):
        k = tuple(ids[i - 8 : i])
        hit += last.get(k) == ids[i]
        last[k] = ids[i]
    return len(ids) >= 32 and 2 * hit >= len(ids)


def same(R):
    """The shares of the tokens in answers that are blank, that run in a circle, and that say what more than half of the load's other answers say: in the whole answer by pieces of 16 tokens where the client kept their numbers, else in its first letters, numbers aside. Agents' answers begin alike with a call of a tool, a fifth
    of them in fair comparisons, so a few alike are no fault, and the whole answer goes before its head."""
    P = [(re.sub(r"[0-9a-f]*\d[0-9a-f]*", "0", o["output_preview"]) if o.get("output_preview") is not None else None, o["output_len_actual"], o.get("output_token_ids")) for o in R]
    whole = all(ids for _, _, ids in P)
    cut = [{tuple(x[i : i + 16]) for i in range(max(1, len(x) - 15))} if (x := ids if whole else (p or "").strip()) else set() for p, _, ids in P]
    seen, all_ = collections.Counter(x for c in cut for x in c), max(1, sum(n for _, n, _ in P))
    is_blank = [p is not None and not p.strip() for p, _, _ in P]
    turns = [not b and bool(ids) and circle(ids) for b, (_, _, ids) in zip(is_blank, P)]
    like = [not b and not t and bool(c) and sum(2 * seen[x] > len(P) for x in c) * 10 >= 9 * len(c) for b, t, c in zip(is_blank, turns, cut)]
    return tuple(sum(n for yes, (_, n, _) in zip(which, P) if yes) / all_ for which in (is_blank, turns, like))


def cards(path):
    """The readings by card: hour, core clock, memory clock, W, GB held, the host's load or None."""
    C, odd = {}, 0
    for l in open(path):
        if m := MI.match(l.strip()):
            C.setdefault(m[2], []).append((int(m[1]), int(m[5]), int(m[6]), int(m[4]) / 1e6, int(m[7]) / 1e9, float(m[8]) if m[8] else None))
        elif m := NV.match(l.strip()):
            t = calendar.timegm(tuple(int(m[i]) for i in range(1, 7)))
            C.setdefault(m[7], []).append((t, int(m[8]), int(m[9]), float(m[10]), int(m[11]) * 2**20 / 1e9, None))
        else:
            odd += bool(l.strip())
    return C, odd


def loads(path):
    return [(calendar.timegm(time.strptime(l.split()[0], "%Y-%m-%dT%H:%M:%SZ")), float(l.split()[1])) for l in open(path) if l.strip()]


def holes(a, b, hours):
    t = [a, *sorted(h for h in hours if a <= h <= b), b]
    return max(y - x for x, y in zip(t, t[1:]))


def pace(f):
    """For both ways of a client, one that gives a chat's place back at its last answer and one that keeps it for the pause behind that: the chats of a load that were in it at once, by how many seconds a request went out later or sooner than it could, and whether a chat waited for a place. With N places the chat that comes as number i behind them takes the place of the one that ended as number i, and none stays empty while a chat is due."""
    chats = {}
    for r in f:
        d, o = r["source"]["data"], r["outcome"]
        chats.setdefault(d.get("session_id"), []).append((d.get("round_idx", 0), o["post_timestamp"], o["complete_timestamp"], (d.get("tool_wait_after_ms") or 0) / 1000, (d.get("arrival_time_ms") or 0) / 1000))
    chats = [sorted(c) for c in chats.values()]
    begin, late = min(c[0][1] - c[0][4] for c in chats), [y[1] - x[2] - x[3] for c in chats for x, y in zip(c, c[1:])]
    came, due, said = sorted(c[0][1] for c in chats), sorted(begin + c[0][4] for c in chats), []
    for pause in (0, 1):
        ends = sorted(c[-1][2] + pause * c[-1][3] for c in chats)
        n = most = 0
        for _, by in sorted([(t, 1) for t in came] + [(t, -1) for t in ends]):
            n += by
            most = max(most, n)
        said.append((most, max([*late, *(t - max(own, ends[i - most] if i >= most else begin) for i, (t, own) in enumerate(zip(came, due)))], key=abs), any(t - own > 1 for t, own in zip(came, due))))
    return said


def inner(x):
    """The names of a length that stand deeper in a request."""
    for v in x.values() if isinstance(x, dict) else x if isinstance(x, list) else ():
        yield from (k for k in v if k in LENGTHS and v[k] is not None) if isinstance(v, dict) else ()
        yield from inner(v)


def start(s, context, gap, at, natural):
    """What lacks in one start, what it tells, and what its pair is held against."""
    bad, told, key = [], {}, {}
    if not re.fullmatch(r"[A-Z]", str(s.get("node", ""))):
        bad.append("NODE: is to be one letter")
    if not re.search(r"\d", str(s.get("driver", ""))):
        bad.append("DRIVER: is not said")
    F = [[json.loads(l) for l in open(at(f))] for f in s["requests"]]
    R = [r for f in F for r in f]
    if not R or not all(F):
        return ["ANSWERS: no request"], told, key
    O = [r["outcome"] for r in R]
    a, b = min(o["post_timestamp"] for o in O), max(o["complete_timestamp"] for o in O)
    D = [r["source"]["data"] for r in R]
    # "length" is a fault in every comparison: behind the room left as max_tokens only a named length gives it
    whole = lambda o, d: o["status"] == "SUCCESS" and (o.get("finish_reason") == "hung_up" and o["output_len_actual"] == d["output_len_target"] or natural and o.get("finish_reason") == "stop" and o["output_len_actual"] > 0)
    if cut := [o for o, d in zip(O, D) if not whole(o, d)]:
        bad.append(f"ANSWERS: {len(cut)} of {len(O)} not whole, or not ended by {'the model or ' * natural}the client: finish_reason {sorted({str(o.get('finish_reason')) for o in cut})}")
    key = dict(asked=sorted((o["request_id"], d.get("prompt_len"), d.get("asset_bytes"), d["output_len_target"], d.get("session_id"), d.get("round_idx"), d.get("tool_wait_after_ms"), d.get("arrival_time_ms")) for o, d in zip(O, D)), a=a, b=b, cards=tuple(sorted(map(str, s["cards"]))), place=s.get("place"))
    key["loads"] = [(sorted(r["outcome"]["request_id"] for r in f), min(r["outcome"]["post_timestamp"] for r in f)) for f in F]
    key["pace"] = [pace(f) for f in F]
    if late := [(k, x) for k, x in ((k, min((y for _, y, _ in ways), key=abs)) for k, ways in enumerate(key["pace"], 1)) if abs(x) > 1]:
        bad.append(f"PACE: load {late[0][0]}: a request went out {late[0][1]:.1f} s off the time when it could")
    if not s["cards"] or len(set(key["cards"])) < len(key["cards"]):
        bad.append(f"CARDS: none is named, or one twice: {s['cards']}")
    if all("first_end_token" in o for o in O):  # the client looked for the end marks: the place, from 1, of the first one among an answer's tokens; null if none came
        E = [o["first_end_token"] for o in O]
        if any(e is not None and (isinstance(e, bool) or not isinstance(e, int) or not 1 <= e <= o["output_len_actual"]) for e, o in zip(E, O)):
            bad.append("ANSWERS: first_end_token is no place in its answer, counted from 1")
        else:
            key["behind"] = sum(o["output_len_actual"] - e for e, o in zip(E, O) if e is not None) / max(1, sum(o["output_len_actual"] for o in O))
            told["behind the end"] = f"{100 * key['behind']:.1f} %"
            if key["behind"] > MOST:
                bad.append(f"ANSWERS: {100 * key['behind']:.0f} % of their tokens stand behind the end mark, by the client's own count")
    if len(O) >= 10 and any(o.get("output_preview") is not None or o.get("output_token_ids") for o in O):
        parts = same(O)
        told["answers blank, in a circle, all alike"] = ", ".join(f"{100 * x:.0f} %" for x in parts) + ("" if any(o.get("output_token_ids") for o in O) else " (circles not looked for: no token numbers kept)")
        if sum(parts) > MOST:
            bad.append("REPEATS: of the answers' tokens {:.0f} % are in blank answers, {:.0f} % in answers that run in a circle, {:.0f} % in answers that say what most others say".format(*(100 * x for x in parts)))
    # the cards and the host, before, all through and behind
    def have(what, read):  # a file that is not there is one lack, and the others are looked for all the same
        try:
            return read(at(s[what]))
        except (OSError, KeyError) as e:
            bad.append(f"FILES: {what}: {type(e).__name__}")

    C, odd = have("cards_log", cards) or ({}, 0)
    if odd:
        bad.append(f"CARDS: {odd} lines that are no reading")
    L = [(x[0], x[5]) for v in C.values() for x in v if x[5] is not None] or (have("load_log", loads) or [] if "load_log" in s else [])
    X = []
    for c in map(str, s["cards"]):
        v = [x for x in C.get(c, []) if a - gap <= x[0] <= b + gap]
        X += v
        h = holes(a, b, [x[0] for x in v])
        if not v or h > gap or min(x[0] for x in v) > a or max(x[0] for x in v) < b:
            bad.append(f"CLOCKS: card {c}: " + (f"{h:.0f} s without a reading, or none before or behind the questions" if v else "no reading"))
    if not L or holes(a, b, [x[0] for x in L]) > gap or min(x[0] for x in L) > a or max(x[0] for x in L) < b:
        bad.append("LOAD: the host's load is not there all through")
    if X:
        told |= {"core MHz": f"{min(x[1] for x in X)} to {max(x[1] for x in X)}", "memory MHz": max(x[2] for x in X), "W at the most": round(max(x[3] for x in X)), "GB held at the most": round(max(x[4] for x in X), 2)}
    if L:
        told["host load at the most"] = max(x[1] for x in L)
    # the server's own words
    T = open(at(s["server_log"]), errors="replace").read()
    if re.search(r"out of memory|OutOfMemory", T, re.I):
        bad.append("MEMORY: its log has an out of memory")
    if "[queue-intercept]" in T:
        bad.append("INTERCEPTED: a profiler stands between it and the card's queues (ROCPROFILER_REGISTER_ENABLED=0 takes it away)")
    if s["side"] == "vllm":
        v, room = re.search(r"\(v(\d+\.\d+\.\d+)\)|version (\d+\.\d+\.\d+)", T), re.search(r"GPU KV cache size: ([\d,]+) tokens", T)
        share, blocks = re.search(r"'gpu_memory_utilization': ([\d.]+)", T), re.search(r"(\d+) KV cache blocks", T)
        key["version"] = (v[1] or v[2]) if v else None
        if not v:
            bad.append("VERSION: vLLM's is not in its log")
        words = int(room[1].replace(",", "")) if room else 0
        told["share of the card"] = share[1] if share else "its default"
        if blocks and words:
            told["words a block"] = words // int(blocks[1])
    else:
        room = re.search(r"plans for \d+ GPUs?, (\d+) pages of (\d+) rows", T)
        words = int(room[1]) * int(room[2]) if room else 0
        if room:
            told["words a block"] = int(room[2])
    if not words:
        bad.append("ROOM: its log does not say how many words it can keep")
    told["room for kept words"] = f"{words:,}"
    # no server is told how long an answer is
    A = [o["asked"] for o in O if o.get("asked")] or have("asked", lambda f: [json.loads(l) for l in open(f)]) or []
    key["bodies"] = sorted((str(x["prompt"]), json.dumps({k: v for k, v in x["body"].items() if k != "model"}, sort_keys=True)) for x in A)
    if len(A) != len(O):
        bad.append(f"LENGTH: {len(A)} requests written down, {len(O)} asked")
    # the numbers of words behind which the room is reckoned are those of the questions; only a chat with pictures has none
    seen = {d.get("session_id") for d in D if d.get("asset_bytes")}
    free, more = sum(d.get("session_id") in seen for d in D), collections.Counter(x["prompt"] for x in A if x["prompt"] is not None) - collections.Counter(d.get("prompt_len") for d in D)
    if more or sum(x["prompt"] is None for x in A) > free:
        bad.append(f"LENGTH: {sum(more.values())} requests written down with another number of words than the question's, {sum(x['prompt'] is None for x in A)} with none in {free} of chats with pictures")
    # a chat with pictures does not know its number of words, and takes the room that is left by itself: it names no length at all
    def named(x):
        said = {k: v for k, v in x["body"].items() if k in LENGTHS and v is not None}
        return any(inner(x["body"])) or said != ({} if x["prompt"] is None else {"max_tokens": context - x["prompt"]})

    wrong = [x for x in A if named(x)]
    if wrong:
        bad.append(f"LENGTH: {len(wrong)} requests carry another length than the room left, the first {dict((k, v) for k, v in wrong[0]['body'].items() if k in LENGTHS)} behind {wrong[0]['prompt']} words")
    return bad, told, key


def judge(comparison, at):
    bad, told, K = [], [], {}
    form, gap, S = comparison["form"], comparison.get("gap_s", 15), comparison["starts"]
    if form not in ("beside", "alternate"):
        bad.append(f"ORDER: no such form: {form}")
    try:
        lacks, left = offered(comparison["offered"], comparison["line"], at)
    except (OSError, KeyError) as e:
        lacks, left = [f"OFFERED: no table of what vLLM was offered: {type(e).__name__}: {e}"], []
    bad += lacks
    if not lacks:
        told.append("vLLM's line: " + (f"the best of what was asked, NOT at its best; nobody asked {', '.join(left)}" if left else "at its best as far as asked"))
    lacks = wording(comparison)
    bad += lacks
    if not lacks:
        x = comparison["text"]
        told.append(f"the text: {x['what']}; {'real' if x['real'] else 'made up'}, {x['different']:,} different tokens among {x['tokens']:,}")
    if comparison.get("natural_end"):
        told.append("answers end by themselves and may differ in length: read answers a minute beside words a second")
    for s in S:
        name = f"pair {s['pair']}, {s['side']}"
        if (s["pair"], s["side"]) in K:
            bad.append(f"{name}: PAIRS: is there twice")
        try:
            b, t, k = start(s, comparison["context"], gap, at, bool(comparison.get("natural_end")))
        except (OSError, ValueError, KeyError) as e:
            b, t, k = [f"FILES: {type(e).__name__}: {e}"], {}, {}
        K[s["pair"], s["side"]] = dict(k, node=s.get("node"), driver=s.get("driver"), again=bool(s.get("again")))
        bad += [f"{name}: {x}" for x in b]
        told.append(f"{name}: " + ", ".join(f"{a} {b}" for a, b in t.items()))
    if not (K and all("behind" in k for k in K.values())):
        said = comparison.get("answers") or {}
        if not isinstance(said.get("behind_end"), (int, float)) or isinstance(said.get("behind_end"), bool) or not 0 <= said["behind_end"] <= 1 or len(str(said.get("how", "")).strip()) < 10:
            bad.append("ANSWERS: how much of them stands behind their end, and how that was counted, is not said")
        elif said["behind_end"] > MOST:
            bad.append(f"ANSWERS: {100 * said['behind_end']:.0f} % of their tokens stand behind the end mark")
    first, on, again, placed = [], [], [], []
    for p in sorted({s["pair"] for s in S}):
        o, v = K.get((p, "ours")), K.get((p, "vllm"))
        if not (o and v):
            bad.append(f"pair {p}: PAIRS: one side is not there")
            continue
        if not (o.get("asked") and v.get("asked")):
            continue
        if o["asked"] != v["asked"]:
            bad.append(f"pair {p}: QUESTIONS: not the same for both")
        if o["bodies"] != v["bodies"]:
            bad.append(f"pair {p}: BODIES: not the same request sent to both")
        if o["node"] != v["node"] or o["driver"] != v["driver"]:
            bad.append(f"pair {p}: NODE: two nodes or two drivers")
        if o["again"] != v["again"]:
            bad.append(f"pair {p}: AGAIN: said of one side alone")
        begins, twice = min(o["a"], v["a"]), o["again"] or v["again"]
        if not (same := [q for q, _ in o["loads"]] == [q for q, _ in v["loads"]]):
            bad.append(f"pair {p}: ORDER: not the same loads one behind the other")
        else:  # a side that never waited for a place shows no number of places: a quicker server has fewer chats at once then
            for k, (x, y) in enumerate(zip(o["pace"], v["pace"]), 1):
                if not any(max(abs(a[1]), abs(b[1])) <= 1 and not (a[2] and a[0] < b[0] or b[2] and b[0] < a[0]) for a, b in zip(x, y)) and all(min(abs(z[1]) for z in w) <= 1 for w in (x, y)):
                    bad.append(f"pair {p}: PACE: load {k}: {x[0][0]} and {y[0][0]} places for chats, or the place kept for the last pause on one side alone")
        if form == "beside":
            if set(o["cards"]) & set(v["cards"]) or len(o["cards"]) != len(v["cards"]):
                bad.append(f"pair {p}: ORDER: not on as many cards of their own")
            if same and max(abs(x - y) for (_, x), (_, y) in zip(o["loads"], v["loads"])) > 30:
                bad.append(f"pair {p}: ORDER: a load began more than 30 s later on one side")
            sides = (str(o["place"]), str(v["place"])) if o["place"] and v["place"] else (o["cards"], v["cards"])
            placed += [(k["cards"], str(k["place"])) for k in (o, v) if k["place"]]
            again.append((p, begins, sides)) if twice else on.append((begins, sides))
        else:
            if o["cards"] != v["cards"]:
                bad.append(f"pair {p}: ORDER: not on the same cards")
            if min(o["b"], v["b"]) > max(o["a"], v["a"]):
                bad.append(f"pair {p}: ORDER: both ran at once")
            lead = "ours" if o["a"] < v["a"] else "vllm"
            first.append(((o["node"], o["cards"]), begins, lead, max(o["b"], v["b"]), twice))
            again.append((p, begins, (o["cards"], lead))) if twice else on.append((begins, (o["cards"], lead)))
    left = list(on)  # each pair is played once more at the most
    for p, begins, how in sorted(again):
        if not (before := [x for x in left if x[0] < begins and x[1] == how]):
            bad.append(f"pair {p}: AGAIN: no pair before it on the same cards in the same order that was not played again already")
        else:
            left.remove(before[0])
    if len(on) < 2:
        bad.append("ORDER: fewer than two pairs count, so no side was changed")
    if form == "beside":
        uses = collections.Counter()  # how much oftener ours was on each set of cards than vLLM
        for _, (o, v) in on:
            uses[o] += 1
            uses[v] -= 1
        if sum(map(abs, uses.values())) > 2 * (len(on) % 2):
            bad.append("ORDER: the cards do not change sides from pair to pair")
        if len({c for c, _ in placed}) < len(set(placed)):
            bad.append("ORDER: the same cards under two places")
    for at_ in {x[0] for x in first}:
        q = sorted(x[1:] for x in first if x[0] == at_)
        once = [x for x in q if not x[3]]
        if any(x[1] == y[1] for x, y in zip(once, once[1:])):
            bad.append("ORDER: the same server first in two pairs on end")
        if any(x[2] > y[0] for x, y in zip(q, q[1:])):
            bad.append("ORDER: a start stands between the two of a pair")
    once = [x[2] for x in first if not x[4]]
    if len(once) > 1 and abs(once.count("ours") * 2 - len(once)) > len(once) % 2:
        bad.append("ORDER: one server is first in more than half of the pairs")
    if len({k.get("version") for (p, side), k in K.items() if side == "vllm" and k.get("version")}) > 1:
        bad.append("VERSION: two of vLLM's in one comparison")
    if not S:
        bad.append("PAIRS: none")
    return bad, told


def main(path):
    try:
        comparison, base = json.load(open(path)), os.path.dirname(os.path.abspath(path))
        bad, told = judge(comparison, lambda f: os.path.join(base, f))
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"FAIR: NOT READ: {type(e).__name__}: {e}")
        return 2
    for t in told:
        print("told", t)
    for b in bad:
        print("LACKS", b)
    print(f"FAIR: REFUSED, {len(bad)} by name" if bad else f"FAIR: {len(comparison['starts'])} starts, every condition there")
    return bool(bad)


def made(form, d):
    """A comparison of four pairs that has every condition; behind it on the disk, the first and the third once more, as 5 and 6."""
    S, T = [], 1_798_000_000
    for p in range(1, 7):
        order = ("vllm", "ours") if p % 2 or p > 4 else ("ours", "vllm")
        for i, side in enumerate(order):
            t, n = T + 1000 * p + (0 if form == "beside" else 400 * i), f"{p}-{side}"
            c = [str(i)] if form == "beside" else ["0"]
            w = lambda k, x: open(f"{d}/{n}.{k}", "w").write(x)
            w("req", "".join(json.dumps(dict(source=dict(data=dict(session_id=f"s{q}", round_idx=0, prompt_len=100 + q, output_len_target=20, arrival_time_ms=1000 * q)), outcome=dict(request_id=f"s{q}_round_0", status="SUCCESS", finish_reason="hung_up", output_len_actual=20, post_timestamp=t + q, complete_timestamp=t + 60 + q))) + "\n" for q in range(5)))
            w("asked", "".join(json.dumps(dict(prompt=100 + q, body=dict(max_tokens=4096 - 100 - q, temperature=0, ignore_eos=True))) + "\n" for q in range(5)))
            if p < 3:
                w("cards", "".join(f"{h} {k} mC 44000 uW 300000000 sclk 1700Mhz mclk 1600Mhz used 60000000000 load 9.5\n" for h in range(t - 10, t + 80, 10) for k in c))
            else:
                w("cards", "".join(time.strftime("%Y/%m/%d %H:%M:%S", time.gmtime(h)) + f".120, {k}, 1980 MHz, 2619 MHz, 325.10 W, 77323 MiB, 99 %, x\n" for h in range(t - 10, t + 80, 10) for k in c))
            w("load", "".join(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(h)) + " 12.31 11 10\n" for h in range(t - 10, t + 80, 5)))
            w("log", "engine (v0.34.0) args: {'gpu_memory_utilization': 0.96}\n20536 KV cache blocks fit\nGPU KV cache size: 1,314,304 tokens\n" if side == "vllm" else "x: 17 plans for 1 GPUs, 30720 pages of 16 rows\n")
            S.append(dict(side=side, pair=p, node="A", driver="580.1", cards=c, requests=[n + ".req"], cards_log=n + ".cards", load_log=n + ".load", server_log=n + ".log", asked=n + ".asked"))
    open(f"{d}/line", "w").write("vllm serve m\n")
    head = "\t".join(("row", "made up", hashlib.sha256(b"vllm serve m\n").hexdigest()))
    open(f"{d}/offered", "w").write("\n".join([head] + [f"{x}\tv\t2026-12-28 03:44Z\ta\tv\tline\t" for x in SETTINGS]) + "\n")
    return dict(form=form, context=4096, answers=dict(behind_end=0.0, how="vLLM's own lengths, asked before the comparison"), offered="offered", line="line", text=dict(what="questions of a benchmark", real=True, tokens=16846, different=970), starts=S[:8], more=S[8:])


def test():
    n = 0

    def sub(k, a, b, some=1):
        def f(comparison, d):
            p = f"{d}/{k}"
            t = open(p).read()
            assert a in t, (k, a)
            open(p, "w").write(t.replace(a, b, some))
        return f

    def put(i, **more):
        return lambda comparison, d: comparison["starts"][i].update(more)

    def swap(comparison, d):  # the second pair in the first one's order
        for s in comparison["starts"]:
            if s["pair"] == 2:
                s["side"] = {"ours": "vllm", "vllm": "ours"}[s["side"]]
                s["server_log"] = "1-" + s["side"] + ".log"

    def column(comparison, d, words=True):  # what was sent in requests.jsonl itself, and no file of its own
        for s in comparison["starts"]:
            f = f"{d}/{s['requests'][0]}"
            R, A = [json.loads(l) for l in open(f)], [json.loads(l) for l in open(f"{d}/{s.pop('asked')}")]
            for r, a in zip(R, A):
                r["outcome"]["asked"] = a if words else dict(a, prompt=None)
                if words is None:  # a chat with pictures
                    r["source"]["data"]["asset_bytes"] = 9
            open(f, "w").write("".join(json.dumps(r) + "\n" for r in R))

    def spread(comparison, d, by):  # in the first pair our side's requests come by another clock
        f = f"{d}/{comparison['starts'][0]['requests'][0]}"
        R = [json.loads(l) for l in open(f)]
        for q, r in enumerate(R):
            r["outcome"]["post_timestamp"], r["outcome"]["complete_timestamp"] = by(q, r["outcome"]["post_timestamp"] - q)
        open(f, "w").write("".join(json.dumps(r) + "\n" for r in R))

    def places(comparison, d, held=0):  # each start plays its five requests as chats that all come at once, with 2 places; ours of the first pair gives one of them back late, or never
        for i, s in enumerate(comparison["starts"]):
            f = f"{d}/{s['requests'][0]}"
            R = [json.loads(l) for l in open(f)]
            t = R[0]["outcome"]["post_timestamp"]
            for q, r in enumerate(R):
                r["source"]["data"]["arrival_time_ms"] = 0
                x, long = (t + 10 * q, 10 if q else 9.5) if held == "one" and not i and q > 1 else (t + 10 * (q // 2) + (held if held != "one" and not i and q > 1 else 0), 10)
                r["outcome"].update(post_timestamp=x, complete_timestamp=x + long)
            open(f, "w").write("".join(json.dumps(r) + "\n" for r in R))

    def ended(comparison, d, at=20, starts=99):  # the client kept the place of the end mark in this many starts, and in ours of the first pair it stands there; the comparison's file says nothing of it
        comparison.pop("answers")
        for i, s in enumerate(comparison["starts"][:starts]):
            f = f"{d}/{s['requests'][0]}"
            R = [json.loads(l) for l in open(f)]
            for r in R:
                r["outcome"]["first_end_token"] = 20 if i else at
            open(f, "w").write("".join(json.dumps(r) + "\n" for r in R))

    def words(comparison, d, how=""):  # each start has twelve questions, and ours of the first pair answers them so
        import random
        some = "river stone lamp quiet orange table under seven walks behind garden letter storm yellow copper engine window paper cloud bridge".split()
        for i, s in enumerate(comparison["starts"]):
            f, G = f"{d}/{s['requests'][0]}", random.Random(i)
            R, A = [json.loads(l) for l in open(f)], [json.loads(l) for l in open(f"{d}/{s['asked']}")]
            R, A = [json.loads(json.dumps(R[q % 5])) for q in range(12)], [A[q % 5] for q in range(12)]
            for q, r in enumerate(R):
                r["source"]["data"]["session_id"] = r["outcome"]["request_id"] = f"q{q}"
                own = " ".join(G.choice(some) for _ in range(18))[:100]
                line = f"def case_{4000 + q}(items): return sorted(set(items))  # {4000 + q} 63c37092cc37c60e790942"
                if not i and how in ("circle", "ids"):  # the same few tokens over and over in every second answer, or a text of its own that quotes itself once
                    r["outcome"]["output_token_ids"] = [7, 8, 9, 10, 11, 12, 13, 14, 15, 16] * 9 if how == "circle" and q % 2 else [G.randrange(5000) for _ in range(60)] * (1 if q % 3 else 2)
                if not i and how in ("heads", "canned", "blind"):  # one long head of a call before texts of their own; one text for all; a circle without a word of preview
                    own_ids = [G.randrange(5000) for _ in range(60)]
                    r["outcome"]["output_token_ids"] = dict(heads=list(range(30)) + own_ids, canned=list(range(90)) + [q], blind=[7, 8, 9, 10, 11, 12, 13, 14, 15, 16] * 9)[how]
                    if how == "blind":
                        r["outcome"].pop("output_preview", None)
                        continue
                r["outcome"]["output_preview"] = own if i or how in ("", "circle", "ids") else dict(short="ok }", heads='{"tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "bash", "arguments": "{\\"command', canned=own, tool=('<think> </think> {"name": "bash", "parameters": {"command": "cat /workspace/repository/' + own[:14]) if q % 4 == 0 else own, line=line, blank="\n" * 100 if q % 3 == 0 else own, head='{"name": "bash", "parameters": {' + own[:68], few=line if q == 5 else own)[how]
            open(f, "w").write("".join(json.dumps(r) + "\n" for r in R))
            open(f"{d}/{s['asked']}", "w").write("".join(json.dumps(a) + "\n" for a in A))

    def quick(comparison, d):  # requests by their own hours, no place is ever waited for, and one server is quicker
        spread(comparison, d, lambda q, t: (t + q, t + q + 2))

    def kept(comparison, d, sides, last=6000):  # two places, each chat has a pause behind its last answer, and these sides keep the place for it
        for s in comparison["starts"]:
            f = f"{d}/{s['requests'][0]}"
            R = [json.loads(l) for l in open(f)]
            t = R[0]["outcome"]["post_timestamp"]
            for q, r in enumerate(R):
                r["source"]["data"].update(arrival_time_ms=0, tool_wait_after_ms=last)
                x = t + (10 + last / 1000 * (s["side"] in sides)) * (q // 2)
                r["outcome"].update(post_timestamp=x, complete_timestamp=x + 10)
            open(f, "w").write("".join(json.dumps(r) + "\n" for r in R))

    def passed(comparison, d):  # two places: one of ours in the first pair stays empty until a later chat comes, while an earlier one waits
        for i, s in enumerate(comparison["starts"]):
            f = f"{d}/{s['requests'][0]}"
            R = [json.loads(l) for l in open(f)][:4]
            t = R[0]["outcome"]["post_timestamp"]
            for r, own, (x, y) in zip(R, (0, 0, 0, 10), ((0, 5), (0, 20), (20, 40), (10, 30)) if not i else ((0, 5), (0, 20), (5, 25), (20, 40))):
                r["source"]["data"]["arrival_time_ms"] = 1000 * own
                r["outcome"].update(post_timestamp=t + x, complete_timestamp=t + y)
            open(f, "w").write("".join(json.dumps(r) + "\n" for r in R))
            A = open(f"{d}/{s['asked']}").readlines()
            open(f"{d}/{s['asked']}", "w").writelines(A[:4])

    def data(comparison, d, **more):  # our side's file of the first pair says another pause or hour, and the request goes out by it
        f = f"{d}/{comparison['starts'][0]['requests'][0]}"
        R = [json.loads(l) for l in open(f)]
        R[-1]["source"]["data"].update(more)
        for k in ("post_timestamp", "complete_timestamp"):
            R[-1]["outcome"][k] += 5
        open(f, "w").write("".join(json.dumps(r) + "\n" for r in R))

    def talk(comparison, d, late=0):  # each start's requests are one chat, with pauses of 2 s; our side's last one in the first pair goes out later
        for i, s in enumerate(comparison["starts"]):
            f = f"{d}/{s['requests'][0]}"
            R = [json.loads(l) for l in open(f)]
            t = R[0]["outcome"]["post_timestamp"]
            for q, r in enumerate(R):
                r["source"]["data"].update(session_id="s", round_idx=q, tool_wait_after_ms=2000)
                x = t + 12 * q + (late if not i and q == 4 else 0)
                r["outcome"].update(post_timestamp=x, complete_timestamp=x + 10)
            open(f, "w").write("".join(json.dumps(r) + "\n" for r in R))

    def played(comparison, d, *pairs):  # these pairs alone, each with its cards
        comparison["starts"] = [dict(s, pair=n, cards=c or s["cards"], **more) for n, (p, c, more) in enumerate(pairs, 1) for s in comparison["starts"] if s["pair"] == p]

    def loads(comparison, d, late=0, turned=False):  # each start of the first pair plays two loads; the second begins later on one side, or stands in front
        for s in comparison["starts"][:2]:
            R, f = [json.loads(l) for l in open(f"{d}/{s['requests'][0]}")], [f"{s['side']}.{k}" for k in "ab"]
            for r in R[3:]:
                for k in ("post_timestamp", "complete_timestamp"):
                    r["outcome"][k] += late if s["side"] == "ours" else 0
            for r in R[3:]:
                r["source"]["data"]["arrival_time_ms"] -= 3000
            for n, part in zip(f, (R[:3], R[3:])):
                open(f"{d}/{n}", "w").write("".join(json.dumps(r) + "\n" for r in part))
            s["requests"] = f[::-1] if turned and s["side"] == "ours" else f

    def twice(comparison, d, **said):
        comparison["starts"] += [dict(s, **said) for s in comparison["more"]]

    def setting(name, new):  # the line of one setting in another form
        def f(comparison, d):
            L = open(f"{d}/offered").read().split("\n")
            open(f"{d}/offered", "w").write("\n".join(new if l.startswith(name + "\t") else l for l in L))
        return f

    PLANTS = [  # what is taken out, and the word by which it has to be refused
        (lambda comparison, d: comparison.pop("offered"), "OFFERED"), (sub("line", "serve m", "serve m --block-size 16"), "OFFERED"), (sub("offered", "graphs\tv", "graph\tv"), "OFFERED"),
        (sub("offered", "graphs\tv", "blocks\tv"), "OFFERED"), (setting("rows", "rows\t32\tNOT TRIED\t\t\t\twe had no time for it tonight"), "OFFERED"),
        (setting("rows", "rows\t32\tNOT TRIED\t\t\t\tCANNOT MATTER: at most 32 ask at once"), None), (setting("rows", "rows\t32\tyesterday\ta\tv\tline\t"), "OFFERED"),
        (setting("share", "share\t0.96\t2026-12-28 EDGE\ta\tv\tline\t"), "OFFERED"), (setting("share", "share\t0.96\t2026-12-28 EDGE\ta\tv\tline\tOPEN: 0.98 was not asked by anybody"), None),
        (lambda comparison, d: comparison.pop("text"), "TEXT"), (lambda comparison, d: comparison["text"].pop("different"), "TEXT"), (lambda comparison, d: comparison["text"].update(different=20000), "TEXT"), (lambda comparison, d: comparison["text"].pop("real"), "TEXT"),
        (lambda comparison, d: comparison["text"].update(different=27), "TEXT"),
        (lambda comparison, d: comparison["text"].update(real=False), None), (lambda comparison, d: (comparison["text"].update(real=False), comparison.update(by_token=True)), "TEXT"), (lambda comparison, d: comparison.update(by_token=True), None),
        (setting("says", "says\tv\tSAME BY FORM\t\t\tline\t"), "OFFERED"), (setting("says", "says\tv\tSAME BY FORM\t\tit does\tno-such-log\t"), "OFFERED"), (setting("place", "place\t\tSAME BY FORM\t\tit does\tline\t"), "OFFERED"),
        (loads, None), (lambda comparison, d: loads(comparison, d, turned=True), "ORDER"), (lambda comparison, d: twice(comparison, d, again=True), None), (twice, "ORDER"), (lambda comparison, d: (twice(comparison, d, again=True), comparison["starts"][8].pop("again")), "AGAIN"),
        (lambda comparison, d: (twice(comparison, d, again=True), [s.update(again=True) for s in comparison["starts"] if s["pair"] in (1, 3)]), "AGAIN"),
        (put(0, node="km1-a100"), "NODE"), (put(0, node="B"), "NODE"), (put(1, driver=""), "DRIVER"),
        (sub("1-vllm.log", "(v0.34.0)", ""), "VERSION"), (sub("1-vllm.log", "v0.34.0", "v0.33.1"), "VERSION"),
        (sub("1-vllm.log", "GPU KV cache size", "size"), "ROOM"), (sub("1-ours.log", "pages of", "x"), "ROOM"),
        (sub("2-ours.log", "17 plans", "HIP out of memory\nx: 17 plans"), "MEMORY"), (sub("1-vllm.log", "engine", "W queue_controller.cpp:170] [queue-intercept] device-memory\nengine"), "INTERCEPTED"),
        (lambda comparison, d: open(f"{d}/1-ours.cards", "w").close(), "CLOCKS"), (sub("1-ours.cards", " sclk 1700Mhz", "", 3), "CARDS"),
        (lambda comparison, d: open(f"{d}/1-ours.cards", "a").close() or open(f"{d}/1-ours.cards", "r+").truncate(200), "CLOCKS"),
        (lambda comparison, d: open(f"{d}/3-ours.load", "w").close(), "LOAD"),
        (sub("1-ours.asked", '"max_tokens": 3996', '"max_tokens": 20'), "LENGTH"), (sub("1-vllm.asked", '"ignore_eos"', '"min_tokens": 20, "ignore_eos"'), "LENGTH"),
        (sub("1-vllm.asked", '"max_tokens": 3996, ', ""), "LENGTH"), (lambda comparison, d: open(f"{d}/1-ours.asked", "w").close(), "LENGTH"),
        (sub("1-ours.req", '"output_len_actual": 20', '"output_len_actual": 19'), "ANSWERS"), (sub("1-ours.req", '"prompt_len": 100', '"prompt_len": 101'), "QUESTIONS"),
        (sub("1-vllm.req", '"hung_up"', '"length"'), "ANSWERS"), (sub("1-ours.req", '"hung_up"', '"stop"'), "ANSWERS"),
        (lambda comparison, d: (comparison.update(natural_end=True), sub("1-ours.req", '"hung_up"', '"stop"')(comparison, d), sub("1-ours.req", '"output_len_actual": 20', '"output_len_actual": 7')(comparison, d)), None),
        (lambda comparison, d: (comparison.update(natural_end=True), sub("1-ours.req", '"hung_up"', '"length"')(comparison, d)), "ANSWERS"),
        (column, None), (lambda comparison, d: (column(comparison, d), sub("1-ours.req", '"max_tokens": 3996', '"max_tokens": 3995')(comparison, d)), "LENGTH"),
        (lambda comparison, d: column(comparison, d, None), "LENGTH"), (lambda comparison, d: (column(comparison, d, None), [sub(f"{p}-{side}.req", f'"max_tokens": {3996 - q}, ', "")(comparison, d) for p in range(1, 5) for side in ("ours", "vllm") for q in range(5)]), None),
        (sub("1-ours.req", '"output_len_target": 20', '"asset_bytes": 9, "output_len_target": 20'), "QUESTIONS"), (sub("1-ours.req", '"s0_round_0"', '"s9_round_0"'), "QUESTIONS"), (lambda comparison, d: (column(comparison, d, None), sub("1-ours.req", '"max_tokens": 3996', '"max_tokens": 20')(comparison, d)), "LENGTH"),
        (lambda comparison, d: [s.update(place="0,1" if (s["pair"] + (s["side"] == "ours")) % 2 else "2,3", cards=s["cards"]) for s in comparison["starts"]], None),
        # ways for a length to hide: a prompt told longer than it is, a chat called one with pictures, a request
        # too many, another body, a length deeper in it
        (lambda comparison, d: sub("1-ours.asked", '"prompt": 100, "body": {"max_tokens": 3996', '"prompt": 4076, "body": {"max_tokens": 20')(comparison, d), "LENGTH"),
        (lambda comparison, d: sub("1-ours.asked", '"prompt": 100, "body": {"max_tokens": 3996, ', '"prompt": null, "body": {')(comparison, d), "LENGTH"), (lambda comparison, d: column(comparison, d, 0), "LENGTH"),
        (lambda comparison, d: open(f"{d}/1-ours.asked", "a").write(open(f"{d}/1-ours.asked").readline()), "LENGTH"), (sub("1-ours.asked", '"temperature": 0', '"temperature": 1'), "BODIES"), (sub("1-ours.asked", '"temperature": 0', '"model": "m", "temperature": 0'), None),
        (lambda comparison, d: [sub(f"1-{x}.asked", '"temperature": 0', '"extra_body": {"max_tokens": 20}, "temperature": 0')(comparison, d) for x in ("ours", "vllm")], "LENGTH"),
        (lambda comparison, d: played(comparison, d, (1, None, {})), "ORDER"), (lambda comparison, d: played(comparison, d, (1, None, {}), (2, None, {})), None),
        (lambda comparison, d: twice(comparison, d, again=True) or comparison["starts"].extend([dict(s, pair=7) for s in comparison["starts"][8:10]]), "AGAIN"),
        (lambda comparison, d: comparison.pop("answers"), "ANSWERS"), (lambda comparison, d: comparison["answers"].update(behind_end=0.3), "ANSWERS"), (lambda comparison, d: comparison["answers"].update(behind_end=True), "ANSWERS"), (lambda comparison, d: comparison["answers"].update(how=" "), "ANSWERS"),
        (ended, None), (lambda comparison, d: ended(comparison, d, 12), "ANSWERS"), (lambda comparison, d: ended(comparison, d, None), None), (lambda comparison, d: ended(comparison, d, 20, 1), "ANSWERS"), (words, None), (lambda comparison, d: words(comparison, d, "line"), "REPEATS"), (lambda comparison, d: words(comparison, d, "blank"), "REPEATS"), (lambda comparison, d: words(comparison, d, "head"), None), (lambda comparison, d: words(comparison, d, "few"), None), (lambda comparison, d: words(comparison, d, "circle"), "REPEATS"), (lambda comparison, d: words(comparison, d, "ids"), None), (lambda comparison, d: words(comparison, d, "tool"), None),
        (lambda comparison, d: words(comparison, d, "short"), "REPEATS"), (lambda comparison, d: words(comparison, d, "heads"), None), (lambda comparison, d: words(comparison, d, "canned"), "REPEATS"), (lambda comparison, d: words(comparison, d, "blind"), "REPEATS"), (lambda comparison, d: ended(comparison, d, 0), "ANSWERS"), (lambda comparison, d: ended(comparison, d, 21), "ANSWERS"),
        (quick, None), (lambda comparison, d: kept(comparison, d, ()), None), (lambda comparison, d: kept(comparison, d, ("ours", "vllm")), None), (lambda comparison, d: kept(comparison, d, ("ours",)), "PACE"), (passed, "PACE"),
        (places, None), (lambda comparison, d: places(comparison, d, 5), "PACE"), (lambda comparison, d: places(comparison, d, "one"), "PACE"), (lambda comparison, d: data(comparison, d, arrival_time_ms=9000), "QUESTIONS"), (lambda comparison, d: data(comparison, d, tool_wait_after_ms=5000), "QUESTIONS"),
        (lambda comparison, d: spread(comparison, d, lambda q, t: (t + (1000 if q == 4 else q), t + (1000.5 if q == 4 else q + 60))), "PACE"), (lambda comparison, d: spread(comparison, d, lambda q, t: (t, t + 60)), "PACE"),
        (talk, None), (lambda comparison, d: talk(comparison, d, 3), "PACE"), (lambda comparison, d: talk(comparison, d, -3), "PACE"), (put(0, cards=[]), "CARDS"), (put(0, cards=["0", "0"]), "CARDS"), (lambda comparison, d: spread(comparison, d, lambda q, t: (t + (0 if not q else 1000), t + 60 + (0 if not q else 1000))), "PACE"), (lambda comparison, d: spread(comparison, d, lambda q, t: (t + 61 * q, t + 61 * q + 60)), "PACE"),
        (lambda comparison, d: (comparison.update(natural_end=True), sub("1-ours.req", '"hung_up"', '"stop"')(comparison, d), sub("1-ours.req", '"output_len_actual": 20', '"output_len_actual": 0')(comparison, d)), "ANSWERS"),
        (lambda comparison, d: comparison["text"].update(what="            "), "TEXT"), (lambda comparison, d: comparison["text"].update(real=False, tokens=True, different=True), "TEXT"), (setting("rows", "rows\t32\t2026-12-28\ta\tv\t.\t"), "OFFERED"),
        (lambda comparison, d: (lambda L: open(f"{d}/3-ours.load", "w").writelines(L[3:]))(open(f"{d}/3-ours.load").readlines()), "LOAD"),
        (lambda comparison, d: comparison["starts"].pop(), "PAIRS"), (put(0, asked="none"), "FILES"), (lambda comparison, d: comparison.update(form="saved"), "ORDER"), (swap, "ORDER"),
    ]
    whole = 0
    for form in ("beside", "alternate"):
        own = [(lambda comparison, d: loads(comparison, d, late=40), "ORDER"), (lambda comparison, d: loads(comparison, d, late=5), None), (lambda comparison, d: [s.update(cards=[{1: "01", 2: "20", 3: "01", 4: "20"}[s["pair"]][s["side"] == "vllm"]]) for s in comparison["starts"]], "ORDER"),
               (lambda comparison, d: [s.update(cards=[str(int(s["side"] == "vllm"))], place=("0,1", "2,3")[(s["pair"] + (s["side"] == "vllm")) % 2]) for s in comparison["starts"]], "ORDER"), (lambda comparison, d: [s.update(place="0,1" if s["side"] == "ours" else "2,3") for s in comparison["starts"]], "ORDER")] * (form == "beside")
        for plant, word in [(None, None), *PLANTS, *own]:
            if plant is swap and form == "beside":
                plant = lambda comparison, d: [s.update(cards=["7"]) for s in comparison["starts"][:2]]  # both on one card
            with tempfile.TemporaryDirectory() as d:
                comparison = made(form, d)
                if plant:
                    plant(comparison, d)
                bad, _ = judge(comparison, lambda f: os.path.join(d, f))
                got = {re.sub(r"^pair \d+(, \w+)?: ", "", b).split(":")[0] for b in bad}
                assert (word in got) if word else not bad, (form, word, bad)
                n, whole = n + 1, whole + (not word)
    for plant, word in ((None, "at its best as far as asked"), (setting("rows", "rows\t32\tNOT TRIED\t\t\t\tOPEN: 64 was not asked by anybody"), "NOT at its best; nobody asked rows")):
        with tempfile.TemporaryDirectory() as d:
            comparison = made("beside", d)
            if plant:
                plant(comparison, d)
            bad, told = judge(comparison, lambda f: os.path.join(d, f))
            assert not bad and any(t.startswith("vLLM's line") and t.endswith(word) for t in told), (word, bad, told[:1])
    print(f"TEST: {n} comparisons, {whole} whole ones pass, {n - whole} planted ones refused by name")


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        test()
    elif len(sys.argv) == 2:
        sys.exit(main(sys.argv[1]))
    else:
        sys.exit(__doc__)
