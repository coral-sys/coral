#!/usr/bin/env python3
"""fair.py COMPARISON.json: were both servers of a speed comparison asked under the same conditions? Reads files only, starts nothing, prints no speed. Exit 0 FAIR, 1 REFUSED (each lack by name), 2 the comparison's file is not to be read.
fair.py --test: a made-up comparison passes, and each condition taken out of it once is refused by its own name.

COMPARISON.json, written by the comparison's own judge; paths may be relative to it:
  form     "beside": both of a pair on one node, each load begun together (30 s), on cards of their own that change sides from pair to pair; "alternate": one after the other on the same cards, vLLM first in every other pair. Either has two pairs at the least; in each load both had as many chats at once, and every request went out when it could (1 s): behind its chat's last answer and the pause recorded there, a chat's first one at its own hour or when a place was free, one chat for each that ended
  context  the words that both servers take, prompt and answer together
  natural_end  true: the model's own word ends an answer (finish_reason "stop"), or the client at the file's number; if not said, only the client does
  gap_s    the longest time without a reading of a card (15 if not said)
  neighbour  on a TPU machine, form "beside", where no start was played alone: the COMPARISON.json files of levels with at least as many users, on the same halves by the same builds, that have such starts and are FAIR
  unknown  sentences: what the client's records cannot say, which is told and not held (client_level.py writes them)
  starts   for each start: side "ours" or "vllm", pair (a number), node (ONE LETTER, no host's name), driver, cards (their names in cards_log), requests (Request Factory's requests.jsonl, one a load), cards_log, server_log, and load_log if cards_log has no load of the host; place, the pair of cards as the
           job dealt it ("0,1"), where the cards' names are others on each node; asked, a file, where requests.jsonl has no column of that name; on a TPU machine server, the number of the process that this start began (its children keep it as their session); version, words that are told; build, what our side calls its build, asked on a TPU machine: "served", or words with "unverified" in them, and its log may not say otherwise. A comparison played by an unverified build is one for that build, and the last line says so; client, form "beside", the name of its load in the readings ("vllm/c32/start1"); alone, true: the same server on the same half once more, the other half empty, for the pair of that number;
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
  1798389826 tpu linux 6.8.0-1021 sees machine chips 0,1,2,3,4,5,6,7 link 32.0x16 held 0,1,2,3,4,5,6,7@174465/173620/1798389000/python3 load 12.31 cores 2200-3500Mhz free 274100MiB shm 84000MiB server 9500MiB builds none cpus 32 throttled 0 servers 173620:0-15 clients vllm/c32/start1:0-15 heat,clock,power not-readable
The third is a TPU machine's, by readings.py, one line a reading for all chips. held: none, or chips@process/session/begun/name, several with ";" between them. sees: machine, or container, where /proc shows its own processes alone. Nobody can read heat, clock and power of a chip there, which fair.py TELLS each time. It holds what can be read: a reading before, all through and behind the questions; every chip held by the start's own server and by nobody else; a server of its own for each start; nothing that builds; one PCI link; the Linux that driver names
On a TPU machine "beside" means two halves, each some chips and some processors, always the same ones together. Held of it: the halves change sides from pair to pair; each server holds its own chips alone, and the others are the other one's of its pair; server and client of a side keep to that side's processors, as many as the other side's, none of them shared, together no more than the container may use (cpus); both loads begin within 5 s
and run at once for half of the longer one; and the neighbour moves nothing: for each side at least two starts alone, and of each of the four numbers of docs/development.md the mean moves by under 2 % between them and the pair's own starts. "servers" and "clients" in a line are the processors that their threads may run on
load_log: 2026-12-27T21:36:30Z 12.31 .."""
import calendar, collections, hashlib, json, os, re, sys, tempfile, time
MI = re.compile(r"^(\d{10}) (\S+) mC (\d+) uW (\d+) sclk (\d+)Mhz mclk (\d+)Mhz used (\d+)(?: load ([\d.]+))?$")
NV = re.compile(r"^(\d{4})/(\d\d)/(\d\d) (\d\d):(\d\d):(\d\d)[.\d]*, (\w+), (\d+) MHz, (\d+) MHz, ([\d.]+) W, (\d+) MiB")
TPU = re.compile(r"^(\d{10}) tpu linux (\S+) sees (machine|container) chips ([\w,]+) link (\S+) held (\S+) load ([\d.]+) cores (\S+) free (\d+)MiB shm (\d+)MiB server (\d+)MiB builds (\S+)(?: cpus (\d+) throttled (\d+|unknown) servers (\S+) clients (\S+))? heat,clock,power not-readable$")
HELD = re.compile(r"([\w,]+)@(\d+)/(\d+)/(\d+)/[^\s;]+")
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


UNVERIFIED = "UNVERIFIED BUILD"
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


def places(words):
    """{name: the processors} of "a:0-15,90;b:16-31"."""
    said = {}
    for x in words.split(";") if words != "none" else ():
        name, _, spans = x.rpartition(":")
        said[name] = {n for a, _, b in (y.partition("-") for y in spans.split(",") if y != "unknown") for n in range(int(a), int(b or a) + 1)}
    return said


def four(R):
    """The four numbers of docs/development.md, as score.py of the bench has them; None where the records have no times of tokens."""
    O = [r["outcome"] for r in R]
    if any(o.get("first_ms") is None or o.get("last_ms") is None for o in O):
        return None
    def rank(v, tenths):  # between two ranks by the line between them
        v = sorted(v)
        low, over = divmod((len(v) - 1) * tenths, 10)
        return v[low] + (v[low + 1] - v[low]) * over / 10 if over else v[low]
    a_token = [(o["last_ms"] - o["first_ms"]) / (o["output_len_actual"] - 1) for o in O if o["output_len_actual"] > 1] or [0]
    return {"tokens a second": sum(o["output_len_actual"] for o in O) / (max(o["post_timestamp"] + o["last_ms"] / 1000 for o in O) - min(o["post_timestamp"] for o in O)), "first token p50": rank([o["first_ms"] for o in O], 5), "a token p50": rank(a_token, 5), "a token p90": rank(a_token, 9)}


MOVED = 0.02  # by how much a neighbour may move a number


def moved(alone, pair):
    """How far each number of the pair's own starts lies from the same server's alone, by the means; and how far the starts of one kind lie apart at the most."""
    mean = lambda R, x: sum(r[x] for r in R) / len(R)
    apart = max((max(r[x] for r in R) - min(r[x] for r in R)) / (mean(R, x) or 1) for R in (alone, pair) for x in alone[0])
    return {x: mean(pair, x) / mean(alone, x) - 1 if mean(alone, x) else float(mean(pair, x) != 0) for x in alone[0]}, apart


def cards(path):
    """The readings by card: hour, core clock, memory clock, W, GB held, the host's load or None; how many lines are no reading; and the readings of a TPU machine."""
    C, H, odd = {}, [], 0
    for l in open(path):
        if m := MI.match(l.strip()):
            C.setdefault(m[2], []).append((int(m[1]), int(m[5]), int(m[6]), int(m[4]) / 1e6, int(m[7]) / 1e9, float(m[8]) if m[8] else None))
        elif m := NV.match(l.strip()):
            t = calendar.timegm(tuple(int(m[i]) for i in range(1, 7)))
            C.setdefault(m[7], []).append((t, int(m[8]), int(m[9]), float(m[10]), int(m[11]) * 2**20 / 1e9, None))
        elif (m := TPU.match(l.strip())) and (m[6] == "none" or all(map(HELD.fullmatch, m[6].split(";")))):
            held = [(set(x[1].split(",")), int(x[2]), int(x[3]), int(x[4]), x[0]) for x in map(HELD.fullmatch, m[6].split(";")) if x]
            H.append(dict(t=int(m[1]), linux=m[2], sees=m[3], chips=m[4].split(","), link=m[5], held=held, load=float(m[7]), cores=m[8], free=int(m[9]), shm=int(m[10]), server=int(m[11]), builds=m[12], cpus=m[13] and int(m[13]), throttled=m[14], servers=places(m[15] or "none"), clients=places(m[16] or "none")))
        else:
            odd += bool(l.strip())
    return C, odd, H


def tpu(s, H, a, b, gap, log, form):
    """What lacks in a TPU machine's readings of one start, what they tell, and what its pair is held against."""
    bad, told = [], {"heat, clock and power of the chips": "NOT READABLE on this machine, so nothing shows that they were the same for both"}
    W = sorted((x for x in H if a - gap <= x["t"] <= b + gap), key=lambda x: x["t"])
    if not W:
        return ["READINGS: none"], told, {}
    h = holes(a, b, [x["t"] for x in W])
    if h > gap or W[0]["t"] > a or W[-1]["t"] < b:
        bad.append(f"READINGS: {h:.0f} s without one, or none before or behind the questions")
    during = [x for x in W if x["t"] <= a][-1:] + [x for x in W if a < x["t"] <= b]
    own, said = {s["server"]} if s.get("server") else set(), {int(x) for x in re.findall(r"\((?:APIServer|EngineCore\w*) pid=(\d+)\)", log)}
    if own and s["side"] == "vllm" and not own <= said:
        bad.append(f"HELD: the server named, {s['server']}, is no process of its log")
    own = own or said
    if not own:
        bad.append("HELD: the start's own server is not named by its process number")
    mine, chips = lambda x: x[1] in own or x[2] in own, set(map(str, s["cards"]))
    if without := [x for x in during if chips - set().union(*(y[0] for y in x["held"] if mine(y)))]:
        bad.append(f"HELD: at {len(without)} of {len(during)} readings the start's own server did not hold all of its chips")
    other = [y for x in during for y in x["held"] if own and not mine(y)]
    if taken := [y[4] for y in other if form != "beside" or y[0] & chips]:
        bad.append(f"HELD: another process held a chip, {len(taken)} times: {taken[0]}")
    if s.get("alone") and other:
        bad.append(f"NEIGHBOUR: played alone, and the other half was held: {other[0][4]}")
    if more := [y[4] for x in during for y in x["held"] if mine(y) and y[0] - chips]:
        bad.append(f"HELD: the start's own server held chips that are not its own: {more[0]}")
    key = dict(tpu=True, others={(y[1], y[3], y[4]) for y in other})
    if form == "beside":
        servers, clients = ([x[what].get(name, set()) for x in during for name in who] for what, who in (("servers", {str(y[2]) for x in during for y in x["held"] if mine(y)}), ("clients", [s.get("client")])))
        key["processors"], key["cpus"] = frozenset(set().union(*servers, *clients)), min((x["cpus"] or 0 for x in during), default=0)
        for who, seen in (("server", servers), ("client", clients)):
            if not any(seen):
                bad.append(f"PROCESSORS: the readings do not show those of the start's {who}")
        told["processors of the half"] = len(key["processors"])
    held_back = [int(x["throttled"]) for x in during if str(x["throttled"]).isdigit()]
    told["ms in which the container had used up its processors"] = (held_back[-1] - held_back[0]) // 1000 if held_back else "not readable"
    if built := [x["builds"] for x in during if x["builds"] != "none"]:
        bad.append(f"BUILDS: at {len(built)} of {len(during)} readings the machine built something: {built[0]}")
    links = sorted({x["link"] for x in W})
    if len(links) > 1:
        bad.append(f"LINK: the chips' PCI link changed: {links}")
    if any(x["linux"] not in str(s.get("driver")) for x in W):
        bad.append(f"DRIVER: the readings are of Linux {W[0]['linux']}, and driver does not say so")
    if any(x["sees"] == "container" for x in W):
        told["processes of the machine outside this container"] = "NOT VISIBLE, so a build or a load there shows in the host's load alone"
    build = re.search(r"\[libtpu\] init: build=(\S+)", log)
    readable = lambda x: x.replace("unknown", "not readable")
    told |= {"PCI link": readable(links[0]), "host cores": readable(during[0]["cores"]), "MiB free on the host at the least": min(x["free"] for x in W), "MiB free in /dev/shm at the least": min(x["shm"] for x in W), "MiB of all that hold chips at the most": max(x["server"] for x in W), "libtpu": build[1] if build else "not in its log"}
    return bad, told, dict(key, link=links, fresh={(y[1], y[3]) for x in during for y in x["held"] if mine(y)})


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


def start(s, context, gap, at, natural, form="alternate"):
    """What lacks in one start, what it tells, and what its pair is held against."""
    bad, told, key = [], {}, {}
    if s.get("version"):
        told["called"] = s["version"]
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
    key = dict(asked=sorted((o["request_id"], d.get("prompt_len"), d.get("asset_bytes"), d["output_len_target"], d.get("session_id"), d.get("round_idx"), d.get("tool_wait_after_ms"), d.get("arrival_time_ms"), d.get("order")) for o, d in zip(O, D)), a=a, b=b, cards=tuple(sorted(map(str, s["cards"]))), place=s.get("place"))
    key["loads"] = [(sorted(r["outcome"]["request_id"] for r in f), min(r["outcome"]["post_timestamp"] for r in f)) for f in F]
    key["pace"] = [pace(f) for f in F]
    key["four"], key["called"] = four(R) if len(F) == 1 else None, (s.get("version"), s.get("build"))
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
        told["answers blank, in a circle, all alike"] = ", ".join(f"{100 * x:.0f} %" for x in parts) + ("" if any(o.get("output_token_ids") for o in O) else " (circles not looked for: no token numbers kept)") + ("" if any(o.get("output_preview") is not None for o in O) else " (blank ones not looked for: no text kept)")
        if sum(parts) > MOST:
            bad.append("REPEATS: of the answers' tokens {:.0f} % are in blank answers, {:.0f} % in answers that run in a circle, {:.0f} % in answers that say what most others say".format(*(100 * x for x in parts)))
    # the cards and the host, before, all through and behind
    def have(what, read):  # a file that is not there is one lack, and the others are looked for all the same
        try:
            return read(at(s[what]))
        except (OSError, KeyError) as e:
            bad.append(f"FILES: {what}: {type(e).__name__}")

    T = open(at(s["server_log"]), errors="replace").read()  # the server's own words
    C, odd, H = have("cards_log", cards) or ({}, 0, [])
    if odd:
        bad.append(f"CARDS: {odd} lines that are no reading")
    L = [(x[0], x[5]) for v in C.values() for x in v if x[5] is not None] or [(x["t"], x["load"]) for x in H if a - gap <= x["t"] <= b + gap] or (have("load_log", loads) or [] if "load_log" in s else [])
    X = []
    if H:
        if C:
            bad.append("CARDS: readings of a TPU machine and of cards in one file")
        lacks, says, more = tpu(s, H, a, b, gap, T, form)
        bad, told, key = bad + lacks, told | says, key | more
    for c in map(str, s["cards"]) if not H else ():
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
    if re.search(r"out of memory|OutOfMemory", T, re.I):
        bad.append("MEMORY: its log has an out of memory")
    if s["side"] == "ours":
        build, trial = s.get("build", "" if H else "served"), "UNVERIFIED TEST BUILD" in T
        key["unverified"] = "unverified" in str(build) or trial
        if key["unverified"]:
            told["our build"] = UNVERIFIED
        if build and build != "served" and not key["unverified"] or not build and not trial:
            bad.append(f"BUILD: neither its start's words nor its log say what build ours is: {build!r}")
        if build == "served" and trial:
            bad.append("BUILD: called served, and its log says UNVERIFIED TEST BUILD")
    if "[queue-intercept]" in T:
        bad.append("INTERCEPTED: a profiler stands between it and the card's queues (ROCPROFILER_REGISTER_ENABLED=0 takes it away)")
    if s["side"] == "vllm":
        v = re.search(r"\(v(\d+\.\d+\.\d+)\)|version (\d+\.\d+\.\d+)", T)
        room = dict(re.findall(r"(?m)^(?:\((EngineCore\w* pid=\d+)\))?.*[GT]PU KV cache size: ([\d,]+) tokens", T))  # by engine: a server may run several copies
        share, blocks = re.search(r"'gpu_memory_utilization': ([\d.]+)", T), re.search(r"(\d+) KV cache blocks|kv_cache_config\.num_blocks=(\d+)", T)
        key["version"] = (v[1] or v[2]) if v else None
        if not v:
            bad.append("VERSION: vLLM's is not in its log")
        room = [int(x.replace(",", "")) for x in room.values()]
        words = sum(room)
        told["share of the card"] = share[1] if share else "its default"
        if blocks and words:
            told["words a block"] = room[0] // int(blocks[1] or blocks[2])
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


def halves(o, v):
    """What lacks in how a pair's two sides share a TPU machine."""
    bad = []
    for name, x, y in (("ours", o, v), ("vllm", v, o)):
        if strange := [z for z in x["others"] if z[:2] not in y["fresh"]]:
            bad.append(f"HELD: beside {name}, a process that is not the pair's other server held a chip: {strange[0][2]}")
    a, b = o["processors"], v["processors"]
    if a & b:
        bad.append(f"PROCESSORS: both sides may run on {len(a & b)} of them")
    if len(a) != len(b):
        bad.append(f"PROCESSORS: not half each: ours has {len(a)}, vLLM {len(b)}")
    if len(a | b) > min(o["cpus"], v["cpus"]):
        bad.append(f"PROCESSORS: {len(a | b)} together, and the container may use {min(o['cpus'], v['cpus'])} at once, so one side can take the other's")
    return bad


def neighbour(comparison, K, gap, at):
    """Whether the other half moves a server's numbers: what lacks, and what it tells."""
    bad, told, by = [], [], {}
    of = {}
    for k in K.values():
        of.setdefault(k.get("cards"), set()).add(k.get("processors"))
    if any(len(x) > 1 for x in of.values()):
        bad.append("PROCESSORS: a half had other processors in another start")
    A = [s for s in comparison["starts"] if s.get("alone")]
    if not A and comparison.get("neighbour"):
        users = lambda K: max((w[0][0] for k in K.values() for w in k.get("pace", ())), default=0)
        found = []
        for f in comparison["neighbour"]:
            other = json.load(open(at(f)))
            lacks, says = judge(other, lambda x: os.path.join(os.path.dirname(at(f)), x)) if any(s.get("alone") for s in other["starts"]) else (["no start alone"], [])
            if lacks:
                bad.append(f"NEIGHBOUR: the comparison that has the starts alone is not fair itself: {lacks[0]}")
                continue
            there = {(s["pair"], s["side"]): start(s, other["context"], gap, lambda x: os.path.join(os.path.dirname(at(f)), x), bool(other.get("natural_end")), "beside")[2] for s in other["starts"] if not s.get("alone")}
            same = lambda K: ({(k.get("cards"), k.get("processors")) for k in K.values()}, {(side, k.get("called")) for (_, side), k in K.items()})
            if same(there) != same(K):
                bad.append("NEIGHBOUR: the comparison that has the starts alone was played on other halves or by other builds")
            found.append(users(there))
            told += [f"at {users(there)} users: {x}" for x in says if x.startswith("neighbour")]
        if not found or max(found) < users(K):
            bad.append(f"NEIGHBOUR: no start alone with as many users as here, {users(K)}")
        return bad, told
    for s in A:
        name, pair = f"pair {s['pair']}, {s['side']}, alone", K.get((s["pair"], s["side"]))
        try:
            lacks, _, k = start(s, comparison["context"], gap, at, bool(comparison.get("natural_end")), "beside")
        except (OSError, ValueError, KeyError) as e:
            lacks, k = [f"FILES: {type(e).__name__}: {e}"], {}
        bad += [f"{name}: {x}" for x in lacks]
        if not pair or not pair.get("four") or not k.get("four"):
            bad.append(f"{name}: NEIGHBOUR: no such start in the pair, or the records have no times of tokens")
        elif any(k.get(x) != pair.get(x) for x in ("asked", "bodies", "cards", "processors", "called", "unverified")):
            bad.append(f"{name}: NEIGHBOUR: other requests, another half or another build than the pair's own start")
        elif k["fresh"] & pair["fresh"]:
            bad.append(f"{name}: FRESH: the same server as in the pair's own start")
        else:
            by.setdefault(s["side"], {})[s["pair"]] = (k["four"], pair["four"])
    for side in ("ours", "vllm"):
        runs = list(by.get(side, {}).values())
        if len(runs) < 2:
            bad.append(f"NEIGHBOUR: {side} was played alone {len(runs)} times, two are asked")
            continue
        by_how, apart = moved(*zip(*runs))
        said = ", ".join(f"{x} {100 * y:+.1f} %" for x, y in by_how.items())
        told.append(f"neighbour, {side}: what the other half moves, by the means of {len(runs)}: {said}")
        if apart >= MOVED:
            told.append(f"NOT KNOWN: whether that is the neighbour or chance: starts of {side} of one kind lie up to {100 * apart:.1f} % apart")
        if far := [f"{x} by {100 * y:+.1f} %" for x, y in by_how.items() if abs(y) >= MOVED]:
            bad.append(f"NEIGHBOUR: the other half moves {side}: {', '.join(far)}")
    return bad, told


def judge(comparison, at):
    bad, told, K = [], [], {}
    form, gap, S = comparison["form"], comparison.get("gap_s", 15), [s for s in comparison["starts"] if not s.get("alone")]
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
        told.append("answers end by themselves and may differ in length: read answers a minute beside tokens a second")
    told += [f"NOT KNOWN: {x}" for x in comparison.get("unknown", [])]
    for s in S:
        name = f"pair {s['pair']}, {s['side']}"
        if (s["pair"], s["side"]) in K:
            bad.append(f"{name}: PAIRS: is there twice")
        try:
            b, t, k = start(s, comparison["context"], gap, at, bool(comparison.get("natural_end")), form)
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
        if o.get("link") != v.get("link"):
            bad.append(f"pair {p}: LINK: two PCI links, {o.get('link')} and {v.get('link')}")
        if form == "beside":
            if set(o["cards"]) & set(v["cards"]) or len(o["cards"]) != len(v["cards"]):
                bad.append(f"pair {p}: ORDER: not on as many cards of their own")
            near = 5 if o.get("tpu") or v.get("tpu") else 30
            if same and max(abs(x - y) for (_, x), (_, y) in zip(o["loads"], v["loads"])) > near:
                bad.append(f"pair {p}: ORDER: a load began more than {near} s later on one side")
            if o.get("tpu") and v.get("tpu"):
                bad += [f"pair {p}: {x}" for x in halves(o, v)]
                at_once = max(0, min(o["b"], v["b"]) - max(o["a"], v["a"])) / max(o["b"] - o["a"], v["b"] - v["a"])
                told.append(f"pair {p}: both loads ran at once for {100 * at_once:.0f} % of the longer one")
                if at_once < 0.5:
                    bad.append(f"pair {p}: ORDER: both loads ran at once for {100 * at_once:.0f} % of the longer one")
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
    if form == "beside" and any(k.get("tpu") for k in K.values()):
        more, says = neighbour(comparison, K, gap, at)
        bad, told = bad + more, told + says
    elif any(s.get("alone") for s in comparison["starts"]):  # nobody would judge it, and nobody would be told
        bad.append("NEIGHBOUR: a start is marked as played alone; only two halves of a TPU machine, side by side, have such")
    if len({k.get("version") for (p, side), k in K.items() if side == "vllm" and k.get("version")}) > 1:
        bad.append("VERSION: two of vLLM's in one comparison")
    if old := [x for x, times in collections.Counter(x for k in K.values() for x in k.get("fresh", ())).items() if times > 1]:
        bad.append(f"FRESH: process {old[0][0]} is the server of two starts")
    if len({k["unverified"] for k in K.values() if "unverified" in k}) > 1:
        bad.append("BUILD: a verified and an unverified one of ours in one comparison")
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
    open_ = [x for x in ("NOT READABLE", "NOT VISIBLE", "NOT KNOWN") if any(x in t for t in told)]
    name = f"FAIR, FOR AN {UNVERIFIED}" if any(UNVERIFIED in t for t in told) else "FAIR"
    print(f"FAIR: REFUSED, {len(bad)} by name" if bad else f"{name}: {len(comparison['starts'])} starts, every condition there" + f", but for what is told as {' or '.join(open_)}" * bool(open_))
    return bool(bad)


def made(form, d, chips=False, fixed=False):
    """A comparison of four pairs that has every condition; behind it on the disk, the first and the third once more, as 5 and 6."""
    S, T = [], 1_798_000_000
    for p in range(1, 7):
        order = ("vllm", "ours") if p % 2 or p > 4 else ("ours", "vllm")
        for i, side, alone in [(i, side, alone) for alone in ((0, 1) if chips and form == "beside" else (0,)) for i, side in enumerate(order)]:
            t, n = T + 1000 * p + (300 * alone * (i + 1) if form == "beside" else 400 * i), f"{p}-{side}" + "-alone" * alone
            c, own, half = [str(i)] if form == "beside" else list("01234567") if chips else ["0"], 100 * p + i + 20 * alone, i if not fixed else int(side == "ours")
            if chips and form == "beside":
                c = ["0123", "4567"][half]
                c = list(c)
            w = lambda k, x: open(f"{d}/{n}.{k}", "w").write(x)
            w("req", "".join(json.dumps(dict(source=dict(data=dict(session_id=f"s{q}", round_idx=0, prompt_len=100 + q, output_len_target=20, arrival_time_ms=1000 * q)), outcome=dict(request_id=f"s{q}_round_0", status="SUCCESS", finish_reason="hung_up", output_len_actual=20, post_timestamp=t + q, complete_timestamp=t + 60 + q, first_ms=500 + q, last_ms=60000))) + "\n" for q in range(5)))
            w("asked", "".join(json.dumps(dict(prompt=100 + q, body=dict(max_tokens=4096 - 100 - q, temperature=0, ignore_eos=True))) + "\n" for q in range(5)))
            if chips:
                both = [(c, own, half, side)] + ([(list(["4567", "0123"][half]), 100 * p + 1 - i, 1 - half, order[1 - i])] if form == "beside" and not alone else [])
                on = ["0-15", "45-60"]
                last = f"cpus 32 throttled 7 servers {';'.join(f'{x[1]}:{on[x[2]]}' for x in both)} clients {';'.join(f'{x[3]}/c5/start{p}:{on[x[2]]}' for x in both)} " if form == "beside" else ""
                w("cards", "".join(f"{h} tpu linux 6.8.0-1021 sees machine chips 0,1,2,3,4,5,6,7 link 32.0x16 held {';'.join(f'{chr(44).join(x[0])}@{x[1] + 50}/{x[1]}/{t - 90}/x' for x in both)} load 9.50 cores 2200-3500Mhz free 274100MiB shm 84000MiB server 9500MiB builds none {last}heat,clock,power not-readable\n" for h in range(t - 10, t + 80, 10)))
            elif p < 3:
                w("cards", "".join(f"{h} {k} mC 44000 uW 300000000 sclk 1700Mhz mclk 1600Mhz used 60000000000 load 9.5\n" for h in range(t - 10, t + 80, 10) for k in c))
            else:
                w("cards", "".join(time.strftime("%Y/%m/%d %H:%M:%S", time.gmtime(h)) + f".120, {k}, 1980 MHz, 2619 MHz, 325.10 W, 77323 MiB, 99 %, x\n" for h in range(t - 10, t + 80, 10) for k in c))
            w("load", "".join(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(h)) + " 12.31 11 10\n" for h in range(t - 10, t + 80, 5)))
            w("log", "engine (v0.34.0) args: {'gpu_memory_utilization': 0.96}\n20536 KV cache blocks fit\nGPU KV cache size: 1,314,304 tokens\n" if side == "vllm" else "x: 17 plans for 1 GPUs, 30720 pages of 16 rows\n")
            S.append(dict(side=side, pair=p, node="A", driver="580.1", cards=c, requests=[n + ".req"], cards_log=n + ".cards", load_log=n + ".load", server_log=n + ".log", asked=n + ".asked"))
            if chips:
                S[-1].update(server=own, driver="vfio of Linux 6.8.0-1021", build="served")
                S[-1].pop("load_log")
                if form == "beside":
                    S[-1].update(client=f"{side}/c5/start{p}", **dict(alone=True) if alone else {})
                if side == "vllm":
                    w("log", f"(APIServer pid={own}) version 0.35.0\n(APIServer pid={own}) args: {{'gpu_memory_utilization': 0.9}}\n(EngineCore pid={own + 50}) TPU KV cache size: 806,144 tokens, Maximum concurrency\n(EngineCore pid={own + 50}) kv_cache_config.num_blocks=3149, x\n")
    open(f"{d}/line", "w").write("vllm serve m\n")
    head = "\t".join(("row", "made up", hashlib.sha256(b"vllm serve m\n").hexdigest()))
    open(f"{d}/offered", "w").write("\n".join([head] + [f"{x}\tv\t2026-12-28 03:44Z\ta\tv\tline\t" for x in SETTINGS]) + "\n")
    return dict(form=form, context=4096, answers=dict(behind_end=0.0, how="vLLM's own lengths, asked before the comparison"), offered="offered", line="line", text=dict(what="questions of a benchmark", real=True, tokens=16846, different=970), starts=[s for s in S if s["pair"] < (3 if s.get("alone") else 5)], more=[s for s in S if s["pair"] > 4 and not s.get("alone")])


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

    def trials(comparison, d):  # every start of ours by an unverified build, which says so itself
        for s in comparison["starts"]:
            if s["side"] == "ours":
                s.update(build="unverified-test-build: a trial")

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
        (put(0, alone=True), "NEIGHBOUR"), (lambda comparison, d: comparison["starts"].append(dict(comparison["starts"][0], pair=7, alone=True, server_log="none")), "NEIGHBOUR"), (put(0, node="km1-a100"), "NODE"), (put(0, node="B"), "NODE"), (put(1, driver=""), "DRIVER"),
        (sub("1-vllm.log", "(v0.34.0)", ""), "VERSION"), (sub("1-vllm.log", "v0.34.0", "v0.33.1"), "VERSION"),
        (sub("1-vllm.log", "GPU KV cache size", "size"), "ROOM"), (sub("1-ours.log", "pages of", "x"), "ROOM"),
        (put(1, build="unverified-test-build: a trial"), "BUILD"), (put(1, build="served"), None), (put(1, build=None), "BUILD"), (put(1, build="a new one"), "BUILD"), (trials, None),
        (lambda comparison, d: (trials(comparison, d), put(1, build="served")(comparison, d)), "BUILD"), (sub("1-ours.log", "x: 17", "UNVERIFIED TEST BUILD: nothing served is verified\nx: 17"), "BUILD"),
        (lambda comparison, d: [sub(f"{p}-ours.log", "x: 17", "UNVERIFIED TEST BUILD: nothing served is verified\nx: 17")(comparison, d) or s.update(build=None) for p in range(1, 5) for s in comparison["starts"] if (s["pair"], s["side"]) == (p, "ours")], None),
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
    def readings(which, a, b, some=99):  # ours of the first pair, or another start's
        return sub(which + ".cards", a, b, some)

    def lines(pick):
        def f(comparison, d):
            L = open(f"{d}/1-ours.cards").readlines()
            open(f"{d}/1-ours.cards", "w").writelines(pick(L))
        return f

    CHIPS = [  # the same of a TPU machine's readings: ours of the first pair is process 151 of session 101
        (None, None), (put(0, alone=True), "NEIGHBOUR"), (readings("1-ours", " not-readable", " 44000", 2), "CARDS"), (lines(lambda L: []), "LOAD"), (lines(lambda L: L[2:]), "READINGS"), (lines(lambda L: L[:3] + L[5:]), "READINGS"), (lines(lambda L: L[:6]), "READINGS"),
        (lines(lambda L: L + ["1798001400 GPU mC 44000 uW 300000000 sclk 1700Mhz mclk 1600Mhz used 60000000000 load 9.5\n"]), "CARDS"), (readings("1-ours", "load 9.50 ", ""), "CARDS"),
        (lambda comparison, d: comparison["starts"][1].pop("server"), "HELD"), (lambda comparison, d: comparison["starts"][0].pop("server"), None), (put(0, server=7), "HELD"), (put(1, server=7), "HELD"), (put(0, cards=list("012345678")), "HELD"),
        (readings("1-ours", "held 0,1,2,3,4,5,6,7@", "held 0,1,2,3,4,5,6@", 4), "HELD"), (readings("1-ours", "held 0,1,2,3,4,5,6,7@", "held 0,1,2,3@152/101/9/x;4,5,6,7@"), None), (readings("1-ours", " load", ";0@999/998/9/python3 load", 4), "HELD"),
        (readings("1-ours", "builds none", "builds rustc*3,ld*1", 3), "BUILDS"), (readings("1-ours", "32.0x16", "8.0x16", 3), "LINK"), (readings("1-ours", "32.0x16", "8.0x16"), "LINK"), (readings("1-ours", "sees machine", "sees container"), None), (put(1, driver="libtpu 0.0.48"), "DRIVER"), (lambda comparison, d: comparison["starts"][1].pop("build"), "BUILD"),
        (lambda comparison, d: (readings("4-ours", "@450/400/1798003910/", "@351/301/1798003310/")(comparison, d), [s.update(server=301) for s in comparison["starts"] if (s["pair"], s["side"]) == (4, "ours")]), "FRESH"),
        (sub("1-vllm.log", "TPU KV cache size", "size"), "ROOM"), (swap, "ORDER"),
    ]
    def level(comparison, d, change=lambda other: None):  # this one has no start alone, and names another level's file that has them
        other = made("beside", d + "/busy", chips=True) if not os.makedirs(d + "/busy") else None
        change(other)
        json.dump(other, open(d + "/busy/COMPARISON.json", "w"))
        comparison.update(starts=[s for s in comparison["starts"] if not s.get("alone")], neighbour=["busy/COMPARISON.json"])

    def both(a, b):  # in every file of readings
        return lambda comparison, d: [readings(s["cards_log"][:-6], a, b)(comparison, d) for s in comparison["starts"] if a in open(f"{d}/{s['cards_log']}").read()]

    def late(which, ms, what="last_ms", old=60000):  # 50 and 1: 500 to 504 ms become 510 to 514
        return lambda comparison, d: [sub(f"{p}-{which}.req", f'"{what}": {old}', f'"{what}": {old + ms}', 9)(comparison, d) for p in (1, 2)]

    def without(p, side):
        return lambda comparison, d: comparison.update(starts=[s for s in comparison["starts"] if not (s.get("alone") and (s["pair"], s["side"]) == (p, side))])

    ours = "0,1,2,3@150/100/"  # of the first pair vLLM is process 150 of session 100 on half 0, ours 151 of 101 on half 1; alone they are 170 of 120 and 171 of 121
    HALVES = [
        (None, None), ("fixed", "ORDER"), (readings("1-ours", ours, "0,1,2,3@999/998/"), "HELD"), (readings("1-ours", "4,5,6,7@151/", "3,4,5,6,7@151/"), "HELD"), (readings("1-ours", "held ", "held 7@999/998/9/python3;"), "HELD"), (readings("1-ours", "4,5,6,7@151/", "4,5,6@151/"), "HELD"),
        (readings("1-ours-alone", "held ", "held 0@999/998/9/python3;"), "NEIGHBOUR"), (lambda comparison, d: (readings("1-ours-alone", "@171/121/1798001510/", "@151/101/1798000910/")(comparison, d), [s.update(server=101) for s in comparison["starts"] if (s["pair"], s["side"]) == (1, "ours")]), "FRESH"), (without(1, "ours"), "NEIGHBOUR"), (without(2, "vllm"), "NEIGHBOUR"), (lambda comparison, d: comparison.update(starts=[s for s in comparison["starts"] if not s.get("alone")]), "NEIGHBOUR"),
        (late("ours-alone", 1300), "NEIGHBOUR"), (late("vllm", -1300), "NEIGHBOUR"), (late("ours-alone", 600), None), (late("vllm-alone", 2, "first_ms", 50), "NEIGHBOUR"), (late("vllm-alone", 1, "first_ms", 50), None), (sub("1-ours-alone.req", '"first_ms": 501, ', ""), "NEIGHBOUR"),
        (lambda comparison, d: [s.update(version="another") for s in comparison["starts"] if s.get("alone") and s["side"] == "ours"], "NEIGHBOUR"), (sub("1-ours-alone.req", '"prompt_len": 100', '"prompt_len": 101'), "NEIGHBOUR"), (lambda comparison, d: comparison["starts"][2].update(cards=list("4567")), "HELD"),
        (readings("1-ours", "servers 101:45-60", "servers 101:0-15"), "PROCESSORS"), (readings("1-ours", "ours/c5/start1:45-60", "ours/c5/start1:0-179"), "PROCESSORS"), (readings("1-ours", "ours/c5/start1:", "ours/c5/start2:"), "PROCESSORS"), (put(1, client=None), "PROCESSORS"), (both("cpus 32", "cpus 31"), "PROCESSORS"),
        (readings("1-ours", " cpus 32 throttled 7 servers 101:45-60;100:0-15 clients ours/c5/start1:45-60;vllm/c5/start1:0-15", ""), "PROCESSORS"), (both("45-60", "45-59"), "PROCESSORS"), (readings("2-ours", ":0-15", ":60-75"), "PROCESSORS"), (readings("1-ours-alone", "45-60", "45-61"), "NEIGHBOUR"),
        (readings("1-ours", "throttled 7", "throttled unknown"), None), (lambda comparison, d: comparison.update(starts=[s for s in comparison["starts"] if s["pair"] == 1]), "ORDER"), (lambda comparison, d: spread(comparison, d, lambda q, t: (t + q + 7, t + q + 67)), "ORDER"), (lambda comparison, d: spread(comparison, d, lambda q, t: (t + q, t + q + 20)), "ORDER"),
        (level, None), (lambda comparison, d: level(comparison, d, lambda other: other.update(starts=[s for s in other["starts"] if not s.get("alone")])), "NEIGHBOUR"), (lambda comparison, d: level(comparison, d, lambda other: late("ours-alone", 1300)(other, d + "/busy")), "NEIGHBOUR"),
        (lambda comparison, d: level(comparison, d, lambda other: [s.update(version="another") for s in other["starts"]]), "NEIGHBOUR"), (lambda comparison, d: level(comparison, d, lambda other: other.pop("offered")), "NEIGHBOUR"),
    ]
    for at_, (plant, word) in enumerate(HALVES):
        with tempfile.TemporaryDirectory() as d:
            comparison = made("beside", d, chips=True, fixed=plant == "fixed")
            if plant and plant != "fixed":
                plant(comparison, d)
            bad, told = judge(comparison, lambda f: os.path.join(d, f))
            got = {re.sub(r"^pair \d+(, \w+)*: ", "", b).split(":")[0] for b in bad}
            assert (word in got) if word else not bad, ("HALVES", at_, word, bad)
            assert plant or sum(t.startswith("neighbour, ") for t in told) == 2 and any("ran at once for 100 %" in t for t in told), told
            n, whole = n + 1, whole + (not word)
    for at_, (plant, word) in enumerate(CHIPS):
        with tempfile.TemporaryDirectory() as d:
            comparison = made("alternate", d, chips=True)
            if plant:
                plant(comparison, d)
            bad, told = judge(comparison, lambda f: os.path.join(d, f))
            got = {re.sub(r"^pair \d+(, \w+)?: ", "", b).split(":")[0] for b in bad}
            assert (word in got) if word else not bad, ("TPU", at_, word, bad)
            assert plant or sum("NOT READABLE" in t for t in told) == 8 and sum("words a block 256, room for kept words 806,144" in t for t in told) == 4, told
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
