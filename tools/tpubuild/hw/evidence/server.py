#!/usr/bin/env python3
"""What a server answers. The words are judged afterwards (judge.py, verdict.py).

server.py main  URL REFERENCE TEXTS OUT --log SERVER.log [--only ..]   on a fresh server: short, many, prefix, leave, put-off
server.py alone URL OUT                               on another fresh server: the same requests of `main` one after the other, none after one that it shares a beginning with
server.py planted URL TEXTS OUT                       a few texts, for the server with two layers' weights exchanged
Into OUT: answers-*.jsonl, a line a request (name, ids, words, at), and facts-*.json, what the counters and replies said."""
import json, os, random, re, statistics, sys, time, urllib.error, urllib.request

from ask import NoAnswer, Watch, ask, at_once, numbers

PAGE, MOST, PLACES, ROWS = 128, 8192, 32, 512
PARTS = ("short", "together", "many", "prefix", "leave", "put-off")


class Run:
    def __init__(self, url, out, name):
        self.url, self.name, self.out, self.facts, self.t0 = url, name, out, {}, time.time()
        self.answers = open(f"{out}/answers-{name}.jsonl", "w")

    def say(self, *x):
        print(f"{time.time() - self.t0:6.1f} s", *x, flush=True)

    def tell(self, part, **facts):
        self.facts[part] = facts
        json.dump(self.facts, open(f"{self.out}/facts-{self.name}.json", "w"), indent=1)
        self.say(part, facts)

    def keep(self, name, answer, **more):
        self.answers.write(json.dumps(dict(name=name, **answer, **more)) + "\n")
        self.answers.flush()

    def counted(self, before, *names):
        now = numbers(self.url)
        return {n: int(now.get(n, 0) - before.get(n, 0)) for n in names}


def cached(n):
    """The counter goes by vLLM's name in /metrics."""
    return n.get("prompt_tokens_cached", n.get("prefix_cache_hits_total", n.get("prefix_cache_hits", -1)))


def short(run, ref):
    failed = []
    got = [at_once(run.url, [(r["ids"], 64, None)])[0] for r in ref[:3]] + at_once(run.url, [(r["ids"], 64, None) for r in ref])
    names = [f"one {i}" for i in range(3)] + [f"six {i}" for i in range(len(ref))]
    # a prompt of over 512 tokens, so its reading takes several steps: the same as own.py's and `llama_step.py extend`'s. It ends in 1, 2, 3, 5, 8, 13,
    fill = [t for r in ref for t in r["ids"][1:] + r["words"]]
    long = ref[0]["ids"][:1] + (fill * 9)[:1200] + ref[3]["ids"][1:]
    got += at_once(run.url, [(long, 64, None)])
    names.append("long")
    for n, g in zip(names, got):
        run.keep(f"short {n}", g)
        failed += [n] * (not g["words"])
    body = json.dumps(dict(prompt=(ref[0]["ids"] * MOST)[:MOST], max_tokens=1, temperature=0)).encode()  # one word more than a request may have
    try:
        with urllib.request.urlopen(urllib.request.Request(run.url + "/v1/completions", body, {"Content-Type": "application/json"}), timeout=60) as r:
            code, said = r.status, r.read()[:200].decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        code, said = e.code, e.read()[:200].decode("utf-8", "replace")
    behind = at_once(run.url, [(ref[0]["ids"], 4, None)])[0]
    run.tell("short", asked=len(names), failed=failed, long=[len(long), len(got[-1]["words"])], too_long=code, said=said, serves_after=bool(behind["words"]))


def together(run, texts):
    """As many requests as the server has places, all at once: short texts, so that the last prompt is read long before the first answer ends."""
    some = [t for t in reversed(texts) if len(t["text"]) < 1500][:PLACES]
    with Watch(run.url) as w:
        got = at_once(run.url, [(t["text"], 64, None) for t in some])
    for i, g in enumerate(got):
        run.keep(f"together {i}", g)
    run.tell("together", asked=len(some), answered=sum(len(g["words"]) == 64 for g in got), ran_at_once=int(w.most("num_requests_running")), why=[g["why"] for g in got if "why" in g][:3])


def many(run, texts):
    """The first texts whose words come to MANY (the environment), 25,000 if it is not set."""
    wanted, some = int(os.environ.get("MANY") or 25000), []
    for t in texts:
        if sum(x["words"] for x in some) < wanted or len(some) < 200:
            some.append(t)
    texts = some
    n0 = numbers(run.url)
    got = at_once(run.url, [(t["text"], t["words"], None) for t in texts], 0.002, run.say)
    for i, (t, g) in enumerate(zip(texts, got)):
        run.keep(f"many {i}", g)
    run.tell("many", wanted=wanted, asked=len(texts), answered=sum(bool(g["words"]) for g in got), words=sum(len(g["words"]) for g in got), why=[g["why"] for g in got if "why" in g][:3], **run.counted(n0, "requests_set_aside"))


class Tokens:
    """Real tokens, from the middle of the texts that were asked before: a new beginning each time."""

    def __init__(self, ids, seed, first):
        self.ids, self.first, self.r, self.used = ids, first, random.Random(seed), set()

    def take(self, n, first=True):
        while (at := self.r.randrange(len(self.ids))) in self.used:
            pass
        self.used.add(at)
        x = (self.ids[at:] + self.ids * (2 + n // len(self.ids)))[: n - first]
        return [self.first] * first + x


def prefix(run, tokens):
    pairs = []
    for how in ("after", "while", "at once"):
        for kind, common in (("full pages", 5 * PAGE), ("inside a page", 5 * PAGE + 57)):
            c = tokens.take(common)
            pairs.append((how, kind, c + tokens.take(30, False), c + tokens.take(43, False)))
    facts = []
    for how, kind, a, b in pairs:
        n0 = numbers(run.url)
        got = at_once(run.url, [(a, 32, None)]) + at_once(run.url, [(b, 32, None)]) if how == "after" else at_once(run.url, [(a, 32, None), (b, 32, None)], 2.0 if how == "while" else 0)
        reused = cached(numbers(run.url)) - cached(n0)
        for who, g in zip(("first", "second"), got):
            run.keep(f"prefix {how}, {kind}, {who}", g, again=who == "second")
        facts.append(dict(how=how, kind=kind, reused=int(reused), due=int(os.environ.get("REUSED", "") or 5 * PAGE), answered=sum(bool(g["words"]) for g in got), first_word=[round(g["at"][0], 2) for g in got if g["at"]]))
        if a[: 5 * PAGE] != b[: 5 * PAGE]:
            raise SystemExit("the pair has no common beginning")
    run.tell("prefix", pairs=facts)


def leave(run, tokens):
    """Six at once; three hang up behind 8, 14 and 20 words."""
    n0, asked = numbers(run.url), []
    for i in range(6):
        asked.append((tokens.take(300 + 111 * i), 40, [None, 8, None, 14, None, 20][i]))
    got = at_once(run.url, asked)
    for i in (0, 2, 4):
        run.keep(f"leave {i} stays", got[i], again=True)
    left = [len(got[i]["words"]) for i in (1, 3, 5)]
    time.sleep(1)
    small = at_once(run.url, [(tokens.take(20), 3, None)])[0]  # the counters of pages are of the last step
    n = numbers(run.url)
    run.tell("leave", stayed=sum(len(got[i]["words"]) == 40 for i in (0, 2, 4)), left_behind=left, held_now=int(n["pages"] - n["pages_without_a_request_now"]), small=bool(small["words"]), **run.counted(n0, "requests_lost", "requests_unserved"))


def sizes(log):
    """What the server says of itself at its start: places, the longest request, pages, a page's rows. Whether a running request can ever lack a page follows from them."""
    said = open(log).read()
    found = [re.search(p, said) for p in (r"(\d+) requests run at once", r"a request takes up to (\d+) tokens", r"(\d+) pages of (\d+) rows")]
    if not all(found):
        raise SystemExit(f"the server's log does not say its places, its longest request or its pages: {log}")
    places, most, pages, page = int(found[0][1]), int(found[1][1]), int(found[2][1]), int(found[2][2])
    if (places, most, page) != (PLACES, MOST, PAGE):
        raise SystemExit(f"{places} places, {most} tokens a request and pages of {page}: the load is made for {PLACES}, {MOST} and {PAGE}")
    need = places * -(-most // page)
    return dict(pages=pages, need=need, can=need > pages, sum=f"{places} x {-(-most // page)} = {need} pages, the pool has {pages}")


def lengths(full=63, over=150):
    """Prompts so long that all 32 requests have `full` pages at about the same step and ask for one more, 64 when `full` is 63, which takes 2,048 pages. The first ones write words while the last prompts are read, a step of 512 rows for each, so they are
    shorter by as many. `over`: steps between the last prompt's end and that page."""
    long = [full * PAGE - over] * PLACES
    for _ in range(50):
        done, ends = 0, []
        for i, n in enumerate(long):
            done += n / (ROWS - i)
            ends.append(done)
        long = [round(full * PAGE + 1 - over - (ends[-1] - e)) for e in ends]
    return long


def put_off(run, tokens, log):
    """All pages in use. Where the pool cannot hold every place's longest request, somebody is put off. Where it can, nobody ever is; then a 33rd long request comes, and the first one ends 40 words before the others:
    from there a place is free and 64 pages are, too few for a prompt of 62 and the 64 that the server keeps for those that run, so it waits for pages until the next one ends."""
    size = sizes(log)
    # where somebody can be put off, all have to run first: a prompt is let in only while 64 pages more are free, so they are read four pages before the pool is full. They ask for six pages more than it has for each.
    full, over = (size["pages"] // PLACES, 4 * PAGE + 20) if size["can"] else (63, 150)
    long, last = lengths(full, over), min(MOST, (full + 6) * PAGE) if size["can"] else MOST
    asked = [(tokens.take(n), last - n, None) for n in long]
    if not size["can"]:
        asked[0] = (asked[0][0], asked[0][1] - 40, None)
        asked.append((tokens.take(62 * PAGE - 6), 40, None))
    n0 = numbers(run.url)
    with Watch(run.url) as w:
        got = at_once(run.url, asked, 0.02, run.say)
    off = []
    for i, g in enumerate(got):
        gaps = [b - a for a, b in zip(g["at"], g["at"][1:])]
        # who is put off hears nothing until another one has ended: many steps
        if gaps and max(gaps) > max(2.0, 8 * statistics.median(gaps)):
            off.append(dict(request=i, words_before=gaps.index(max(gaps)) + 1, pause=round(max(gaps), 2), step=round(statistics.median(gaps), 3)))
    off.sort(key=lambda o: -o["pause"])
    if size["can"]:
        for o in off[:2]:
            run.keep(f"put off {o['request']}", got[o["request"]], again=True, resumed=o["words_before"])
    else:  # `resumed`: where the planted fault is laid
        run.keep("put off: waits for pages", got[-1], again=True, resumed=5)
    count = run.counted(n0, "requests_set_aside", "records_short_of_pages", "requests_lost", "requests_unserved", "head_of_line_blocked:Pages")
    run.tell("put-off", **size, asked=len(asked), prompts=[min(long), max(long)], answered=sum(bool(g["words"]) for g in got), why=[g["why"] for g in got if "why" in g][:3], off=off,
             held_most=int(max(numbers(run.url).get("pages_held_most", 0), w.most("pages") - min((s["pages_without_a_request_now"] for s in w.seen if "pages_without_a_request_now" in s), default=w.most("pages")))), pages_told=int(w.most("pages")), running_most=int(w.most("num_requests_running")),
             waited_for_pages=count.pop("head_of_line_blocked:Pages"), **count)


def main():
    what, url, *rest = sys.argv[1:]
    only, log = PARTS, None
    if "--log" in rest:
        at = rest.index("--log")
        log, rest = rest[at + 1], rest[:at] + rest[at + 2 :]
    if "--only" in rest:
        at = rest.index("--only")
        only, rest = rest[at + 1].split(","), rest[:at]
    out = rest[-1]
    run = Run(url, out, "exchanged" if what == "planted" else what)
    if what == "main":
        ref, texts = json.load(open(rest[0])), json.load(open(rest[1]))
        if "short" in only:
            short(run, ref)
        if "together" in only:
            together(run, texts)
        if "many" in only:
            many(run, texts)
        run.answers.flush()
        ids = [t for l in open(f"{out}/answers-main.jsonl") if (o := json.loads(l))["ids"] for t in o["ids"][1:]]
        if len(ids) < 4000:  # `many` did not run: the reference's tokens
            ids = [t for r in ref for t in r["ids"][1:] + r["words"]] * 5
        for k, (name, part) in enumerate((("prefix", prefix), ("leave", leave), ("put-off", put_off))):
            if name in only:
                part(run, Tokens(ids, k, ref[0]["ids"][0]), *([log] if name == "put-off" else []))
    elif what == "alone":
        n = 0
        for l in open(f"{out}/answers-main.jsonl"):
            o = json.loads(l)
            if o.get("again") and o["words"]:
                n0 = numbers(url)
                g = at_once(url, [(o["ids"], len(o["words"]), None)])[0]
                run.keep(o["name"], g, reused=int(cached(numbers(url)) - cached(n0)))
                n += 1
        run.tell("alone", asked=n)
    else:
        texts = json.load(open(rest[0]))[:24]
        for i, g in enumerate(at_once(url, [(t["text"], 64, None) for t in texts])):
            run.keep(f"exchanged {i}", g)
        run.tell("planted", asked=len(texts))
    run.say("done")


if __name__ == "__main__":
    main()
