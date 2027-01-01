"""The host's part of a step of Gemma 3: which rows of which requests go into it, and in which page of which store each position lies.

Two stores of pages. In store 0 a request keeps every page. In store 1, that of the layers with a window, a page is given back once no later step reads it, and the next request that needs one takes it at once.
A page that leaves in a step is free only after that step: its last reader is in it.

The host checks itself: it knows who wrote each position of each pool last, and each position that a row of a step reads has to be its own request's. `harmed` counts those that are not; without a planted fault one is an error.

Faults, each planted on purpose (`plant`):
  early    a page of the window's store is given back one step early: before the step that is the last to read it
  first    the request's list of window pages begins one page too late
  low      the window begins one position too late, wherever the host reckons with it: a page may be gone while its last position is still read
  listed   the count of listed positions goes by a `first` one page less than that of the list"""
import collections
import dataclasses
import itertools
import random

import numpy as np

PLANTS = ("early", "first", "low", "listed")
ONE = 0x3F80_0000


@dataclasses.dataclass
class Request:
    id: object
    prompt: list
    want: int
    slot: int = -1
    #: The prompt and the tokens behind it, and how many of them the pages have.
    text: list = None
    kept: int = 0
    #: For each store the pages by their place in the text; the first `gone` of them are given back.
    pages: tuple = None
    gone: int = 0
    #: The last step that it was in.
    turn: int = -1
    done: bool = False

    @property
    def tokens(self):
        return self.text[len(self.prompt) :]


class Store:
    def __init__(self, pages, entries, page, window, seed):
        self.page, self.entries, self.window = page, entries, window
        self.free = list(range(pages))
        random.Random(seed).shuffle(self.free)
        self.room, self.given, self.again = pages, set(), 0
        #: Who wrote each position last: the request's number, and the place in its text.
        self.owner = np.full((pages * page, 2), -1, np.int64)

    def take(self):
        if not self.free:
            raise RuntimeError("no free page: the host let in too many requests")
        p = self.free.pop()
        self.again += p in self.given
        self.given.add(p)
        return p

    def give(self, pages):
        # The one given back last is the first to go again, so that a page that is read too late has other numbers.
        for p in pages:
            assert p not in self.free, "a page given back twice"
            self.free.append(p)


@dataclasses.dataclass
class Step:
    #: The step's size: how many rows its program has.
    rows: int
    live: int
    tables: dict
    #: Which request gets a token, and at which place of the step's tokens it stands.
    gives: list
    pieces: int
    seen: list


class Host:
    """`sizes`: step size -> its step file. `limit`: how many pages of each store are used at all, to have them go round sooner; the pools stay as large as the programs have them."""

    def __init__(self, sizes, texts, stop, plant=None, limit=None, piece=None, seed=1):
        if plant not in (None, *PLANTS):
            raise ValueError(plant)
        self.sizes, self.plant, self.stop = sizes, plant, stop
        any_ = next(iter(sizes.values()))
        self.page, self.slots, self.context = any_["page"], any_["slots"], any_["context"]
        for s in sizes.values():
            same = [s[k] == any_[k] for k in ("page", "slots", "context", "stores")]
            if not all(same) or s["requests"] != self.slots:
                raise ValueError("the step sizes have other pages, requests or stores")
        limit = limit or [None, None]
        self.stores = [Store(min(l or s["pages"], s["pages"]), s["entries"], self.page, s["window"], seed + i) for i, (s, l) in enumerate(zip(any_["stores"], limit))]
        if [s.window is None for s in self.stores] != [True, False]:
            raise ValueError("wanted a store of all pages, then one with a window")
        self.window = self.stores[1].window
        self.most = max(sizes)
        self.piece = piece or self.most
        self.waiting = collections.deque(Request(t["id"], list(t["prompt"]), t["want"], text=list(t["prompt"])) for t in texts)
        self.running, self.ended = [None] * self.slots, []
        self.numbers = {id(r): i for i, r in enumerate(self.waiting)}
        for r in self.waiting:
            n = len(r.prompt) + r.want
            if not r.prompt or r.want < 1 or n > self.context or self.pages_of(n) > min(self.stores[0].entries, self.stores[0].room):
                raise ValueError(f"request {r.id}: {len(r.prompt)} and {r.want} tokens do not fit")
        self.counts = collections.Counter()

    def pages_of(self, n):
        return -(-n // self.page)

    def most_window_pages(self, r):
        """The most pages of the window's store that `r` has at once: the window before a step's first row, and its rows."""
        return min(self.pages_of(len(r.prompt) + r.want), self.pages_of(self.window - 1 + min(self.piece, self.most, len(r.prompt))) + 1)

    def admit(self):
        for slot in range(self.slots):
            if self.running[slot] or not self.waiting:
                continue
            r = self.waiting[0]
            need = (self.pages_of(len(r.prompt) + r.want), self.most_window_pages(r))
            held = [r for r in self.running if r]
            for s, n in enumerate(need):
                now = sum((self.pages_of(len(q.prompt) + q.want), self.most_window_pages(q))[s] for q in held)
                if now + n > self.stores[s].room:
                    return
            self.waiting.popleft()
            r.slot, r.pages = slot, ([], [])
            self.running[slot] = r
            self.counts["handed on"] += bool(self.ended)

    def low(self, position, off=0):
        """The first position that the row at `position` reads in a layer with a window."""
        return max(0, position + 1 - (self.window - off))

    def next(self):
        """The next step, or None if every request has its tokens."""
        self.admit()
        live = [r for r in self.running if r]
        if not live:
            if self.waiting:
                raise RuntimeError("a request waits, and nobody runs")
            return None
        # A size may have fewer rows than there are requests. Those that go on alone, without a piece of a prompt, take the smallest size by turns, the one that waited longest first.
        singles = sorted((r for r in live if len(r.text) - r.kept == 1), key=lambda r: r.turn)
        left = self.most if len(singles) < len(live) else min(self.sizes)
        take = {r.slot: 1 for r in singles[:left]}
        left, pieces = left - len(take), 0
        for r in live:
            n = min(len(r.text) - r.kept, self.piece, left)
            if r.slot not in take and n:
                take[r.slot], left, pieces = n, left - n, pieces + 1
        rows = sum(take.values())
        size = min(s for s in self.sizes if s >= rows and (self.sizes[s]["picks"] or max(take.values()) == 1))
        return self.filled(size, take, pieces)

    def filled(self, size, take, pieces):
        of, page = self.sizes[size], self.page
        t = {"tok": np.zeros(size, np.int32), "pos": np.zeros(size, np.int64), "starts": np.zeros(self.slots + 1, np.int32), "lens": np.zeros(self.slots, np.int32)}
        for s, store in enumerate(self.stores):
            t["table", s] = np.zeros((self.slots, store.entries), np.int32)
            t["slots", s] = np.full(size, -1, np.int64)
        t["listed", 1], t["first", 1], t["low", 1] = np.zeros(self.slots, np.int32), np.zeros(self.slots, np.int32), np.zeros(size, np.int32)
        off = self.plant == "low"
        row, gives, picks, reads, leaves = 0, [], [], [], []
        # First all pages for the step's rows: a page that a fault gives back too early is then written in the same step that still reads it.
        for r in (self.running[s] for s in sorted(take)):
            n = take[r.slot]
            for s, store in enumerate(self.stores):
                while len(r.pages[s]) * page < r.kept + n:
                    r.pages[s].append(store.take())
            if self.plant == "early":
                # What the step after this one no longer reads, before this one has read it.
                self.release(r, self.low(r.kept + n))
        for slot in range(self.slots):
            r = self.running[slot]
            t["starts"][slot] = row
            if not r:
                continue
            if slot in take:
                r.turn = self.counts["steps"]
            n = take.get(slot, 0)
            t["lens"][slot] = r.kept + n
            places = np.arange(r.kept, r.kept + n)
            first = self.low(r.kept, off) // page if n else r.gone
            shown = first + (self.plant == "first" and first + 1 < len(r.pages[1]))
            lists = r.pages[0], r.pages[1][shown:]
            for s, pages in enumerate(lists):
                if len(pages) > self.stores[s].entries:
                    raise RuntimeError(f"a request lists {len(pages)} pages in store {s}")
                t["table", s][slot, : len(pages)] = pages
            t["first", 1][slot] = shown
            t["listed", 1][slot] = r.kept + n - page * (shown - (self.plant == "listed" and shown > 0)) if n else 0
            if n:
                at = slice(row, row + n)
                t["tok"][at], t["pos"][at] = r.text[r.kept : r.kept + n], places
                t["low", 1][at] = [self.low(p, off) for p in places]
                for s, store in enumerate(self.stores):
                    t["slots", s][at] = cells = np.array([r.pages[s][p // page] * page + p % page for p in places])
                    store.owner[cells] = np.stack([np.full(n, self.numbers[id(r)]), places], 1)
                    begin = 0 if s == 0 else self.low(r.kept)
                    read = np.arange(begin, r.kept + n)
                    reads.append((s, r, read, np.array(r.pages[s])[read // page] * page + read % page))
                row += n
                r.kept += n
                if r.kept == len(r.text):
                    gives.append((r, len(picks) if of["picks"] else row - 1))
                    picks.append(row - 1)
                leaves.append(r)
        t["starts"][self.slots] = row
        for s, r, read, cells in reads:
            own = self.stores[s].owner[cells]
            wrong = int(((own[:, 0] != self.numbers[id(r)]) | (own[:, 1] != read)).sum())
            self.counts["harmed"] += wrong
            if wrong and not self.plant:
                raise RuntimeError(f"request {r.id} reads {wrong} positions of store {s} that another one has written")
        n = of["most_picks"] if of["picks"] else size
        t["pick_rows"] = np.zeros(n, np.int32)
        t["pick_rows"][: len(picks)] = picks
        # Where a step can take the last step's token on the chip: it never does, the host has every token before the next step.
        t["has"], t["src"] = np.zeros(size, np.int32), np.zeros(size, np.int32)
        t["pick_pos"] = t["pos"][t["pick_rows"]] if of["picks"] else t["pos"]
        # Temperature 0: the first of the largest. No top-k, top-p 1, no min-p, no stream.
        t["words"] = t["pick_words"] = np.tile(np.array([0, 0, ONE, 0, 0, 0, 0], np.uint32), (n, 1))
        c = self.counts
        c["steps"] += 1
        c[f"steps of {size} rows"] += 1
        c["prompt pieces beside single rows"] += bool(pieces and pieces < len(take))
        c["steps with absent requests"] += len(take) < self.slots
        c["steps that leave a running request out"] += len(take) < sum(1 for r in self.running if r)
        c["most requests at once"] = max(c["most requests at once"], sum(1 for r in self.running if r))
        c["most rows of one"] = max(c["most rows of one"], max(take.values()))
        c["rows past the window"] += int((t["low", 1] > 0).sum())
        for r in leaves:
            if self.plant != "early":
                self.release(r, self.low(r.kept, off))
        return Step(size, row, t, gives, pieces, [])

    def release(self, r, low):
        """Gives back the window pages that lie wholly before `low`."""
        gone = low // self.page
        if gone > r.gone:
            self.stores[1].give(r.pages[1][r.gone : gone])
            self.counts["window pages given back"] += gone - r.gone
            r.gone = gone

    def told(self, step, tokens):
        """The step's tokens go behind their texts; a request that has all of its own ends, and its pages are free."""
        for r, at in step.gives:
            token = int(tokens[at])
            if token < 0:
                raise RuntimeError(f"request {r.id} got {token} for a token: {'a logit is not finite' if token == -2 else 'the settings leave none'}")
            r.text.append(token)
            if token == self.stop or len(r.tokens) == r.want:
                r.done = True
                self.running[r.slot] = None
                self.stores[0].give(r.pages[0])
                self.stores[1].give(r.pages[1][r.gone :])
                self.ended.append(r)

    def report(self):
        self.counts["window pages taken again"] = self.stores[1].again
        self.counts["whole-text pages taken again"] = self.stores[0].again
        return dict(self.counts)
