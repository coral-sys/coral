"""Holds a whole step of DeepSeek-V2-Lite over eight ranks against the chain of its single programs: run_whole.py's judge and rules, word for word, with this model's arguments.

    run_whole_latent.py WHOLE SINGLES [NAME-PART]
    run_whole_latent.py --shrink FOLDER..      the texts of a count with a pool of 512 pages, an embedding of 8,192 rows, and lists of 6 pages, in place: array sizes alone, for a judge with little memory

What is this model's own:
- a pool is one array a chip, `[P / 8, C / 2, 2, 640]`: chip `k` has the pages from `k P / 8` on, their positions in pairs, each a latent, a turned key and padding. The positions that the step stored are compared number by number on the chip that has them, their padding too, and all the rest by run_whole.py's two sums;
- each live row has the slot and the position that its request's tables give it; the positions turn queries and keys, by frequencies in f32, of which each rank has other ones here;
- a step whose tokens stay on the chips takes every second one there, of the first chip; the others have other tokens in that place;
- the experts' matrices and the shared block's, whose numbers are as small as the other weights', so that no layer outgrows the row that it is added to;
- the step that asks (asking.py), made here out of the same text: its first results are the step's, and each value that it gives besides is the chain's own under that name, on every chip."""
import re
import sys
from pathlib import Path

import numpy as np

import asking
import run_whole as whole  # it puts its own judge into run_merged
import run_merged as rm
import run_ranks as rr

#: Numbers of a position in the pool.
CELL = 640
#: The numbers that a step makes for itself or that `memory` puts there: any will do before.
LATER = ("ids", "weights", "slots", "pos")
given = rr.given


def frequencies(count, rank):
    """Falling from 1 as the model's do, a little other ones on each rank."""
    return ((1 - rank / 64) * 10000.0 ** (-np.arange(count) / count)).astype(np.float32)


def of_this_model(p, stem, rng):
    stem = stem.removesuffix("_of_few")
    if stem not in ("feed_once", "embed", "latent_in", "attend_latent", "experts_shared"):
        return given(p, stem, rng)
    draw, values = whole.Rng(rng), {}
    if stem == "embed":
        # The chain makes the table's numbers: all of them, since a token may be the last step's.
        tok = draw.integers(0, SMALL["rows"], p.shape["tok"], np.int32)
        return {"tok": tok, "table": np.ones(p.shape["table"], np.uint16)}
    if stem == "feed_once":
        # Every second row takes in a token that the first chip keeps; the other chips have others there, which nobody may take.
        rows, kept = p.shape["leaf"][0], p.shape["last0"][0]
        values = {f"last{k}": draw.integers(0, SMALL["rows"], kept, np.int64) for k in range(rr.CHIPS)}
        values.update(leaf=draw.integers(0, SMALL["rows"], rows, np.int32), has=(np.arange(rows) % 2).astype(np.int32), src=draw.integers(0, kept, rows, np.int32))
        return values
    for slot, kind, shape, _ in p.takes:
        name = p.slots[slot]
        base, rank = rr.split(name)
        if base == "pool":
            values[name] = whole.Made(shape)
        elif base == "freq":
            values[name] = frequencies(shape[0], rank or 0).view(kind)
        elif base in ("table", "lens", "starts"):
            sizes = rr.stem_shapes(p)
            pages, half, two, _ = sizes["pool"]
            values[name] = rr.tables(p, {**sizes, "pool": (rr.CHIPS * pages, half * two)})[base]
        elif base in LATER:
            values[name] = np.zeros(shape, kind)
        else:
            small = 0.05 if len(shape) > 1 and base not in ("q", "kv", "x") else 1.0
            values[name] = rr.bits(draw.standard_normal(tuple(shape), np.float32) * np.float32(small))
    return values


rr.given = of_this_model
run = rr.Program.run


def with_its_copies(self, values):
    """[run_whole.run]; a choice that a single program gives as one array stands in the places of all chips, as a whole step leaves it there."""
    found = run(self, values)
    given = {self.slots[s] for s, _, _, _ in self.takes + self.gives}
    for name in self.slots:
        first = f"{rr.split(name)[0]}0"
        if name not in given and first in found:
            found[name] = found[first]
    return found


rr.Program.run = with_its_copies
whole.positions = lambda shape: shape[0] * shape[1] * 2 if len(shape) == 4 and shape[2:] == (2, CELL) else None
told = whole.told


def told_of_a_part(part, slots, count):
    """[run_whole.told] of one chip's part: a slot of another chip's names no position here, so that nothing here is let change for it."""
    (device,) = part.devices()
    own = slots - rr.jax.devices().index(device) * count
    return told(part, np.where((own >= 0) & (own < count), own, count).astype(np.int32), count)


whole.told = told_of_a_part


def memory(self):
    there = whole.memory(self)
    listed = next(places for _, places in self.parts if "lens" in places)
    table, lens, starts = (np.asarray(there[listed[k]]) for k in ("table", "lens", "starts"))
    page = next(2 * p.shape["pool0"][1] for p, _ in self.parts if "pool0" in p.shape)
    for p, places in self.parts:
        if "slots" not in places:
            continue
        slots, positions = np.full(p.shape["slots"], -1, np.int64), np.zeros(p.shape["pos"], np.int64)
        for r in range(len(lens)):
            for t in range(starts[r], starts[r + 1]):
                at = lens[r] - (starts[r + 1] - t)
                slots[t], positions[t] = table[r, at // page] * page + at % page, at
        live = slots[slots >= 0]
        if not len(live) == starts[-1] == len(set(live)) or positions.max() < page:
            raise ValueError("a live row without a slot of its own, or positions of one page alone")
        there[places["slots"]], there[places["pos"]] = slots, positions
        whole.STORED["slots"] = live.astype(np.int32)
    # One argument of each kind is exchanged, in another layer each.
    kinds = {}
    for (n, base) in self.own:
        kinds.setdefault((self.parts[n][0].name, base), []).append((n, base))
    kept = [all_[(7 * k) % len(all_)] for k, all_ in enumerate(kinds.values())]
    # The first is left out too, and a pool is only made on its chip.
    first = next(k for k in self.own if k[1] == "w")
    self.own = {k: self.own[k] for k in dict.fromkeys([first, *kept])}
    return there


rm.Chain.memory = memory


def handed_over(text, first=rm.handed_over):
    """[run_merged.handed_over] of the first product that is a chip's own: a gate of the dense layer, 1,368 of 10,944 numbers. What stands before it all chips have the same."""
    at = re.search(r'  %\w+ = "stablehlo.dot_general"[^\n]* -> tensor<\d+x1368x\w+>\n', text)
    if not at:
        raise ValueError("no product of the dense layer in the text")
    return text[: at.start()] + first(text[at.start() :])


rm.handed_over = handed_over

of_its_own = rm.Chain.of_its_own


def with_the_fed_tokens(self, there):
    """[run_whole.one_of_each], and two of a step that takes tokens on the chips: another chip's kept ones in the place of the first's, and the host's word for every row."""
    faults = of_its_own(self, there)
    for _, at in self.parts:
        if "last0" in at:
            swapped = {at["last0"]: there[at["last5"]], at["last5"]: there[at["last0"]]}
            faults += [("the first chip's kept tokens exchanged with chip 5's", {**there, **swapped}), ("the host's word taken for every row", {**there, at["has"]: np.zeros_like(there[at["has"]])})]
    return faults


rm.Chain.of_its_own = with_the_fed_tokens
judge = rm.judge


def asked_right(name, unit, text, singles):
    """Why the asking step does not give the step's results and the chain's values, if so; and how many it gives."""
    chain = rm.Chain(unit, singles)
    there = chain.with_clear_choices(chain.memory())
    want, stores = chain.run(there), [(p, at) for p, at in chain.parts if "_latent_in_" in p.name]
    text, names = asking.asking(text, list(range(len(stores))))
    slots = [f"{n}@{chip}" for n, _ in names for chip in range(rr.CHIPS)]
    first = min(slot for slot, *_ in rr.head_of(text)[1][-len(slots) :])
    if first != len(unit["args"]):
        return f"the asked arrays begin at slot {first} of {len(unit['args'])}", 0
    got = rm.Merged(name, text, unit["args"] + slots).results(there)
    live = len(whole.STORED["slots"])
    off = rm.differ({k: x for k, x in got.items() if k not in slots}, want, (live, max(len(x) for x in want.values() if x.ndim == 2)))
    if off:
        return f"other results than the step's: {off}", 0
    by_result = {at[p.slots[g[0]]]: (p, at) for p, at in chain.parts for g in p.gives}
    # The head reads it, or it is what a step with prompts leaves for the head's own program.
    head = next((rr.of_rank(at, "x", 0) for p, at in chain.parts if rm.is_head(p)), None)
    chains = {"asked.final_norm": head or rr.of_rank(chain.parts[-1][1], "y", 0)}
    for n, (p, at) in enumerate(stores):
        chains[f"asked.L{n}.queries"] = at["out"]
        product, places = by_result[at["q"]]
        chains[f"asked.L{n}.hidden"] = by_result[places["x"]][1]["x"]
    for (asked, _), chip in ((n, c) for n in names for c in range(rr.CHIPS)):
        x = got[f"{asked}@{chip}"][:live]
        if asked in chains:
            y = want[chains[asked]][:live]
        else:
            # The chip that has a row's page has it as it was stored.
            _, at = stores[int(re.search(r"L(\d+)", asked)[1])]
            pages, half, two, _ = next(p.shape["pool0"] for p, _ in stores)
            own = whole.STORED["slots"] // (pages * half * two)
            cell = np.stack([want[at[f"pool{k}"]][t] for t, k in enumerate(own)])
            y = cell[:, : asking.LATENT] if asked.endswith("latent") else cell[:, asking.LATENT : asking.LATENT + asking.ROPE]
        if not np.array_equal(x, y):
            return f"{asked} on chip {chip}: {np.count_nonzero(x != y)} of {x.size} numbers are not the chain's", 0
    return None, len(names)


def with_the_asking_step(name, unit, text, singles):
    said = judge(name, unit, text, singles)
    if not re.match(r"\d+ results the same", said):
        return said
    why, count = asked_right(name, unit, text, singles)
    return f"THE ASKING STEP: {why}" if why else f"{said}; the asking step gives the same results, and {count} values more that are the chain's on all {rr.CHIPS} chips"


rm.judge = with_the_asking_step

#: Array sizes of a judge with little memory: pages of a chip, listed pages of a request, rows of the embedding.
SMALL = {"pages": 64, "listed": 6, "rows": 8192}


def shrink(folder):
    """The three sizes stand in shapes, in the places of a slice, in the counts of a chip's own pages and positions, and in the texts' heads. Which numbers they are now the texts say themselves. As many as the listed pages are other things of
    the model too, so those are told by where they stand; a place that is missed makes a text whose shapes do not fit, which no compiler takes."""
    texts = {f: f.read_text() for f in sorted((Path(folder) / "texts").glob("*.mlir"))}
    every = "\n".join(texts.values())
    found = [set(re.findall(p, every)) for p in (rf"takes slot \d+ ui16 \[(\d+), (\d+), 2, {CELL}\] on", r"takes slot \d+ i32 \[\d+, (\d+)\] whole", r"takes slot \d+ (?:ui|bf)16 \[(\d+), 2048\] (?:whole|on \d+)\n")]
    # A row's choice of experts is such an array too, and a short one.
    ((pages, half),), listed, rows = found[0], max(map(int, found[1])), max(map(int, found[2]))
    pages, half, page = int(pages), int(half), 2 * int(half)
    new = SMALL
    alone = {"pages": (pages, new["pages"]), "pairs": (pages * half, new["pages"] * half), "positions": (pages * page, new["pages"] * page), "places": (listed * page, new["listed"] * page)}
    if len({old for old, _ in alone.values()} | {rows, listed}) != 6:
        raise SystemExit(f"{alone}, {rows} rows, {listed} listed: two sizes are one number, so they cannot be told in the text")
    # Such a number behind a letter `v` is a value's name.
    changes = [(name, rf"(?<![\dv]){old}(?!\d)", str(now)) for name, (old, now) in alone.items()]
    changes += [
        ("embedding", rf"(?<!\d){rows}(x2048x|, 2048\])", rf"{new['rows']}\1"),
        ("lists", rf"(?<=x){listed}((?:x{page})?xi(?:1|32)>|x{half}x2x{CELL}x)", rf"{new['listed']}\1"),
        ("lists' slices", rf"(slice_sizes = array<i64: 1, ){listed}>", rf"\g<1>{new['listed']}>"),
        ("lists' ends", rf"(limit_indices = array<i64: \d+, ){listed}(?=>[^\n]*xi(?:1|32)>\n)", rf"\g<1>{new['listed']}"),
        ("lists' heads", rf"(i32 \[\d+, ){listed}\]", rf"\g<1>{new['listed']}]"),
    ]
    count = dict.fromkeys((c[0] for c in changes), 0)
    # Each row of a step against each other, where a store looks for the two of one pair: as many as the listed pages in a step of 512.
    pairing = re.compile(r'(?<="stablehlo\.xor")[^\n]*\n.*?\n  \}\) : \(tensor<(\d+)x\1xi32>, tensor<i32>\) -> tensor<\1xi32>\n', re.S)
    for file, text in texts.items():
        text = pairing.sub(lambda m: m[0].replace(f"{m[1]}x{m[1]}x", f"{m[1]}x@{m[1]}x"), text)
        for name, old, now in changes:
            text, n = re.subn(old, now, text)
            count[name] += n
        file.write_text(text.replace("x@", "x"))
    print(f"{Path(folder).name}: {pages} pages a chip, {listed} listed, {rows} rows of the embedding made {SMALL}; places changed {count}", flush=True)
    if not all(count.values()):
        raise SystemExit(f"{folder}: nothing changed of one kind")


if __name__ == "__main__":
    if sys.argv[1] == "--shrink":
        for folder in sys.argv[2:]:
            shrink(folder)
    else:
        sys.exit(rm.main())
