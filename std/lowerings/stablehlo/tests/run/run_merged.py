"""Holds the text of each merged unit over eight ranks against the chain of its single programs, on simulated chips at the real sizes.

    run_merged.py MERGED SINGLES [NAME-PART]
    CORAL_ON_CHIPS=1 run_merged.py MERGED SINGLES [NAME-PART]      on eight real chips; both folders are then those of a server's compiled programs too (manifests/, programs/), and hw/programs.py of the chips' runs lies beside this file

MERGED: what a count of merged units wrote (`names`, `chains`, texts/); SINGLES: the folder of the single programs, whose own numbers run_ranks.py has shown. A unit's arguments are made as run_ranks.py makes them for the part that reads them first,
each rank's with its own numbers. The parts run one after the other over places of memory, and the merged text gets what lay there before the first of them.

**What is asked, said before any run.** The merged text rounds where its parts round, so every result has to be the same bit for bit, the rows past the live ones apart. A unit whose results are not is a failure, however near they are.
**On chips** another rule is needed, written down here before the first run. A compiler may drop a rounding f32 -> bf16 -> f32 that lies inside the merged text and must do it where a single program ends, so equal bits cannot be asked. Each such rounding, had it been done, moves a number by at most half a step of bf16.
They lie at two kinds of place: every number that passes from one part to a later one, and every rank's own product before the sum over the ranks. So if a unit is not the same bit for bit, its chain is run four times more with an error of half a step (root mean square: one number in four moved by a whole step, up or down
by chance) at every one of these places, and the parts behind carry it on ([shaken]). The merged unit is right if in every row of every result the root mean square of its difference is at most the largest that the four shaken runs have in that row, and tokens are the same. The line says which of the two rules a unit met.
A fault has to be beyond the rule that the unit is judged by. `CORAL_RULE_2=1` judges by this rule on simulated chips too: a trial of the rule, which shows no unit right there.
**Planted**, and each has to change a result: every argument that a rank has of its own exchanged between ranks 2 and 5, one at a time; rank 2's first one left out; and what only a unit of several parts can have ([Chain.of_its_own]). What a result does not depend on is said by the chain itself: a fault that the chain does not see either
is counted apart and named. And once in the TEXT: the first product hands chip 5's value to chip 3 ([handed_over]), which no check of a start can see.
Every rank has other numbers in every argument, also where a plan gives all ranks a copy of one value: there a served step could not show such an exchange, since the numbers would be equal; here it shows.
A unit that ends in the sampler gives tokens alone, and a clear choice hides a wrong value before it. So for such a unit a copy of the text gives out the head's input too, 4,096 numbers a row: it is judged by the same rule, and every fault is looked for in it and in the tokens.
**A sick row**: NaN in one row of each argument that has a row a step row, on all ranks and on rank 4 alone. Every other row of every result, and every byte of a pool but that row's own position, stays the same bit for bit; a token is -2 in that row on all ranks."""
import re
import sys
import time
from pathlib import Path

import numpy as np

import run_ranks as rr


def is_head(p):
    """Whether a program ends in the sampler, on every chip or with the tokens kept on the first."""
    return re.search(r"heads_(?:sampled|once|greedy)_", p.name) is not None


def read(folder):
    units, unit = {}, None
    for line in (folder / "chains").read_text().splitlines():
        kind, *rest = line.split()
        if kind == "unit":
            unit = units.setdefault(rest[0], {"parts": [], "args": []})
        elif kind == "part":
            unit["parts"].append((rest[0], dict(x.split("=") for x in rest[1:])))
        else:
            unit["args"] = rest
    return units


class Chain:
    def __init__(self, unit, singles):
        self.parts = [(singles[name], places) for name, places in unit["parts"]]
        self.args = unit["args"]
        self.own, self.first, self.opened = {}, {}, {}

    def feeds_gate(self, n, places):
        """Whether part `n` is the product whose result a later part takes as its gate."""
        gates = {there["gate0"] for _, there in self.parts[n + 1 :] if "gate0" in there}
        return places.get("y0") in gates

    def of_its_own(self, there):
        """Faults that only a unit of several parts can have: the weights of two of its parts exchanged on every rank, two requests' pages exchanged, and one rank's part of a sum left out."""
        weights, faults = {}, []
        for (n, base), by in self.own.items():
            if base == "w":
                weights.setdefault(there[by[0]].shape, []).append((n, by))
        for shape, those in weights.items():
            if len(those) > 1:
                (a, one), (b, other) = those[0], those[-1]
                swapped = {**{one[r]: there[other[r]] for r in one}, **{other[r]: there[one[r]] for r in one}}
                faults.append((f"the weights {list(shape)} of parts {a} and {b} exchanged", {**there, **swapped}))
        for n, (p, places) in enumerate(self.parts):
            if "table" in places and places["table"] in there:
                table = there[places["table"]].copy()
                table[[0, 1]] = table[[1, 0]]
                faults.append((f"the pages of two requests exchanged in part {n}", {**there, places["table"]: table}))
            if "products_summed" in p.name and (n, "w") in self.own:
                at = self.own[n, "w"][2]
                faults.append((f"rank 2's part of the sum in part {n} left out", {**there, at: np.zeros_like(there[at])}))
        return faults

    def memory(self):
        """What lies where before the first part, by who reads it first."""
        there, made = {}, set()
        rng = np.random.default_rng(7)
        for n, (p, places) in enumerate(self.parts):
            stem = re.match(r"(?:all|dealt)8_([a-z_]*?)_[a-z]+\d", p.name)[1]
            values = rr.given(p, stem, rng)
            for name in (x for x in values if stem in ("embed", "angles", "embed_by_rows") and x.startswith(("table", "held"))):
                # A single lookup is asked with any bits. Here numbers go on into norms and turns, and those of 10^38 would make zeros of all that comes behind.
                table = values[name] = values[name].copy()
                rows = np.flatnonzero(table.any(1))
                table[rows] = rr.bits(rng.standard_normal((len(rows), table.shape[1]), np.float32) if stem != "angles" else rng.uniform(-1, 1, (len(rows), table.shape[1])))
            for slot, _, _, chip in p.takes:
                name = p.slots[slot]
                at = places[name]
                if at in there or at in made:
                    continue
                there[at] = values[name]
                if name[0] == "w" and self.feeds_gate(n, places):
                    # A gate's inputs reach from about -25 to 25 so, and many lie from -17 to -5, where a coarse logistic shows.
                    there[at] = rr.bits(2 * rr.number(values[name]))
                if chip is not None:
                    self.own.setdefault((n, rr.split(name)[0]), {})[chip] = at
            made |= {places[p.slots[slot]] for slot, _, _, _ in p.gives}
        return there

    def with_clear_choices(self, there):
        """Each row of a head that lies behind other parts gets a token whose logit is far ahead, by the values that arrive there, so that no rounding decides a choice: row t's is of rank t mod 8."""
        heads = [places for p, places in self.parts[1:] if is_head(p)]
        if not heads:
            return there
        arrived, there = self.run(there), dict(there)
        for places in heads:
            # Tokens that stay on the chips lie in an array as long as the longest step's.
            for t in range(min(len(arrived[rr.of_rank(places, k, 0)]) for k in ("out", "x"))):
                rank = t % rr.CHIPS
                w = there[places[f"w{rank}"]] = there[places[f"w{rank}"]].copy()
                own = (37 * t + 5) % len(w)
                w[own] = rr.bits(rr.number(w[own]) + 0.02 * rr.number(arrived[rr.of_rank(places, "x", rank)][t]))
        return there

    def own_products(self, n, there):
        """What each rank adds to the sum of part `n`, by rank: a copy of its text gives it out."""
        p, places = self.parts[n]
        if p.name not in self.opened:
            unit, inside = opened(p.text, p.slots, p.name)
            self.opened[p.name] = unit, inside[0]
        unit, own = self.opened[p.name]
        got = unit.results({p.slots[s]: there[places[p.slots[s]]] for s, _, _, _ in p.takes})
        return [got[f"{own}@{c}"] for c in range(rr.CHIPS)]

    def run(self, there, shake=None):
        there, read = dict(there), set()
        for p, places in self.parts:
            read |= {places[p.slots[s]] for s, _, _, _ in p.takes}
        for n, (p, places) in enumerate(self.parts):
            got = p.run({p.slots[s]: there[places[p.slots[s]]] for s, _, _, _ in p.takes})
            before = 0
            if shake is not None and "products_summed" in p.name:
                # A sum is the same on all ranks, and so is what the ranks' own roundings do to it.
                before = sum(rr.number(moved(x, shake)) - rr.number(x) for x in self.own_products(n, there))
            for name, x in got.items():
                x = x.view(np.uint16) if x.dtype == rr.BF16 else x
                if shake is not None and x.dtype == np.uint16 and x.ndim == 2 and places[name] in read:
                    x = moved(rr.bits(rr.number(x) + before) if "products_summed" in p.name else x, shake)
                there[places[name]] = x
        return there


class Merged(rr.Program):
    """A merged text, whose slots are the places of its launch."""

    def __init__(self, name, text, args):
        self.name, self.text, self.slots, self.compiled = name, text, args, None
        self.takes, self.gives = rr.head_of(text)
        self.type = {args[s]: t for s, t, _, _ in self.takes + self.gives}

    def results(self, there):
        got = self.run({self.slots[s]: there[self.slots[s]] for s, _, _, _ in self.takes})
        return {k: x.view(np.uint16) if x.dtype == rr.BF16 else x for k, x in got.items()}


def opened(text, args, name, last_of=None):
    """The unit with every value inside that is rounded to bf16, a row a step row, as one result more, in the order of the text; and those values' names. `last_of`: only the last one with that many numbers a row."""
    inside = re.findall(r'  (%\w+) = "stablehlo.convert"\(%\w+\) : \(tensor<\d+x\d+xf32>\) -> (tensor<(\d+)x(\d+)xbf16>)\n', text)
    if last_of is not None:
        inside = [x for x in inside if int(x[3]) == last_of][-1:]
    head, module = text.split("// end of head\n", 1)
    begin = module.index("@main(")
    body = module.index(") -> (", begin)
    close = module.index(") {\n", body)
    module = module[:close] + "".join(f", {kind}" for _, kind, _, _ in inside) + module[close:]
    back = re.search(r'  "func.return"\((.*?)\) : \((.*?)\) -> \(\)\n', module[begin:])
    line = f'  "func.return"({back[1]}{"".join(f", {v}" for v, *_ in inside)}) : ({back[2]}{"".join(f", {kind}" for _, kind, _, _ in inside)}) -> ()\n'
    at = begin + back.start()
    module = module[:at] + line + module[at + len(back[0]) :]
    unit = Merged(name, head + "// end of head\n" + module, list(args))
    for v, _, rows, width in inside:
        for chip in range(rr.CHIPS):
            unit.slots.append(f"{v}@{chip}")
            unit.gives.append((len(unit.slots) - 1, rr.TYPES["bf16"], (int(rows), int(width)), chip))
    return unit, [v for v, *_ in inside]


def with_heads_input(text, chain, args, name):
    """A copy of a unit that ends in the sampler, which gives out what its head reads too: a token whose choice is clear says little of the values before it. Other units as they are."""
    heads = [(p, places) for p, places in chain.parts[1:] if is_head(p)]
    if not heads:
        return None
    (p, places), = heads
    unit, _ = opened(text, args, name, last_of=rr.of_rank(p.shape, "x", 0)[1])
    unit.slots[-rr.CHIPS :] = [rr.of_rank(places, "x", c) for c in range(rr.CHIPS)]
    return unit


def first_node(chain, there, merged_text, args, name):
    """Holds every rounded value inside the unit against the result of the part that it is, by chip: how many numbers differ."""
    unit, inside = opened(merged_text, args, name)
    got, now, results = unit.results(there), dict(there), []
    for n, (p, places) in enumerate(chain.parts):
        for k, x in p.run({p.slots[s]: now[places[p.slots[s]]] for s, _, _, _ in p.takes}).items():
            now[places[k]] = x.view(np.uint16) if x.dtype == rr.BF16 else x
            if k.endswith("0") and now[places[k]].ndim == 2:
                results.append((f"part {n} {p.name.split('_k')[0].split('_w')[0]} {k[:-1]}", [places[f"{k[:-1]}{c}"] for c in range(rr.CHIPS)]))
    for v in inside:
        own = [got[f"{v}@{c}"] for c in range(rr.CHIPS)]
        best = min(((sum(int(np.count_nonzero(x != now[at])) for x, at in zip(own, places)), what) for what, places in results if now[places[0]].shape == own[0].shape), default=(-1, "no part's result has this shape"))
        print(f"     {v} {list(own[0].shape)}: nearest is {best[1]}, {best[0]} of {8 * own[0].size} numbers differ")


def handed_over(text):
    """`text`, in which chip 3 goes on with the result that chip 5 has of the first product."""
    m = re.search(r'  (%\w+) = "stablehlo.dot_general".* -> (tensor<([\dx]+)x\w+>)\n', text)
    if not m:
        raise ValueError("no product in the text")
    name, kind, sizes = m.groups()
    line = m[0].replace(f"{name} =", "%own =", 1)
    steps = [f'%other = "stablehlo.collective_permute"(%own) <{{source_target_pairs = dense<[[5, 3]]> : tensor<1x2xi64>}}> : ({kind}) -> {kind}',
             '%chip = "stablehlo.replica_id"() : () -> tensor<ui32>',
             '%three = "stablehlo.constant"() <{value = dense<3> : tensor<ui32>}> : () -> tensor<ui32>',
             '%isit = "stablehlo.compare"(%chip, %three) <{comparison_direction = #stablehlo<comparison_direction EQ>}> : (tensor<ui32>, tensor<ui32>) -> tensor<i1>',
             f'%each = "stablehlo.broadcast_in_dim"(%isit) <{{broadcast_dimensions = array<i64>}}> : (tensor<i1>) -> tensor<{sizes}xi1>',
             f'{name} = "stablehlo.select"(%each, %other, %own) : (tensor<{sizes}xi1>, {kind}, {kind}) -> {kind}']
    return text[: m.start()] + line + "".join(f"  {step}\n" for step in steps) + text[m.end() :]


def moved(x, rng):
    """bf16 numbers with an error of half a step, root mean square: one in four is moved by a whole step, up or down. Zeros and numbers that are none stay."""
    step = np.where(rng.integers(0, 4, x.shape) == 0, rng.integers(0, 2, x.shape) * 2 - 1, 0)
    return np.where(((x & 0x7FFF) == 0) | ((x & 0x7F80) == 0x7F80), x, x + step).astype(np.uint16)


def values_of(x):
    return rr.number(x).astype(np.float64) if x.dtype == np.uint16 else x.astype(np.float64)


def by_row(got, want, rows):
    """The root mean square of the difference in each row of each result; a pool's rows are its positions that differ in either."""
    out = {}
    for at, x in got.items():
        a, b = values_of(x), values_of(want[at])
        n = rows[0] if len(x) == rows[1] and x.ndim < 4 else len(x)
        d = np.abs(a - b)[:n]
        out[at] = np.sqrt((d.reshape(n * (d.shape[1] if d.ndim > 2 else 1), -1) ** 2).mean(1))
    return out


def shaken(chain, there, places, rows, want):
    """The largest difference in each row that four runs of the chain have, with half a step of bf16 at every place where a rounding may be dropped."""
    most = {}
    for seed in range(4):
        moved = chain.run(there, np.random.default_rng(100 + seed))
        for at, d in by_row({k: moved[k] for k in places}, want, rows).items():
            most[at] = np.maximum(most.get(at, 0), d)
    return most


def beyond(got, want, rows, limit):
    """The largest part of its limit that a row's difference is; infinite for another token, another shape or a number that is none."""
    worst = 0.0
    for at, d in by_row(got, want, rows).items():
        if got[at].dtype != np.uint16:
            worst = max(worst, 0.0 if np.array_equal(got[at], want[at]) else np.inf)
            continue
        part = np.where(d == 0, 0, d / (limit[at] + 1e-300))
        worst = max(worst, float(np.where(np.isnan(part), np.inf, part).max()))
    return worst


def differ(got, want, rows):
    """The results that are not the same, each with how many numbers differ. `rows`: how many of a result with a row a step row count."""
    off = {}
    for at, x in got.items():
        y = want[at]
        if x.shape != y.shape:
            off[at] = f"{x.shape}, wanted {y.shape}"
            continue
        n = rows if len(x) == rows[1] and x.ndim < 4 else None
        a, b = (x, y) if n is None else (x[: rows[0]], y[: rows[0]])
        if not np.array_equal(a, b):
            off[at] = int(np.count_nonzero(a != b))
    return off


def of_its_row(x, y, rows):
    """Each difference of two results as a part of the root mean square of its row, by the chain's numbers; a pool's rows are its positions."""
    a, b = values_of(x), values_of(y)
    if x.ndim > 2:
        a, b = a.reshape(a.shape[0] * a.shape[1], -1), b.reshape(b.shape[0] * b.shape[1], -1)
        there = (a != b).any(1)
        a, b = a[there], b[there]
    elif len(x) == rows[1]:
        a, b = a[: rows[0]], b[: rows[0]]
    return np.abs(a - b) / np.sqrt((b**2).mean(1, keepdims=True))


def sizes(got, want, rows, chain, there):
    """How large the differences are. For each kind of result (its eight ranks together): the largest difference and that at 99 of 100, as a part of the root mean square of its row. Over all results that differ: in steps of bf16. A token with the gap between its row's two best logits, in steps of bf16 at the best one."""
    said, steps, count, kinds = [], [], 0, {}
    names = {at: f"{n} {p.name.split('_k')[0].split('_w')[0].split('_g')[0]} {rr.split(k)[0]}" for n, (p, places) in enumerate(chain.parts) for k, at in places.items() if any(p.slots[g[0]] == k for g in p.gives)}
    for at in differ(got, want, rows):
        x, y = got[at], want[at]
        if x.shape != y.shape or x.dtype != np.uint16:
            continue
        kinds.setdefault(names[at], []).append(of_its_row(x, y, rows).ravel())
        a, b = (np.where(v & 0x8000, -(v & 0x7FFF).astype(np.int64), (v & 0x7FFF).astype(np.int64)) for v in (x, y))
        d = np.abs(a - b)
        if x.ndim < 4 and len(x) == rows[1]:
            d = d[: rows[0]]
        steps.append(d[d > 0])
        count += d.size if x.ndim < 4 else int((d.reshape(d.shape[0], d.shape[1], -1).any(2)).sum()) * int(np.prod(d.shape[2:]))
    for name, d in kinds.items():
        d = np.concatenate(d)
        said.append(f"part {name}: at most {d.max():.4f} of its row's root mean square, {np.percentile(d, 99):.4f} at 99 of 100, {int((d > 0).sum())} of {d.size} differ")
    if steps:
        steps = np.concatenate(steps)
        said.append(f"{len(steps)} of {count} bf16 numbers differ, by {int(np.median(steps))} steps in the median, {int(np.percentile(steps, 99))} at 99 of 100, {steps.max()} at most")
    after = None
    for p, places in chain.parts:
        at = rr.of_rank(places, "out", 0)
        if not is_head(p) or at not in got or np.array_equal(got[at], want[at]):
            continue
        after = after or chain.run(there)
        for t in np.flatnonzero(got[at] != want[at]):
            logits = np.concatenate([rr.number(after[places[f"w{r}"]]) @ rr.number(after[rr.of_rank(places, "x", r)][t]) for r in range(rr.CHIPS)])
            best = np.argsort(-logits)[:2]
            step = 2.0 ** (np.floor(np.log2(abs(logits[best[0]]))) - 7)
            said.append(f"row {t}: token {got[at][t]}, the chain {want[at][t]}; best logits {logits[best[0]]:.4f} of {best[0]} and {logits[best[1]]:.4f} of {best[1]}, {(logits[best[0]] - logits[best[1]]) / step:.2f} steps apart; the row's sampling words: {[hex(w) for w in after[places['words']][t]]}")
    return "; ".join(said)


#: The programs that run from a server's own compiled files, by their names.
FILES = {}


def from_files(*folders):
    """Loads the compiled files of server folders; says how many are its own, since one that does not start is compiled from its text."""
    import programs

    for folder in folders:
        made = programs.Programs(folder)
        for p in made.all:
            if p.made is None:
                made.load(p)
            FILES[p.name] = p.made
        print(f"{folder}: {made.own} of {len(made.all)} programs run from the server's compiled files{'' if made.own == len(made.all) else ', the others compiled from their texts: ' + made.why_not}", flush=True)


def judge(name, unit, text, singles):
    chain = Chain(unit, singles)
    there = chain.with_clear_choices(chain.memory())
    merged = Merged(name, text, unit["args"])
    merged.compiled = FILES.get(name)
    step = max(shape[0] for p, _ in chain.parts for _, _, shape, _ in p.gives if len(shape) == 2)
    attends = [places["starts"] for p, places in chain.parts if "starts" in places]
    live = int(there[attends[0]][-1]) if attends else step
    want, got = chain.run(there), merged.results(there)
    for at, x in want.items():
        y = values_of(x[:live]) if at in got and x.dtype == np.uint16 and x.ndim == 2 else None
        if y is not None and not (np.isfinite(y).all() and np.count_nonzero(y) * 2 > y.size):
            return f"it tests nothing: {at} has {np.count_nonzero(y)} numbers other than 0 of {y.size}, {np.count_nonzero(~np.isfinite(y))} not finite"
    if "CORAL_ONLY_COMPARE" in rr.os.environ:
        first_node(chain, there, text, unit["args"], name)
        return f"COMPARED: {differ(got, want, (live, step)) or 'the same'}; {sizes(got, want, (live, step), chain, there)}"
    copy = with_heads_input(text, chain, unit["args"], name)
    if copy:
        got = {**copy.results(there), **got}
    asked = copy or merged
    off = differ(got, want, (live, step))
    large = sizes(got, want, (live, step), chain, there) if off else ""
    if off and not {"CORAL_ON_CHIPS", "CORAL_RULE_2"} & set(rr.os.environ):
        return f"not the chain's results: {len(off)} of {len(got)} differ, {dict(list(off.items())[:4])}; {large}"
    how = "the same bit for bit"
    seen = lambda x: bool(differ(x, want, (live, step)))  # noqa: E731
    if off:
        limit = shaken(chain, there, list(got), (live, step), want)
        part = beyond(got, want, (live, step), limit)
        if not part <= 1:
            return f"not the chain's results, and {part:.2f} times what half a step at every rounding that may be dropped does: {dict(list(off.items())[:4])}; {large}"
        how = f"not bit for bit ({len(off)} differ), within {part:.2f} of what half a step at every rounding that may be dropped does; {large}"
        far = []

        def seen(x):
            by = beyond(x, want, (live, step), limit)
            far.extend([by] if by > 1 else [])
            return by > 1

    said, unseen = 0, []
    faults = [(f"{base} of part {n}", {**there, by[2]: there[by[5]], by[5]: there[by[2]]}) for (n, base), by in chain.own.items()]
    (n, base), by = next(iter(chain.own.items()))
    faults.append((f"{base} of part {n} left out", {**there, by[2]: np.zeros_like(there[by[2]])}))
    faults += chain.of_its_own(there)
    for fault, planted in faults:
        if seen(asked.results(planted)):
            said += 1
        elif seen({k: v for k, v in chain.run(planted).items() if k in got}):
            return f"NOT SEEN: {fault}, and the chain sees it"
        else:
            unseen.append(fault)
    wrong = handed_over(text)
    if not seen((with_heads_input(wrong, chain, unit["args"], name) or Merged(name, wrong, unit["args"])).results(there)):
        return "NOT SEEN: chip 5's value handed to chip 3 inside the text"
    sick = 0
    for (n, base), by in chain.own.items():
        p = chain.parts[n][0]
        shape = there[by[0]].shape
        if len(shape) != 2 or shape[0] != step or p.type[f"{base}0"] is rr.TYPES["bf16"]:
            continue
        for ranks in (range(rr.CHIPS), [4]):
            ill = dict(there)
            for r in ranks:
                x = there[by[r]].copy()
                x[3, 11] = 0x7FC0
                ill[by[r]] = x
            why = spread(merged.results(ill), got, step, 3, ranks)
            if why:
                return f"a sick row of {base} of part {n} on ranks {list(ranks)}: {why}"
            sick += 1
    if off:
        how += f"; the faults lie from {min(far):.2f} times it"
    beside = " (what its head reads among them, given out by a copy)" if copy else ""
    return f"{len(got)} results {how}{beside}; {said} of {len(faults)} faults seen, chip 5's value on chip 3 inside the text seen{', without effect in the chain too: ' + ', '.join(unseen) if unseen else ''}; {sick} cases with a sick row"


def spread(ill, healthy, step, row, ranks):
    for at, x in ill.items():
        y = healthy[at]
        if x.ndim == 1:
            wrong = np.flatnonzero(x != y)
            if set(wrong) - {row} or x[row] != -2:
                return f"{at}: tokens of rows {wrong[:5]} moved, row {row} has {x[row]}"
        elif x.ndim == 2 and len(x) == step:
            wrong = np.flatnonzero((x != y).any(1))
            if set(wrong) - {row}:
                return f"{at}: rows {wrong[:5]} moved"
        elif x.ndim > 2:
            wrong = np.argwhere((x != y).reshape(x.shape[0], x.shape[1], -1).any(2))
            if len(wrong) > 1:
                return f"{at}: {len(wrong)} positions of the pool moved"
        elif not np.array_equal(x, y):
            wrong = np.flatnonzero((x != y).any(1))
            if len(wrong) > 1:
                return f"{at}: rows {wrong[:5]} moved"
    return None


def main():
    folder, single, part = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else ""
    slots = {line.split()[0]: line.split()[1:] for line in (single / "slots").read_text().splitlines()}
    singles = {n: rr.Program(n, (single / "texts" / f"{d}.mlir").read_text(), slots[n]) for n, d in (line.split() for line in (single / "names").read_text().splitlines())}
    if "CORAL_ON_CHIPS" in rr.os.environ:
        from_files(folder, single)
        for n, p in singles.items():
            p.compiled = FILES[n]
    names, units, good, asked = dict(line.split() for line in (folder / "names").read_text().splitlines()), read(folder), 0, 0
    for name, digest in names.items():
        if part not in name:
            continue
        asked += 1
        begin = time.monotonic()
        text = (folder / "texts" / f"{digest}.mlir").read_text()
        try:
            said = judge(name, units[name], text, singles)
        except Exception as e:  # a text that does not compile is a finding, not the end of the run
            said = " ".join(f"FAILED {type(e).__name__}: {e}".split())[:600]
        right = re.match(r"\d+ results (the same|not bit for bit)", said) is not None
        good += right
        print(f"{'ok  ' if right else 'FAIL'} {name} ({len(units[name]['parts'])} parts): {said} ({time.monotonic() - begin:.0f} s)", flush=True)
    print(f"{good} of {asked} merged programs over ranks right")
    return 0 if good == asked and asked else 1


if __name__ == "__main__":
    sys.exit(main())
