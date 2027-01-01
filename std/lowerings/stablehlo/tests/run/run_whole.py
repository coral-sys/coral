"""Holds a WHOLE STEP over eight ranks against the chain of its single programs: run_merged.py's judge and rules, word for word, with three things of its own.

    run_whole.py WHOLE SINGLES [NAME-PART]                      on simulated chips
    CORAL_ON_CHIPS=1 run_whole.py WHOLE SINGLES [NAME-PART]     on eight real chips; SINGLES is then the folder of the single programs, whose texts are compiled by the same library as the whole step's

1. **The slots are true.** A whole step attends over what it has just stored, so each row's slot is the place of its own position in its request's pages (table, lens, starts), as in a served step; no page belongs to two requests.
2. **The pools stay on the chips.** They are made there from a seed. Of a pool that comes back the rows that the step stored are compared number by number, by the rule of run_merged.py, and all the rest by two sums over every number, exactly: nothing but those rows may change.
3. **One fault of a kind.** Each kind of argument that a rank has of its own (the weight of a part, a pool, a table) is exchanged between ranks 2 and 5 in ONE layer, another layer for each kind; so a step of 32 layers has about as many faults as one of 2.
**`CORAL_ROUND_SUMS=1`: for the same form, on simulated chips.** It also leaves out one rounding at each sum over the chips, by its design, so it can not have the chain's bits. With the variable a copy of its text is judged that has the rounding: then the bits have to be the same, and all else that could be wrong still shows.
**`CORAL_EQUAL_COPIES=1`: for the form that adds the residual before the gather.** Each chip adds its own run of columns there, so it is right only where all chips have the same row, as in every plan: the eight embeddings are copies of one. With the variable they are equal here
too. Without it every rank has other numbers in its embedding, which the plain form has to bear and this one can not. All other arguments of the ranks, the norms' weights among them, stay different.
A sick row is not asked here: a step's own arguments with a row a step row are whole numbers. What a sick value does inside is asked of the emitter's cases."""
import collections
import functools
import os
import re
import sys

import run_merged as rm
import run_ranks as rr
import jax
import jax.numpy as jnp
import numpy as np

OTHERS = []  # not empty: each chip has an embedding of its own, whatever the variable says
STORED = {}  # the slots of the step's live rows


def positions(shape):
    """Of an array that is a pool of pages: how many positions it has, and None of any other. Another model's judge says its own."""
    return shape[0] * shape[1] if len(shape) == 5 else None


class Made:
    """A pool of made numbers, laid on a chip whenever a program takes it. Its bits are the seed's alone."""

    ndim, dtype, count = 5, np.dtype(np.uint16), 0

    def __init__(self, shape):
        Made.count += 1
        self.shape, self.seed = tuple(shape), Made.count

    def on(self, device):
        with jax.default_device(device):
            return numbers(self.seed, self.shape)


def numbers(seed, shape):
    return jax.device_put(_numbers(jnp.uint32(seed), shape))


def _bits(seed, shape):
    # Numbers from 2^-4 to 2^3 in both signs: the sign, the exponent and the digits of a bf16 from one draw.
    x = jax.random.bits(jax.random.key(seed), shape, jnp.uint16)
    return (x & 0x8000) | ((123 + ((x >> 8) & 7)) << 7).astype(jnp.uint16) | (x & 0x7F)


_numbers = jax.jit(_bits, static_argnums=1)


class Five:
    def __init__(self, shape):
        self.shape = shape


BLOCK = []


class Rng:
    """The judge's draws, but that a pool is only named."""

    def __init__(self, rng):
        self.rng = rng

    def __getattr__(self, name):
        return getattr(self.rng, name)

    def standard_normal(self, shape, *more):
        if isinstance(shape, tuple) and len(shape) == 5:
            return Five(shape)
        count = int(np.prod(shape))
        if count < 2**20 or count > 2**26:
            return self.rng.standard_normal(shape, *more)
        # A weight is a stretch of one long draw, from a place of its own: a step of 32 layers has 8 billion numbers.
        if not BLOCK:
            BLOCK.append(np.random.default_rng(11).standard_normal(2**27, np.float32))
        at = int(self.rng.integers(0, 2**27 - count))
        return BLOCK[0][at : at + count].reshape(shape)


given, to_bits = rr.given, rr.bits
rr.given = lambda p, stem, rng: given(p, stem, rng if isinstance(rng, Rng) else Rng(rng))
rr.bits = lambda x: Made(x.shape) if isinstance(x, Five) else to_bits(x)

LAID = collections.OrderedDict()  # what lies on the chips and is asked for again: weights
ROOM = (48 if "CORAL_ON_CHIPS" in os.environ else 3) * 2**30  # simulated chips have the machine's own memory


def lay(x, bf16, device):
    if isinstance(x, Made):
        return x.on(device)
    if isinstance(x, jax.Array):
        return x if x.devices() == {device} else jax.device_put(x, device)
    see = x.view(rr.BF16) if bf16 else x
    if x.nbytes < 2**20:
        return jax.device_put(see, device)
    key = (id(x), bf16, device.id)
    if key not in LAID:
        LAID[key] = (x, jax.device_put(see, device))
        while sum(a.nbytes for a, _ in LAID.values()) > ROOM:
            LAID.popitem(last=False)
    LAID.move_to_end(key)
    return LAID[key][1]


def run(self, values):
    """[run_ranks.Program.run], with pools that stay on the chips and weights that are laid once."""
    devices = jax.devices()[: rr.CHIPS]
    if self.compiled is None:
        options = rr.xla_client.CompileOptions()
        options.num_replicas, options.num_partitions = rr.CHIPS, 1
        options.executable_build_options.device_assignment = rr.xla_client.DeviceAssignment.create(np.arange(rr.CHIPS).reshape(rr.CHIPS, 1))
        self.compiled = rr.backend.get_backend().compile_and_load(self.text, rr._jax.DeviceList(tuple(devices)), options)
    everywhere = jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(devices), ("chip",)), jax.sharding.PartitionSpec())
    by_chip = [self.of_chip(self.takes, c) for c in range(rr.CHIPS)]
    arrays = []
    for at in range(len(by_chip[0])):
        parts = [lay(values[by_chip[c][at]], self.type[by_chip[c][at]] is rr.TYPES["bf16"], d) for c, d in enumerate(devices)]
        arrays.append(jax.make_array_from_single_device_arrays(parts[0].shape, everywhere, parts))
    found = {}
    for at, result in enumerate(self.compiled.execute_sharded(arrays).disassemble_into_single_device_arrays()):
        for chip, part in enumerate(result):
            name, x = self.of_chip(self.gives, chip)[at], np.asarray(part) if positions(part.shape) is None else part
            if name in found and not np.array_equal(found[name], x, equal_nan=x.dtype.kind == "f"):
                raise ValueError(f"{self.name}: {name} is one array for all chips, and chip {chip} has other bits")
            found[name] = x
    return found


rr.Program.run = run


@functools.partial(jax.jit, static_argnums=2)
def told(pool, slots, count):
    flat = pool.reshape(count, -1)
    rows, rest = flat[slots], flat.at[slots].set(0).astype(jnp.uint32) + 1
    down, along = (2 * jnp.arange(n, dtype=jnp.uint32) + 1 for n in rest.shape)
    line = (rest * along).sum(1, dtype=jnp.uint32)
    return rows, jnp.stack([(line * down).sum(dtype=jnp.uint32), (line ^ (line >> 7) * down).sum(dtype=jnp.uint32)])


def without_pools(found):
    """Each pool as the rows that the step stored, and beside it what stands for all its other numbers."""
    out = {}
    for at, x in found.items():
        if isinstance(x, jax.Array) and positions(x.shape) is not None:
            rows, rest = told(x, STORED["slots"], positions(x.shape))
            out[at], out[f"{at}#rest"] = np.asarray(rows), np.asarray(rest)
        else:
            out[at] = x
    return out


chain_run, memory, own_faults = rm.Chain.run, rm.Chain.memory, rm.Chain.of_its_own
rm.Chain.run = lambda self, there, shake=None: without_pools(chain_run(self, there, shake))


def results(self, there):
    got = self.run({self.slots[s]: there[self.slots[s]] for s, _, _, _ in self.takes})
    return without_pools({k: x.view(np.uint16) if x.dtype == rr.BF16 else x for k, x in got.items()})


rm.Merged.results = results


def with_true_slots(self):
    there = memory(self)
    places = next((places for _, places in self.parts if "starts" in places), None)
    if places:
        table, lens, starts = (np.asarray(there[places[k]]) for k in ("table", "lens", "starts"))
        page = next(p.shape["pool0"][1] for p, places in self.parts if "pool0" in p.shape)
        for p, places in self.parts:
            if "slots" in places:
                slots = np.full(p.shape["slots"], -1, np.int64)
                for r in range(len(lens)):
                    for t in range(starts[r], starts[r + 1]):
                        at = lens[r] - (starts[r + 1] - t)
                        slots[t] = table[r, at // page] * page + at % page
                live = slots[slots >= 0]
                assert len(live) == starts[-1] == len(set(live)), "each live row has a slot of its own"
                there[places["slots"]] = slots
                STORED["slots"] = live.astype(np.int32)
    if "CORAL_EQUAL_COPIES" in os.environ and not OTHERS:
        for p, places in self.parts:
            if "_embed_" in p.name:
                for r in range(1, rr.CHIPS):
                    there[places[f"table{r}"]] = there[places["table0"]]
    kinds = collections.defaultdict(list)
    for (n, base), by in self.own.items():
        kinds[self.parts[n][0].name, base].append((n, base))
    kept = [all_[(7 * k) % len(all_)] for k, all_ in enumerate(kinds.values())]
    first = next(iter(self.own))
    self.own = {k: self.own[k] for k in dict.fromkeys([first, *kept])}
    return there


def one_of_each(self, there):
    kinds = collections.defaultdict(list)
    for fault, planted in own_faults(self, there):
        kinds[re.sub(r"\d+", "", fault)].append((fault, planted))
    return [x[i] for x in kinds.values() for i in sorted({0, len(x) // 2, len(x) - 1})]


rm.Chain.memory, rm.Chain.of_its_own = with_true_slots, one_of_each
rm.FILES = collections.defaultdict(lambda: None)


def from_files(whole, singles):
    """No compiled files: the whole step and the chain's programs are compiled here, by one library, from their texts."""
    d = jax.devices()
    print(f"{len(d)} {d[0].platform} devices, {d[0].device_kind}, {d[0].client.platform_version.splitlines()[0][:120]}; all programs compiled here from their texts", flush=True)


rm.from_files = from_files

def with_the_rounding(text):
    """The cheaper form with the one rounding that it leaves out put back: the sum over the chips goes to bf16 and back before the residual is added. How many sums there are."""
    sums = re.findall(r'  (%\w+) = "stablehlo.reduce_scatter"\(', text)
    for v in sums:
        begin = text.index(f'  {v} = "stablehlo.reduce_scatter"(')
        end = re.compile(r"\n  \}\) : \([^\n]*\) -> (tensor<([\dx]+)xf32>)\n").search(text, begin)
        kind, small = end[1], f"tensor<{end[2]}xbf16>"
        rest = re.sub(re.escape(v) + r"\b", v + "_back", text[end.end() :])
        text = text[: end.end()] + f'  {v}_low = "stablehlo.convert"({v}) : ({kind}) -> {small}\n  {v}_back = "stablehlo.convert"({v}_low) : ({small}) -> {kind}\n' + rest
    return text, len(sums)


judge = rm.judge


def judge_with_others(name, unit, text, singles):
    """The judge, and for the form that needs equal rows the fault that shows the need: with another embedding on each chip it must NOT give the chain's results."""
    if "CORAL_ROUND_SUMS" in os.environ:
        text, sums = with_the_rounding(text)
        print(f"{name}: {sums} sums over the chips rounded to bf16 before the residual is added, as the chain does", flush=True)
    said = judge(name, unit, text, singles)
    if "CORAL_EQUAL_COPIES" not in os.environ or "CORAL_ONLY_COMPARE" in os.environ or not re.match(r"\d+ results", said) or not any("_embed_" in part for part, _ in unit["parts"]):
        return said
    OTHERS.append(1)
    try:
        chain = rm.Chain(unit, singles)
        there = chain.with_clear_choices(chain.memory())
        merged = rm.Merged(name, text, unit["args"])
        want, got = chain.run(there), merged.results(there)
        rows = [len(STORED["slots"]), max(shape[0] for p, _ in chain.parts for _, _, shape, _ in p.gives if len(shape) == 2)]
        off = rm.differ(got, want, rows)
        limit = rm.shaken(chain, there, list(got), rows, want) if off else {}
        by = rm.beyond(got, want, rows, limit) if off else 0.0
    finally:
        OTHERS.clear()
    if by <= 1:
        return f"NOT SEEN: another embedding on each chip, which this form can not bear ({by:.2f} of the limit)"
    return f"{said}; another embedding on each chip is seen, {by:.1f} times the limit"


rm.judge = judge_with_others

if __name__ == "__main__":
    sys.exit(rm.main())
