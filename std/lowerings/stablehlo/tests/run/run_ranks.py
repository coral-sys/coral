"""Runs the texts of the programs over eight ranks at their real sizes on simulated chips, each against the operator itself in numpy.

    run_ranks.py FOLDER [NAME-PART [SAVE]]

FOLDER is what a count of texts wrote (tests/plans/support/mesh_texts.rs): `names`, `slots` (each program's argument names in order) and texts/. A text's head says on which chip each array lies. Every rank gets numbers of its own, also
where a plan would give all the same, so that a value from another chip is a wrong one. Each program is run again with planted faults that have to be seen: an argument of two ranks exchanged, each argument in its turn (weights and pools too), and one
rank's first argument left out (zeros).

The limits are derived, not tried. U = 2^-8 is the relative error of a number rounded to bf16. What only moves is compared bit by bit. What is computed in f32 and rounded once: 2 U |y| and a term for the f32 sums, K 2^-23 of the sum of the
absolute products. The sum of parts that were rounded each: U of the sum of their absolute values more. An attention: the scores' f32 error d moves each weight by at most 2 d of itself, and the text
rounds each weight to bf16 before its product with a value (`emit/pages.rs`), U of the weight more.

A program that chooses a token is asked more: the choice is chip 0's on every chip, also when another chip's logits differ in the last digit ([one_choice]), and a row without a number gives -2 and changes no other row's token ([sick_rows]). With SAVE the inputs and tokens of the latter are written there.

Exit code 0: every text gave its numbers and every fault was seen in each. A text with a kernel that no CPU has is left out by name."""
import os
import re
import sys
import time
from pathlib import Path

if "CORAL_ON_CHIPS" not in os.environ:
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8 " + os.environ.get("CORAL_XLA_MORE", "")
    os.environ["JAX_PLATFORMS"] = "cpu"
import jax  # noqa: E402
import numpy as np  # noqa: E402
from jax.extend import backend  # noqa: E402
from jaxlib import _jax, xla_client  # noqa: E402

import attention_reference  # noqa: E402

jax.config.update("jax_enable_x64", True)
CHIPS = 8
U = 2.0**-8
TYPES = {"bf16": jax.numpy.bfloat16, "ui16": np.uint16, "ui32": np.uint32, "i32": np.int32, "i64": np.int64, "f32": np.float32}
BF16 = np.dtype(jax.numpy.bfloat16)


def bits(x):
    """Numbers as bf16, by their bits."""
    return np.asarray(x, np.float32).astype(BF16).view(np.uint16)


def number(x):
    """The numbers of a bf16 array, or of one kept as its bits."""
    return x.view(BF16).astype(np.float32) if x.dtype in (np.uint16, BF16) else x


def split(name):
    return (name[:-1], int(name[-1])) if len(name) > 1 and name[-1] in "01234567" else (name, None)


def of_rank(values, base, rank):
    """What rank `rank` has under the name `base`: its own, or the one that all ranks have."""
    return values.get(f"{base}{rank}", values.get(base))


def head_of(text):
    """What a text's head says that it takes and gives: (slot, element, shape, chip or None for all)."""
    takes, gives = [], []
    for line in text.split("// end of head", 1)[0].splitlines():
        m = re.fullmatch(r"// (takes|gives) (slot|in place of) (\d+) (\w+) \[([\d, ]*)\] (whole|on (\d+))( donated)?", line)
        if not m:
            if re.match(r"// (takes|gives)", line):
                raise ValueError(f"an array that no program over ranks has: {line}")
            continue
        shape = tuple(int(n) for n in m[5].split(",") if n.strip())
        slot = int(m[3]) if m[2] == "slot" else takes[int(m[3])][0]
        (takes if m[1] == "takes" else gives).append((slot, TYPES[m[4]], shape, None if m[7] is None else int(m[7])))
    return takes, gives


class Program:
    def __init__(self, name, text, slots):
        self.name, self.text, self.slots = name, text, slots
        self.takes, self.gives = head_of(text)
        for slot, _, _, chip in self.takes + self.gives:
            # A value that all chips have as one may stand in the slot of each.
            if chip is not None and split(slots[slot])[1] != chip:
                raise ValueError(f"{slots[slot]} lies on chip {chip}")
        self.shape = {slots[s]: shape for s, _, shape, _ in self.takes + self.gives}
        self.type = {slots[s]: t for s, t, _, _ in self.takes + self.gives}
        self.compiled = None

    def of_chip(self, arrays, chip):
        return [self.slots[s] for s, _, _, c in arrays if c in (None, chip)]

    def run(self, values):
        """What each result is, by its slot's name."""
        devices = jax.devices()[:CHIPS]
        if self.compiled is None:
            options = xla_client.CompileOptions()
            options.num_replicas, options.num_partitions = CHIPS, 1
            assignment = xla_client.DeviceAssignment.create(np.arange(CHIPS).reshape(CHIPS, 1))
            options.executable_build_options.device_assignment = assignment
            self.compiled = backend.get_backend().compile_and_load(self.text, _jax.DeviceList(tuple(devices)), options)
        everywhere = jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(devices), ("chip",)), jax.sharding.PartitionSpec())
        by_chip = [self.of_chip(self.takes, c) for c in range(CHIPS)]
        arrays = []
        for at in range(len(by_chip[0])):
            parts = []
            for chip, device in enumerate(devices):
                x = values[by_chip[chip][at]]
                parts.append(jax.device_put(x.view(BF16) if self.type[by_chip[chip][at]] is TYPES["bf16"] else x, device))
            arrays.append(jax.make_array_from_single_device_arrays(parts[0].shape, everywhere, parts))
        results = self.compiled.execute_sharded(arrays).disassemble_into_single_device_arrays()
        found = {}
        for at, result in enumerate(results):
            for chip, part in enumerate(result):
                found[self.of_chip(self.gives, chip)[at]] = np.asarray(part)
        return found


def exact(want):
    return want, None, None


def chosen(logits, limit):
    return logits, limit, "choice"


def near(want, limit, rows=None):
    return want, limit, rows


def gates_of(shape, rng):
    """Gates where a coarse logistic shows: most from -20 to 0, where the sigmoid is small, others from -100 to 40, zeros, and numbers so small that a chip takes them for 0. The last row has NaN and both infinities."""
    kinds = rng.random(shape)
    x = rng.uniform(-20, 0, shape)
    for from_, low, high in ((0.5, -17, 6), (0.65, -100, 40), (0.8, -1, 1)):
        x = np.where(kinds >= from_, rng.uniform(low, high, shape), x)
    x = bits(x)
    x[kinds >= 0.9] = (rng.integers(0, 0x100, shape, np.uint16) | rng.integers(0, 2, shape, np.uint16) << 15)[kinds >= 0.9]
    x[kinds >= 0.97] = 0
    x[-1] = np.resize(np.array([0x7FC0, 0x7F80, 0xFF80], np.uint16), shape[1])
    return x


def given(p, stem, rng):
    """Numbers for each argument."""
    v = {}

    def normal(name, scale=1.0):
        v[name] = bits(rng.standard_normal(p.shape[name], np.float32) * np.float32(scale))

    long = None
    for slot, _, shape, _ in p.takes:
        name = p.slots[slot]
        base, rank = split(name)
        rank = rank or 0
        if (stem, base) == ("embed", "tok"):
            v[name] = rng.integers(0, p.shape["table0"][0], shape, np.int32)
        elif (stem, base) == ("embed", "table"):
            # Only the rows that are looked up and their neighbours have numbers: eight whole tables are 8 GB.
            v[name] = np.zeros(shape, np.uint16)
            rows = np.unique(np.concatenate([v.get("tok", v.get(f"tok{rank}")) + d for d in (0, 1)]) % shape[0])
            v[name][rows] = rng.integers(1, 0x7F80, (len(rows), shape[1]), np.uint16)
        elif (stem, base) == ("embed_by_rows", "tok"):
            v[name] = rng.integers(0, CHIPS * p.shape["held0"][0], shape, np.int32)
        elif (stem, base) == ("embed_by_rows", "held"):
            # A rank's rows of the one table: those that are looked up have numbers.
            v[name] = np.zeros(shape, np.uint16)
            rows = np.unique(v["tok"][v["tok"] // shape[0] == rank] % shape[0])
            v[name][rows] = rng.integers(1, 0x7F80, (len(rows), shape[1]), np.uint16)
        elif base == "table" and stem == "angles":
            # One array a little longer than a table: each rank's begins a row further on.
            if long is None:
                long = rng.integers(0, 0x7F80, (shape[0] + CHIPS, shape[1]), np.uint16)
            v[name] = long[rank : rank + shape[0]]
        elif (stem, base) == ("angles", "pos"):
            v[name] = rng.integers(0, p.shape["table0"][0], shape, np.int64)
        elif base == "pick_rows":
            v[name] = np.sort(rng.choice(max(of_rank(p.shape, "x", 0)[0], shape[0]), shape[0], False)).astype(np.int32)
        elif base == "slots":
            pages, page = p.shape["pool0"][:2]
            v[name] = rng.choice(pages * page, shape[0], False).astype(np.int64)
            v[name][3::7] = -1
        elif base == "pool":
            v[name] = bits(rng.standard_normal(shape, np.float32))
        elif stem.startswith("attend") and base in ("table", "lens", "listed", "starts"):
            v[name] = tables(p, stem_shapes(p))[base]
        elif base == "words":
            v[name] = np.zeros(shape, np.uint32)
        elif base == "pos":
            v[name] = np.arange(shape[0], dtype=np.int64)
        else:
            if (stem, base) in (("gate", "gate"), ("gelu_gate", "gate")):
                v[name] = gates_of(shape, rng)
                continue
            normal(name, 0.05 if base == "w" and len(shape) == 2 else 1.0)
    if stem.endswith("heads_sampled"):
        # Each row has a token whose logit is far above the others, so that no rounding decides a choice: row t's is of rank t mod 8.
        count = p.shape["w0"][0]
        for t, row in enumerate(v.get("pick_rows", np.arange(of_rank(p.shape, "out", 0)[0]))):
            rank, own = t % CHIPS, (37 * t + 5) % count
            v[f"w{rank}"][own] = bits(number(v[f"w{rank}"][own]) + 0.02 * number(of_rank(v, "x", rank)[row]))
    return v


def stem_shapes(p):
    return {split(n)[0]: s for n, s in p.shape.items()}


def tables(p, shape):
    """A step of an attention: the requests' rows, how long each is, or with a window how many positions stand on its listed pages, and its pages, no page twice. All ranks have the same."""
    rng = np.random.default_rng(5)
    told = "lens" if "lens" in shape else "listed"
    rows, requests = shape["q"][0], shape[told][0]
    held, listed = shape["table"]
    pages, page = shape["pool"][:2]
    cuts = np.sort(rng.integers(0, rows + 1 - rows // 16, requests - 1)) if rows > requests else np.arange(1, requests)
    starts = np.concatenate([[0], cuts, [rows - rows // 16 if rows > requests else requests]]).astype(np.int32)
    most = min(listed, pages // requests) * page
    lens = np.array([max(starts[r + 1] - starts[r], n) for r, n in enumerate(rng.integers(1, most + 1, requests))], np.int32)
    table = np.zeros((held, listed), np.int32)
    order = rng.permutation(pages)
    for r in range(requests):
        table[r, : most // page] = order[r * (most // page) : (r + 1) * (most // page)]
    return {"table": table, told: lens, "starts": starts}


def product(x, w):
    x, w = number(x), number(w)
    return x @ w.T, x.shape[1] * 2.0**-23 * (np.abs(x) @ np.abs(w).T)


def wanted(p, stem, v):
    """What each result has to be: the numbers, how far off they may be (none: the same bits), and the rows that count."""
    want = {}
    own = lambda base, rank: v.get(f"{base}{rank}", v.get(base))  # noqa: E731
    ranks = range(CHIPS)
    told = attention_reference.of_all([[own(n, r) for n in ("q", "pool", "table", "lens", "starts")] for r in ranks]) if stem == "attend" else None
    if told:
        v["told"] = told
    if stem in ("products_summed", "products_beside", "picked_products_beside", "heads_sampled", "picked_heads_sampled"):
        parts, off = [], []
        for r in ranks:
            x = own("x", r)
            if stem.startswith("picked"):
                x = x[own("pick_rows", r)]
                want[f"k{r}"] = exact(x)
            y, limit = product(x, own("w", r))
            parts.append(y)
            off.append(limit)
        if stem == "products_summed":
            y = np.sum(parts, axis=0)
            limit = np.sum(off, axis=0) + U * np.sum(np.abs(parts), axis=0) + 2 * U * np.abs(y)
        else:
            y = np.concatenate(parts, axis=1)
            limit = np.concatenate(off, axis=1) + 2 * U * np.abs(y)
        want.update({f"out{r}": chosen(y, limit) for r in ranks} if stem.endswith("sampled") else {f"y{r}": near(y, limit) for r in ranks})
        return want
    for r in ranks:
        x = own("x", r)
        if stem == "embed":
            want[f"out{r}"] = exact(own("table", r)[own("tok", r)])
        elif stem == "angles":
            row = own("table", r)[own("pos", r)]
            half = row.shape[1] // 2
            want[f"cos{r}"] = exact(np.tile(row[:, :half], 2))
            want[f"sin{r}"] = exact(np.tile(row[:, half:], 2))
        elif stem == "norm":
            x = number(x)
            y = x / np.sqrt((x.astype(np.float64) ** 2).mean(1, keepdims=True) + 1e-5) * number(own("w", r))
            want[f"y{r}"] = near(y, (2 * U + x.shape[1] * 2.0**-23) * np.abs(y))
        elif stem == "add":
            y = number(own("a", r)) + number(own("b", r))
            want[f"y{r}"] = near(y, U * np.abs(y))
        elif stem == "product":
            y, limit = product(x, own("w", r))
            want[f"y{r}"] = near(y, limit + 2 * U * np.abs(y))
        elif stem == "turn":
            cos, sin = number(own("cos", r))[:, None], number(own("sin", r))[:, None]
            x = number(x).reshape(len(x), -1, cos.shape[2])
            half = x.shape[2] // 2
            turned = np.concatenate([-x[:, :, half:], x[:, :, :half]], axis=2)
            y = x * cos + turned * sin
            limit = 2 * U * np.abs(y) + 2.0**-22 * (np.abs(x * cos) + np.abs(turned * sin))
            want[f"y{r}"] = near(y.reshape(len(y), -1), limit.reshape(len(y), -1))
        elif stem == "gate":
            gate, up = number(own("gate", r)).astype(np.float64), number(own("up", r))
            with np.errstate(over="ignore", invalid="ignore"):
                y = gate / (1 + np.exp(-gate)) * up
                # A sigmoid below 2^-126 is 0 for a chip, and so is an argument below it.
                limit = (2 * U + 2.0**-18) * np.abs(y) + (1 + np.abs(gate)) * (1 + np.abs(up)) * 2.0**-126
            want[f"y{r}"] = near(y, limit)
        elif stem == "keep":
            pool, slots = own("pool", r).copy(), own("slots", r)
            live = slots >= 0
            at = slots[live] // pool.shape[1], slots[live] % pool.shape[1]
            for half, name in enumerate(("k", "v")):
                pool[at[0], at[1], half] = own(name, r)[live].reshape(-1, *pool.shape[3:])
            want[f"pool{r}"] = exact(pool)
        elif stem == "attend":
            starts = own("starts", r)
            y, _, moved, rounding = told[r][:4]
            want[f"out{r}"] = near(y, moved + rounding + 2 * U * np.abs(y), int(starts[-1]))
        elif stem == "take":
            want[f"out{r}"] = exact(x[own("pick_rows", r)])
        elif stem == "sample":
            # The first rank's choice is everyone's.
            want[f"out{r}"] = exact(np.argmax(number(own("logits", 0)), 1).astype(np.int64))
        else:
            raise ValueError(f"no operator is known of {p.name}")
    return want


def compare(got, want):
    """How much of its limit the worst number uses, or in words the first result that is wrong."""
    if got.keys() != want.keys():
        return f"results {sorted(got)}, wanted {sorted(want)}"
    worst = 0.0
    for name, (numbers, limit, rows) in want.items():
        has = got[name]
        if has.shape != (numbers.shape[:1] if isinstance(rows, str) else numbers.shape):
            return f"{name}: {has.shape}, wanted {numbers.shape}"
        if isinstance(rows, str):
            # The greatest number of a row, or one that rounding may have put before it.
            t = np.arange(len(numbers))
            off = (numbers.max(1) - numbers[t, has]) / (2 * limit.max(1)) if has.min() >= 0 else np.array([np.inf])
            if not off.max() <= 1:
                return f"{name}: token {int(has[np.argmax(off)])} in row {int(np.argmax(off))}, wanted {int(numbers.argmax(1)[np.argmax(off)])}"
            if not np.array_equal(has, got[f"{name[:-1]}0"]):
                return f"{name}: another choice than the first rank's"
            continue
        if limit is None:
            as_kept = has.view(np.uint16) if has.dtype == BF16 else has
            if not np.array_equal(as_kept, numbers):
                return f"{name}: {np.count_nonzero(as_kept != numbers)} of {has.size} differ, and it only moves numbers"
            continue
        finite = np.isfinite(numbers)
        with np.errstate(invalid="ignore"):
            off = np.abs(number(has).astype(np.float64) - numbers)[:rows] / (limit[:rows] + 1e-45)
        # What is no finite number has to be the same: that infinity, or no number.
        if not np.array_equal(number(has)[~finite].astype(np.float64), numbers[~finite].astype(np.float64), equal_nan=True):
            return f"{name}: another infinity, or a number where there is none"
        off[~finite[:rows]] = 0
        if not off.max() <= 1:
            at = np.unravel_index(np.argmax(np.where(np.isnan(off), np.inf, off)), off.shape)
            return f"{name}{list(map(int, at))}: {number(has)[at]}, wanted {numbers[at]} within {limit[at]:.2e}"
        worst = max(worst, float(off.max()))
    return worst


def one_digit_more(text, chip, token):
    """`text`, in which chip `chip` has token `token`'s logits one last digit greater than the others have them."""
    joined = [m for m in re.finditer(r'  (%\w+) = "stablehlo.all_gather".* -> tensor<(\d+)x(\d+)x(\w+)>\n', text)]
    if len(joined) != 1:
        raise ValueError(f"{len(joined)} rows of all ranks' logits")
    name, rows, width, kept = joined[0].groups()
    of = f"{rows}x{width}x"
    steps = [f'%p0 = "stablehlo.bitcast_convert"(%raw) : (tensor<{of}{kept}>) -> tensor<{of}ui16>',
             '%p1 = "stablehlo.replica_id"() : () -> tensor<ui32>',
             f'%p2 = "stablehlo.constant"() <{{value = dense<{chip}> : tensor<ui32>}}> : () -> tensor<ui32>',
             '%p3 = "stablehlo.compare"(%p1, %p2) <{comparison_direction = #stablehlo<comparison_direction EQ>}> : (tensor<ui32>, tensor<ui32>) -> tensor<i1>',
             f'%p4 = "stablehlo.broadcast_in_dim"(%p3) <{{broadcast_dimensions = array<i64>}}> : (tensor<i1>) -> tensor<{of}i1>',
             f'%p5 = "stablehlo.iota"() <{{iota_dimension = 1 : i64}}> : () -> tensor<{of}i32>',
             f'%p6 = "stablehlo.constant"() <{{value = dense<{token}> : tensor<{of}i32>}}> : () -> tensor<{of}i32>',
             f'%p7 = "stablehlo.compare"(%p5, %p6) <{{comparison_direction = #stablehlo<comparison_direction EQ>}}> : (tensor<{of}i32>, tensor<{of}i32>) -> tensor<{of}i1>',
             f'%p8 = "stablehlo.and"(%p4, %p7) : (tensor<{of}i1>, tensor<{of}i1>) -> tensor<{of}i1>',
             f'%p9 = "stablehlo.convert"(%p8) : (tensor<{of}i1>) -> tensor<{of}ui16>',
             f'%p10 = "stablehlo.add"(%p0, %p9) : (tensor<{of}ui16>, tensor<{of}ui16>) -> tensor<{of}ui16>',
             f'{name} = "stablehlo.bitcast_convert"(%p10) : (tensor<{of}ui16>) -> tensor<{of}{kept}>']
    begin, end = joined[0].span()
    line = text[begin:end].replace(f"{name} =", "%raw =", 1)
    return text[:begin] + line + "".join(f"  {step}\n" for step in steps) + text[end:]


def one_choice(p, values):
    """Two tokens of two ranks have the same greatest logits, so the first is chosen. Then one chip has the second's a last digit greater: chip 3's own choice would be another one, and nobody may see it; of chip 0 everyone sees it."""
    count, width = p.shape["w0"]
    first, second = 1 * count + 5, 6 * count + 7
    toward = np.random.default_rng(3).standard_normal(width, np.float32)
    values = dict(values)
    for rank in range(CHIPS):
        values[f"x{rank}"] = bits(toward + 0.01 * number(values[f"x{rank}"]))
    # Each rank's part reads its own rows, and equal logits need equal ones.
    values["x6"] = values["x1"]
    for token in (first, second):
        w = values[f"w{token // count}"].copy()
        w[token % count] = bits(toward)
        values[f"w{token // count}"] = w
    for chip, wanted in ((None, first), (3, first), (0, second)):
        q = p if chip is None else Program(p.name, one_digit_more(p.text, chip, second), p.slots)
        got = q.run(values)
        for rank in range(CHIPS):
            if not np.all(got[f"out{rank}"] == wanted):
                return f"with chip {chip}'s logits a digit off chip {rank} has tokens {got[f'out{rank}'][:4]}, wanted {wanted}"
    return None


def sick_rows(p, values, save):
    """One row of the step has no number, on all chips or on one alone: every chip gives -2 for it, and each other row has the token that it has without the sick one."""
    healthy = p.run(values)
    row = int(values["pick_rows"][3]) if "pick_rows" in values else 3
    cases = {"all-chips": (row, range(CHIPS)), "chip-4-alone": (row, [4])}
    if "pick_rows" in values:
        # A row that gives no token is nobody's.
        cases["a-row-not-picked"] = (next(t for t in range(len(values["x0"])) if t not in values["pick_rows"]), range(CHIPS))
    arrays = {"healthy": healthy}
    for case, (at, ranks) in cases.items():
        sick = dict(values)
        for rank in ranks:
            x = values[f"x{rank}"].copy()
            x[at, 11] = 0x7FC0
            sick[f"x{rank}"] = x
        arrays[case] = p.run(sick)
        for rank in range(CHIPS):
            want = healthy[f"out{rank}"].copy()
            if case != "a-row-not-picked":
                want[3] = -2
            if not np.array_equal(arrays[case][f"out{rank}"], want):
                return f"sick row, {case}, chip {rank}: tokens {arrays[case][f'out{rank}'][:6]}, wanted {want[:6]}"
    if save:
        folder = Path(save) / p.name
        folder.mkdir(parents=True, exist_ok=True)
        for name, x in values.items():
            np.save(folder / f"{name}.npy", x)
        for case, got in arrays.items():
            np.save(folder / f"tokens-{case}.npy", np.stack([got[f"out{rank}"] for rank in range(CHIPS)]))
        said = [f"{case}: number 11 of row {at} of x is 0x7FC0 (NaN) on chips {list(ranks)}" for case, (at, ranks) in cases.items()]
        (folder / "README").write_text("\n".join(["Inputs by slot, bf16 as its 16 bits. tokens-<case>.npy: [chip, row]; healthy: the inputs as they are.", *said]) + "\n")
    return None


def faults_of(p, stem, values):
    """The planted faults: each a name and the arguments with it."""
    # What each rank has of its own, argument by argument; of a choice the first rank's logits alone count.
    own = [split(p.slots[slot])[0] for slot, _, _, chip in p.takes if chip == 0]
    one, other = (0, 5) if stem == "sample" else (2, 5)
    faults = []
    for base in own:
        a, b = f"{base}{one}", f"{base}{other}"
        faults.append((f"{a} and {b} exchanged", {**values, a: values[b], b: values[a]}))
    faults.append((f"{own[0]}{one} left out", {**values, f"{own[0]}{one}": np.zeros_like(values[f"{own[0]}{one}"])}))
    return faults


def times_over(got, want):
    """How many times its limit the worst number of each result is off, the greatest of them."""
    of = lambda name, y, limit, rows: float((np.abs(number(got[name]).astype(np.float64) - y)[:rows] / (limit[:rows] + 1e-30)).max())  # noqa: E731
    return max(of(name, *w) for name, w in want.items())


def weights_in_f32(text):
    """`text`, an attention, without the one rounding of its weights: they and the values go into the product as f32. Every product of rounded weights is changed, and there has to be one."""
    rounds = re.compile(r'  (%\w+) = "stablehlo.convert"\((%\w+)\) : \((tensor<[\dx]+xf32>)\) -> tensor<[\dx]+xbf16>\n')
    changed = 0
    for m in list(rounds.finditer(text)):
        product = re.search(rf'  (%\w+) = "stablehlo.dot_general"\({re.escape(m[1])}, (%\w+)\) (<.*>) : \((tensor<[\dx]+)xbf16>, (tensor<[\dx]+)xbf16>\) -> (tensor<[\dx]+xf32>)\n', text)
        if not product:
            continue
        wide = f"%wide{changed}"
        new = f'  {wide} = "stablehlo.convert"({product[2]}) : ({product[5]}xbf16>) -> {product[5]}xf32>\n  {product[1]} = "stablehlo.dot_general"({m[2]}, {wide}) {product[3]} : ({product[4]}xf32>, {product[5]}xf32>) -> {product[6]}\n'
        text = text.replace(product[0], new, 1).replace(m[0], "", 1)
        changed += 1
    if changed == 0:
        raise ValueError("no product of rounded weights")
    return text, changed


def attention_told(p, values, want, planted, save):
    """What the limit of an attention rests on. The same text without the rounding of its weights lies within the limit that has no term for it, against exact weights. And against weights rounded as the text rounds them the text itself does, but for rows with a weight so near the middle of two bf16 numbers that f32 may take the other one. Then how far beyond its limit each fault lies."""
    got = p.run(values)
    plain, middles, past, unexplained = {}, {}, 0, 0
    for r in range(CHIPS):
        rows = want[f"out{r}"][2]
        _, y, moved, _, middle, near_by = values["told"][r]
        old = moved + 2 * U * np.abs(y)
        plain[f"out{r}"], middles[f"out{r}"] = near(y, old, rows), near(y, old + middle, rows)
        off = np.abs(number(got[f"out{r}"]).astype(np.float64) - y)[:rows]
        beyond = off > old[:rows]
        at = np.unravel_index(np.argmax(off / (old[:rows] + 1e-30)), off.shape)
        print(f"     out{r}{list(map(int, at))}, the worst: off {off[at]:.3e}, limit without the weights' term {old[at]:.3e}, weights at a middle {int(near_by[at])}, their steps {middle[at]:.3e}")
        past, unexplained = past + int(beyond.sum()), unexplained + int((beyond & (middle[:rows] == 0)).sum())
    told = {"exact weights, whole limit": times_over(got, want), "rounded weights, limit without their term": times_over(got, plain), "the same with a step for weights at a middle": times_over(got, middles)}
    text, changed = weights_in_f32(p.text)
    exact = {}
    for r in range(CHIPS):
        y, _, moved = values["told"][r][:3]
        exact[f"out{r}"] = near(y, moved + 2 * U * np.abs(y), want[f"out{r}"][2])
    unrounded = f"the text with weights in f32 ({changed} products), exact weights, limit without their term"
    told[unrounded] = times_over(Program(p.name, text, p.slots).run(values), exact)
    told.update({fault: times_over(p.run(v), want) for fault, v in planted})
    print(f"     {p.name}, times the limit: " + "; ".join(f"{k}: {v:.2f}" for k, v in told.items()), flush=True)
    print(f"     {past} numbers beyond the limit without the weights' term, {unexplained} of them in a row without a weight at a middle", flush=True)
    if save:
        folder = Path(save) / p.name
        folder.mkdir(parents=True, exist_ok=True)
        for name in (n for n in values if n != "told"):
            np.save(folder / f"{name}.npy", values[name])
        for name, (y, limit, _) in want.items():
            np.save(folder / f"reference-{name}.npy", y)
            np.save(folder / f"limit-{name}.npy", limit)
        rows = next(iter(want.values()))[2]
        (folder / "README").write_text(f"Inputs by slot, bf16 as its 16 bits. reference-out<chip>.npy and limit-out<chip>.npy: f32; the first {rows} rows count, each number has to be within its limit (derivation: run_ranks.py).\n")
    if told[unrounded] > 1:
        return "without the rounding of its weights the text is still beyond the limit that has no term for it: something else is there"
    if unexplained or told["the same with a step for weights at a middle"] > 1:
        return "with rounded weights it is still beyond the limit without their term: the miss has another cause"
    return None


def judge(p, stem, save):
    values = given(p, stem, np.random.default_rng(7))
    want = wanted(p, stem, values)
    said = compare(p.run(values), want)
    if not isinstance(said, float):
        return said
    faults = faults_of(p, stem, values)
    for fault, planted in faults:
        if isinstance(compare(p.run(planted), want), float):
            return f"NOT SEEN: {fault}"
    if stem == "attend":
        return attention_told(p, values, want, faults, save) or said
    return (stem.endswith("sampled") and (sick_rows(p, values, save) or one_choice(p, values))) or said


def main():
    folder, part = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else ""
    save = sys.argv[3] if len(sys.argv) > 3 else None
    slots = {l.split()[0]: l.split()[1:] for l in (folder / "slots").read_text().splitlines()}
    lines = [l.split() for l in next(f for f in (folder / "names", folder / "names-incomplete") if f.exists()).read_text().splitlines()]
    good = bad = 0
    out = []
    for name, digest in lines:
        if part not in name or not name.startswith("all8_"):
            continue
        text = (folder / "texts" / f"{digest}.mlir").read_text()
        if "custom_call" in text and "tpu" in text:
            out.append(name)
            continue
        begin = time.monotonic()
        stem = re.match(r"all8_([a-z_]*?)_[a-z]+\d", name)[1]
        try:
            said = judge(Program(name, text, slots[name]), stem, save)
        except Exception as e:  # a text that does not compile is a finding, not the end of the run
            said = " ".join(f"{type(e).__name__}: {e}".split())[:600]
        right = isinstance(said, float)
        good, bad = good + right, bad + (not right)
        print(f"{'ok  ' if right else 'FAIL'} {name}: {f'worst {said:.2f} of its limit, every fault seen' if right else said} ({time.monotonic() - begin:.0f} s)", flush=True)
    for name in out:
        print(f"left out {name}: a kernel of the chips")
    print(f"{good} of {good + bad} programs over ranks right, {len(out)} left out")
    return 1 if bad or not good else 0


if __name__ == "__main__":
    sys.exit(main())
