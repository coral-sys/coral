#!/usr/bin/env python3
"""The launch diff: one step of our server beside the same step of vLLM's, launch by launch, the largest loss on top.

    launch_diff.py OURS THEIRS word:8          a word step with 8 chats
    launch_diff.py OURS THEIRS word:8:4000     the same behind 4,000 words of text each
    launch_diff.py OURS THEIRS prompt:8000     the largest step of a prompt of 8,000 words, alone
    launch_diff.py OURS THEIRS prompt:8000:7   the same while 7 others write

OURS and THEIRS are folders of the kernel recorder; they may be one folder (`ours.srv`, `vllm.srv` stand beside each
other in it). Read are `<side>.srv/k.*` (every kernel with its times), `<side>.s1/users`, `long` and `prompts.tsv`
(when each question ran), our log's `REC` lines (the rows of each of our steps) and vLLM's `line.txt` (its start line).
No GPU and no build. Exit 0 with a table, 2 when a side holds no such step.

Work is compared with like work, never name with name:
- A step is cut into BLOCKS at its layer norms, and the n-th block of a kind (recurrent, attention, experts, dense) is
  held against the other side's n-th. A header line says so when the two sides' blocks do not follow alike.
- Inside a block the launches fall into GROUPS by their work. An experts' block is one group as a whole: one server
  may run a shared expert inside the routed product and the other apart, so only the whole block is the same work.
- Inside a group launches are paired: equal names in the order of launch, then equal names wherever they stand, then
  the same kernel with other template numbers, then the library's matrix products in their order (only if as many are
  left on both sides). What is left is alone.

States: `the same` (build and grid) | `another build` (the numbers that differ, ours|theirs) | `another launch grid` | `ours alone` |
`theirs alone`. A launch without a recorded grid never says `the same` but `same build`, with `grid not recorded`. A
kernel whose name carries no template numbers says `same name`, or `same name and grid`: its build is not known.

A line that differs is a place to look, not an order to copy: the tool sees names, builds, grids and times, never
whether two kernels compute the same function.

Times are ms of the CARD: a moment in which two kernels run is shared between them, so the lines add up to the step
even where a server runs two streams. The pauses between kernels are not in the table. The recorder slows both
sides; its times are for this comparison alone."""

from __future__ import annotations

import argparse
import bisect
import collections
import difflib
import gzip
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace_check import Kernel  # noqa: E402

SIDES = ("ours", "vllm")
THEIR_FIRST = "_prepare_pos_seq_lens_kernel"  # vLLM launches it once a step, first
THEIR_PROMPT = "_prepare_prefill_inputs"  # in front of a step that holds prompt tokens
MIN_STEP = 100  # launches: fewer under one correlation number is no step of ours (a copy, a start-up fill)

NORM = re.compile(r"RMSNormKernel|triton_red_fused\w*(norm|rsqrt)|rmsNormLamport|AllreduceFusionKernel")
BLOCKS = (("experts", re.compile(r"moe")), ("recurrent", re.compile(r"delta_rule|conv1d")),
          ("attention", re.compile(r"FlashAttn|unified_attention")), ("dense", re.compile(r"act_and_mul|silu|gelu")))
PRODUCT = re.compile(r"nvjet|[Gg]emm|[Gg]emv|splitK|scale_1x128|per_token_group_quant")  # with what scales its input
SUM, NORMS = "sums between the GPUs", "norms between the blocks"  # one kernel may do both: then they are one group
# (the kinds of block it can stand in or None for all, the work, the kernels that do it); the first that fits counts.
WORK = ((None, NORMS, NORM),
        (None, SUM, re.compile(r"ncclDev|llreduce|cross_device_reduce")),
        (("experts",), "experts' block, all of it", re.compile("")),
        (("dense",), "dense block, all of it", re.compile("")),
        (("recurrent",), "recurrent rule", re.compile(r"delta_rule")),
        (("recurrent",), "gated norm", re.compile(r"gated_rms_norm")),
        (("recurrent",), "convolution", re.compile(r"conv1d|post_conv")),
        (("recurrent",), "states in and out", re.compile(r"state|checkpoint")),
        (("attention",), "attention", re.compile(r"FlashAttn|unified_attention|reduce_segments|prepare_varlen")),
        (("attention",), "cache write", re.compile(r"_and_cache_")),
        (("recurrent", "attention"), "{}: products of matrices", PRODUCT),
        (("begin", "end"), "{} of the step", re.compile("")),
        (None, "{}: the rest", re.compile("")))


class NoStep(ValueError):
    """The recording cannot answer: no such step, or a file is missing."""


# ---- names -----------------------------------------------------------------------------------------------------------

def demangled(names: list[str]) -> list[str]:
    if not any(n.startswith("_Z") for n in names):
        return names
    out = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True, check=True).stdout
    return out.split("\n")[:len(names)]


def instance(name: str) -> str:
    """A kernel's name with its template numbers, without its result and its arguments."""
    name = name.replace("(anonymous namespace)::", "")
    depth, out = 0, []
    for i, c in enumerate(name):
        depth += (c == "<") - (c == ">" and name[i - 1] != "-")
        if c == "(" and depth == 0:
            break
        out.append(c)
    s = re.sub(r"^void ", "", "".join(out))
    return re.sub(r"\((bool|int|unsigned int|unsigned long|long)\)", "", s).replace("cutlass::arch::", "").replace("cute::", "")


def base(name: str) -> str:
    """The kernel without its template numbers. A wrapper that only launches another kernel keeps that one's name."""
    if name.startswith("nvjet_"):
        return "nvjet"
    head = name.split("<")
    return "<".join(head[:3 if "enable_sm90_or_later" in name else 2]) if head[0].endswith("device_kernel") else head[0]


def carries_build(name: str) -> bool:
    return "<" in name or name.startswith(("nvjet_", "kernel_cutlass_"))


def differing(a: str, b: str) -> str:
    """The template numbers that differ, as ours|theirs with their place in the name."""
    cut = (lambda n: re.findall(r"\w+(?:::\w+)*", n)) if "<" in a else (lambda n: n.split("_"))
    x, y = cut(a), cut(b)
    if len(x) == len(y):
        return ", ".join(f"#{i} {p}|{q}" for i, (p, q) in enumerate(zip(x, y)) if p != q)
    ops = difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes()
    return ", ".join(f"#{i} {' '.join(x[i:j]) or '-'}|{' '.join(y[k:m]) or '-'}" for op, i, j, k, m in ops if op != "equal")


# ---- the recording ---------------------------------------------------------------------------------------------------

def numbers(path: Path) -> list[list[str]]:
    if not path.is_file():
        raise NoStep(f"{path} is missing")
    return [ln.split() for ln in path.read_text(errors="replace").splitlines() if ln.strip()]


@dataclass
class Shape:
    kind: str  # word or prompt
    size: int  # chats that write, or tokens of the prompt
    more: int  # tokens of text behind each chat (0: the short questions), or chats that write beside the prompt

    @staticmethod
    def of(text: str) -> "Shape":
        m = re.fullmatch(r"(word|prompt):(\d+)(?::(\d+))?", text)
        if not m:
            raise argparse.ArgumentTypeError(f"{text}: word:CHATS[:WORDS] or prompt:WORDS[:CHATS]")
        return Shape(m[1], int(m[2]), int(m[3] or 0))

    def windows(self, folder: Path) -> list[tuple[int, int]]:
        """When this shape ran, in ns: the questions' own times. A prompt's round 0 fills caches and does not count."""
        ns = lambda s: round(float(s) * 1e9)
        if self.kind == "prompt":
            return [(ns(q[4]), ns(q[5])) for q in numbers(folder / "prompts.tsv")
                    if (int(q[1]), int(q[3])) == (self.size, self.more) and int(q[2]) > 0]
        rows = numbers(folder / ("long" if self.more else "users"))
        return [(ns(q[2]), ns(q[3])) for q in rows if int(q[0]) == self.size and (not self.more or int(q[1]) == self.more)]


@dataclass
class Step:
    kernels: list[Kernel]
    prompt: bool  # it holds tokens of a prompt
    chats: int | None = None  # ours alone: the record says it
    words: int | None = None

    @property
    def start(self) -> int:
        return self.kernels[0].start


def kernels(folder: Path, windows: list[tuple[int, int]], graphs_too: bool) -> tuple[list[Kernel], list[int]]:
    """The kernels in and around `windows` on the GPU that chooses the words, by start; and, if asked, the
    correlation number of every launch of a whole graph in the recording, by start (our steps, to count them against
    our records)."""
    files = sorted(p for p in folder.glob("k.*") if p.stat().st_size)
    if not files:
        raise NoStep(f"{folder}: no k.* file")
    lo, hi = min(w[0] for w in windows) - 10**9, max(w[1] for w in windows) + 10**9
    cards: dict[tuple[str, int], list[Kernel]] = collections.defaultdict(list)
    graphs: dict[tuple[str, int], dict[int, list[int]]] = collections.defaultdict(dict)
    for f in files:
        own: dict[int, str] = {}
        shift = 0
        with (gzip.open if f.suffix == ".gz" else open)(f, "rt", errors="replace") as lines:
            for ln in lines:
                if ln[0] == "K":
                    # A recording has millions of lines and a question a few thousand: the start alone decides first.
                    if not graphs_too and not lo <= int(ln[2:ln.index(" ", 2)]) + shift <= hi:
                        continue
                    w = ln.split()
                    if len(w) not in (8, 14):
                        continue  # the last line of a server that was stopped
                    grid = tuple(map(int, w[8:14]))
                    s, card, corr = int(w[1]) + shift, (f.name, int(w[3])), int(w[6])
                    g = graphs[card].setdefault(corr, [s, 0])
                    g[0], g[1] = min(g[0], s), g[1] + 1
                    if lo <= s <= hi:
                        cards[card].append(Kernel(s, int(w[2]) + shift, int(w[4]), corr, own.get(int(w[7]), f"unnamed kernel {w[7]} of {folder.name}"), None,
                                                  grid if grid and all(grid) else (), card[1]))
                elif ln[0] == "N":
                    w = ln.split(" ", 2)
                    own[int(w[1])] = w[2].strip()
                elif ln[0] == "Z":
                    w = ln.split()
                    shift = int(w[2]) - int(w[1])
                elif ln[0] == "D" and int(ln.split()[1]):
                    raise NoStep(f"{f}: the recorder dropped {ln.split()[1]} records")
    if not cards:
        raise NoStep(f"{folder}: no kernel at the hours of this question")
    card = min(cards, key=lambda c: (not any("sample" in k.name for k in cards[c]), c))
    ks = sorted(cards[card], key=lambda k: (k.start, k.end))
    names = sorted({k.name for k in ks})
    real = {n: instance(d) for n, d in zip(names, demangled(names))}
    for k in ks:
        k.name = real[k.name]
    return ks, [c for c, (s, n) in sorted(graphs[card].items(), key=lambda g: g[1]) if n > MIN_STEP]


def records(log: Path) -> list[tuple[int, int, int]]:
    """Our log's steps: (when the record was made, chats, words of prompts)."""
    out = []
    for w in numbers(log):
        if len(w) > 4 and w[1] == "REC":
            rows = [x.split(":") for x in w[4:]]
            out.append((round(float(w[0]) * 1e9), len(rows), sum(int(r[2]) for r in rows if r[1].isdigit())))
    return out


def our_steps(folder: Path, windows: list[tuple[int, int]]) -> tuple[list[Step], list[Kernel]]:
    """One launch of a captured graph is one step: all its kernels carry one correlation number. Also the kernels that
    ran outside of every graph while the question ran: no step holds them."""
    ks, numbered = kernels(folder / "ours.srv", windows, True)
    by = collections.defaultdict(list)
    for k in ks:
        by[k.corr].append(k)
    recs = records(folder / "ours.srv" / "ours.log")
    if not recs:
        raise NoStep(f"{folder}: no REC line in our log")
    at = [r[0] for r in recs]
    nth = dict(zip(numbered, recs)) if len(numbered) == len(recs) else {}

    def record(corr: int, s: int) -> tuple[int, int, int]:
        if corr in nth:  # the n-th step is the n-th record, whatever hour it was made
            return nth[corr]
        i = bisect.bisect(at, s)
        return min(recs[max(0, i - 2):i + 2], key=lambda r: abs(r[0] - s))
    out = []
    for step in sorted((s for s in by.values() if len(s) > MIN_STEP), key=lambda s: s[0].start):
        _, chats, words = record(step[0].corr, step[0].start)
        out.append(Step(step, words > 0, chats, words))
    return out, [k for ks in by.values() if len(ks) <= MIN_STEP for k in ks if any(a <= k.start <= b for a, b in windows)]


def their_steps(folder: Path, windows: list[tuple[int, int]]) -> tuple[list[Step], list[Kernel]]:
    ks, _ = kernels(folder / "vllm.srv", windows, False)
    out: list[Step] = []
    ahead: list[Kernel] = []  # the preparation of a prompt runs in front of its step's first kernel
    for k in ks:
        if THEIR_PROMPT in k.name:
            ahead.append(k)
            continue
        if k.name == THEIR_FIRST:
            out.append(Step(ahead, bool(ahead)))
            ahead = []
        if out:
            out[-1].kernels.append(k)
            out[-1].prompt |= "conv1d_fwd" in k.name
    return out, []


def chosen(steps: list[Step], shape: Shape, windows: list[tuple[int, int]]) -> tuple[list[Step], list[Step]]:
    """The steps to compare, and a prompt's further steps (for every counted round). The last step read may be cut off
    and never counts."""
    pick, more = [], []
    for a, b in windows:
        if shape.kind == "prompt":
            mine = sorted((s for s in steps[:-1] if s.prompt and a - 200_000 <= s.start <= b), key=lambda s: sum(card_ns(s.kernels)))
            pick += mine[-1:]
            more += mine[:-1]
        else:
            pick += [s for s, nxt in zip(steps, steps[1:]) if a <= s.start <= b and not s.prompt and not nxt.prompt
                     and s.chats in (None, shape.size)]
    return pick, more


# ---- a step as blocks of work ----------------------------------------------------------------------------------------

def card_ns(ks: list[Kernel]) -> list[float]:
    """Each kernel's share of the card's time: a moment with n kernels gives each an n-th."""
    ran = [(i, k) for i, k in enumerate(ks) if k.end > k.start]  # one without a length has no moment to share
    marks = sorted([(k.start, 1, i) for i, k in ran] + [(k.end, 0, i) for i, k in ran])
    share, live, last = [0.0] * len(ks), set(), 0
    for t, begins, i in marks:
        for j in live:
            share[j] += (t - last) / len(live)
        last = t
        (live.add if begins else live.discard)(i)
    return share


@dataclass(frozen=True)
class Launch:
    name: str
    grid: tuple  # x, y, z of the grid and of the block; () when the recorder kept none

    def size(self) -> str:
        return ",".join(map(str, self.grid[:3])) + "/" + ",".join(map(str, self.grid[3:])) if self.grid else "not recorded"


def blocks(ks: list[Kernel]) -> list[tuple[str, list[int]]]:
    """The step cut in front of each layer norm: (kind, the places of its kernels). Inside a block the busiest stream
    goes first, so that two streams give one order whichever ran ahead."""
    cut: list[list[int]] = [[]]
    for i, k in enumerate(ks):
        if NORM.search(k.name) and not all(NORM.search(ks[j].name) for j in cut[-1]):
            cut.append([])  # norms alone make no block
        cut[-1].append(i)
    main = collections.Counter(k.stream for k in ks).most_common(1)[0][0]
    out = []
    for n, places in enumerate(cut):
        kind = next((b for b, p in BLOCKS if any(p.search(ks[i].name) for i in places)),
                    "begin" if n == 0 else "end" if n == len(cut) - 1 else "other")
        out.append((kind, sorted(places, key=lambda i: (ks[i].stream != main, ks[i].start))))
    return out


@dataclass
class Side:
    blocks: list[tuple[str, list[Launch]]]  # in the order of the step
    ns: list[list[float]]  # the same places: ns of the card, the mean over the counted steps
    counted: int
    found: int
    hidden: float = 0.0  # ns a step that its kernels, added up, last longer than the card is busy

    def total(self) -> float:
        return sum(map(sum, self.ns))


def side_of(steps: list[Step]) -> Side:
    """The mean of the steps that launch the same kernels in the same order; the commonest order counts."""
    forms = collections.defaultdict(list)
    for s in steps:
        share, cut = card_ns(s.kernels), blocks(s.kernels)
        form = tuple((kind, tuple(Launch(s.kernels[i].name, s.kernels[i].sig) for i in places)) for kind, places in cut)
        added = sum(max(0, k.end - k.start) for k in s.kernels)
        forms[form].append(([[share[i] for i in places] for _, places in cut], added - sum(share)))
    form, runs = max(forms.items(), key=lambda x: len(x[1]))
    times = [t for t, _ in runs]
    mean = [[sum(t[b][i] for t in times) / len(times) for i in range(len(ls))] for b, (_, ls) in enumerate(form)]
    return Side([(k, list(ls)) for k, ls in form], mean, len(times), len(steps), sum(h for _, h in runs) / len(runs))


def work_of(kind: str, name: str) -> str:
    return next(w for kinds, w, p in WORK if (kinds is None or kind in kinds) and p.search(name)).format(kind)


# ---- the diff --------------------------------------------------------------------------------------------------------

def in_order(a: list[Launch], b: list[Launch]) -> list[tuple[int, int]]:
    """The most launches of equal name that can be paired without crossing; an equal grid breaks a tie."""
    worth = lambda x, y: 0 if x.name != y.name else 1001 if x.grid == y.grid else 1000
    best = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            w = worth(a[i], b[j])
            best[i][j] = max(best[i + 1][j], best[i][j + 1], w + best[i + 1][j + 1] if w else 0)
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        w = worth(a[i], b[j])
        if w and best[i][j] == w + best[i + 1][j + 1]:
            out.append((i, j))
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    return out


def paired(a: list[Launch], b: list[Launch]) -> list[tuple[int | None, int | None]]:
    """The launches of one group in one block, by place: a pair, or one side alone."""
    out = in_order(a, b)
    left, right = ([i for i in range(len(ls)) if i not in {p[s] for p in out}] for s, ls in enumerate((a, b)))

    def take(same) -> None:
        for i in left[:]:
            j = next((j for j in right if same(a[i], b[j])), None)
            if j is not None:
                left.remove(i)
                right.remove(j)
                out.append((i, j))
    take(lambda x, y: x == y)
    take(lambda x, y: x.name == y.name)
    take(lambda x, y: base(x.name) == base(y.name) != "nvjet")
    p, q = ([i for i in side if base(ls[i].name) == "nvjet"] for side, ls in ((left, a), (right, b)))
    if len(p) == len(q):
        out += zip(p, q)
        left, right = [i for i in left if i not in p], [j for j in right if j not in q]
    return out + [(i, None) for i in left] + [(None, j) for j in right]


def state(x: Launch | None, y: Launch | None) -> tuple[str, str]:
    """The state of a line and what differs."""
    if x is None or y is None:
        return ("theirs alone" if x is None else "ours alone"), ""
    if x.name != y.name:
        return "another build", differing(x.name, y.name)
    if not x.grid or not y.grid:
        return ("same build" if carries_build(x.name) else "same name"), "grid not recorded"
    if x.grid != y.grid:
        return "another launch grid", ""
    return ("the same", "") if carries_build(x.name) else ("same name and grid", "its name gives no build")


@dataclass
class Line:
    ours: Launch | None
    theirs: Launch | None
    ns: list[float] = field(default_factory=lambda: [0.0, 0.0])
    count: list[int] = field(default_factory=lambda: [0, 0])
    places: list[int] = field(default_factory=list)  # the blocks it stands in, by their place among its kind

    def loss(self) -> float:
        return self.ns[0] - self.ns[1]


def diff(ours: Side, theirs: Side) -> dict[str, list[Line]]:
    """The groups of work with their lines, the largest loss first in both."""
    by = [collections.defaultdict(list), collections.defaultdict(list)]
    for s, side in enumerate((ours, theirs)):
        for (kind, ls), ns in zip(side.blocks, side.ns):
            by[s][kind].append((ls, ns))
    groups: dict[str, dict[tuple, Line]] = collections.defaultdict(dict)
    for kind in dict.fromkeys([k for k, _ in ours.blocks + theirs.blocks]):
        a, b = by[0][kind], by[1][kind]
        for n in range(max(len(a), len(b))):
            here = [x[n] if n < len(x) else ([], []) for x in (a, b)]
            works = [collections.defaultdict(list), collections.defaultdict(list)]
            for s, (ls, _) in enumerate(here):
                for i, x in enumerate(ls):
                    works[s][work_of(kind, x.name)].append(i)
            for w in {**works[0], **works[1]}:
                at = [works[s][w] for s in (0, 1)]
                ls = [[here[s][0][i] for i in at[s]] for s in (0, 1)]
                for pair in paired(*ls):
                    key = tuple(None if i is None else ls[s][i] for s, i in enumerate(pair))
                    line = groups[w].setdefault(key, Line(*key))
                    if n not in line.places[-1:]:
                        line.places.append(n)
                    for s, i in enumerate(pair):
                        if i is not None:
                            line.ns[s] += here[s][1][at[s][i]]
                            line.count[s] += 1
    if SUM in groups and NORMS in groups:
        a, b = groups.pop(SUM), groups.pop(NORMS)
        groups[f"{SUM}, and the {NORMS}"] = {**a, **b}
    out = {w: sorted(ls.values(), key=lambda x: -x.loss()) for w, ls in groups.items()}
    return dict(sorted(out.items(), key=lambda g: -sum(x.loss() for x in g[1])))


# ---- the table -------------------------------------------------------------------------------------------------------

def short(name: str, whole: bool) -> str:
    if name.startswith("kernel_cutlass_kernel_") and not whole:
        name = name.split("_object_at_")[0].removeprefix("kernel_cutlass_kernel_") + " (cute)"
    return name if whole or len(name) <= 90 else name[:60] + ".." + name[-28:]


def unlike(ours: Side, theirs: Side) -> str:
    a, b = ([k for k, _ in s.blocks] for s in (ours, theirs))
    if a == b:
        return ""
    count = lambda x: ", ".join(f"{n} {k}" for k, n in collections.Counter(x).items())
    return f"THE BLOCKS DO NOT FOLLOW ALIKE, read the groups with care. Ours: {count(a)}. Theirs: {count(b)}."


def table(ours: Side, theirs: Side, whole: bool = False) -> str:
    ms = lambda ns: f"{ns / 1e6:.3f}"
    groups = diff(ours, theirs)
    launches = [sum(len(ls) for _, ls in s.blocks) for s in (ours, theirs)]
    out = [x for x in [unlike(ours, theirs)] if x]
    bare = [sum(not x.grid for _, ls in s.blocks for x in ls) for s in (ours, theirs)]
    if any(bare):
        out.append(f"Launches without a recorded grid: {bare[0]} of ours, {bare[1]} of theirs. Their lines never say `the same`.")
    out += ["", f"{'loss ms':>8} {'ours ms':>8} {'theirs':>8}  work, the largest loss on top"]
    for w, ls in groups.items():
        a, b = (sum(x.ns[s] for x in ls) for s in (0, 1))
        out.append(f"{(a - b) / 1e6:+8.3f} {ms(a):>8} {ms(b):>8}  {w}")
    a, b = ours.total(), theirs.total()
    out.append(f"{(a - b) / 1e6:+8.3f} {ms(a):>8} {ms(b):>8}  the step: {launches[0]} launches | {launches[1]}")
    for w, ls in groups.items():
        out += ["", f"## {w}: {sum(x.loss() for x in ls) / 1e6:+.3f} ms",
                f"{'loss ms':>8} {'ours ms':>8} {'theirs':>8} {'launches':>9} {'us each':>13}  state: kernel"]
        ends = " of the step" in w and not whole  # single launches of the host's bookkeeping: the tiny ones in one line
        tiny = [x for x in ls if ends and x.theirs and not x.ours and x.ns[1] < 10_000]
        if len(tiny) > 1:
            ls = [x for x in ls if x not in tiny]
            n, t = sum(x.count[1] for x in tiny), sum(x.ns[1] for x in tiny)
            out.append(f"{-t / 1e6:+8.3f} {ms(0):>8} {ms(t):>8} {f'0|{n}':>9} {f'-|{t / n / 1e3:.1f}':>13}  "
                       f"theirs alone: {len(tiny)} kernels under 0.01 ms each (--whole names them)")
        for x in ls:
            st, what = state(x.ours, x.theirs)
            each = "|".join(f"{x.ns[s] / x.count[s] / 1e3:.1f}" if x.count[s] else "-" for s in (0, 1))
            names = [short(k.name, whole) for k in dict.fromkeys(k for k in (x.ours, x.theirs) if k)]
            names = list(dict.fromkeys(names))
            both = [k.size() for k in (x.ours, x.theirs) if k]
            grid = "" if both[0] == "not recorded" == both[-1] else "  grid " + "|".join(dict.fromkeys(both))
            few = f"  in block {', '.join(str(n + 1) for n in x.places)} of its kind" if len(x.places) <= 2 and not ends else ""
            out.append(f"{x.loss() / 1e6:+8.3f} {ms(x.ns[0]):>8} {ms(x.ns[1]):>8} {f'{x.count[0]}|{x.count[1]}':>9} {each:>13}  "
                       f"{st}{f' ({what})' if what else ''}: {' | '.join(names)}{grid}{few}")
    return "\n".join(out)


def filled(folder: Path, words: int) -> str:
    """vLLM may fill a prompt step up to the next size that it captured a graph of; its start line names the sizes."""
    line = folder / "vllm.srv" / "line.txt"
    m = re.search(r'cudagraph_capture_sizes"?\s*:\s*\[([\d,\s]+)\]', line.read_text()) if line.is_file() else None
    size = next((s for s in sorted(map(int, m[1].split(","))) if s >= words), None) if m else None
    return f"; it has a graph of {size} rows, so the step may be filled up to that" if size and size != words else ""


def compare(ours: Path, theirs: Path, shape: Shape, whole: bool = False) -> str:
    head, sides = [], []
    for name, folder, steps_of in zip(SIDES, (ours, theirs), (our_steps, their_steps)):
        windows = shape.windows(folder / f"{name}.s1")
        if not windows:
            raise NoStep(f"{name}, {folder}: this shape was not asked")
        steps, stray = steps_of(folder, windows)
        pick, more = chosen(steps, shape, windows)
        if not pick:
            raise NoStep(f"{name}, {folder}: asked {len(windows)} times, no such step found")
        sides.append(side_of(pick))
        s = sides[-1]
        text = f"{name}: {folder.name}, {s.counted} of {s.found} steps alike and counted, {s.total() / 1e6:.2f} ms of card"
        if s.hidden > 0.02 * s.total():
            text += f"; it runs two at once: its kernels added up are {s.hidden / 1e6:.2f} ms more"
        if stray:
            text += (f". NOT IN THE TABLE: {len(stray)} launches outside of its graphs while the question ran, "
                     f"{sum(card_ns(sorted(stray, key=lambda k: k.start))) / 1e6:.2f} ms in all")
        if shape.kind == "word":
            rounds = "/".join(str(sum(a <= p.start <= b for p in pick)) for a, b in windows)
            text += f"; steps in each round: {rounds}"
            if name == "vllm":
                text += "; how many chats each of its steps holds is NOT KNOWN"
        else:
            words = "/".join(sorted({str(p.words) for p in pick}))
            text += f", {words} words in it, filled up to its plan's rows" if name == "ours" else filled(folder, shape.size)
            if more:
                text += (f". NOT IN THE TABLE: {len(more) / len(pick):.1f} further steps a prompt, "
                         f"{sum(sum(card_ns(p.kernels)) for p in more) / len(pick) / 1e6:.2f} ms")
        head.append(text)
    asked = f"{shape.kind}:{shape.size}" + (f":{shape.more}" if shape.more else "")
    return "\n".join([f"# {asked}", *head, table(*sides, whole)])


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ours", type=Path)
    ap.add_argument("theirs", type=Path)
    ap.add_argument("shape", type=Shape.of)
    ap.add_argument("--whole", action="store_true", help="print kernel names whole")
    a = ap.parse_args(argv)
    try:
        print(compare(a.ours.resolve(), a.theirs.resolve(), a.shape, a.whole))
    except NoStep as e:
        print(f"launch_diff: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
