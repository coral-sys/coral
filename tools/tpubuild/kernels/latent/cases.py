"""Drawn steps of attention over pages of latents, how far an answer may be from the operator's, and what must not reach an answer.

Whatever the contract does not promise is garbage in every step: random bits, NaN and infinities among them. That is the numbers behind the
turned key of every cell, cells behind a request's length, pages of nobody and rows past the live ones."""
import contextlib
import dataclasses
import functools
import os
from concurrent import futures
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from kernels.attention.cases import SICK
from kernels.latent import kernel

BF16 = np.dtype(jnp.bfloat16)


@dataclasses.dataclass(frozen=True)
class Step:
    """The arguments of the call, in numpy; `q` and `weight` as `ui16` too, so that no copy changes a NaN's bits. The pool is laid where the call runs: it is far larger than what the requests hold."""

    q: np.ndarray
    weight: np.ndarray
    #: the pages that requests name, in rising order, and what they hold by position
    named: np.ndarray
    cells: np.ndarray
    #: what the pages of nobody hold, over and over
    rest: np.ndarray
    #: pages of the pool
    whole: int
    pages: np.ndarray
    lens: np.ndarray
    starts: np.ndarray

    def pool(self) -> jax.Array:
        return _laid(self.rest, self.named, self.cells, self.whole)

    def arguments(self):
        return jnp.asarray(self.q.view(BF16)), jnp.asarray(self.weight.view(BF16)), self.pool(), *(jnp.asarray(x) for x in (self.pages, self.lens, self.starts))

    def index(self, pages) -> np.ndarray:
        """Where these named pages stand in `cells`."""
        return np.searchsorted(self.named, pages)

    def rows(self, r: int) -> slice:
        return slice(int(self.starts[r]), int(self.starts[r + 1]))

    def held(self, r: int):
        """Where the positions of request `r` stand in `cells`."""
        at = np.arange(self.lens[r])
        return self.index(self.pages[r])[at // self.cells.shape[1]], at % self.cells.shape[1]


@functools.partial(jax.jit, static_argnums=3)
def _laid(rest, named, cells, whole: int):
    return rest[jnp.arange(whole) % rest.shape[0]].at[named].set(cells).reshape(whole, -1, 2, cells.shape[2])


def bits(x) -> np.ndarray:
    return np.asarray(x, np.float32).astype(BF16).view(np.uint16)


def numbers(x) -> np.ndarray:
    return x.view(BF16).astype(np.float64)


def step(requests, shared: bool, *, seed=0, garbage=0, order=None, H, N, E, L, V, C, R, Q, M, P) -> Step:
    """`requests` has the rows and positions of each; with `shared` all have one first page. `garbage` draws what nobody promises anew. Pages are
    given out as `order` has them, else at random.

    A key's part without position is about 1 a number and the queries are 2, so the scores spread by about 3 and a few positions decide."""
    draw, waste = np.random.default_rng(seed), np.random.default_rng((seed, garbage))
    normal = lambda *shape: bits(draw.standard_normal(shape, np.float32))
    random = lambda *shape: waste.integers(0, 1 << 16, shape, np.uint16)
    free = list(1 + draw.permutation(P - 1)) if order is None else list(order)[::-1]  # page 0 is nobody's
    width = L + -(-E // 128) * 128
    pages, lens, starts = np.zeros((Q, M), np.int32), np.zeros(Q, np.int32), np.zeros(Q + 1, np.int32)
    first, owned = free.pop(), []
    for r, (rows, length) in enumerate(requests):
        own = [free.pop() for _ in range(-(-length // C))]
        if shared and own:
            own[0] = first
        pages[r, :len(own)], lens[r], starts[r + 1] = own, length, starts[r] + rows
        owned += own
    named = np.unique(np.array(owned or [first], np.int32))
    cells = np.resize(random(1 << 20), (len(named), C, width))
    for r, (_, length) in enumerate(requests):
        # the first request fills the shared page as far as the longest one reads it
        at = np.arange(C, length) if shared and r > 0 else np.arange(max(length, min(C, max(n for _, n in requests))) if shared else length)
        cells[np.searchsorted(named, pages[r])[at // C], at % C, :L + E] = normal(len(at), L + E)
    starts[len(requests) + 1:] = starts[len(requests)]
    q = random(R, H, N + E)
    q[:starts[-1]] = bits(2 * draw.standard_normal((int(starts[-1]), H, N + E), np.float32))
    weight = bits(draw.standard_normal((H * (N + V), L), np.float32) * L**-0.5)
    return Step(q, weight, named, cells, random(16, C, width), P, pages, lens, starts)


#: How many times the root of the sum of squares a sum of independent roundings may be. Each rounding is at most `u` and as often up as
#: down, so by Hoeffding's inequality a sum passes it once in 2 e^-(7.5^2 / 2) = 1 in 8e11 sums, and the largest step has 2e8 of them.
SPREAD = 7.5


@dataclasses.dataclass(frozen=True)
class Exact:
    """What the operator gives in 64 bits for each row's head, over the positions that count, and how far a kernel's may be from it."""

    answer: np.ndarray
    far: np.ndarray
    #: the largest score and the logarithm of the sum of exp(score), minus infinity where no position counts, and how far both may be
    top: np.ndarray
    whole: np.ndarray
    moved: np.ndarray


def limits(s: Step, *, nope: int, gain: float) -> tuple[np.ndarray, np.ndarray]:
    found = exact(s, nope=nope, gain=gain)
    return found.answer, found.far


def exact(s: Step, *, nope: int, gain: float, counts=None, in_parts: bool = False) -> Exact:
    """The operator's answer `o` in 64 bits, and how far the kernel's may be from it, for each number. It is derived from the kernel's
    roundings and no measured distance is in it. `u` = 2^-8 is the unit roundoff of `bf16`, `t` = 2^-24 that of `f32`. For a row's head, `p` are
    the shares of the positions, `v` their values, and means and spreads are under `p`.

    - The query times the key weight, `a`, is rounded to `bf16`: each number by its own factor 1 + e, |e| <= u. The score of a position
      with latent `c` moves by scale * sum(e a c), at most d = SPREAD u scale root(sum((a c)^2)). The scores are sums of `f32` numbers
      on top: t (numbers in a sum + 8) scale sum(|a c| + |q k|), the sum at most |a| |c| + |q| |k| by their lengths.
      Shares that move by factors r = e^+-d move the answer by sum(p (r - 1) (v - o)) / sum(p r): by Cauchy and Schwarz at most
      A / (1 - A) times the spread of `v`, with A = root(sum(p (e^d - 1)^2)).
    - A chip may round each share to `bf16` as it goes into the product with the latents, though not in the sum of the shares:
      u sum(p |v|), at most u root(sum(p v^2)).
    - The quotient is by an approximate reciprocal, which we take to be good to `u`: one factor for the whole row. libtpu does not say how
      good it is, so this is an assumption. The answer is rounded to `bf16`, and so is the twin's: 3 u |o| together.
    - What was attended, a latent `m`, is rounded to `bf16` before the value weight `w`: SPREAD u root(sum((w m)^2)). With `in_parts` each chip rounds
      its own part of `m`. The squares of the parts sum up to at most sum(p c^2), which takes the place of m^2, however the positions are dealt.
    - Shares, sums over `n` positions and joins of blocks in `f32`: (n + 64) t root(sum(p v^2)), twice.
    - Each of these roundings meets an answer that the others have moved. While A < 0.15 that adds less than a twentieth: to the spread's
      part (SPREAD + 4) u = 0.045 of it, to the others at most A. A step with a larger A is refused.

    `counts` says for each page of the common table whether its positions count (all). The largest score and the logarithm of the sum of
    exp(score) move by no more than the score that moves most, and by (n + 64) t for the sum in `f32`."""
    u, t = 2.0**-8, 2.0**-24
    rows, heads, dim = s.q.shape
    latent = s.weight.shape[1]
    length = lambda x: np.sqrt((x**2).sum(1))
    scale = kernel.score_scale(gain, dim)
    weight = numbers(s.weight).reshape(heads, -1, latent)
    answer, far = np.zeros((2, rows, heads, weight.shape[1] - nope))
    top, whole, most = np.full((3, rows, heads), -np.inf)
    for r in range(len(s.lens)):
        mine = s.rows(r)
        if mine.start == mine.stop:
            continue
        n, count = int(s.lens[r]), mine.stop - mine.start
        # the positions that count: the others cost time alone
        at = np.arange(n) if counts is None else np.flatnonzero(counts[r][np.arange(n) // s.cells.shape[1]])
        if not at.size:
            continue
        page, place = s.held(r)
        cells = numbers(s.cells[page[at], place[at], :latent + dim - nope])
        c, k = cells[:, :latent], cells[:, latent:]
        squares, c_length, k_length = c**2, length(c), length(k)
        # some rows at once: a step's scores over the longest request are gigabytes
        def some_rows(at_once):
            h, first = at_once
            part = slice(mine.start + first, min(mine.start + first + 64, mine.stop))
            seen = at[None] <= (n - count + np.arange(first, first + part.stop - part.start))[:, None]
            some = seen.any(1)
            if not some.any():
                return
            # a row that sees none is worked out over all of them and left out below
            seen[~some] = True
            q = numbers(s.q[part, h])
            a, w, turned = q[:, :nope] @ weight[h, :nope], weight[h, nope:], q[:, nope:]
            score = scale * (a @ c.T + turned @ k.T)
            score = np.where(seen, score, -np.inf)
            largest = score.max(1, keepdims=True)
            p = np.exp(score - largest)
            total = p.sum(1, keepdims=True)
            p /= total
            sizes = np.outer(length(a), c_length) + np.outer(length(turned), k_length)
            moved = SPREAD * u * scale * np.sqrt(a**2 @ squares.T) + t * (latent + dim + 8) * scale * sizes
            shift = np.sqrt((p * np.expm1(moved) ** 2).sum(1, keepdims=True))
            if not shift.max() < 0.15:  # a number of the step that is none too
                raise ValueError(f"the scores of request {r} may move by {shift.max():.2f}: no limit can be given")
            v, m = c @ w.T, p @ c
            o, square = p @ v, p @ v**2
            size = np.sqrt(square)
            spread = np.sqrt(np.maximum(square - o**2, 0))
            rounded = p @ squares if in_parts else m**2
            limit = 1.05 * (
                shift / (1 - shift) * spread + (u + 2 * (n + 64) * t) * size + 3 * u * np.abs(o) + SPREAD * u * np.sqrt(rounded @ (w**2).T)
            )
            answer[part, h], far[part, h] = o * some[:, None], limit * some[:, None]
            top[part, h] = np.where(some, largest[:, 0], -np.inf)
            whole[part, h] = np.where(some, largest[:, 0] + np.log(total[:, 0]), -np.inf)
            most[part, h] = np.where(some, np.where(seen, moved, 0).max(1) + (n + 64) * t, 0)

        # numpy lets go of the lock while it works: a judge of a large step is most of what a check on the chip takes
        with futures.ThreadPoolExecutor(min(16, len(os.sched_getaffinity(0)))) as threads:
            list(threads.map(some_rows, [(h, first) for h in range(heads) for first in range(0, count, 64)]))
    return Exact(answer, far, top, whole, most)


def furthest(got, want, limit, s: Step, requests=None) -> float:
    """The largest difference over the rows of `requests` (all), in units of its limit: up to 1 is right. NaN counts as infinitely far."""
    rows = np.zeros(len(s.q), bool)
    for r in range(len(s.lens)) if requests is None else requests:
        rows[s.rows(r)] = True
    d = np.abs(np.asarray(got, np.float64)[rows] - np.asarray(want, np.float64)[rows]) / limit[rows]
    return float(np.nan_to_num(d, nan=np.inf).max(initial=0))


def same(a, b, rows) -> bool:
    """Every bit of these rows, of which there has to be one."""
    a, b = (np.asarray(x)[rows].view(np.uint16) for x in (a, b))
    return a.size > 0 and np.array_equal(a, b)


# What must not reach an answer.


def _promised(s: Step, others) -> np.ndarray:
    """The cells, by page and position, that requests `others` hold."""
    held = np.zeros(s.cells.shape[:2], bool)
    for r in others:
        held[s.held(r)] = True
    return held


def _full(words, shape) -> np.ndarray:
    # in two steps: numpy takes 8 s to repeat a few words over a whole pool
    return np.resize(np.resize(np.array(words, np.uint16), len(words) << 16), shape)


def sick(s: Step, one: int, words, keys: int) -> tuple[Step, np.ndarray]:
    """The step with `words` in request `one` and in all that nobody promises, and the rows of the others. They fill the rows of `one` and the cells
    that it alone holds, all numbers from `keys` on of every cell, the healthy ones too, all cells behind a length, all pages of nobody and all rows past the live ones."""
    others = [r for r in range(len(s.lens)) if r != one]
    held = _promised(s, others)[:, :, None] & (np.arange(s.cells.shape[2]) < keys)
    cells = np.where(held, s.cells, _full(words, s.cells.shape))
    rows = np.arange(len(s.q)) < s.starts[-1]
    rows[s.rows(one)] = False
    return dataclasses.replace(s, q=np.where(rows[:, None, None], s.q, _full(words, s.q.shape)), cells=cells, rest=_full(words, s.rest.shape)), rows


def others_changed(s: Step, one: int, seed: int, keys: int) -> Step:
    """All other requests anew, and all garbage: their queries, cells, lengths and which page is whose. Request `one` and how many rows each has stay as they are."""
    draw = np.random.default_rng((seed, 77))
    keep = _promised(s, [one])
    cells = np.where(keep[:, :, None], s.cells, np.resize(bits(draw.standard_normal(1 << 20, np.float32)), s.cells.shape))
    garbage = draw.integers(0, 1 << 16, 1 << 20, np.uint16)
    cells[:, :, keys:] = np.resize(garbage, cells[:, :, keys:].shape)
    q = bits(2 * draw.standard_normal(s.q.shape, np.float32))
    q[s.rows(one)] = s.q[s.rows(one)]
    pages, lens, C = s.pages.copy(), s.lens.copy(), s.cells.shape[1]
    kept = set(pages[one, :-(-lens[one] // C)].tolist())
    places = [(r, i) for r in range(len(lens)) if r != one for i in range(-(-lens[r] // C)) if pages[r, i] not in kept]
    if places:
        at = tuple(np.array(places).T)
        pages[at] = np.roll(pages[at], 1)
    for r in range(len(lens)):
        rows = s.starts[r + 1] - s.starts[r]
        if r != one and rows:
            lens[r] = draw.integers(max(rows, lens[r] - C // 2), -(-lens[r] // C) * C + 1)
    return dataclasses.replace(s, q=q, cells=cells, rest=np.resize(garbage, s.rest.shape), pages=pages, lens=lens)


# Planted faults.


@dataclasses.dataclass(frozen=True)
class Fault:
    """A step that has the fault in its arguments, or a call that has it. The requests of `reached` have to be wrong by it, and all others right."""

    step: Step
    reached: list[int]
    meaning: dict


def faults(s: Step, one: int, other: int, meaning: dict) -> dict[str, Fault]:
    """Wrong calls, each with one fault. That it is found for its own reason is shown by the twin: it gives the kernel's wrong answer if it is given the same fault."""
    live = [r for r in range(len(s.lens)) if s.starts[r] < s.starts[r + 1]]
    latent, keys, heads = s.weight.shape[1], s.q.shape[2] - meaning["nope"], s.q.shape[1]
    cells = s.cells
    page, place = divmod(int(s.lens[one]), cells.shape[1])
    if not place:
        raise ValueError("the request ends with its page: the position behind it is on none")
    longer = cells.copy()
    # one that the request's last row would look at above all others
    longer[s.index(s.pages[one, page]), place, :latent + keys] = np.append(np.zeros(latent, np.uint16), bits(numbers(s.q[s.rows(one)][-1, 0, meaning["nope"]:]) / 2))
    new = lambda **changes: dataclasses.replace(s, **{n: x.reshape(getattr(s, n).shape) for n, x in changes.items()})
    lens, pages = s.lens.copy(), s.pages.copy()
    lens[one] += 1
    pages[one, 0] = s.pages[other, 0]
    exchanged = np.concatenate([cells[..., latent:latent + keys], cells[..., :latent], cells[..., latent + keys:]], -1)
    return {
        "latent and key part exchanged": Fault(new(cells=exchanged), live, meaning),
        "the gain left out": Fault(s, live, meaning | {"gain": 1.0}),
        "one position too many": Fault(new(cells=longer, lens=lens), [one], meaning),
        "a page of another request": Fault(new(pages=pages), [one], meaning),
        "two heads' weights exchanged": Fault(new(weight=np.roll(s.weight.reshape(heads, -1, latent), 1, axis=0)), live, meaning),
    }


@contextlib.contextmanager
def one_number_too_wide():
    """While this holds, a kernel is made that multiplies one number more than the turned key of each cell: one that belongs to nobody."""
    keys = kernel._Keys

    class Wide(keys):
        def __init__(self, ref, width, words=False):
            super().__init__(ref, width if words else width + 1, words)

    with mock.patch.object(kernel, "_Keys", Wide):
        yield


__all__ = ["SICK", "Fault", "Step", "faults", "furthest", "limits", "one_number_too_wide", "others_changed", "same", "sick", "step"]
