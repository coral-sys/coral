"""Drawn steps of attention over pages, and how far two answers are apart. Whatever the contract does not promise is NaN: pages of nobody,
positions past a request, rows past the live ones."""
import jax
import jax.numpy as jnp
import numpy as np

from kernels.attention import twin


def drawn(requests, shared, dtype, *, H, G, D, C, R, Q, M, P, seed=0, draw=None):
    """(q, k, v, the pool before the step, pages, lens, starts). `draw` gives the numbers in the place of numpy's generator of `seed`."""
    draw = draw or np.random.default_rng(seed)
    a = lambda *shape: draw.normal(size=shape).astype(np.float32)
    free = list(1 + draw.permutation(P - 1))  # page 0 is nobody's
    pool = np.full((P, C, G, 2, -(-D // 128) * 128), np.nan, np.float32)
    pages, lens, starts = np.zeros((Q, M), np.int32), np.zeros(Q, np.int32), np.zeros(Q + 1, np.int32)
    first = free.pop()
    for r, (rows, length) in enumerate(requests):
        own = [free.pop() for _ in range(-(-length // C))]
        if shared:
            own[0] = first
        pages[r, :len(own)] = own
        lens[r] = length
        starts[r + 1] = starts[r] + rows
        at = np.arange(C if shared and r > 0 else 0, length - rows)
        page = np.asarray(own, np.int32)[at // C]
        pool[page, at % C, :, :, :D] = a(len(at), G, 2, D)
        pool[page, at % C, :, :, D:] = 0
    starts[len(requests) + 1:] = starts[len(requests)]
    q, k, v = a(R, H, D) * 2, a(R, G, D), a(R, G, D)
    for x in (q, k, v):
        x[starts[-1]:] = np.nan
    return *(jnp.asarray(x, dtype) for x in (q, k, v, pool)), *(jnp.asarray(x) for x in (pages, lens, starts))


def bits(pool):
    """The pool as a program holds it."""
    return jax.lax.bitcast_convert_type(pool, jnp.uint16) if pool.dtype == jnp.bfloat16 else pool


def limits(q, pool, pages, lens, starts, picture=None, *, running, prompts, pictures=None, chip=False, divisor=None, window=0, keys_before_values=False) -> np.ndarray:
    """How far the kernel may be from the twin, for each number of the answer `o`. It is derived from the kernel's roundings; no measured
    distance is in it, and the number of pages in the pool is not either: only a request's length and the blocks count.

    `u` is the unit roundoff of the kernel's sums (2^-8 for `bf16`), `t` that of `f32`, `N` the weighted mean of |value|, so |o| <= N.
    The kernel goes over a request of `n` positions in `K` blocks and keeps a numerator, a denominator and the largest score `m`.
    - Every block's numerator is rounded once: u N. The quotient and the twin's own rounding: 2 u |o|.
    - The weights are rounded to `u`'s type and added up in it (`jnp.sum(p, dtype=out_dtype)` in upstream's kernel): u |o|, and u |o|
      more for each addition that a weight goes through. This one factor for a whole row of a head is most of the distance. In a block of
      c positions there are at most c - 1 additions in a row, in whatever order. With `chip` we take it that a chip adds the 128 lanes of
      a register pairwise, 7, and the registers one after another, c / 128 - 1: libtpu does not say so, it is an assumption.
    - From the second block on, what was kept is multiplied and added to, 2 u, and the factor e^(m_old - m_new) is rounded, u: 3 u for
      each of K - 1 blocks. The exponent is rounded too, u (m_new - m_old), which counts for the share F of the kept part in the
      result. F <= n e^-(m_last - m_old), m only grows, so over all blocks that is at most u (ln n + 1), the integral of min(1, n e^-x).
      These touch numerator and denominator: times N + |o|.
      These registers hold positions. A head wider than 128 numbers takes more registers for its queries, keys and answers, which are
      moved and multiplied, but its weights are no more, so D does not count here.
    - The scores are `f32` sums of D products on both sides, off by (D + 2) t |q| |k| / sqrt(D) each at the most, and the sums over
      n positions and the exponential by (n + 8) t in the numerators and denominators of both.

    The divisor stands in the last line alone, in the place of D under the root: a score is a sum of D products, off by D t |q| |k|, times a factor that is rounded once, t, and whose product is rounded once, t.
    That holds for the root of 168 as for that of 128, neither of which an `f32` has. All else is said of scores as they come, however they were scaled.
    With a `window` of w positions the others get the weight e^(-3.4e38 - m) = 0, exactly, and adding a 0 rounds nothing: a row's sums have at most min(n, w) terms, which is `s` in the place of n. Those stand on at most s / 128 + 1
    registers. The kernel begins at the block that the first row's window begins in, so it goes over fewer. The largest score so far may be that of a block without a seen position: then what is kept is 0 too.
    """
    if keys_before_values:
        pool = pool.swapaxes(2, 3)
    form = dict(divisor=divisor, window=window) | ({} if picture is None else dict(picture=picture))
    u, t = float(np.finfo(np.float32).eps) / 2 if q.dtype == jnp.float32 else 2.0**-8, 2.0**-24
    raw = pool.dtype == jnp.uint16
    size = pool.at[..., 1, :].set(pool[..., 1, :] & 0x7FFF if raw else jnp.abs(pool[..., 1, :]))
    o = np.abs(np.asarray(twin.attend_paged_read(q, pool, pages, lens, starts, **form), np.float64))
    mean = np.asarray(twin.attend_paged_read(q, size, pages, lens, starts, **form), np.float64) * (1 + 2 * u)
    found = np.zeros(o.shape)
    norm = lambda x: float(np.linalg.norm(np.asarray(x, np.float64), axis=-1).max())
    dim, leading = q.shape[2], True
    for r, (first, last, n) in enumerate(zip(starts[:-1].tolist(), starts[1:].tolist(), lens.tolist())):
        if first == last:
            continue
        leading = leading and last - first == 1
        whole = picture is not None and int(picture[r]) != 0  # a row of a picture sees up to the end of it, so with a window up to a picture's length more
        block = (running if leading or picture is not None and last - first == 1 else pictures if whole else prompts)[3]
        blocks, s, registers = -(-n // block), n, -(-n // 128)
        if window:
            blocks -= max(n - (last - first) - window, 0) // block
            s = min(n, window + (last - first) * whole)
            registers = min(registers, -(-s // 128) + 1)
        added = 7 + min(registers, block // 128) - 1 if chip else min(s, block) - 1
        used = pool[pages[r, :-(-n // pool.shape[1])]].reshape(-1, *pool.shape[2:])[:n, :, 0, :dim]
        keys = jax.lax.bitcast_convert_type(used, jnp.bfloat16) if raw else used
        rows = slice(first, last)
        kept = np.expm1(u * (3 * (blocks - 1) + np.log(s) + 1)) if blocks > 1 else 0.0
        score = (dim + 2) * t * norm(q[rows]) * norm(keys) / (divisor or dim) ** 0.5
        exact = np.expm1(4 * score + 4 * (s + 8) * t)
        found[rows] = u * (mean[rows] + (3 + added) * o[rows]) + (kept + exact) * (mean[rows] + o[rows])
    return found


def furthest(a, b, limit, starts) -> float:
    """The largest difference over the live rows, each in units of its limit: up to 1 is right. NaN counts as infinitely far."""
    live = int(starts[-1])
    d = np.abs(np.asarray(a[:live], np.float64) - np.asarray(b[:live], np.float64)) / limit[:live]
    return float(np.nan_to_num(d, nan=np.inf).max(initial=0))


def step(requests, shared, dtype, *, seed=0, draw=None, keys_before_values=False, **sizes):
    """The arguments of `attend_paged_read`: a drawn step whose own keys and values are stored."""
    q, k, v, pool, *tables = drawn(requests, shared, dtype, seed=seed, draw=draw, **sizes)
    pool = bits(twin.store(k, v, pool, *tables))
    return q, pool.swapaxes(2, 3) if keys_before_values else pool, *tables


def loud(args, back: int):
    """The step `args`, its pool with both keys and then both values, and in each request the position `back` before its first row made loud: where that row sees it, nearly all weight goes to it, since each key is twice
    the query of the first head that reads it, and that head's answer is about 100. And the rows whose position it is: a request that has none so far back has none here."""
    q, pool, pages, lens, starts = (np.asarray(a) for a in args)
    pool, rows, keys = pool.copy(), [], pool.shape[3]
    word = lambda x: np.asarray(jnp.asarray(x, jnp.bfloat16)).view(np.uint16)
    for r, (first, last) in enumerate(zip(starts[:-1], starts[1:])):
        at = int(lens[r]) - int(last - first) - back
        if first == last or at < 0:
            continue
        place = pages[r, at // pool.shape[1]], at % pool.shape[1]
        pool[*place, 0] = word(2 * np.asarray(q[first, :: q.shape[1] // keys], np.float32))
        pool[*place, 1] = word(100)
        rows.append(int(first))
    return (args[0], jnp.asarray(pool), *args[2:]), rows


#: What fills a sick neighbour. The largest finite numbers stand alone too: they overflow only in a sum, and beside a NaN that would not be seen.
SICK = {"NaN, infinities, the largest": (0x7FC0, 0x7F80, 0xFF80, 0x7F7F, 0xFF7F), "the largest alone": (0x7F7F, 0x7F7F, 0xFF7F)}


def apart(args, one: int, words):
    """The step `args` of finite numbers, the same step with `words` (of `SICK`) around the other requests, and the rows of the others.

    The words fill the queries of request `one` and the pages that it alone names, the pages that nobody names or wrote (page 0
    among them), the positions behind each request's length and the rows of `q` past the live ones."""
    q, pool, pages, lens, starts = (np.asarray(a) for a in args)
    q = q.view(np.uint16).copy()
    clean_q, clean_pool = (np.where((x & 0x7FFF) > 0x7F80, 0, x).astype(np.uint16) for x in (q, pool))
    others = np.zeros(pool.shape[:2], bool)
    for r in range(len(lens)):
        at = np.arange(lens[r])
        if r != one:
            others[pages[r, at // pool.shape[1]], at % pool.shape[1]] = True
    rows = np.arange(len(q)) < starts[-1]
    rows[starts[one]:starts[one + 1]] = False
    none = lambda x: np.tile(np.array(words, np.uint16), x.size // len(words) + 1)[: x.size].reshape(x.shape)  # `np.resize` takes seconds for a large pool
    dirty_q = np.where(rows[:, None, None], clean_q, none(q))
    dirty_pool = np.where(others[:, :, None, None, None], clean_pool, none(pool))
    of = lambda q, pool: (jnp.asarray(q.view(jnp.bfloat16)), jnp.asarray(pool), *args[2:])
    return of(clean_q, clean_pool), of(dirty_q, dirty_pool), rows


def storing(requests, shared, *, seed=0, **sizes):
    """The arguments of `attend_paged`: every bit pattern stands somewhere in the pool where the step reads nothing."""
    q, k, v, pool, pages, lens, starts = drawn(requests, shared, jnp.bfloat16, seed=seed, **sizes)
    held = np.asarray(pool).view(np.uint16).copy()
    unread = np.isnan(np.asarray(pool, np.float32))
    held[unread] = np.resize(np.arange(1 << 16, dtype=np.uint16), int(unread.sum()))
    return q, k, v, jnp.asarray(held), pages, lens, starts


def apart_storing(args, one: int, words):
    """`apart` for the arguments of `attend_paged`: the new keys and values of request `one`, and those past the live rows, are sick too."""
    q, k, v, pool, *tables = args
    (clean_q, clean_pool, *_), (dirty_q, dirty_pool, *_), others = apart((q, pool, *tables), one, words)
    clean, dirty = [], []
    for x in (k, v):
        bits = np.asarray(x).view(np.uint16)
        bits = np.where((bits & 0x7FFF) > 0x7F80, 0, bits).astype(np.uint16)
        clean.append(jnp.asarray(bits.view(jnp.bfloat16)))
        dirty.append(jnp.asarray(np.where(others[:, None, None], bits, np.resize(np.array(words, np.uint16), bits.shape)).view(jnp.bfloat16)))
    return (clean_q, *clean, clean_pool, *tables), (dirty_q, *dirty, dirty_pool, *tables), others


def one_page(writer_first: bool, **sizes):
    """The arguments of `attend_paged` for two requests on one page that is not full. One has 8 positions, all of them common, and its
    row is the last of them again, with the key and value that the page holds; the other writes 4 rows behind the common part."""
    requests = [(4, 12), (1, 8)] if writer_first else [(1, 8), (4, 12)]
    writer, reader = (0, 1) if writer_first else (1, 0)
    q, k, v, pool, pages, lens, starts = storing(requests, False, **sizes)
    pages = pages.at[reader, 0].set(pages[writer, 0])
    row = int(starts[reader])
    held = pool[pages[writer, 0], 7, :, :, : k.shape[2]]
    k, v = (x.at[row].set(jax.lax.bitcast_convert_type(held[:, i], jnp.bfloat16)) for i, x in enumerate((k, v)))
    return q, k, v, pool, pages, lens, starts
