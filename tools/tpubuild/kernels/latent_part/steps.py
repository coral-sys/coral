"""Steps with real tables for `tpubuild/transfers.py`: the kernel of a pinned size, with its own rows, lists and blocks. A chip's pool alone is shorter: how many pages it has is no number of the body but the length of that one array.

What decides which transfers come, and in which order: how many blocks of rows a pass has, over how many turns each block goes, and how many pages a turn loads. The queries and answers go round over two slots by the block's number, the
cells by the number of turns so far. So what stands at a slot hangs on the block before and on whether the turns so far are even."""
import itertools

import jax.numpy as jnp
import numpy as np

#: on one chip in the followed kernel
PAGES = 24


def turned(s):
    """Over how many turns each block of a pass goes: one turn each in up to five blocks; every pair of one to three turns that follow one another, from either slot of the cells; and eight blocks of all kinds."""
    pairs = itertools.product((1, 2, 3), repeat=2)
    return list(dict.fromkeys([(1,) * n for n in range(1, 6)] + [(*before, *pair) for pair in pairs for before in ((), (1,))] + [(2, 1, 3, 3, 1, 2, 2, 1)]))


def request(s, turns: int, rows: int, load: int, last: int, other: bool):
    """(rows, pages, tokens) of a request whose last row sees `turns` loads of `load` pages on chip 0, the last of them by its `last`th kind: one page just begun, one short of a token, full and one token behind it, all pages with
    three tokens on the last, and all full. With `other` a page of another chip stands between its own."""
    ends = (1, s.C - 1, s.C, s.C + 1, (load - 1) * s.C + 3, load * s.C)
    tokens = max((turns - 1) * load * s.C + ends[last % len(ends)], rows)
    own = -(-tokens // s.C)
    pages = [1 + (7 * rows + i) % (PAGES - 1) for i in range(own)]
    if other:
        pages.insert(own // 2, PAGES + 1)
        tokens += s.C
    return rows, pages, tokens


def operands(s, requests):
    """The step of these requests, as chip 0 is given it. A page may stand in several lists and twice in one, as a table may have it; the numbers are zeros, since no transfer hangs on them."""
    pages, lens, starts = np.zeros((s.Q, s.M), np.int32), np.zeros(s.Q, np.int32), np.zeros(s.Q + 1, np.int32)
    for r, (rows, listed, tokens) in enumerate(requests):
        pages[r, : len(listed)], lens[r], starts[r + 1] = listed, tokens, starts[r] + rows
    starts[len(requests) + 1 :] = starts[len(requests)]
    assert starts[-1] <= s.R and len(requests) <= s.Q
    q, weight, pool, *_ = s.shapes()
    return jnp.zeros(q.shape, q.dtype), jnp.zeros(weight.shape, weight.dtype), jnp.zeros((PAGES, *pool.shape[1:]), pool.dtype), jnp.asarray(pages), jnp.asarray(lens), jnp.asarray(starts), jnp.int32(0)


def tables(s):
    """(the turns of each running request's block, those of each prompt's, the requests). Both passes of a step go through `turned`, one from its front and one from its back; then each pass alone, and beside requests that see nothing on
    this chip; and a prompt of two blocks, whose rows decide how far its first block sees."""
    (_, one), (rows, many), all_ = s.running, s.prompts, turned(s)
    found = []
    for at, (first, second) in enumerate(zip(all_, reversed(all_))):
        running = [request(s, t, 1, one, at + i, (at + i) % 3 == 1) for i, t in enumerate(first)]
        prompts = [request(s, t, 2 + i % 2, many, at + 2 * i, (at + i) % 3 == 2) for i, t in enumerate(second)]
        found.append((first, second, running + prompts))
    nothing = [(1, [PAGES + 2], 40), (3, [2 * PAGES, PAGES], s.C + 9)]
    found.append(((2, 1), (), [request(s, 2, 1, one, 0, False), *nothing, request(s, 1, 1, one, 4, True)]))
    found.append(((), (1, 2), [*nothing, request(s, 1, 2, many, 1, True), request(s, 2, 3, many, 3, False)]))
    if s.R > rows + 3:
        long = request(s, 2, rows + 3, many, 0, False)  # its second block ends one token into the second load, and the first block sees the first load alone
        found.append(((1,), (1, 2), [request(s, 1, 1, one, 2, False), long]))
    return found


def steps(s):
    """Those of `tables`, by name."""
    return [(f"running requests over {first} turns, prompts over {second}", operands(s, requests)) for first, second, requests in tables(s)]
