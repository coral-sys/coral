"""Steps with real tables for `tpubuild/transfers.py`: the kernel of a pinned size, with its own rows, lists and blocks. The pool alone is shorter: how many pages there are is no number of the body but the length of that one array.

A request's rows go in blocks of rows, and each of these over blocks of pages, as in upstream's attention (`kernels/attention`). Which transfers come, and in which order, hangs on the number of these blocks."""
import itertools

import jax.numpy as jnp
import numpy as np

PAGES = 97


def operands(s, requests):
    """The step of requests of so many rows and tokens. Pages are named more than once, as shared ones are; the numbers are zeros, since no transfer hangs on them."""
    pages, lens, starts = np.zeros((s.Q, s.M), np.int32), np.zeros(s.Q, np.int32), np.zeros(s.Q + 1, np.int32)
    for r, (rows, tokens) in enumerate(requests):
        assert rows <= tokens <= s.M * s.C
        own = -(-tokens // s.C)
        pages[r, :own], lens[r], starts[r + 1] = 1 + (31 * r + np.arange(own)) % (PAGES - 1), tokens, starts[r] + rows
    starts[len(requests) + 1 :] = starts[len(requests)]
    assert starts[-1] <= s.R and len(requests) <= s.Q
    q, weight, pool, *_ = s.shapes()
    return jnp.zeros(q.shape, q.dtype), jnp.zeros(weight.shape, weight.dtype), jnp.zeros((PAGES, *pool.shape[1:]), pool.dtype), jnp.asarray(pages), jnp.asarray(lens), jnp.asarray(starts)


def steps(s):
    """One to five running requests of one block, one of two to five blocks of pages, every pair of one to three blocks that follow one another in both passes; prompts over as many blocks of rows as the step has room for, up to four."""
    (_, one), (rows, many) = ((n, pages * s.C) for n, pages in (s.running, s.prompts))
    found = [(f"{n} running requests of one block", [(1, 100)] * n) for n in range(1, 6)]
    found += [(f"one running request over {b} blocks of pages", [(1, b * one - 5)]) for b in range(2, 6)]
    found += [(f"two running requests and two prompts over {a} and {b} blocks of pages", [(1, a * one - 7), (1, b * one), (3, a * many - 7), (2, b * many)]) for a, b in itertools.product((1, 2, 3), repeat=2)]
    found += [(f"a prompt over {b} blocks of rows behind a running request", [(1, 9), (min(b * rows - 3, s.R - 1), 2 * many + 9)]) for b in range(1, 5) if (b - 1) * rows < s.R - 1]
    return [(what, operands(s, requests)) for what, requests in found]
