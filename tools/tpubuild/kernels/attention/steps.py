"""Steps with real tables for `tpubuild/transfers.py`: the kernel of a pinned size, with its own rows, places, lists and blocks. The pool alone is shorter: how many pages there are is no number of the body but the length of that one array."""
import itertools

import jax.numpy as jnp
import numpy as np

PAGES = 97


def operands(s, requests, stores=False):
    """The step of requests of so many rows and tokens; with `stores` for the kernel that is given the step's keys and values too. Pages are named more than once, as shared ones are; the numbers are zeros, since no transfer hangs on
    them."""
    pages, lens, starts = np.zeros((s.Q, s.M), np.int32), np.zeros(s.Q, np.int32), np.zeros(s.Q + 1, np.int32)
    for r, (rows, tokens) in enumerate(requests):
        assert rows <= tokens <= s.M * s.C
        own = -(-tokens // s.C)
        pages[r, :own], lens[r], starts[r + 1] = 1 + (31 * r + np.arange(own)) % (PAGES - 1), tokens, starts[r] + rows
    starts[len(requests) + 1 :] = starts[len(requests)]
    assert starts[-1] <= s.R and len(requests) <= s.Q
    new = [jnp.zeros((s.R, s.G, s.D), jnp.bfloat16)] * 2 if stores else []
    return jnp.zeros((s.R, s.H, s.D), jnp.bfloat16), *new, jnp.zeros((PAGES, s.C, s.G, 2, s.D), jnp.uint16), jnp.asarray(pages), jnp.asarray(lens), jnp.asarray(starts)


def storing(s):
    """What the kernel that stores needs beside the others. A block of tokens is stored if new rows lie in it, so the order hangs on where a request's rows lie: they are laid at the start, behind one token, at the end of a page and up to,
    at and behind the end of a block, few of them and so many that they take several blocks of rows; and two prompts follow one another with every pair of one to three blocks, since the one's last block is stored while the other's are
    loaded."""
    (fetch, tokens, _, _), most = s.prompts, s.M * s.C
    found = []
    for behind, rows in itertools.product((0, 1, s.C - 1, tokens - 1, tokens, tokens + 1), sorted({2, fetch, 2 * fetch + 1, s.R})):
        if rows <= s.R and behind + rows <= most:
            found.append((f"a prompt of {rows} rows behind {behind} tokens", [(rows, behind + rows)]))
    found += [(f"two prompts over {a} and {b} blocks of tokens", [(3, a * tokens - 7), (2, b * tokens)]) for a, b in itertools.product((1, 2, 3), repeat=2)]
    return found


def windowed(s):
    """What a kernel with a window needs beside the others. A request's walk begins at the block in which its first row's window begins, `(tokens before that row - window) // block`, and not at the first one, and a prompt's next rows
    reckon it anew. So the tokens before the first row lie up to, at and behind the window's length, a page further, and up to, at and behind the end of the first block that is left out and of the second, for running requests and for
    prompts of one block of rows and of three; and requests whose walks begin at the first block, at the second and at the third follow one another in both orders, since the one's first block is loaded while the other's last is
    computed."""
    (_, one, _, _), (fetch, many, _, _), most = s.running, s.prompts, s.M * s.C
    edges = lambda block: [s.window + d for d in (-1, 0, 1, s.C - 1, s.C, *(k * block + d for k in (1, 2) for d in (-1, 0, 1)))]
    found = [(f"a running request behind {behind} tokens, a window of {s.window}", [(1, behind + 1)]) for behind in edges(one) if behind < most]
    for behind, rows in itertools.product(edges(many), sorted({2, fetch, min(2 * fetch + 1, s.R)})):
        if behind + rows <= most:
            found.append((f"a prompt of {rows} rows behind {behind} tokens, a window of {s.window}", [(rows, behind + rows)]))
    for a, b in itertools.product(range(3), repeat=2):
        found.append((f"two running requests that begin at blocks {a} and {b}", [(1, min(s.window * (n > 0) + n * one + 9, most)) for n in (a, b)]))
        found.append((f"two prompts that begin at blocks {a} and {b}", [(rows, min(s.window * (n > 0) + n * many + 9, most)) for rows, n in ((3, a), (2, b))]))
    return found


def asked(s, stores=False):
    """The requests of each step that is followed, (what, [(rows, tokens)]): every number of running requests from one to seven, every number of blocks of tokens from one to five that a request may have, prompts over several blocks of rows, and all together; `stores`: and those of `storing`; with a window
    those of `windowed`."""
    block, (fetch, tokens, _, _), most = s.running[1], s.prompts, s.M * s.C
    of = lambda blocks: min(blocks * block, most) - 5
    found = [(f"{n} running requests of one block", [(1, 100)] * n) for n in range(1, 8)]
    found += [(f"one running request over {b} blocks of tokens", [(1, of(b))]) for b in range(2, 6) if b * block <= most]
    found.append(("6 running over one to three blocks, one request without a row among them", [(1, of(1)), (1, of(2)), (0, 40), (1, of(3)), (1, 7), (1, of(2)), (1, of(1))]))
    for b in range(1, 6):
        if b * fetch <= s.R:
            found.append((f"one prompt over {b} blocks of rows", [(b * fetch - 3, max(b * fetch - 3, min(2 * tokens + 9, most)))]))
    rows = min(s.R - 6, 2 * fetch + 1)
    found.append((f"3 running, prompts of {rows} and 2 rows, one running behind", [(1, 50), (1, of(2)), (1, 9), (rows, max(rows, min(3 * tokens - 1, most))), (2, tokens + 1), (1, 30)]))
    if stores:
        found += storing(s)
    if s.window:
        found += windowed(s)
    return found


def steps(s, stores=False):
    return [(what, operands(s, requests, stores)) for what, requests in asked(s, stores)]


TEXT, PICTURE = False, True


def with_pictures(s, requests):
    """The operands of `kernel.attend_runs_read`. A request is its tokens before the step and its rows, (`TEXT` or `PICTURE`, how many) one after another; a picture's rows see up to its end."""
    size = lambda parts: sum(n for _, n in parts)
    high, row = np.zeros(s.R, np.int32), 0
    for before, parts in requests:
        at = before
        for kind, n in parts:
            at += n
            high[row : row + n] = at if kind == PICTURE else np.arange(at - n, at) + 1
            row += n
    return *operands(s, [(size(parts), before + size(parts)) for before, parts in requests]), jnp.asarray(high)


def pictures(s, blocks):
    """What a kernel whose steps may hold pictures needs beside the steps of text; `blocks` are those of its third pass, which takes the pictures alone. A picture is a run of its own there, as a prompt is in the second pass, but all its
    rows read up to its end, the first ones too. So a picture stands at the start, in the middle and at the end of its request's rows; its end lies up to, at and behind the end of a page and of a block of tokens, over one to five
    blocks; its rows take one block and several; one to seven pictures follow one another, in one request and in several, with every pair of one to three blocks of tokens; and running rows, prompts and a request without a row stand
    beside them. With a window its walk begins at the block where its first row's window begins, as a prompt's does."""
    (fetch, tokens, _, _), most, p = blocks, s.M * s.C, 256  # a picture of Gemma's has 256 rows
    alone = lambda before, rows=p: (before, [(PICTURE, rows)])
    found = [(f"a picture {where}", [(300, parts)]) for where, parts in {
        "alone": [(PICTURE, p)], "at the start of its rows": [(PICTURE, p), (TEXT, 9)], "in the middle": [(TEXT, 5), (PICTURE, p), (TEXT, 9)], "at the end": [(TEXT, 11), (PICTURE, p)], "between single rows": [(TEXT, 1), (PICTURE, p), (TEXT, 1)],
    }.items()]
    for end in sorted({p, *(e + d for e in (p + s.C, tokens, 2 * tokens) for d in (-1, 0, 1)), *(min(b * tokens, most) - 5 for b in range(1, 6))}):
        found.append((f"a picture that ends at token {end}", [alone(end - p)]))
    found += [(f"a picture over {b} blocks of rows", [alone(70, b * fetch - 3)]) for b in range(2, s.R // fetch + 1)]
    for n in range(2, 8):
        rows = p if n * p <= s.R else 16
        found.append((f"{n} pictures of {rows} rows, one request each", [alone(40 * r, rows) for r in range(n)]))
        found.append((f"{n} pictures of {rows} rows, back to back in one request", [(33, [(PICTURE, rows)] * n)]))
    for a, b in itertools.product((1, 2, 3), repeat=2):
        found.append((f"two pictures over {a} and {b} blocks of tokens", [alone(a * tokens - p - 7), alone(b * tokens - p)]))
    running = [(99, [(TEXT, 1)]), (s.running[1] + 40, [(TEXT, 1)]), (8, [(TEXT, 1)])]
    found.append(("3 running, a picture between text, a request without a row, one running behind", [*running, (tokens + 60, [(TEXT, 5), (PICTURE, p), (TEXT, 9)]), (40, []), (29, [(TEXT, 1)])]))
    found.append(("3 running, a prompt, a picture behind text, one running behind", [*running, (tokens - 3, [(TEXT, 30)]), (60, [(TEXT, 20), (PICTURE, p)]), (29, [(TEXT, 1)])]))
    if s.window:
        edges = [s.window + d for d in (-p // 2, -1, 0, 1, s.C - 1, s.C, *(k * tokens + d for k in (1, 2) for d in (-1, 0, 1)))]
        found += [(f"a picture behind {before} tokens, a window of {s.window}", [alone(before)]) for before in edges if before + p <= most]
        for a, b in itertools.product(range(3), repeat=2):
            found.append((f"two pictures that begin at blocks {a} and {b}", [alone(s.window * (n > 0) + n * tokens + 9) for n in (a, b)]))
    return found


def steps_with_pictures(s, blocks):
    """All steps of text, which here go through a pass of running rows and one of prompts as they do without pictures, and those of `pictures`."""
    text = [(what, [(tokens - rows, [(TEXT, rows)] if rows else []) for rows, tokens in requests]) for what, requests in asked(s)]
    return [(what, with_pictures(s, requests)) for what, requests in text + pictures(s, blocks)]
