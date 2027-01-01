"""The largest calls that a table can ask of `attend_latent_part`, followed once by the rule of `tpubuild/transfers.py`: as many blocks as a step can have, and one block over as many turns as the longest request has loads of pages.
`env/run.sh -m kernels.latent_part.largest` does it, outside of the tests, which stop at eight blocks and three turns (`steps.py`)."""
import time

import numpy as np

from kernels.latent_part import kernel, pins
from kernels.latent_part.steps import PAGES, operands, request
from tpubuild.transfers import follow


def turns(s, requests):
    """Over how many turns the blocks of each pass go, by the kernel's own tables: (running requests', prompts')."""
    *_, pages, lens, starts, chip = operands(s, requests)
    _, before, mine = kernel.own_pages(pages, lens, chip, PAGES, s.C)
    seen = kernel.seen_here(s.R, before, mine, lens, starts, s.C)
    count, found = starts[1:] - starts[:-1], []
    for chosen, (rows, load), most in ((count == 1, s.running, min(s.Q, s.R)), (count > 1, s.prompts, s.R // s.prompts[0] + min(s.Q, s.R // 2))):
        table, live = kernel.blocks_of(chosen, seen, lens, starts, rows, most, load * s.C)
        found.append(tuple(-(-int(need) // (load * s.C)) for need in np.asarray(table)[3, : int(live)]))
    return tuple(found)


def calls(s):
    """(what, requests). Every block of the first two sees something on this chip. A prompt of two rows is the shortest, so a step has most blocks with one long prompt and all others of two rows; the turns go 1, 2, 1, 3 and so on."""
    (_, one), (rows, many) = s.running, s.prompts
    others = s.Q - 1 if 2 * s.Q <= s.R else s.R // 2 - 1
    wave = (1, 2, 1, 3)
    return [
        ("as many running requests as a step names", [request(s, wave[i % 4], 1, one, i, i % 3 == 1) for i in range(min(s.Q, s.R))]),
        ("as many blocks of prompts as a step can have", [request(s, 3, s.R - 2 * others, many, 1, False), *(request(s, wave[i % 4], 2, many, i, i % 3 == 1) for i in range(others))]),
        ("one running request and one prompt with every page of the longest text on this chip", [request(s, s.M // one, 1, one, 5, False), request(s, s.M // many, 2, many, 5, False)]),
    ]


def main():
    for s in (s for s in pins.SIZES if (s.R, s.Q) in ((2048, 256), (128, 128))):
        for what, requests in calls(s):
            began, (first, second) = time.monotonic(), turns(s, requests)
            follow(s.name, s.call(), [(what, operands(s, requests))], s.generation)
            most = max(first + second)
            print(f"largest, {s.R} rows and {s.Q} requests, {what}: {len(first)} blocks of running requests, {len(second)} of prompts, up to {most} turns a block, {time.monotonic() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
