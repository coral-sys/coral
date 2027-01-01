# Which buffer is filled when, and waited for when

**Who changes `_body` in `kernel.py` changes this page.** The kernel is compiled with its semaphore checks and its bounds checks off. If a wait were missing, a row could get numbers of another request, and a run might show nothing.

Block `b` has rows of one request: one row, or up to 32 or 64 of a prompt. It takes one or more turns over the latents that its last row sees on this chip.

| Buffer, 2 slots each | Filled | Waited for | Filled again |
| --- | --- | --- | --- |
| queries, slot `b mod 2` | in block `b - 1`; block 0 fills its own | in the first turn of block `b`. Each block has a turn, since blocks that see nothing are left out | in block `b + 1`, for `b + 2`, when `b` is computed |
| latents, slot `(turns before) mod 2` | one turn ahead, and only if a turn or a block follows | in its own turn, with the same count, pages and lengths, since all three follow from block and turn | in the turn behind its own, when its own is computed |
| answers and marks, slot `b mod 2` | by the body at the end of block `b`; then the store out of it starts | in block `b + 2`, **before** the body writes that slot; the last two at the end of the last block | after that wait |

- **All pages of one load of latents share one semaphore.** Which page a wait answers for does not matter, since the turn waits for as many as were started before it reads any.
- **The two calls** (requests of one row, then prompts) run one after the other. The second gets the results of the first and writes other rows.
- **What is carried from turn to turn** (largest score, total, sum) lies in buffers that no transfer touches.

## Why every index stays inside
- A page is loaded only if its number lies on this chip, whatever else the list names, and at the place `page mod S`.
- A block loads no more pages than its request has on this chip.
- Rows come from `starts`. They stay inside, and the blocks fit their table, if `starts` rises from 0 and ends within the step. This is asked of the caller.
- The widths of a word of the list are checked when the text is built.

## Who says so
Read line by line by somebody other than the writer: every transfer that is started is waited for once, by the same numbers, and no slot is written while a store out of it is under way.

**Followed by the build tool's rule too** (`tpubuild/transfers.py`, with the tables of `steps.py`): the body as JAX has traced it, at the ten pinned sizes, 249 steps with up to eight blocks and up to three turns a block. Every transfer has one wait, and no slot is used while a transfer of it is under way (`tools/tpubuild/tests/test_transfers_of_latents.py`). With one wait left out it refuses the kernel, each by its clause: the wait for the answers of block `b - 2`, for a turn's latents, for a block's queries, and the last one (`tools/tpubuild/tests/test_transfers_latent.py`).

**What neither can see:** that libtpu keeps this order, and that a wait ends only when the bytes have arrived. Neither is a proof: for more blocks and turns it is argued that each buffer has two slots and the order repeats. The table has room for 288 blocks, in a step of 2,048 rows with lists for 256 requests 32 blocks of 64 rows and one more for each request; a step has at most 280 of prompts. The largest calls were followed once, by a run outside the tests (`largest.py`). A block has up to 256 turns: nothing in the tables forbids that all 512 pages of the longest text, 131,072 positions, lie on one chip, and a turn takes two or four of them. Dealt evenly to eight chips they give 32 turns at the most.
