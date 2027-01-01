# Attention over pages of latents that are dealt to the chips

`attend_latent_part` is one chip's part of DeepSeek-V2's attention, for all heads, when each page of latents lies on one chip alone. For a row's head it gives three numbers or rows of numbers over the positions that this chip has: the largest score, the sum of `exp(score - largest)`, and that sum with the values. The caller puts the chips' parts together with one maximum and two sums; `joined` in `kernel.py` says how.

- **Start at** `kernel.py`. `twin.py` is the same in plain JAX by true positions, `pins.py` has the sizes.
- **Page `p` of the common page table lies on chip `p / S` at `p mod S`,** with `S` pages a chip. The pool is `[S, pairs of positions, 2, 640]` of `ui16`, cells as in `kernels/latent`. The chip's number is an operand, so one chip can play all in a test.
- **The contract of an empty part:** the largest score is a finite number for every row and head, also where the chip sees nothing; total and values are 0 there. It holds for dead rows and for chips without a page, in steps whose own numbers are finite. The caller's text could do with minus infinity there; the kernel is held to the narrower rule, since what is proved of the putting together rests on it.
- **What a table may name:** any page of the whole pool, page 0 like the others. A page may stand in lists of several requests, in any order, and at several places of one list. What stands behind a request's length may be any page, and does nothing.
- **What a sick number reaches:** a query that is no number reaches its own row alone, not the other rows of its request. A latent or key that is no number may reach every row of the requests that hold it at one of their positions, also a row in front of it, and no other request.
- **How large a score may be:** the scores that a row sees have to stay above -0.7 times the largest `f32`, the score that the kernel gives to a position that the row does not see. Below it the answer is wrong and not only rounded. No case asks this.
- **The body is Coral's.** Upstream's `mla/v1` and `v2` count the positions that a row sees on from its block's first row, which is wrong when a request's pages on a chip have gaps between them; its kernel for DeepSeek-V4 has no turned key and lets an old NaN through. The arithmetic and the order of loads and stores are `v1`'s.

## How a call goes
1. In front of the kernel: each request's pages on this chip are sorted to the front of a list, in the order of the text, and the rows are cut into blocks of one request. Both are the same for all layers, and the compiler makes them once for several calls in one program. The key rows of the weight go to the query.
2. The kernel takes a block a turn, over the positions that the block's last row sees here. Requests of one row and prompts are two calls with their own block sizes. Blocks that see nothing are not visited.
3. The value rows of the weight go to what was attended. Rows without a position here get the neutral parts from the tables.

## Buffers
Cells, queries and answers have two slots each. [WAITS.md](WAITS.md) says for each when it is filled and waited for. Which slot, and what a transfer moves, follow from the block's number alone, so a wait asks for just what was started. A slot of answers is written again only after its last store was waited for; a slot of cells or queries is loaded again only after the block that used it was computed. Cells behind the last position that a block sees, and the padding, are made 0 before they are multiplied.

## Limits
- A word of the list has 14 bits for a page's place in its request and 16 for its place on the chip.
- The lists stand in the chip's memory for scalars, 1 MiB: 256 requests with 512 pages take half.
- A call declares 16 MiB of fast memory. Prompts go 32 rows at once over 1,024 positions, or 64 over 512 in the steps of 256 rows and more; 64 over 1,024 the compiler refuses.

## Checks
`on_chip.py` has the cases, those of `kernels/latent` and each chip's part by itself, with planted faults of the dealing and of the putting together; `tools/tpubuild/tests/test_latent_part.py` runs them on the CPU, `tools/tpubuild/tests/test_latent_part_texts.py` compiles the texts, `names.py` asks what a table may name and what a sick query reaches, `tools/tpubuild/tests/test_latent_part_names.py` the same on the CPU; `steps.py` has the tables in which every load, store and wait is followed (`tpubuild/transfers.py`), `tools/tpubuild/tests/test_transfers_latent.py` says what they show and leaves waits out; `largest.py` follows the largest calls that a table can ask, by hand; `times.py` says what a call costs. The exchange between the chips is in none of them.
