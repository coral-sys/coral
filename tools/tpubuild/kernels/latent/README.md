# Attention over pages of latents

`attend_latent_read` is DeepSeek-V2's attention on one chip's heads: each row's query over the latents and turned keys that its request keeps, up to the row's own position. It stores nothing: a step writes its own latents first and then makes this call. Both small products with the key/value weight are inside.

- **Start at** `kernel.py`: what Coral puts around upstream's kernel (`mla/v1` of tpu-inference, word for word below `kernels/upstream`). `pins.py` has the sizes of DeepSeek-V2-Lite, `twin.py` the operator's text in plain JAX.
- **A pool** is `[pages, 64, 2, 640]` of `ui16`: position `j` of a page is at `[j / 2, j % 2]`, a latent of 512 numbers, the turned key's 64, then 64 that belong to nobody. The two positions of a pair lie beside each other on the chip, so a pool `[pages, 128, 640]` would be copied in front of the call.
- **Why `v1`:** it stores by plain operations in front of its Pallas call, which can be left out, and it makes 0 of all that lies behind a request's length. `v2` and the kernel for DeepSeek-V4 mask the scores alone, and what an earlier request left in the buffer still meets a weight of 0: 0 times its NaN is NaN.
- **What nobody promises** (padding of a cell, cells behind a length, pages of nobody, rows past the live ones) is random bits in every test. Upstream multiplies the padding of a cell by 0, so Coral makes it 0 first.

## Buffers, by reading
| Buffer | Slots | Filled again only after |
| --- | --- | --- |
| latents and turned keys | 2 | the slot's own load was waited for, transfer by transfer, and the block that used it is computed. A slot is never stored from |
| queries | 2 | the same |
| answers | 2 | `wait_send_bo`: the slot's last store is waited for before the next answer is written into it. |
| maximum, sum of shares, sums | 1 | they start anew at a row block's first block of positions |

- Loads and waits work out the same sizes from the same tables, so each start has its wait. The last two stores are waited for at the end.
- The queries' array is also the answers'. A block of answers goes over rows that were loaded, and the next load is of other rows.
- A request without a row would end the chain of loads early. Coral puts those behind the others and does not visit them.
- Not to be had by reading: that a load into a slot, started after the block that read it, cannot overtake that read. Upstream's attention rests on it too. The repeated steps and the changed neighbours of `on_chip.py` look for it.

## Memory for vectors
The compiler was seen to keep 16 MiB of a chip's fast memory free around a kernel, whatever the kernel declares. A call declares just that, so one that needs more is refused. A call needs far more than its buffers, since the compiler has a stack of its own beside them. "Needs" is the smallest limit, in steps of 1/16 MiB, under which the call compiles for v6e.

| Call | Rows, pages at once | Buffers, MiB | Needs, MiB |
| --- | --- | --- | --- |
| running | 1, 2 | 0.64 | 0.94 |
| | 1, 4 | 1.26 | 1.88 |
| | **1, 8** | 2.51 | 3.63 |
| | 1, 16 | 5.01 | 7.38 |
| prompts, step of 32 rows | **16, 8** | 2.73 | 4.06 |
| prompts, step of 512 rows | 64, 8 | 3.44 | 5.38 |
| | 128, 4 | 3.12 | 4.75 |
| | **128, 8** | 4.38 | 7.31 |
| | 256, 8 | 6.25 | 11.25 |

The two calls of a step run one after the other. Buffers are 2,560 bytes a position and 15,360 a row of queries. Bold is pinned.

## Pages a request
The page table, the lengths and the starts go to the chip's memory for scalars, 1 MiB as the compiler says for v5e, 3.6 KiB of it for all else. So requests times pages may be about 261,000: the pinned 32 times 1,024 are an eighth of it. Nothing else in the kernel knows how long a request may be.

## Checks
- `cases.py` derives the limits and draws the steps; `tools/tpubuild/tests/test_latent.py` runs all kinds of case on the CPU, `on_chip.py` on a chip, `times.py` what a call costs for a few block sizes.
- `tools/tpubuild/tests/test_latent_texts.py` compiles the pinned texts: none makes a second pool, and two forms that do are found.
- The texts stand in the emitter's crate, `std/lowerings/stablehlo/calls`, by the role `attend_latent_read` and the constant `gain`.
