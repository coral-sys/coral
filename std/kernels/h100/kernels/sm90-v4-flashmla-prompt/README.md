# FlashMLA's attention for prompts, four rows of 16 heads a block, for H100 (sm_90a)

FlashMLA has two kernels for a prompt on `sm_90a`: one for 64 heads, and one for 8, 16 or 32 with a row a block. A GPU of four has 16 of the model's heads, for which vLLM takes the second. This one is the first, with the heads of four rows in place of 64 of one.

| Entry | What | Launch |
|---|---|---|
| `flashmla_v4_prompt_four` | 16 heads of 512 a row, four rows of one request a block, over the rows of one table that a list names, with a length a block and a sink a head: the list says of each key which of the four rows read it (`src/four`, 18 lines of ours) | grid blocks, 384 threads, 214,480 shared bytes |

**Why four rows.** Rows of one text next to each other read almost the same kept rows, and the kernel for 16 heads loads them again for each row. Measured on an H100 against that kernel, 2,048 rows, the kernels alone: 2.8 to 4.4 times as fast over all closed entries of 128, and 2.0 to 2.5 times over 512 chosen entries.
A block has rows of ONE request alone: a key that a row may not read counts nothing, but 0 times a number that is none is none, and it would reach a neighbour. A request whose rows are no multiple of four leaves places empty.

**What it reads.** The kept rows as numbers of 16 bits, one behind the other: `sm90-v4-attention` has the kernels that unpack them and list them. A word of the list that no row reads, or whose place is at `s_kv` or behind, counts for nothing (`src/four/four.cuh`).

**What it writes.** The result, through a tensor map, into the first 16 places of a row's 64; and two words a head, the largest score and the logarithm of the sum, which nobody reads.

- `src/prompt/`: what neither `../sm90-flashmla` nor `../sm90-v4-flashmla` carries, unedited (`UPSTREAM.toml`); the links lead to the rest.
- `probe/`: how the compiler lays out the by-value parameter; `structs/` is what it said.
