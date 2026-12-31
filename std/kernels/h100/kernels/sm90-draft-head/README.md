# The small steps of a trained draft head for H100 (sm_90)

Four kernels of this project (`src/`). A draft head is one layer of its own beside the model: it reads the word and a row
of the model side by side, not normed, has a bias behind its first product, and its queries, keys and values are products
of their own. vLLM's kernels for this GPU take these rows joined or normed.

| Entry | What | Launch |
|---|---|---|
| `draft_head_input_bf16` | the word's row of the table and the model's row, side by side; zeros for a word outside the table | grid (rows), 128 threads |
| `add_rows_bf16` | the sum of a row and another, or of each row and one for all | grid (rows), 256 threads |
| `turn_rows_bf16` | the rotary turn of a key or a query, any number of heads | grid (rows), 256 threads |
| `first_largest_bf16` | the first place of a row's largest number, any width | grid (rows), 1,024 threads |

Each takes its sizes as arguments, so another head of the same form needs rows of the contracts and no build. The other
launches of a head are served ones: the products by cuBLASLt, the attention by `../sm90-fa3`, the store of keys and
values, the norm and the gated activation by vLLM's and FlashInfer's.

**Shown on an H100:** every number of the four is right at 1 to 16,384 rows, and no byte beside a buffer changed. The seven
small launches of a pass for two draft tokens take 26 to 28 us as one captured graph at 1 to 32 requests. **Not shown:** that
each keeps to its own memory in a server's plans.
