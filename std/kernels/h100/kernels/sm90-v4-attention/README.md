# DeepSeek-V4-Flash's attention for H100 (sm_90): the kernels around the attention itself

vLLM v0.34.0's kernels, adopted verbatim: ten by Triton, one by nvcc; and seven of this project's (`src/coral/`). For an entry vLLM runs a kernel in CuTe-DSL on this GPU; this set has those that vLLM
runs on every other GPU. The two differ in the least scale of an entry's rounded numbers: `1e-4 / 448`, up to a power of two 2^-22, in the kernel here and with the model's authors; `1e-4`, so 2^-13, in the one for this GPU
(`sparse_attn_compress_cutedsl.py:81`, `:343`). Of 64 numbers whose largest is below 0.0273 the scales differ. The attention is in `../sm90-v4-flashmla`, the products are in `../sm90-v4-fp8`.

| Entry | What | Launch |
|---|---|---|
| `v4_two_norms_bf16_q1024_kv512` | the norms of the short query and of the row of keys and values | grid (rows, 2), 128 threads |
| `v4_query_and_row_bf16_h64` | each head's query normed and turned, filled up to 64 heads; the row that is key and value turned, rounded and written into its page | grid ceil(rows x 65 / 8), 256 threads; below 1,024 rows, above which vLLM takes a kernel with a block a row |
| `v4_block_list_i32` | this project's: for each row the numbers of the window's rows, or of the entries, that it attends to, how many, and where it keeps an entry of its own | grid (rows), 128 threads |
| `v4_copies_bf16` | this project's: the embedded row as equal copies, for the first layer | grid (rows), 128 threads |
| `v4_block_rows_i32` | this project's: for each token of the drafter's block the rows of the copy below that it attends to, up to 128 in front of the block, from the request's first row on, and the block's own | grid (rows), 128 threads |
| `v4_block_copy_fp8` | this project's: those rows out of the store as they are, 192 places a request, zeros where it has fewer | grid (requests, 6), 128 threads |
| `v4_copies_mean_bf16` | this project's: the mean of a row's copies behind three layers, joined, for the drafter | grid (rows, 3), 128 threads |
| `v4_picked_sum_bf16` | this project's: a row of the drafter's logits, by a table, and what the token before adds to it | grid (rows, 64), 128 threads: any second number gives the same bytes |
| `v4_partial_rows_r4_h1024`, `v4_partial_rows_r128_h512` | a row's values and gates, kept until an entry is made of them | grid (rows), 128 threads |
| `v4_entry_r4_p32_s18688` | the entry of a block of 4 tokens, in the row that ends it, made, normed, turned, rounded and written into its page | grid (rows), 128 threads |
| `v4_entry_sums_r128_s16`, then `v4_entry_store_r128_p1_s640` | the same of a block of 128 tokens in two launches: the sums, 32 of the 512 numbers a program; then the rest. vLLM's own first launch for this GPU takes pages of 8 kept rows alone, ours have 128 | grid (rows x 16), then (rows), 128 threads |
| `v4_index_rows_i32` | this project's: for each row how many blocks of tokens are closed at its position, and the pages of its request, for the index; for all of the pages, or for one GPU's share of them | grid (rows), 128 threads |
| `v4_partial_rows_r4_h256` | the same as the other partial rows, for the index | grid (rows), 128 threads |
| `v4_index_entry_r4_p32_s4224` | the index's entry of a block of 4 tokens: made, normed, turned, all 128 numbers rounded with one scale, which is kept in f32 | grid (rows), 32 threads |
| `v4_chosen_rows_i32` | this project's: the numbers of the chosen entries turned into rows of the pool, -1 for one of no closed block of the row's request | grid (rows), 128 threads |
| `v4_part_entries_f32` | this project's: what one GPU chose among its share of the pages, as numbers of the whole row, and each one's score | grid (rows), 128 threads |
| `v4_last_choice_i32` | this project's: the best 512 of what each GPU chose from its share, the same numbers in the same order on each GPU | grid (rows), 1,024 threads |
| `v4_unpack_pages_i32` | this project's: for a step of prompts, which pages of a store its rows read, request by request | grid 1, 128 threads |
| `v4_unpack_rows_bf16` | this project's: those pages' rows as numbers of 16 bits, for `../sm90-v4-flashmla-prompt` | grid (rows / 16), 128 threads |
| `v4_four_places_i32` | this project's: the list of a block of four rows among the unpacked rows, the window's and every entry's, with a bit for each row that reads a place | grid (rows / 4 + requests), 128 threads |
| `v4_unpacked_from_i32` | this project's: where each request's unpacked entries begin, where an index chose them: all of the request's, or each row's own 512, whichever are fewer | grid 1, 1 thread |
| `v4_unpack_chosen_bf16` | this project's: those entries as numbers of 16 bits | grid (places / 32), 128 threads |
| `v4_four_chosen_i32` | this project's: a block's list over them, the numbers in any order | grid (rows / 4 + pieces x requests), 128 threads |
| `v4_unturn_quant_h8_d512` | the result turned back and rounded to FP8, for the product in groups | grid (rows up to a multiple of 4, 4), 128 threads; up to 508 rows, above which vLLM takes a build with one warp |

`v4_unturn_quant_h8_d512` takes the table of cosines and sines at the row's position and checks no position. Its least scale is `1e-10 / 448`, rounded up to a power of two; the model's authors
stop at `1e-4 / 448` (`std/kernels/contract-parts/src/quant_mx.rs` says what differs by that).

The norms, the turning back and the queries' kernel wait for a launch before them (`gdc_wait`). We start none as a dependent launch: `trust/assumptions/pdl-wait-first.md`.

- `src/vllm034_tree/`: the six files and this project's import shims (`UPSTREAM.toml`). vLLM writes each kernel as a static method of a class; the shim of that class's base gives
  it the module's name `kernel`.
- `src/vllm/`, `src/torch_device/`: the C++ kernel and the two headers that no other set has yet (`src/UPSTREAM.toml`); the links lead to `../sm90-vllm034-moe`.
- `specs/`, `manifests/`: the recipes, and what `tools/kbuild/cuda_rebuild.py --write` wrote. `toolchains.json`: Triton 3.8.0 and nvcc 13.1.80.
