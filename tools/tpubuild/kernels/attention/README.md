# Attention over pages

`attend_paged_read` answers each row's query from the kept keys and values of its request, up to the row's own position. It stores nothing: a step writes its keys and values first and then makes this call.

`attend_paged` stores the step's keys and values too and gives the pool back in its own place: upstream's kernel in its own mode. It finds the place of a row from its request's list, length and first row, and a row or a request without the other stores nothing. No request of a step may write a position that another one's list holds up to its length. Three programs of `tpu-v6e` take it; all others store first.

- **Start at** `kernel.py`: what Coral puts around upstream's kernel (`ragged_paged_attention/v3` of tpu-inference, word for word below `kernels/upstream`). The pool is `ui16` and is cast to `bf16` only inside the kernel, since a chip changes bits of a `bf16` array that nobody wrote. `pins.py` has the sizes of Llama 3.1 8B and Qwen 3.6, `twin.py` the same in plain JAX.
- **Against the twin** (`cases.py` derives the limits): on the CPU in `tools/tpubuild/tests/test_attention.py`, with planted faults, and on one v5e chip in `on_chip.py`, where the kernel was at most 0.031 away. Most of that is upstream's rounding of a row's summed weights to `bf16`.
- **Copies:** `tools/tpubuild/tests/test_attention_texts.py` compiles the pinned texts; none makes a second pool, and two forms that do are found.
- **The kernel that stores:** `tools/tpubuild/tests/test_attention_store.py` asks its answers and every bit of the pool on the CPU, with a length that is wrong by one planted, a page that two requests share, and a sick request.
- **Store, then read, in one program:** `stored_first.py` on one chip, 14 of 14 steps right and 6 of 6 planted faults seen; `tools/tpubuild/tests/test_attention_program.py` on the CPU, with the twin in the kernel's place.
- **For v6e** a text declares 16 MiB of the chip's 128 MiB of fast memory.
- **Sick requests:** NaN, infinities or the largest numbers in one request change no bit of another. Inside one prompt, a later row's NaN reaches earlier rows of the same block of queries.
- **Time** on one v5e chip, 32 requests running, 100 to 2,000 tokens long (`times.py`): 35 us a call for Llama, 57 us for Qwen; with upstream's own block sizes 80 and 123 us.
- **Qwen's whole attention on each chip** is two calls, one for each key head with a pool of its own (`h8g1` in `pins.py`). `whole.py` times them against one chip's part of today.

## Two key heads, a divisor and a window (Gemma 3 27B on eight chips)

`pins.py`, list `GEMMA`: 4 query heads over 2 key heads of 128, scores divided by the root of 168, 64 requests at once and 32 in a step of 32 rows; the whole text (1,024 pages a request, 11,264 in the pool) and a window of 1,024 (32 and 1,408), each for steps of 32 to 1,024 rows: 12 texts, **for v6e alone**.

- **Constants of a pinned text:** `score_scale_squared` 1/168, `window` (0: the whole text) and `keys_before_values` 1. With two key heads the shape of the pool is the same in both orders, so a caller has to ask for the last one.
- **The window** is upstream's own word: a row sees its last 1,024 positions, itself among them. `lens` counts the positions on the pages that a request still lists.
- **The pool has both keys, then both values.** Upstream looks for a key and its value in one 32-bit word. `_Paired` in `kernel.py` stands before the buffer in the chip's fast memory and puts them together after the load; upstream's file is as published, the pool is not copied, and nothing is new in the large memory. **Cost:** each head loads the words of both, so 2 loads from fast memory in the place of 1, and 3 operations on bits, for each 8 positions of a head. What is fetched from the large memory is the same.
- **Eight more texts store as well**, list `GEMMA_STORES`: the steps with prompts, 128 to 1,024 rows, of both stores. A request may have at most as many rows in a step as the window: the kernel would leave the first of more unstored, without a word.
- **Which of them the emitter believes,** with the window and the divisor of each: `std/lowerings/stablehlo/src/calls/believed/sighted.rs`. What would have to be believed of the four texts for steps that hold a picture is written in `grouped.rs` beside it. It is not in force, and the proved check refuses a unit that calls one. `tools/tpubuild/tests/test_windowed_list.py` makes each listed text again with those two numbers.
- **Tested** in `tools/tpubuild/tests/test_attention_two_heads.py`: against the twin, and bit for bit against the same kernel over upstream's order. `gemma.py` asks the same of a v6e chip, with the time of a call beside upstream's order. What ran on one, and what did not, stands on [the target's page](../../../../docs/guarantee/05k-target-tpu-gemma3.md).

### On v6e

- **Positions** are compared in 16 bits where a request's table has at most 32,767 of them, else in 32. The window's has 4,096, and no sum there reaches 7,168; the whole text's has 131,072 and is compared in 32. A test holds both.
- **Block sizes** by upstream's formula are those of v5e. The 2,048 positions at once for requests of one row were faster than the formula's on a v5e chip; on v6e that is not measured, and `gemma.py` times both for 32 rows.
- **The page lists** of 64 requests and 1,024 pages are 256 KiB of the chip's memory for scalars; the compiler takes them.
- **Fast memory.** Each call declares 16 of the chip's 128 MiB. The compiled call has a region of just that size, and the compiler refuses a kernel that needs more. A kernel that declares nothing gets 32 MiB on v6e (libtpu 0.0.55). "Needs" is the smallest limit, in steps of 1/16 MiB, under which a text compiles; it is about twice the buffers, since the compiler lays its own values beside them.

| Text | Needs, MiB |
| --- | --- |
| whole text, 32 to 512 rows | 8.06 |
| window, 32 to 512 rows | 8.00 |
| both, 1,024 rows | 11.19 |

### Every buffer that a transfer fills or empties

Read in upstream's `kernel.py` as Coral calls it, with `update_kv_cache=False`. Each has two slots that are used in turn. "Started" is a transfer that the kernel does not wait for at once.

| Buffer | Started | Waited for | Before its slot is filled again |
| --- | --- | --- | --- |
| Queries, `bq_x2_ref` | the load of block t + 1, at the beginning of block t (`prefetch_next_bq`) | `wait_cur_bq`, before the first use of block t + 1 | block t + 1 takes the slot of t - 1, whose computation has ended. Nothing is stored from it |
| Keys and values, `bkv_x2_ref` | the load of block t + 1, one transfer a page, at the beginning of block t (`prefetch_next_bkv`) | `wait_fetch_bkv`, before `load_bkv` reads it | as above. Nothing is stored from it: with `update_kv_cache=False` no store is ever started, and `wait_update_kv_cache` finds none |
| Answers, `bo_x2_ref` | **the store of block t (`start_send_bo`), the only store of the kernel** | `wait_send_bo` of the same slot, before `strided_store` writes block t + 2 into it; the last two in `epilogue` | that wait stands directly before the only line that writes the slot |

- **The wait is for the whole load.** Load and wait reckon the same number of positions from the same request and block: the pages' parts add up to `min(positions left, block)`, and that is what is waited for.
- **The window changes which blocks are loaded, not the order.** The block that is started ahead and the one that the loop begins at come from one formula, `max(first position of the block of queries - window, 0) // block`, in the same block of queries, in the next one and in the next request. So no block is waited for that was not started. A block of queries always has at least one block of positions, since a row sees itself.
- **The first pass and the second** (requests of one row, all others) are two calls. Each begins with its own marks (-1: nothing under way) and ends with `epilogue`.
- **Answers take the place of the queries** in the large memory. The store of block t writes the rows of block t alone, which were loaded and waited for before; the load under way is of later rows.
- **`_Paired` moves nothing.** It hands the transfers the buffer itself, reads only in `load_bkv`, behind the wait, and never writes.
- **A block that is not full is waited for as a full one.** The kernel takes one request at a time, so no block holds rows of two requests. A prompt whose rows end inside a block of queries loads, waits for and stores those rows alone (`sz` in `_fetch_bq` and `_send_bo`), the wait with the same number as the start. Requests without a row go behind the others and are in no block.
- **At these sizes:** requests of one row are blocks of 1 row and 2,048 positions, 16 transfers a block; the others half the step's rows and 1,024 positions, 8 transfers. With the window a request of one row lists at most 1,151 positions, one block, and a prompt of 1,024 rows at most 2,174, three blocks.

`_transfers_in_time` in `tpubuild/lower.py` stays on for these texts. It refuses any transfer into the pool; that a wait stands before a slot of this kernel is filled again it does not judge, so for that there are this reading, `tpubuild/transfers.py` and the repeated calls.
**Not shown by reading:** what the chip does in the merged program. That needs the repeated steps of `tools/tpubuild/README.md`.
