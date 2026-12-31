# Broken H100 kernels for `qualify`

Kernels that are broken on purpose, for the checks of `qualify` on what a launch writes, what it reads of old memory, what it reads of
another request, and whether its numbers are right. Each is a served source with the one change that its spec's `patch` states, or under the one
define that it names, built as `../README.md` says. No object is in git.

The first six are built from the set `sm90-qwen`, but for the write of K and V, which is of `sm90-vllm-cache`.

| Kernel | Its fault | Meant for |
|---|---|---|
| `embed_gather_bf16_mut_row_past_live` | the last row that the launch names also writes the first 8 values of the row after it, so after the class | the check of writes outside |
| `vllm_kv_write_flash_bf16_b512_mut_row_past_live` | a row also writes the first value of the keys' slot after its own, where that slot is in the same page and no row of the launch writes it | the same, right after the live rows |
| `gdn_row_compact_.._mut_scratch_unwritten` | the last 8 values of each row are never copied into the work buffer that the next launch reads | the work buffer filled in two ways |
| `gdn_row_compact_.._mut_next_request` | each row is the next request's, but for the last row of the launch | the values, and the check of neighbours |
| `gdn_row_compact_.._mut_next_row_by_zero` | as if the value of the next row of the launch, times 0, were added | a NaN or an infinity in the neighbour's row, and nothing else |
| `gdn_row_compact_.._mut_next_row_larger` | the larger of its own value and that of the next row of the launch, where that one is finite | the values, and large finite numbers in the neighbour's row |

`gdn_row_compact_bf16_w4096_s12288` is the first of the two launches at the end of a recurrent layer of Qwen3.6 on one H100. Its output is a work
buffer, which the gated norm after it reads. The embedding's output is the model's. Its launch
names all rows of the class, and its contract lets it write them, live or not. So a right embedding writes after the live rows, and the check of
writes outside has to be silent there; only the write of K and V ends at the live rows.

The fault of the K and V write shows in a step where some row has a slot that is not its page's last, and the slot after it is no other row's: one
request whose last new position does not end a page is enough. A step that fills whole pages does not show it.

## The same questions in one start of Llama

These three stand beside those below, so that one start of Llama asks a broken kernel of each check that can have one. The graph check has none: it holds a captured graph against the
launches of the same kernel, so a broken one stands on both sides, and the check's own planted faults are what tests it.

| Kernel | Set | Its fault | Meant for |
|---|---|---|---|
| `sample_bf16_mut_row_past_live` | `sm90-sampler` | the last row that the launch names also writes a word in the row after it | the check of writes outside |
| `sample_bf16_mut_next_row_by_zero` | `sm90-sampler` | each row but the last answers "not finite" when the row after it holds a NaN or an infinity | the check of neighbours |
| `rope_rows_gather_bf16_mut_by_the_tokens` | `sm90-qwen` | a row whose token is 1 gets the angles of the position before its own | the tables that no launch is given |

The last one reads the tokens' table, which its contract does not give it: in the step of 32 requests and 512 rows it ends where the positions' table begins. A step
without a token 1 shows nothing of it; the memory check lays 0 and 1 in turns there.

## Wrong numbers

The check of the values has to refuse each. All of them are launched by the plan of Llama for 32 requests and 512 rows. `refused_with` in a
spec is what `qualify` is expected to print among its refusals, by reading; no card has run it yet.

| Kernel | Set | Its fault |
|---|---|---|
| `fa3_fwd_hd128_bf16_paged_causal_m64_mut_scale_lost` | `sm90-fa3` | the attention weighs every tile of keys but the last without the softmax's scale. The kernel that plans its work runs before it, the right one |
| `ind_2069f144_mut_gate_and_value_exchanged` | `sm90-ind-llama`, with `--triton` | the gated activation takes the gate for the value and the value for the gate |
| `sample_bf16_mut_top_p_dropped` | `sm90-sampler` | the sampler does not cut by top-p |
| `sample_bf16_mut_temperature_ignored` | the same | it cuts and draws at temperature 1 |
| `sample_bf16_mut_ties_larger_index` | the same | of equal scores it takes the last |
| `sample_bf16_mut_wrong_key` | the same | it draws by another stream: the halves of its key are exchanged |
| `ind_86034d73_sm90_mut_lane_lost`, `ind_5727e995_sm90_mut_lane_lost` | `sm90-ind-llama`, with `--triton` | the norm, and the add and norm: the sum of squares misses the last 16 of the 4,096 values, what one thread sums |
| `rope_rows_gather_bf16_mut_next_row` | `sm90-qwen` | the angles' rows of the next position |
| `rope_rows_gather_bf16_mut_no_repeat` | the same | the second half of a row is not the first once more |
| `rope_rows_gather_bf16_mut_swap` | the same | the cosines for the sines, and the sines for the cosines |

Of Qwen3.6 on FP8 weights, in a step of 96 rows or more:

| Kernel | Set | Its fault |
|---|---|---|
| `vllm034_silu_mul_fp8_bf16_g128_mut_least_of_a_row` | `sm90-vllm034-silu-fp8` | the rounding between the two products of an expert has the least magnitude of a row's rounding, 1e-10 for 1/512. Only the inputs with one number under 1/512 show it (`coral_oracle`, `inputs/small_group.rs`) |
| `experts_up_fp8_h2048_i512_t128_mut_least_of_a_row` | `sm90-moe-fp8` | the same fault in our own kernel for gate, up and their rounding (8,192 rows and more) |

A lost lane shows only where its values are a large part of the sum: in the norm's rows with a large number in one run of eight out of 64 (`coral_oracle`,
`inputs/norms.rs`), of which two have one in the last 16 values. Without it the scale is 7 % too large there, and about 1 % is allowed.

`wrong_key` breaks no word of the contract, which claims nothing of the draw: any token that the cuts allow meets it. It breaks a rule of the test: in some rows
the stream is chosen so that the served sampler draws one known token (`coral_oracle::near_cut`), and another one is refused there.

The attention takes a struct, whose table of fields is in `structs/`. A run needs it beside the manifest, as `<entry>.fields`.
