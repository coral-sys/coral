# Planted kernels for `qualify`, MI210

Kernels that are broken on purpose, one for each fault of memory, of another request's row, of the sampler's cuts and of the angles' rows. `qualify` has to refuse each.

They are the norm `rmsnorm_bf16`, which Gemma 3 is served with on two GPUs, the rows of angles `rope_rows_gather_bf16`, and the sampler `sample_bf16`, which Gemma 3 and
Llama are served with, Llama on one GPU too. In each one line of the source is changed (`patch` in the spec), or it is built under one define. Nothing of the served folder changes, and no plan names them.

| Kernel `rmsnorm_bf16_mut_` | What it does | How it shows |
|---|---|---|
| `row_past_live` | the last row that the launch names also writes the first value of the row after it | a write outside: the launch names the whole class, so this is after it at every number of live rows |
| `adds_into_out` | adds each value to what stands in the output | the result follows what was there before |
| `adds_into_local` | the same with a work group's local memory | the result follows what the launch before left; surely only if that memory is filled |
| `next_request` | each row but the last is the norm of the row after it | a wrong value |
| `next_row_by_zero` | each row but the last adds zero times the row after it | right values until a NaN or an infinity stands there |

| Kernel `sample_bf16_mut_` | What it does | How it shows |
|---|---|---|
| `row_past_live` | the last row that the launch names also writes a word in the row after it | a write outside |
| `adds_into_out` | adds each token to what stands in the output | the token follows what was there before, and is mostly no token at all |
| `next_request` | each row but the last picks from the logits of the row after it | a wrong token |
| `next_row_by_zero` | each row but the last answers "not finite" when the row after it holds a NaN or an infinity | right tokens until one stands there |
| `top_p_dropped` | does not cut by top-p | a token outside top-p |
| `temperature_ignored` | cuts and draws at temperature 1 | a token outside top-p |
| `ties_larger_index` | takes the last of equal scores | a greedy pick that is not the first largest |
| `wrong_key` | draws by another stream: the halves of its key are exchanged | another token than the one that the row's stream was chosen for |

`wrong_key` breaks no word of the contract, which claims nothing of the draw. It breaks a rule of the test (`coral_oracle::near_cut`), by which the check of the values
refuses it.

| Kernel `rope_rows_gather_bf16_mut_` | What it does | How it shows |
|---|---|---|
| `next_row` | the angles' rows of the next position | a wrong value, but for the table's last position |
| `no_repeat` | the second half of a row is not the first once more | a wrong value in the second half |
| `swap` | the cosines for the sines, and the sines for the cosines | a wrong value |

What has to pass beside them: the right norm with fewer live rows than its class, which writes the rows after the live ones, as its contract allows.

`refused_with` in a spec: for the last four samplers, what `qualify` prints among its refusals on an MI210 (for `ties_larger_index` it is the second one). For the rows of
angles, what it is expected to print, by reading; no card has run those yet. For the others, a word for the first refusal on an MI210. The build: `gfx90a_rebuild.py OUT --entries` this folder, with
hipcc 7.1.
