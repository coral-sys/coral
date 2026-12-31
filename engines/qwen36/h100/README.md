# coral-qwen36-h100

## Role
Qwen3.6-35B-A3B, text, on 16-bit weights on one H100, as the one value that the shared boot (`server/startup`) takes. The card is `server/devices/h100`'s.

| Name | GPUs | Served |
| --- | --- | --- |
| `h100-qwen36` (`H100_QWEN36`, `src/qwen36.rs`) | 1 | `SERVED` or `WITHDRAWN` in `cli/src/lib.rs` says it |

On one H100 it has seven classes: a row each of up to 1, 2, 4, 8 and 32 requests, and 32 requests with 512 and with 2,048 rows, where a prompt goes in by pieces. It has 4,736 pages of 64 rows, one request of the whole context beside others, and 113 states of each recurrent layer: one for each request in the block table, and what is left stays at the ends of prompts for later requests with the same beginning.

The model on FP8 weights is `engines/qwen36/h100-fp8`, a crate of its own, since it links another library. What the two have in common is `engines/qwen36/defaults`.

## Trust
Plain Rust, no proof. The verified startup checks the bytes and the plan that it is given.

## Entry points
`H100_QWEN36`
