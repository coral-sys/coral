# coral-qwen36-h100-fp8

## Role
The application `h100-qwen36-fp8` (`H100_QWEN36_FP8`): Qwen3.6-35B-A3B, text, from its published FP8 checkpoint on one H100. `cli/src/lib.rs` says whether `coral serve` serves it (`SERVED`) or did and does not now (`WITHDRAWN`).

And the application `h100-qwen36-fp8-mtp` (`H100_QWEN36_FP8_SPECULATIVE`): the same checkpoint, whose own drafter proposes up to three tokens after each step; up to five of the request's own text go on behind them. The next step verifies them, and a client gets the model's own tokens alone. Its serving root is
the same, and so are its lists; its model's token rule names nine steps a record. Running requests try their draft tokens by themselves, in steps for up to 1, 2, 4, 8, 16, 24 and 32 of them, and beside prompts in steps of 96 to 16,384 rows. It keeps 241 states, of which a step writes one behind each of its rows with a token to verify, and 19,456 pages.
The same place says it of this one. Its page is `docs/guarantee/05k-target-h100-qwen36-fp8-mtp.md`.

The card is `coral-server-device-h100`'s: its driver's list, the CUDA runtime and cuBLASLt.
Its own are the serving root, `engines/qwen36/h100-fp8-session`, which links the library of 8-bit weights, and that root's lists of kernels, products and struct tables.

It is a crate of its own so that no server of a dense model links a quantizer: no other crate of `engines/` may use its roots (`config/layers/900-engines-qwen36-h100-fp8.toml`).

It has the page size and the states of `h100-qwen36`, the server on 16-bit weights, by one definition (`engines/qwen36/defaults`). It has 27,648 pages of 64 rows unless `--pages` says fewer.
It has 12 sizes of a step (a test), five more than the BF16 application `h100-qwen36`: seven with a token of each request, for up to 1, 2, 4, 8, 16, 24 and 32 requests, and five of 512 to 8,192 rows, in which prompts go in by pieces beside the tokens of up to 32 requests.

## How to start it
`coral pin h100-qwen36-fp8 <dir>` once, for the folder of the published checkpoint, then

`coral serve h100-qwen36-fp8 <dir> <address> --host-cache-pages 72000 --host-cache-states 160`

The two options offload idle conversations to host memory, with the recurrent states to continue from. Without them a conversation whose pages were evicted from the GPU is computed again. The host needs 256 GB. At most 64 pages are in flight at once in each direction, unless `--max-copy-pages` says another number.

That its kernels calculate right is tested, on test builds. This server was never started on an H100 as a whole and never timed.
The application's page, `docs/guarantee/05k-target-h100-qwen36-fp8.md`, says both in full.

With speculative decoding the name is `h100-qwen36-fp8-mtp`, for `coral pin` and `coral serve`, with the same options. That server offloads idle conversations without being told, as far as the host has room: 72,000 pages with 1,000 states are 168 GB, and `--host-cache-pages 0` turns it off. What it decides of a step, who is read first and when answers go alone, is in `src/policy.rs`, with what was measured.
Without `--max-copy-pages` the server counts how many pages go at once; with it that number is the limit. It was timed with 64 and with 256, never without. Which number serves requests best is open: more at once costs the thread more, and fewer keep a request waiting longer for its pages. The ten pieces of a page go by one call of the driver, for the start lays the ten stores side by side. As ten calls they took the calling thread of a test program on an H100 13 us a page with 64 pages at once and 37 us with 256; as one call nobody has measured that. In a replay of recorded conversations on a pretend card, 32 users, a token came more slowly without the option (29.5 ms for 23 to 25), before a cure of that count; behind it nobody has asked. Beside draft passes an offload is sized to be over before the next step's tokens are due (`docs/architecture.d/47-host-memory.md`).

## Trust
Plain Rust, no proof. The verified startup checks the bytes and the plan that it is given.

## Entry points
`H100_QWEN36_FP8`, `CARD`, `H100_QWEN36_FP8_SPECULATIVE`, `plans_with`
