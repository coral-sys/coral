# coral-deepseek4-h100

## Role
DeepSeek-V4-Flash from its published checkpoint on four H100s, for texts of up to 524,288 tokens. There are two targets:
- `h100-deepseek4-drafts` (`H100_DEEPSEEK4_DRAFTS`) is served by `coral serve`. The model's own drafter proposes up to
  six draft tokens in each plan invocation. Its page is `docs/guarantee/05k-target-h100-deepseek4-drafts.md`.
- `h100-deepseek4` (`H100_DEEPSEEK4`), on which it builds, has no draft tokens and is not served: `STAND_INS` says why.
  `tests/fake-driver/tests/unserved.rs` starts it for tests.

The card is `coral-server-device-h100`'s: its driver's list, the CUDA runtime, cuBLASLt, NCCL and its tuner. This crate has its
own serving root, `engines/deepseek4/h100-session`, that root's lists of kernels, products and struct tables, and every
setting of the target. Who is read next, and which steps the answers sit out, is in `engines/deepseek4/h100-policy`.

Every GPU holds each page of cached rows whole. Beside the pages of its request slots the sliding-window stores have 128 more, 64 in the server with the drafter, in which an idle conversation keeps the end of its sequence. With the drafter a start with all 43 layers plans 73.4 GB on each card, of the 81.6 GB that it may take beside the collective library (read in its plan on pretend cards). The drafter's rows lie in the first sliding-window store, for a pass reads the last 128 alone. A prompt goes in by pieces that end where a page does, of up to 4,096 tokens. The contracts are V4's one list (`vocab_129280`) and the joins of four GPUs, at the sizes of a step for one token each of 1, 8 and 32 requests, and for 128, 512, 1,024, 2,048 and 4,096 rows of prompts.

**Nothing is claimed of what a drafter proposes.** Its plans state no value. The plan verifier checks that, and that they
leave every kept value alone (`coral-plan-dataflow`, `lemma_proposes_no_value`, `proposals_apart`). The model's own pick
judges each draft token. The drafter's attention kernel reads, for each token of a block, also the tokens after it, and
the kernel's contract names them. A node of a graph reads no step after its own, so the drafter's graph names fewer
tokens there and its value is not the kernel's. No statement rests on that value, and the model's own graph has no such
node.

It is a crate of its own so that no server of another model links V4's library: no other target may use its root (`config/layers/900-engines-deepseek4-h100.toml`).

## Trust
Plain Rust, no proof. The verified startup checks the bytes and the plan that it is given.

## Entry points
`H100_DEEPSEEK4`, `STAND_INS`, `GPUS`, `MAX_REQUEST_TOKENS`, `LONGEST`, `PAGE_ROWS`, `PAGES`, `CLASSES`, `H100_DEEPSEEK4_DRAFTS`, `DRAFTS_CLASSES`, `ModelAndDrafter`
