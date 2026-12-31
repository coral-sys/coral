# external-composed-engine-run

## Role

The composed engine (`../README.md`) at work on Coral's simulated CPU device: plain Rust, with its scheduler, its card, the two tiny models and the tests.

These crates of Coral's are for tests, or are what a real engine would replace. An author with a card of their own has in their place:

| Crate | What it gives here | What a real author has |
|---|---|---|
| `coral-test-plans` | made-up declarations of kernels, a `config.json`'s reader, a checkpoint in memory, and the tiny model with pages: its plans, weights and reference tokens | the declarations of their card's kernels, and the model's own files |
| `coral-cpu-kernels` | kernels for the simulated CPU, and their catalog | their card's kernels and catalog |
| `coral-simulated-backend`, `coral-simulated-driver` | the simulated device | the backend and the driver of their card |
| `coral-planner-lm` | the plans, which the start checks from scratch | the same, or a planner of their own |
| `coral-policy-prefix-cache` | the cache of equal beginnings | the same, or their own |
| `coral-server-worker` | the `Scheduler` trait, and Coral's scheduler to compare with | the same |

`rwkv7-run` and `mamba2-run`, beside this folder, give the made-up weights and what the references said, compiled in. Nothing is read from a checkout when it runs.

## What the tests show

`tests/requests.rs`, on both models, against the tokens of each model's reference, a 64-bit Python program that knows nothing of Coral:

- six requests, two of them asked while the first runs, end with one request slot in the exact order of the policy. That is neither the order of arrival, nor the last first, nor what one sort at the start gives. The engine names its scheduler in one place (`CHOSEN` in `src/lib.rs`), and the test fails when Coral's `BatchScheduler` is named there: under that one the same requests on the same engine end as they came, which a second test asks for exactly;
- each is given its reference's tokens, with one, two and three request slots, and by `answer_alone`.

`tests/two_by_two.rs`, on a tiny model in Llama's shape that keeps pages, since a cache of equal beginnings shows nothing without them: five requests, of which two share two whole pages, under this engine's scheduler and under Coral's, each with `RadixCache` and with
`NoPrefixes`. All four runs match the reference tokens. This engine's scheduler finishes requests in the same order with either cache because it looks only at a request's length, prompt and answer together. Coral's scheduler also checks the cache when more requests wait than there are slots: with `RadixCache` the second request sharing pages runs right after the first, whereas without a cache requests finish in arrival order. The cache saves the 8 shared tokens under both schedulers (in the scheduler's count and as 8 fewer records).

`tests/refused.rs`: the engine without `SquareReluOp` refuses RWKV-7 with `UnknownId(Op, row, "external.rwkv7/square-relu")`, from `compose`, and with the same in its own words from the start, with no device left open. The whole engine takes the same plans, and
the engine without that operator takes Mamba-2, which does not use it.

`tests/deadline.rs`: a controller of this example's own (`src/deadline.rs`) under Coral's standard engine, with no scheduler: of four asks, the second refused, the nearest deadline runs first, by the labels; each record is found over by a look, and none is waited for; where a look sees nothing, each is waited for in the end.

`tests/own_root.rs`: the model with pages opened by the engine's own serving root (`../src/root.rs`), which names each plugin itself, with the root's cache: five requests are given the reference's tokens, and the cache has the same tokens as under `start`.

## Trust

None: test code outside the claim. What its kernels are declared to be is made up.

## Entry points

`src/main.rs`; `src/scheduler.rs` (`ByLength`), `src/card.rs` (`OneCpu`), `src/config.rs` (`opens`), `src/lib.rs` (`CHOSEN`, `run`, `run_alone`), `src/paged.rs` (`Cache`, `run`: either cache under either scheduler); `tests/requests.rs`, `tests/two_by_two.rs`, `tests/own_root.rs` and `tests/refused.rs`, run by `tools/external_build.sh --test`.
