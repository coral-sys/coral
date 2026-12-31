# coral-llama31-h100

## Role

Llama 3.1 on the H100: what `coral serve h100` runs on one GPU, and a target for two, which is not served. The crate gives each as one value to the shared startup (`server/startup`): the card (`server/devices/h100`), the model, and what holds
for the two together. The card's driver, files and options are on [the card's page](../../../server/devices/h100/README.md).

| Target | Model | GPUs | Served |
| --- | --- | --- | --- |
| `h100` (`H100`, its settings in `src/llama.rs`) | Llama 3.1 | 1 | yes |
| `h100-two` (`H100_TWO`, `src/two.rs`) | Llama 3.1 | 2 | no: `TWO_STAND_INS` says what is missing |

- **Pages:** 28,672 of 16 rows on the one GPU, 56 GiB. So all requests that run have 458,752 tokens together, and one has at most the model's 131,072. The memory limit of startup has
  room for some 32,000 pages; what is left stays free.
- **Plans:** four: one token each for up to 1, 8 and 32 requests, and 32 requests with 512 rows, where prompts go in. A step takes the smallest with room (a test).
- **Not measured on an H100:** a policy of its own. It reads by arrival, and a plan invocation gets as many prompt tokens as fit.
- **Two H100s:** `H100_TWO` has 4,096 pages a GPU, and takes `--nccl` and `--tuner` for the collective library. Once it is served it is a second number of GPUs of `H100`.
- **Speed against live vLLM:** not measured.

## Trust

Plain Rust, no proof. The verified startup checks the bytes and the plan that it is given.

## Entry points

`H100`, `H100_TWO`, `STAND_INS`, `TWO_STAND_INS`
