# Scenario 10: draft-model speculative decoding on one H100 (vLLM baseline)

These are the numbers Coral's draft-model speculation has to reach. The headline will be a natural-text run
(`draft_model/natural_trace.py` on a ShareGPT-style chat set, as vLLM's own speculative-decoding numbers are
measured); it runs in the same one-GPU sweep as Coral's first live pair. The table below uses the committed synthetic
workload. Coral has no number here yet: coral-serve has no
draft-model drafter (its first live pair will be Gemma 3 27B with a Gemma 3 4B draft, which this scenario also
configures).

Setup: one H100 80 GB, vLLM 0.34.0. Target Llama-3.1-8B-Instruct (BF16), draft Llama-3.2-1B-Instruct proposing
k = 4 tokens (`--speculative-config {"method": "draft_model", ..., "num_speculative_tokens": 4}`),
`--max-model-len 4096 --max-num-seqs 32`. Workload: scenario `s10-draft-model` (24 synthetic multi-turn sessions, 105
requests, 128 to 256 output tokens, `ignore_eos`), closed loop at c = 1 and c = 16. Greedy is temperature 0; sampled
is temperature 0.7 with seed 1. Acceptance comes from vLLM's `vllm:spec_decode_*` counters around each run: the share
of drafted tokens accepted, and tokens emitted per target pass (accepted per pass plus one).

Command: `VLLM_PY=... TARGET=... DRAFT=... draft_model/run_vllm.sh 0 out/s10`, then the same with `4`.

| Mode | c | Target alone (tok/s) | With draft (tok/s) | Speedup | TPOT p50 alone / with draft (ms) | Acceptance | Tokens per target pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| greedy | 1 | 155.3 | 264.2 | 1.70x | 6.29 / 3.52 | 61.2% | 3.45 |
| greedy | 16 | 1,674.1 | 2,653.2 | 1.58x | 7.20 / 4.14 | 61.2% | 3.45 |
| temperature 0.7 | 1 | 155.3 | 181.7 | 1.17x | 6.34 / 4.84 | 33.7% | 2.35 |
| temperature 0.7 | 16 | 1,663.4 | 2,034.3 | 1.22x | 7.26 / 5.63 | 33.7% | 2.35 |

The synthetic prompts are word lists, so they are harder to predict than natural text: on 64 natural-language math
prompts (not in the repository) the same pair accepted 85.5% greedy and 77.1% at temperature 0.7, with 2.0x to 2.3x
speedups. Compare Coral against this table, which uses the committed workload. vLLM accepts sampled drafts by
rejection sampling. Coral accepts a draft only when it equals the target's own seeded pick, so Coral's acceptance
under sampling depends on the draft sampling with the target's random numbers (coupled drafts).
