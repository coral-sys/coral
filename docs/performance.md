# Performance

The goal is a verified server as fast as production engines.

## The bar

On the same hardware, model and workload, Coral is to serve at or above **1.00x live vLLM** on four metrics:
output tokens per second, time to first token (p50), time per output token (p50 and p90). It is met over the
whole range of loads:

- 1 to 32 users at once;
- short prompts and long ones;
- closed loop (each user asks again when the answer is there) and open loop (requests arrive at their own times).

**An optimization that stops at some number of users, size of step or length of prompt is not finished.**

vLLM is the release 0.34.0, tuned: with the settings and kernels that make it fastest on that card and load, and its prefix cache on.
It is the faster of its attention modes (as deployed, and with its Triton kernels), run live, in the
same job as Coral.

**Most comparisons of main do not meet that last part.** vLLM is played anew only when the project's owner asks: its side is saved runs, on H100s
one start a level of another day and machine. Such a ratio is no verdict, also over 1.

Each target's page tells the ratios, commit, vLLM's version, Coral's prefix cache on or off and whether vLLM played beside it.

Measured on MI210s, both servers on the cards' socket.
*Met*: over 1 on all four metrics in each of six pairs, three judged by a rule fixed before, p90 measured beside them.
Llama's and Gemma's rows of text on two MI210s: recorded coding sessions; the one with pictures: made-up questions; in all three both servers guess tokens. **The others are not against vLLM at its fastest:** answers
are one made-up line repeated, and vLLM's guessing (`ngram`, `suffix`) was off.

| Model, cards, chats at once | The bar |
|---|---|
| Llama 3.1 8B, two MI210s, 1, 3, 8, 12, 24 and 32 | met by all four numbers at the release R4, `840fe636`, where nobody pauses, in 12 of 12 starts, the lowest 1.218, the first token p50 at 32; over saved runs of vLLM. With pauses main at 396f680f was judged faster at each on 29 December, by means ([SPEED.md](../engines/llama31/mi210/SPEED.md#two-mi210s-a-pool-of-467-recorded-requests-30-december-2026)) |
| Llama 3.1 8B, one MI210, 32 | met against the graph sizes that vLLM chooses by itself; p90 1.018. Against its quickest start line it is not shown |
| Llama 3.1 8B, one MI210, 8 | not shown: the time per output token is level, 1.003 at p50, where it did not pass, and 1.004 at p90; the others are over 1 |
| Gemma 3 27B, text, two MI210s, 1, 3, 8, 12, 24 and 32, and 12 with 24 chats | **missed at 24 by the time per output token at p90, 0.77 on two sets of sessions and 0.60 on two others,** at R4; met at the others, at 32 level in that number (0.96 and 1.08 in two looks), and where nobody pauses at all six; over saved runs of vLLM ([SPEED.md](../engines/gemma3/mi210/SPEED.md#the-numbers)) |
| Gemma 3 27B with pictures, two MI210s, 1 to 32 | **missed in the burst of eight questions by the time per output token at p90, 0.93 and 0.98 in two starts,** at R4; met at the other seventeen loads, the lowest number 1.027, on questions whose form helps Coral, over saved runs of vLLM ([SPEED-PICTURES.md](../engines/gemma3/mi210/SPEED-PICTURES.md#the-release-r4-30-december-2026)) |

**Without pauses main passes 6 of 18 H100 levels:** V4 misses to 12 users, DeepSeek-V2-Lite and FP8 from 8 (all misses: `performance-curves.md`).

## How a change is judged

End-to-end A/B pairs on H100 spread by 2 to 6 points, so they cannot resolve a change under 1%. A change
passes when:

- it costs at most 0.5% of step time in the low-noise component measures, per shape class: device step
  time by CUDA events, and host time per step;
- the decode step is no slower than main's;
- end to end stays at or above 1.00x live vLLM on all four metrics, over at least four ABBA pairs (a guard,
  not the decider; by turns with main while vLLM is not played anew).

Cheapest first: host time per step on a CPU, a device microbenchmark, the
component measures, the end-to-end guard (skill `optimize-performance`; an idea first by `perf-trial`).

**A change of which request is read next is asked who waits longer for it,** with and without pauses:
`tests/hardware/bench/repro/lib/harm.py`.
