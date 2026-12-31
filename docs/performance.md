# Performance

Coral aims to match or exceed **1.00x live tuned vLLM 0.34.0** across the full range of serving loads. This page reports the performance bar, release R4 (`840fe636`) verdicts on AMD MI210s, and how changes are judged; [performance-curves.md](performance-curves.md) holds the full 1-to-32-user sweep tables from the 29 December 2026 build (and subsequent `main` runs on 30 December, including H100).

At release R4 (`840fe636`), Llama 3.1 8B on 2x MI210 meets the bar on all six concurrency levels where nobody pauses (12 of 12 starts, against saved vLLM runs). Gemma 3 27B text misses TPOT p90 at 24 users on recorded sessions (0.77 on two session sets, 0.60 on two others) while passing where nobody pauses. Gemma 3 27B with images passed all six levels on the 29 December build, and at R4 misses 1 of 18 loads (a burst of 8 requests on TPOT p90: 0.93 and 0.98 in two starts). On H100s, `main` without pauses passes 6 of 18 levels against saved vLLM runs from another day and machine.

*(Commits named on this page and in [performance-curves.md](performance-curves.md) are commits of the private development repository.)*

## The bar

On the same hardware, model, and workload, Coral is to serve at or above **1.00x live vLLM** on four metrics: output tokens per second, time to first token (p50), and time per output token (p50 and p90). It is met over the whole range of loads:

- 1 to 32 users at once;
- short prompts and long ones;
- closed loop (each user asks again when the answer is there) and open loop (requests arrive at their own times).

**An optimization that stops at some number of users, size of step, or length of prompt is not finished.**

vLLM is release 0.34.0, tuned: with the settings and kernels that make it fastest on that card and load, and its prefix cache on. It is the faster of its attention modes (as deployed, and with its Triton kernels), run live, in the same job as Coral.

**Most comparisons of `main` do not meet that last part.** Most `main` numbers compare against saved vLLM runs (on H100s, one start per level from another day and another machine). Such a ratio is not a verdict under the bar, even when over 1.00.

Each target's guarantee page states the ratios, commit, vLLM version, whether Coral's prefix cache was on or off, and whether vLLM ran live beside it.

## MI210 status at release R4

Measured on MI210s, both servers on the GPUs' CPU socket. *Met*: over 1.00 on all four metrics in each of six pairs, three judged by a rule fixed before, p90 measured beside them. Llama's and Gemma's text rows on two MI210s use recorded coding sessions; the one with images uses synthetic questions; in all three, both servers use speculative decoding (draft tokens). **The single-GPU rows are not against vLLM at its fastest:** answers are one repeated synthetic line, and vLLM's speculative decoding (`ngram`, `suffix`) was off.

| Model, cards, chats at once | The bar |
| --- | --- |
| Llama 3.1 8B, two MI210s, 1, 3, 8, 12, 24 and 32 | met by all four numbers at release R4 (`840fe636`), where nobody pauses, in 12 of 12 starts, the lowest 1.218 (first token p50 at 32); over saved runs of vLLM. With pauses, `main` at `396f680f` was judged faster at each on 29 December by means ([SPEED.md](../engines/llama31/mi210/SPEED.md#two-mi210s-a-pool-of-467-recorded-requests-30-december-2026)). |
| Llama 3.1 8B, one MI210, 32 | met against the graph sizes that vLLM chooses by itself; p90 1.018. Against its quickest start line it is not shown. |
| Llama 3.1 8B, one MI210, 8 | not shown: time per output token is level (1.003 at p50, where it did not pass, and 1.004 at p90); the other metrics are over 1.00. |
| Gemma 3 27B, text, two MI210s, 1, 3, 8, 12, 24 and 32, and 12 with 24 chats | **missed at 24 by time per output token at p90: 0.77 on two sets of sessions and 0.60 on two others** at R4; met at the others, at 32 level in that number (0.96 and 1.08 in two looks), and where nobody pauses at all six; over saved runs of vLLM ([SPEED.md](../engines/gemma3/mi210/SPEED.md#the-numbers)). |
| Gemma 3 27B with images, two MI210s, 1 to 32 | **missed in the burst of eight questions by time per output token at p90: 0.93 and 0.98 in two starts** at R4; met at the other seventeen loads (lowest number 1.027), on questions whose form helps Coral, over saved runs of vLLM ([SPEED-PICTURES.md](../engines/gemma3/mi210/SPEED-PICTURES.md#the-release-r4-30-december-2026)). |

**Without pauses `main` passes 6 of 18 H100 levels:** DeepSeek-V4-Flash misses to 12 users, DeepSeek-V2-Lite and Qwen3.6 FP8 from 8. All misses and full 1-to-32-user tables stand in [performance-curves.md](performance-curves.md).

## How a change is judged

End-to-end A/B pairs on H100 spread by 2 to 6 percentage points, so they cannot resolve a change under 1%. A change passes when:

- it costs at most 0.5% of step time in low-noise component measures, per shape class: device step time by CUDA events, and host time per step;
- the decode step is no slower than `main`;
- end to end stays at or above 1.00x live vLLM on all four metrics, over at least four ABBA pairs (a guard, not the decider; run by turns with `main` while vLLM is not run anew).

Run the cheapest checks first: host time per step on CPU, a device microbenchmark, component measures, then the end-to-end guard.

**A change to request scheduling order must check who waits longer for it,** with and without pauses, using `tests/hardware/bench/repro/lib/harm.py`.
