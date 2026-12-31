# Speed at 1 to 32 active users

Coral beside vLLM 0.34.0, run by turns on MI210s on 29 December 2026: Llama 3.1 8B and Gemma 3 27B on the same recorded coding-agent sessions, and Gemma 3 27B with an image in each request, plus `main` runs on 30 December 2026 (including H100s against saved vLLM runs). This is a measurement sweep and not a verdict by [the bar](#the-bar): no level is left out or rerun for its number.

*(Commits named on this page are commits of the private development repository.)*

## The bar

On the same hardware, model, and workload, Coral is to serve at or above **1.00x live tuned vLLM 0.34.0** on four metrics: output tokens per second, time to first token (p50), and time per output token (p50 and p90). The bar counts as met only over the whole range of loads: 1 to 32 concurrent users, short and long prompts, closed loop (each user waits for the answer before asking again), and open loop (requests arrive at their own times).

"Tuned" means vLLM 0.34.0 with the settings and kernels that make it fastest on that card and load, its prefix cache on, the faster of its attention modes (as deployed, and with its Triton kernels), run live in the same job as Coral. Most numbers for `main` compare against saved runs of vLLM (on H100s, one start per level from another day and machine); a ratio over saved runs is not a verdict under the bar, even when over 1.00.

## What it shows

- **By the four metrics of [the bar](#the-bar), 15 of 18 MI210 levels pass in both starts of the 29 December release.** Missed: Llama's median first token at 32 users (0.476 and 0.491 of vLLM's speed) and in one start at 24 (0.960); Gemma's median time per token at 12 users in one start (0.993). **`main` since then passes for Llama at all six levels** ([both rows](#the-four-metrics-on-recorded-sessions)). vLLM's side is both of its starts together; how far they lie apart stands in the tables.
- **Work per GPU** (output tokens per second while all users are busy): Coral does 1.55 to 1.64 times vLLM's with Llama and 1.15 to 1.35 times with Gemma over the six levels. **Speed for one user** at the same number of users: 1.36 to 2.12 and 1.16 to 1.47 times.
- **Coral is behind in time to first token** at 32 users of Llama (6.07 s vs 4.56 s mean; 3.15 s vs 1.52 s median) and at 24 users of Gemma (12.85 s vs 12.55 s mean).
- **Why the first token is late there:** Coral reads prompts in arrival order, whereas vLLM lets requests with less new text go first. So at 32 users of Llama vLLM's median first token comes sooner, while Coral's whole answers finish sooner: 15.8 s vs 25.0 s mean. Reading shortest prompts first was tried in Coral on other text and not taken: median first token came sooner where many wait, whole answers did not improve in the mean, and the longest wait grew.
- **`main`'s Llama reads longer steps now,** 4,864 prompt tokens in place of 2,432 while at least 4,400 wait. That was chosen after these curves were measured, so the tables below stay as the 29 December release. On this load (two starts per side), it brought mean first token at 24 and 32 users from 3.41 and 5.56 s to 2.39 and 3.70 s (vLLM: 3.52 and 4.56 s). It is a trade-off: whole answers took 11.50 and 14.76 s vs 11.44 and 14.85 without it, speed for one user fell from 10.45 and 8.79 to 9.02 and 7.56 tokens/s (vLLM 5.49 and 4.02), and work per GPU went from 87.7 and 86.6 to 84.9 and 88.1 output tokens/s (vLLM 53.0 and 51.7). Its answers at these two levels were scored as below: none of 14,664 tokens is more than 0.25 nats below the reference's best ([all six levels](../engines/llama31/mi210/README.md)).
- **With images,** Coral does 1.07 to 1.32 times vLLM's work per GPU and 1.06 to 1.33 times its speed for one user; its lead is smallest at 32 users. Coral is behind in p99 time per token at 32 users (189 ms vs 137 ms) and p99 whole answer at 24 users (17.25 s vs 16.16 s). One hundredth of this load's 192 requests is two requests.
- **No difference in accuracy** was found between the servers' answers. With images both lie farther from the reference model than with text: 2.1 (Coral) and 2.6 (vLLM) tokens per 1,000 are more than 1 nat below its best, with text none. With an image the model is sensitive to rounding: its authors' own code in 16 bits, as servers compute, moves a token's score by up to 4.4 nats and has 89 such tokens where 32-bit has 70. Not every far token of a server is shown to be rounding.
- The coding sessions are mostly prompts: 40 to 46 computed prompt tokens for each output token. They say little about loads with long answers.

## The four metrics on recorded sessions

Coral over vLLM 0.34.0 at 1, 3, 8, 12, 24, and 32 users who never pause: 467 requests of recorded coding sessions per level, and 192 synthetic questions with images. A level passes when all four metrics are 1.00 or more in every start.
**On H100s `main` passes 6 of 18 levels; on MI210s the 29 December release passes 15 of 18.**

| Model, cards, which build | Missed: metric, over vLLM's, at so many users | Levels that pass |
| --- | --- | --- |
| DeepSeek-V4-Flash, four H100s: `main`, one start, two at 3 users (`guarantee/05k-target-h100-deepseek4-drafts.md`) | time a token p50 0.995 at 1, 0.972 and 0.952 at 3, 0.917 at 8, 0.973 at 12; time a token p90 0.937 at 1, 0.998 and 0.923 at 3 | 2 of 6: 24, 32 |
| DeepSeek-V2-Lite, one H100: `main`, two starts (`guarantee/05k-target-h100-deepseek-v2.md`) | time a token p50 0.963 and 0.997 at 8, 0.927 and 0.945 at 12, 0.981 and 0.935 at 24, 0.971 and 0.989 at 32; time a token p90 0.964 at 8, 0.996 at 32; tokens a second 0.985 and 0.986 at 12, 0.966 and 0.983 at 24; first token p50 0.949 at 24, 0.989 at 32 | 2 of 6: 1, 3 |
| Qwen3.6 35B-A3B FP8, one H100: `main`, two starts (`guarantee/05k-target-h100-qwen36-fp8-mtp.md`) | first token p50 0.821 and 0.824 at 8, 0.444 and 0.427 at 12, 0.356 and 0.376 at 24, 0.450 and 0.420 at 32 | 2 of 6: 1, 3 |
| Llama 3.1 8B, two MI210s: the release of 29 December, two starts | first token p50 0.960 at 24, 0.476 and 0.491 at 32 | 4 of 6: 1, 3, 8, 12 |
| **the same, `main` since:** 30 December, 4 starts at 1, 3 and 32 users, 2 at 8, 12 and 24; 32 users with a build some hours older | nothing; the lowest of the four 1.251 at 1, 1.521 at 3, 1.527 at 8, 1.473 at 12, 1.602 at 24, 1.355 at 32 | 6 of 6: 1, 3, 8, 12, 24, 32 |
| Gemma 3 27B, text, two MI210s: the release of 29 December, two starts | time a token p50 0.993 at 12 | 5 of 6: 1, 3, 8, 24, 32 |
| **the same, `main` since:** 30 December, 9 starts at 24 users, 6 at 32 | time a token p50 0.982 at 32 in one of 6; at 24 the lowest of the four 1.120 | 1 of 2 run: 24. 1, 3, 8 and 12 were not run |
| Gemma 3 27B, an image per question, two MI210s: the release of 29 December, two starts | nothing | 6 of 6: 1, 3, 8, 12, 24, 32 |

- **On H100s,** `main` is that of 30 December 2026, beside one saved start of vLLM per level from another day and machine: a miss or pass by 2 or 3% says nothing certain.
- **On MI210s,** the release is the build of these curves, and vLLM ran by turns with it (two starts per level taken together). `main` since stands beside those same two saved starts of vLLM, not run anew. Llama's first token at 24 and 32 users is from the longer reading step above.
- **How the four metrics are computed** (matching vLLM's own benchmark): output tokens per second over the whole level; time per output token of each request from its first packet to its last divided by its tokens minus one; p50 and p90 are percentiles with linear interpolation (as `numpy`). The time after the first packet alone, which leaves that packet's own tokens out, is reported beside a table where it differs by over 1%, and judges nothing.
- `tests/hardware/bench/repro/lib/score.py` reads all four out of a run and reports pass or miss; `second_score.py` recomputes each number independently.

## On H100s, against saved runs of vLLM

On H100s `main` at `985e0e1b` ran six levels of 467 recorded requests on 30 December 2026, with users who never pause. **None of the three was judged by [the bar](#the-bar):** vLLM's side is one saved start per level from the day before on another machine with the same GPU type and driver, so nothing shows what the machine or the hour did to one side alone, nor how far vLLM's own starts vary; and open loop was not run. What would be compared was fixed before the first request, by the sums of the times.

**Read by the bar's four metrics afterwards, 6 of these 18 levels pass in every start:** FP8 and DeepSeek-V2-Lite at 1 and 3 users, V4 at 24 and 32. FP8 misses on median first token alone, V4 and DeepSeek-V2-Lite above all on median time per token ([every miss](#the-four-metrics-on-recorded-sessions); full tables stand on the three target pages named below).

By the sums, vLLM's seconds divided by Coral's, so over 1.00 Coral is faster:

| Model, cards, Coral's starts a level | Behind vLLM | Ahead |
| --- | --- | --- |
| Qwen3.6 35B-A3B FP8, one H100, two (`guarantee/05k-target-h100-qwen36-fp8-mtp.md`) | first token from 8 users on: 0.74 at 8, 0.43 to 0.49 at 12, 24 and 32, where one waited up to 31 s vs vLLM's 3.3; at 3 users 0.98 | whole answer at all six levels, 1.20 to 1.28; time a token, 1.26 to 2.17 |
| DeepSeek-V2-Lite, one H100, two (`guarantee/05k-target-h100-deepseek-v2.md`) | time a token at 12 users, 0.98; longest wait for a first token from 8 users on. At 24 and 32 users the servers are level | everything at 1 and 3 users, 1.14 to 1.23; first token at 8 and 12 users, 1.17 and 1.31 |
| DeepSeek-V4-Flash, four H100s, one, at 3 users two (`guarantee/05k-target-h100-deepseek4-drafts.md`) | time a token at 3 users, 0.97 in both starts, and at 1 user 0.99; longest wait for a first token at 8, 24 and 32 users | whole answer, 1.03 to 1.07, and first token, 1.03 to 1.18, at all six levels |

## How it was measured

- **The load.** N users share one pool of 100 sessions with 467 requests. Each user runs a session whole, sending the next request the moment the previous answer ends, then takes another. Every level runs every request, and both servers read the same prompts. [The harness](../tests/hardware/bench/repro/README.md) says where the sessions come from and how to run them again.
- **The load with images.** 96 sessions of two independent requests, 192 images drawn by a script: each has a number on a sign, paired with a SQuAD 1.1 passage and a question or task. Each runs until the model ends it. Both servers name the sign's number in 93 of 100 answers at each level.
- **One user:** tokens after an answer's first packet divided by the seconds they took. **Per GPU:** output tokens produced while all users were busy; computed prompt tokens are over the whole level.
- **An answer** ends where the model ends it, or at the recorded length, where the client closes it. Both servers' answers have about the same length. Of Llama's tokens, 3 to 5% stand in one or two repetitive answers per start on both sides.
- **The answers were scored** against the reference model, in 64 bits for text and 32 bits for images: the same 40 requests per level, chosen without regard to any answer, of each server's first start. The other requests and second starts were not scored. With images, a control was scored too (Coral's answers beside mismatched images), and it failed as required. Six repetitive Llama answers from Coral are included, hence its larger scored token count.
- **Each start is a fresh server,** two per side at every level, with interleaved order. Llama's servers and image servers ran concurrently on two halves of one machine; Gemma's text servers ran one after the other.
- **vLLM's settings** are the best found for these loads. One alternative line was tried on the coding sessions for each model (one start each, none on images). Llama: same work per GPU at 8 and 32 users, 6% more speed for one user at 32 users and first token 22% later. Gemma without host-memory offload: 5% less per GPU at 8 users; at 32 users it had answered 289 of 467 requests after 41 minutes (vs 15 minutes for the whole level with offload) and was stopped. Other differences stand in the deployment files ([Llama](../tests/hardware/bench/repro/deployments/mi210-llama31-8b.json), [Gemma](../tests/hardware/bench/repro/deployments/mi210-gemma3-27b-text.json), [Gemma with images](../tests/hardware/bench/repro/deployments/mi210-gemma3-27b-images.json)).

**The build.** Coral was the served build of `main` of midday, 29 December 2026, Pacific time. `main` has changed since: its Llama reads the longer steps described above. The coding sessions were played by the harness's client and the pictures by the harness whole, both of that afternoon. Each side's start line stands in its script of [the harness](../tests/hardware/bench/repro/README.md#the-files), which pins vLLM's by checksum. Two programs that share no code read the numbers out of each start's own records. The tables are the output of `plot_grid.py --md`. No image is kept here: `python3 tests/hardware/bench/repro/lib/plot_grid.py OUT` draws the curves from a run's folder.

## Gemma 3 27B Instruct, pictures, 2 MI210s

Mean of 2 starts a side. The servers compute 3.7 to 3.8 prompt tokens for one answer token. Coral is behind in: 99th of 100 times a token at 32 users (189 ms for 137 ms); 99th of 100 whole answers at 24 users (17.25 s for 16.16 s). Answers scored against the reference model, 28,452 tokens of Coral and 28,356 of vLLM: no difference between the servers was found. Tokens over 1 nat under its best: 61 and 74; the furthest 3.23 and 7.25. vLLM 0.34.0.

| Server | users | tokens/s, one user | lowest to highest start | answer tokens/s per GPU | lowest to highest start | computed prompt tokens/s per GPU | first token, s, mean | median | 99th of 100 | time a token, ms, 99th of 100 | whole answer, s, mean | 99th of 100 | answer tokens | answers that ended before the recorded length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coral, verified | 1 | 48.6 | 48.5 to 48.8 | 22.5 | 22.4 to 22.6 | 85 | 0.21 | 0.22 | 0.27 | 27 | 2.56 | 5.33 | 22,096 | 192 of 192 |
| Coral, verified | 3 | 40.5 | 40.5 to 40.5 | 56.3 | 56.3 to 56.3 | 210 | 0.24 | 0.24 | 0.43 | 33 | 3.07 | 6.37 | 22,166 | 192 of 192 |
| Coral, verified | 8 | 29.8 | 29.6 to 29.9 | 110.7 | 110.0 to 111.5 | 405 | 0.27 | 0.24 | 0.55 | 50 | 4.10 | 8.91 | 22,096 | 192 of 192 |
| Coral, verified | 12 | 25.0 | 24.8 to 25.1 | 140.3 | 139.3 to 141.2 | 498 | 0.27 | 0.24 | 0.57 | 66 | 4.86 | 10.60 | 22,202 | 192 of 192 |
| Coral, verified | 24 | 16.3 | 16.2 to 16.5 | 181.0 | 179.1 to 182.9 | 628 | 0.32 | 0.25 | 0.68 | 133 | 7.33 | 17.25 | 22,190 | 192 of 192 |
| Coral, verified | 32 | 13.6 | 13.4 to 13.8 | 198.6 | 197.1 to 200.1 | 674 | 0.34 | 0.26 | 0.93 | 189 | 8.74 | 18.93 | 22,167 | 192 of 192 |
| vLLM | 1 | 36.4 | 35.9 to 37.0 | 17.1 | 16.9 to 17.3 | 64 | 0.24 | 0.23 | 0.28 | 28 | 3.39 | 6.56 | 22,223 | 192 of 192 |
| vLLM | 3 | 30.7 | 30.7 to 30.8 | 42.9 | 42.8 to 43.0 | 160 | 0.30 | 0.29 | 0.49 | 45 | 4.01 | 7.82 | 22,077 | 192 of 192 |
| vLLM | 8 | 24.9 | 24.8 to 25.0 | 93.1 | 92.6 to 93.6 | 339 | 0.33 | 0.30 | 0.56 | 53 | 4.91 | 9.89 | 22,086 | 192 of 192 |
| vLLM | 12 | 21.3 | 21.3 to 21.3 | 119.2 | 119.2 to 119.2 | 419 | 0.36 | 0.31 | 0.62 | 66 | 5.74 | 11.46 | 22,199 | 192 of 192 |
| vLLM | 24 | 14.7 | 14.7 to 14.8 | 162.6 | 162.5 to 162.7 | 556 | 0.45 | 0.47 | 0.93 | 135 | 8.18 | 16.16 | 22,051 | 192 of 192 |
| vLLM | 32 | 12.8 | 12.8 to 12.9 | 186.2 | 185.2 to 187.1 | 622 | 0.52 | 0.50 | 1.00 | 137 | 9.43 | 19.07 | 22,098 | 192 of 192 |

[The bar](#the-bar), each metric over vLLM's, 1.00 or more: **6 of 6 levels pass in every start.** No metric is missed.

| Users | the bar | tokens a second | first token p50 | time a token p50 | time a token p90 | vLLM: starts; tokens a second; first token p50, s; time a token p50 and p90, ms |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | passes | 1.322, 1.311 | 1.085, 1.062 | 1.362, 1.352 | 1.132, 1.123 | 2; 33.7 to 34.6; 0.232 to 0.232; 27.0 to 27.9; 27.1 to 28.0 |
| 3 | passes | 1.316, 1.317 | 1.215, 1.193 | 1.332, 1.356 | 1.207, 1.204 | 2; 84.7 to 85.0; 0.285 to 0.286; 31.7 to 31.7; 37.3 to 37.4 |
| 8 | passes | 1.202, 1.191 | 1.250, 1.221 | 1.236, 1.197 | 1.101, 1.083 | 2; 179.5 to 180.3; 0.298 to 0.300; 39.4 to 39.7; 46.6 to 46.9 |
| 12 | passes | 1.198, 1.180 | 1.290, 1.257 | 1.179, 1.177 | 1.113, 1.086 | 2; 223.2 to 224.0; 0.307 to 0.313; 46.3 to 46.4; 54.7 to 55.4 |
| 24 | passes | 1.143, 1.132 | 1.853, 1.805 | 1.110, 1.099 | 1.080, 1.047 | 2; 294.1 to 295.0; 0.464 to 0.469; 68.6 to 69.1; 81.9 to 83.5 |
| 32 | passes | 1.104, 1.071 | 1.970, 1.880 | 1.053, 1.035 | 1.038, 1.009 | 2; 330.1 to 330.6; 0.494 to 0.501; 79.2 to 80.3; 96.9 to 97.6 |

## Gemma 3 27B Instruct, 2 MI210s

Mean of 2 starts a side. The servers compute 43 to 46 prompt tokens for one answer token. At 24 and 32 users the sessions outgrow the GPUs: both sides' stores in the host's memory are asked. Coral is behind in: mean first token at 24 users (12.85 s for 12.55 s). Answers scored against the reference model, 21,086 tokens of Coral and 21,164 of vLLM: no difference between the servers was found. Tokens over 1 nat under its best: 0 and 0; the furthest 0.62 and 0.62. vLLM 0.34.0.

| Server | users | tokens/s, one user | lowest to highest start | answer tokens/s per GPU | lowest to highest start | computed prompt tokens/s per GPU | first token, s, mean | median | 99th of 100 | time a token, ms, 99th of 100 | whole answer, s, mean | 99th of 100 | answer tokens | answers that ended before the recorded length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coral, verified | 1 | 58.4 | 58.2 to 58.5 | 16.6 | 16.5 to 16.7 | 723 | 1.46 | 0.64 | 8.74 | 26 | 3.34 | 12.55 | 51,666 | 78 of 467 |
| Coral, verified | 3 | 23.0 | 23.0 to 23.0 | 25.9 | 25.9 to 25.9 | 1,127 | 1.64 | 0.72 | 9.91 | 175 | 6.41 | 30.43 | 51,676 | 75 of 467 |
| Coral, verified | 8 | 9.8 | 9.7 to 10.0 | 32.1 | 32.0 to 32.3 | 1,402 | 2.59 | 1.07 | 33.09 | 335 | 13.70 | 67.35 | 51,502 | 78 of 467 |
| Coral, verified | 12 | 6.7 | 6.7 to 6.7 | 33.0 | 32.9 to 33.1 | 1,449 | 3.61 | 1.42 | 57.00 | 461 | 19.89 | 95.61 | 51,418 | 80 of 467 |
| Coral, verified | 24 | 4.3 | 4.2 to 4.4 | 34.8 | 34.3 to 35.3 | 1,529 | 12.85 | 3.79 | 134.64 | 576 | 38.21 | 174.07 | 51,482 | 78 of 467 |
| Coral, verified | 32 | 3.9 | 3.9 to 3.9 | 34.6 | 34.6 to 34.7 | 1,534 | 22.76 | 5.46 | 196.78 | 593 | 50.80 | 239.44 | 51,293 | 78 of 467 |
| vLLM | 1 | 39.7 | 39.6 to 39.8 | 12.2 | 12.2 to 12.3 | 538 | 1.73 | 0.81 | 10.40 | 37 | 4.45 | 18.49 | 50,869 | 79 of 467 |
| vLLM | 3 | 19.0 | 19.0 to 19.0 | 21.2 | 21.1 to 21.3 | 923 | 2.04 | 0.98 | 11.24 | 228 | 7.77 | 39.61 | 51,284 | 76 of 467 |
| vLLM | 8 | 8.3 | 8.3 to 8.3 | 27.2 | 27.2 to 27.2 | 1,186 | 2.98 | 1.40 | 39.71 | 538 | 16.13 | 83.66 | 51,334 | 80 of 467 |
| vLLM | 12 | 5.8 | 5.8 to 5.8 | 28.6 | 28.5 to 28.7 | 1,221 | 4.14 | 1.83 | 65.37 | 715 | 23.36 | 115.51 | 52,374 | 76 of 467 |
| vLLM | 24 | 3.5 | 3.4 to 3.5 | 29.6 | 29.1 to 30.1 | 1,288 | 12.55 | 6.92 | 150.06 | 1,327 | 44.23 | 212.75 | 51,716 | 78 of 467 |
| vLLM | 32 | 3.3 | 3.2 to 3.4 | 29.2 | 28.6 to 29.9 | 1,277 | 26.75 | 19.67 | 205.43 | 1,445 | 59.55 | 283.11 | 51,244 | 78 of 467 |

[The bar](#the-bar), each metric over vLLM's, 1.00 or more: **5 of 6 levels pass in every start.** Missed, by the number of users: time a token p50 0.993 at 12.

| Users | the bar | tokens a second | first token p50 | time a token p50 | time a token p90 | vLLM: starts; tokens a second; first token p50, s; time a token p50 and p90, ms |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | passes | 1.347, 1.361 | 1.263, 1.294 | 1.313, 1.327 | 1.336, 1.340 | 2; 24.4 to 24.6; 0.808 to 0.818; 24.5 to 24.6; 31.7 to 31.8 |
| 3 | passes | 1.219, 1.222 | 1.346, 1.368 | 1.117, 1.098 | 1.162, 1.076 | 2; 42.3 to 42.5; 0.972 to 0.981; 36.5 to 38.2; 109.0 to 111.5 |
| 8 | passes | 1.177, 1.187 | 1.303, 1.297 | 1.123, 1.140 | 1.116, 1.170 | 2; 54.3 to 54.4; 1.344 to 1.462; 104.4 to 106.8; 234.4 to 255.0 |
| 12 | **misses in 1 of 2 starts** | 1.157, 1.151 | 1.333, 1.272 | **0.993**, 1.056 | 1.282, 1.273 | 2; 57.1 to 57.4; 1.804 to 1.856; 152.3 to 154.8; 391.6 to 393.0 |
| 24 | passes | 1.137, 1.152 | 1.691, 1.973 | 1.138, 1.238 | 1.366, 1.460 | 2; 58.3 to 60.4; 6.857 to 6.981; 281.6 to 282.0; 622.6 to 625.4 |
| 32 | passes | 1.164, 1.146 | 3.620, 3.630 | 1.081, 1.076 | 1.359, 1.378 | 2; 57.0 to 58.7; 19.352 to 19.988; 263.1 to 290.8; 643.0 to 679.9 |

## Llama 3.1 8B Instruct, 2 MI210s

Mean of 2 starts a side. The servers compute 40 to 43 prompt tokens for one answer token. No level of this pool outgrows a GPU's memory, so neither side's store in the host's memory is asked. Coral is behind in: mean first token at 32 users (6.07 s for 4.56 s); median first token at 32 users (3.15 s for 1.52 s). Answers scored against the reference model, 22,092 tokens of Coral and 15,599 of vLLM: no difference between the servers was found. Tokens over 1 nat under its best: 0 and 0; the furthest 0.16 and 0.39. vLLM 0.34.0.

| Server | users | tokens/s, one user | lowest to highest start | answer tokens/s per GPU | lowest to highest start | computed prompt tokens/s per GPU | first token, s, mean | median | 99th of 100 | time a token, ms, 99th of 100 | whole answer, s, mean | 99th of 100 | answer tokens | answers that ended before the recorded length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coral, verified | 1 | 222.6 | 222.1 to 223.0 | 51.6 | 51.6 to 51.7 | 2,114 | 0.44 | 0.22 | 2.59 | 8 | 0.81 | 3.36 | 39,124 | 174 of 467 |
| Coral, verified | 3 | 64.8 | 63.4 to 66.1 | 68.4 | 67.3 to 69.5 | 2,814 | 0.55 | 0.33 | 2.98 | 60 | 1.83 | 11.25 | 38,922 | 171 of 467 |
| Coral, verified | 8 | 25.1 | 25.0 to 25.2 | 79.8 | 79.7 to 79.9 | 3,232 | 0.91 | 0.49 | 10.70 | 118 | 4.23 | 23.06 | 39,461 | 171 of 467 |
| Coral, verified | 12 | 17.5 | 17.4 to 17.6 | 82.2 | 81.9 to 82.5 | 3,321 | 1.35 | 0.65 | 15.98 | 160 | 6.15 | 31.32 | 39,703 | 172 of 467 |
| Coral, verified | 24 | 10.2 | 10.0 to 10.4 | 84.9 | 83.5 to 86.3 | 3,459 | 3.54 | 1.53 | 29.82 | 238 | 11.66 | 62.09 | 39,146 | 174 of 467 |
| Coral, verified | 32 | 8.5 | 8.4 to 8.6 | 82.6 | 81.6 to 83.5 | 3,386 | 6.07 | 3.15 | 38.47 | 262 | 15.79 | 79.13 | 39,072 | 172 of 467 |
| vLLM | 1 | 163.6 | 162.7 to 164.6 | 33.3 | 33.2 to 33.4 | 1,385 | 0.74 | 0.40 | 4.77 | 12 | 1.25 | 6.19 | 38,738 | 173 of 467 |
| vLLM | 3 | 39.0 | 38.4 to 39.5 | 41.7 | 41.5 to 41.9 | 1,778 | 0.86 | 0.48 | 5.16 | 110 | 2.91 | 16.65 | 37,756 | 174 of 467 |
| vLLM | 8 | 15.3 | 15.1 to 15.5 | 50.0 | 49.4 to 50.5 | 2,100 | 1.24 | 0.70 | 16.62 | 218 | 6.56 | 39.54 | 38,352 | 171 of 467 |
| vLLM | 12 | 10.2 | 10.2 to 10.3 | 50.9 | 50.7 to 51.0 | 2,134 | 1.68 | 0.91 | 25.76 | 400 | 9.65 | 51.20 | 38,584 | 172 of 467 |
| vLLM | 24 | 5.5 | 5.3 to 5.7 | 53.0 | 51.4 to 54.5 | 2,204 | 3.52 | 1.53 | 51.31 | 722 | 18.52 | 99.28 | 38,939 | 174 of 467 |
| vLLM | 32 | 4.0 | 4.0 to 4.0 | 51.7 | 51.3 to 52.1 | 2,172 | 4.56 | 1.52 | 67.54 | 832 | 24.96 | 140.37 | 38,728 | 168 of 467 |

[The bar](#the-bar), each metric over vLLM's, 1.00 or more: **4 of 6 levels pass in every start.** Missed, by the number of users: first token p50 0.960 at 24, 0.476 and 0.491 at 32.

| Users | the bar | tokens a second | first token p50 | time a token p50 | time a token p90 | vLLM: starts; tokens a second; first token p50, s; time a token p50 and p90, ms |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | passes | 1.550, 1.553 | 1.804, 1.780 | 1.269, 1.270 | 1.379, 1.393 | 2; 66.4 to 66.8; 0.400 to 0.404; 4.8 to 4.9; 9.3 to 9.4 |
| 3 | passes | 1.615, 1.668 | 1.424, 1.461 | 1.545, 1.537 | 1.766, 1.825 | 2; 82.9 to 83.7; 0.473 to 0.491; 17.2 to 17.9; 53.2 to 53.2 |
| 8 | passes | 1.596, 1.590 | 1.459, 1.383 | 1.654, 1.585 | 1.595, 1.562 | 2; 99.0 to 100.9; 0.691 to 0.701; 53.7 to 55.1; 117.0 to 118.6 |
| 12 | passes | 1.619, 1.604 | 1.423, 1.334 | 1.718, 1.728 | 1.672, 1.672 | 2; 102.0 to 102.4; 0.879 to 0.934; 86.8 to 88.6; 171.0 to 175.2 |
| 24 | **misses in 1 of 2 starts** | 1.613, 1.562 | 1.102, **0.960** | 1.879, 1.789 | 2.088, 1.911 | 2; 103.6 to 109.6; 1.454 to 1.606; 157.7 to 163.6; 337.9 to 355.2 |
| 32 | **misses** | 1.568, 1.595 | **0.476**, **0.491** | 2.294, 2.476 | 2.346, 2.371 | 2; 104.0 to 105.0; 1.462 to 1.573; 239.3 to 253.1; 462.7 to 469.9 |
