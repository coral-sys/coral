# Speed at 1 to 32 active users

Coral beside vLLM 0.34.0 on MI210s, with users who never pause: all three deployments (Gemma 3 27B with images, Gemma 3 27B text, and Llama 3.1 8B) are the public build (`47532952` and `871b818e`, beside vLLM's two saved starts of 29 December), plus `main` runs on 30 December 2026 (including H100s against saved vLLM runs). This is a measurement sweep and not a verdict by [the bar](#the-bar): no level is left out or rerun for its number.

*(Commits named on this page are commits of the private development repository, except where marked public.)*

## The bar

On the same hardware, model, and workload, Coral is to serve at or above **1.00x live tuned vLLM 0.34.0** on four metrics: output tokens per second, time to first token (p50), and time per output token (p50 and p90). The bar counts as met only over the whole range of loads: 1 to 32 concurrent users, short and long prompts, closed loop (each user waits for the answer before asking again), and open loop (requests arrive at their own times). The comparison curves below cover only closed-loop levels with users who never pause against saved vLLM runs, so the bar as a whole is not met or claimed here.

"Tuned" means vLLM 0.34.0 with the settings and kernels that make it fastest on that card and load, its prefix cache on, the faster of its attention modes (as deployed, and with its Triton kernels), run live in the same job as Coral. Most numbers for `main` compare against saved runs of vLLM (on H100s, one start per level from another day and machine); a ratio over saved runs is not a verdict under the bar, even when over 1.00.

## What it shows

- **By the four metrics of [the bar](#the-bar), all 18 of 18 MI210 levels (users who never pause) pass in every start of the public build** (64 of 64 starts: 24 for Llama, 24 for Gemma with images, and 16 for Gemma text; lowest metric 1.011, Gemma text's time a token p50 at 12 users). vLLM's side is both of its saved starts of 29 December taken together; how far they lie apart stands in the tables.
- **Two loads outside these levels miss [the bar](#the-bar), both with Gemma and both in time per token p90** (an older build, private commit `840fe636` of 30 December, over saved vLLM; the public build was not played on them; see [release-evidence.md](release-evidence.md#r4-evidence-table)): text on recorded sessions with their pauses at 24 users (0.77 of vLLM's speed on two sets of sessions and 0.60 on two others, while the other three metrics are ahead), and a burst of eight questions with images at one moment, beside 24 users with one picture a question (0.93 and 0.98).
- **Work per GPU** (output tokens per second while all users are busy): Coral does 1.56 to 1.69 times vLLM's with Llama, 1.17 to 1.36 times with Gemma text, and 1.07 to 1.31 times with Gemma with images over the six levels. **Speed for one user** at the same number of users: 1.39 to 1.84 times with Llama, 1.17 to 1.47 times with Gemma text, and 1.07 to 1.33 times with Gemma with images.
- **Coral is behind in time to first token** at 24 users of Gemma text in the mean (13.36 s vs 12.55 s, behind in all four starts, though the median is far ahead at 3.90 s vs 6.92 s) and for prompts with over 8,192 new tokens at 32 users (61.73 s vs 54.84 s in all four starts) and 24 users (33.52 s vs 32.71 s in three of four). For Gemma text alone (public `47532952`), Coral reads prompts with at most 512 new tokens first always, reads prompts with at most 8,192 new tokens before longer ones while more than 7 wait, and lets a prompt that has waited long go before all; Gemma with images and Llama read in arrival order. As set here, vLLM admits first the requests with the most text already in the GPU's cache (arrival breaks ties), so a few long later questions of running conversations fall behind by Coral's rule and go ahead by vLLM's. At 32 users, the 11 prompts over 8,192 new tokens that continue a running conversation wait 88.5 s in the mean vs vLLM's 26.6 s (the five slowest 157 s vs 36.5 s), while the 87 long first prompts are level (58.4 s vs 58.4 s); at 24 users, the 11 wait 28.4 s vs 12.0 s, while the long first prompts wait 34.2 s vs 35.3 s. Those eleven do not explain the mean gap at 24 users: most of it comes from later questions with 512 to 8,192 new tokens, which wait 1.4 to 2.8 s longer than with vLLM.
- **Llama (public build `47532952` and `871b818e`, four starts per level, beside vLLM's saved starts of 29 December):** Coral passes all 6 levels of users who never pause in all 24 starts (lowest metric 1.194, first token p50 at 32 users), and is ahead of vLLM in all 18 slowest-1-of-100 numbers. Because the public build reads longer prompt steps (4,864 tokens in place of 2,432 while at least 4,400 wait), first token at 24 and 32 users moved from behind vLLM on the older build to ahead (mean 2.37 s vs 3.52 s at 24 users; 3.70 s vs 4.56 s at 32), and mean whole answers are slightly shorter at every level (0.78 s to 14.74 s vs 0.81 s to 15.79 s; vLLM 1.25 s to 24.96 s). Against the older build, time per token is less far ahead at most levels (p90 at 32 users 1.805 vs 2.346, 23.0% lower; p50 at 32 users 1.965 vs 2.294, 14.3% lower): the longer reading step explains the median (p50) at 24 and 32 users and the slowest tenth (p90) at 12 users (measured side by side, 0.94 of the speed without that step; in exchange, the same step gives the first token 1.2 times sooner in the median at 12 users); at 3 users a second measurement could not decide it; at 8 users, and the slowest tenth at 24 and 32 users, it was not measured. Answers of public `47532952`'s first starts (40 requests per level, 20,975 tokens of Coral and 15,599 of vLLM) were scored against the reference model: none of either more than 1 nat under its best, no difference between the servers was found.
- **Above its limit, Llama's speed halves** when requests arrive at their own times (Llama 3.1 8B on two MI210s, public build `871b818e`; one pool of 100 recorded sessions played twelve times, one start per rate; 29% of turns at 1.65 waited for their own session's previous answer, so arrivals are not fully open). At 1.65 requests per second, Coral stayed level for 57 minutes and answered all 5,604 of 5,604 requests. At 1.96 requests per second, a queue formed after about ten minutes, output fell to 60 to 70 answer tokens per second on both GPUs together, about half of the 133 that it held at 1.65, and requests that had waited 300 seconds were refused (110 of 3,384 sent). vLLM was not run this way, so nothing is compared.
- **With images (public build `47532952` and `871b818e`, four starts per level, beside vLLM's saved starts of 29 December):** Coral passes all 6 levels of users who never pause in all 24 starts (work per GPU 1.07 to 1.31 times vLLM's; speed for one user 1.07 to 1.33 times; single-start output tokens per second 1.085 to 1.322 times). At 32 users, the slowest tenth of time per token (p90) leads by 1.4% in the lowest of four starts (1.014 to 1.025). Coral is behind in two of the 18 slowest-1-of-100 numbers: p99 time per token at 32 users (196 ms vs 137 ms) and p99 whole answer at 24 users (16.61 s vs 16.16 s); at 12 users, p99 first token is level over four starts (0.61 s vs 0.62 s; 0.67 s over the first two). One hundredth of this load's 192 requests is two requests. Answers of public `47532952`'s first starts (first turn, 40 questions per level) were scored against the reference model: 63 of Coral's 28,390 tokens (2.2 in 1,000) and 74 of vLLM's 28,356 (2.6 in 1,000) were more than 1 nat under its best (gap inside the error; no difference between the servers was found).
- **No difference in accuracy** was found between the servers' answers in the scored runs (public `47532952` for all three MI210 deployments). With images (public `47532952` beside vLLM's saved answers) both lay farther from the reference model than with text: 2.2 (Coral) and 2.6 (vLLM) tokens per 1,000 were more than 1 nat below its best, with text none. With an image the model is sensitive to rounding: its authors' own code in 16 bits, as servers compute, moves a token's score by up to 4.4 nats and has 89 such tokens where 32-bit has 70. Not every far token of a server is shown to be rounding.
- The coding sessions are mostly prompts: 40 to 46 computed prompt tokens for each output token. They say little about loads with long answers.

## The four metrics on recorded sessions

Coral over vLLM 0.34.0 at 1, 3, 8, 12, 24, and 32 users who never pause: 467 requests of recorded coding sessions per level, and 192 synthetic questions with images. A level passes when all four metrics are 1.00 or more in every start.
**On H100s `main` passes 6 of 18 levels; on MI210s the public build passes 18 of 18** (64 of 64 starts).

| Model, cards, which build | Missed: metric, over vLLM's, at so many users | Levels that pass |
| --- | --- | --- |
| DeepSeek-V4-Flash, four H100s: `main`, one start, two at 3 users (`guarantee/05k-target-h100-deepseek4-drafts.md`) | time a token p50 0.995 at 1, 0.972 and 0.952 at 3, 0.917 at 8, 0.973 at 12; time a token p90 0.937 at 1, 0.998 and 0.923 at 3 | 2 of 6: 24, 32 |
| DeepSeek-V2-Lite, one H100: `main`, two starts (`guarantee/05k-target-h100-deepseek-v2.md`) | time a token p50 0.963 and 0.997 at 8, 0.927 and 0.945 at 12, 0.981 and 0.935 at 24, 0.971 and 0.989 at 32; time a token p90 0.964 at 8, 0.996 at 32; tokens a second 0.985 and 0.986 at 12, 0.966 and 0.983 at 24; first token p50 0.949 at 24, 0.989 at 32 | 2 of 6: 1, 3 |
| Qwen3.6 35B-A3B FP8, one H100: `main`, two starts (`guarantee/05k-target-h100-qwen36-fp8-mtp.md`) | first token p50 0.821 and 0.824 at 8, 0.444 and 0.427 at 12, 0.356 and 0.376 at 24, 0.450 and 0.420 at 32 | 2 of 6: 1, 3 |
| Llama 3.1 8B, two MI210s: public build `47532952` and `871b818e`, four starts (beside vLLM's saved starts of 29 December) | nothing (lowest 1.194, first token p50 at 32 users) | 6 of 6: 1, 3, 8, 12, 24, 32 |
| Gemma 3 27B, text, two MI210s: public build `47532952` and `871b818e`, two starts at 1 to 12 users, four at 24 and 32 (beside vLLM's saved starts of 29 December) | nothing (lowest 1.011, time a token p50 at 12 users) | 6 of 6: 1, 3, 8, 12, 24, 32 |
| Gemma 3 27B, an image per question, two MI210s: public build `47532952` and `871b818e`, four starts (beside vLLM's saved starts of 29 December) | nothing (lowest 1.014, time a token p90 at 32 users) | 6 of 6: 1, 3, 8, 12, 24, 32 |

- **On H100s,** `main` is that of 30 December 2026, beside one saved start of vLLM per level from another day and machine: a miss or pass by 2 or 3% says nothing certain.
- **On MI210s,** all three deployments are the public build (`47532952` and `871b818e`, four starts per level for Llama and Gemma with images; two at 1 to 12 users and four at 24 and 32 for Gemma text) beside vLLM's two saved starts of 29 December, not run anew.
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
- **The load with images.** 96 sessions of two independent requests, 192 images drawn by a script: each has a number on a sign, paired with a SQuAD 1.1 passage and a question or task. Each runs until the model ends it. In the 29 December run, both servers named the sign's number in 93 of 100 answers at each level.
- **One user:** tokens after an answer's first packet divided by the seconds they took. **Per GPU:** output tokens produced while all users were busy; computed prompt tokens are over the whole level.
- **An answer** ends where the model ends it, or at the recorded length, where the client closes it. Both servers' answers have about the same length. Of Llama's tokens, 3 to 5% stand in one or two repetitive answers per start on both sides.
- **The answers were scored** against the reference model (public `47532952` for all three MI210 deployments), in 64 bits for text and 32 bits for images: the same 40 requests per level, chosen without regard to any answer, of each server's first start. The other requests and second starts were not scored. With images, a control (Coral's answers beside mismatched images) was scored on 29 December alone, and failed as required. Five repetitive Llama answers from Coral (one question at five of the six levels) are included (the reference model repeats itself there too), hence its larger scored token count.
- **Each start is a fresh server.** In the public-build sweeps, Coral ran fresh starts per level (four across two machines for Llama; four on one machine for Gemma with images; two at 1 to 12 users and four across two machines at 24 and 32 for Gemma text) against vLLM's saved starts of 29 December. In the 29 December runs that produced vLLM's saved starts, each side ran two starts per level with interleaved order.
- **vLLM's settings** are the best found for these loads. One alternative line was tried on the coding sessions for each model (one start each, none on images). Llama: same work per GPU at 8 and 32 users, 6% more speed for one user at 32 users and first token 22% later. Gemma without host-memory offload: 5% less per GPU at 8 users; at 32 users it had answered 289 of 467 requests after 41 minutes (vs 15 minutes for the whole level with offload) and was stopped. Other differences stand in the deployment files ([Llama](../tests/hardware/bench/repro/deployments/mi210-llama31-8b.json), [Gemma](../tests/hardware/bench/repro/deployments/mi210-gemma3-27b-text.json), [Gemma with images](../tests/hardware/bench/repro/deployments/mi210-gemma3-27b-images.json)).

**The build.** For all three MI210 deployments, Coral is the public build (`47532952` and `871b818e`; the two commits differ only in the launcher, its test, and one doc page) beside vLLM's saved starts of 29 December. The coding sessions were played by the harness's client and the pictures by the harness whole. Each side's start line stands in its script of [the harness](../tests/hardware/bench/repro/README.md#the-files), which pins vLLM's by checksum. Two programs that share no code read the numbers out of each start's own records. The tables are the output of `plot_grid.py --md`. No image is kept here: `python3 tests/hardware/bench/repro/lib/plot_grid.py OUT` draws the curves from a run's folder.

## Gemma 3 27B Instruct, pictures, 2 MI210s

Public build (`47532952` starts 1 and 2; `871b818e` starts 1 and 2; the two commits differ only in the launcher, its test, and one doc page), mean of 4 starts per level (192 of 192 questions each), beside vLLM 0.34.0's two saved starts of 29 December (another day). No answer repeated itself (0.0% on both sides). Answers scored against the reference model, public `47532952`'s first starts (first turn): 40 questions with a picture at each number of users, 63 of Coral's 28,390 tokens (2.2 in 1,000) and 74 of vLLM's 28,356 (2.6 in 1,000) more than 1 (natural log) under the reference model's best token, the farthest 3.35 and 7.25; no difference between the servers was found. The gap between the two counts is inside the error, so neither server is shown to be more exact; second turns, second starts, `871b818e`'s starts, and the other questions were not scored.

| Server | users | tokens/s, one user | lowest to highest start | answer tokens/s per GPU | lowest to highest start | computed prompt tokens/s per GPU | first token, s, mean | median | 99th of 100 | time a token, ms, 99th of 100 | whole answer, s, mean | 99th of 100 | answer tokens | answers that ended before the recorded length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coral, verified | 1 | 48.5 | 48.3 to 48.8 | 22.5 | 22.4 to 22.6 | 85 | 0.21 | 0.21 | 0.27 | 27 | 2.56 | 5.34 | 22,092 | 192 of 192 |
| Coral, verified | 3 | 40.5 | 40.3 to 40.6 | 56.3 | 55.9 to 56.5 | 210 | 0.24 | 0.24 | 0.44 | 33 | 3.06 | 6.34 | 22,132 | 192 of 192 |
| Coral, verified | 8 | 29.8 | 29.6 to 30.0 | 111.0 | 110.5 to 112.0 | 405 | 0.26 | 0.24 | 0.51 | 48 | 4.10 | 8.83 | 22,156 | 192 of 192 |
| Coral, verified | 12 | 25.1 | 25.0 to 25.2 | 140.9 | 140.5 to 141.2 | 499 | 0.27 | 0.24 | 0.61 | 66 | 4.85 | 10.83 | 22,250 | 192 of 192 |
| Coral, verified | 24 | 16.4 | 16.4 to 16.5 | 181.3 | 179.9 to 183.0 | 632 | 0.32 | 0.25 | 0.85 | 131 | 7.27 | 16.61 | 22,108 | 192 of 192 |
| Coral, verified | 32 | 13.7 | 13.6 to 13.7 | 198.9 | 198.4 to 199.2 | 679 | 0.34 | 0.26 | 0.81 | 196 | 8.70 | 18.33 | 22,086 | 192 of 192 |
| vLLM | 1 | 36.4 | 35.9 to 37.0 | 17.1 | 16.9 to 17.3 | 64 | 0.24 | 0.23 | 0.28 | 28 | 3.39 | 6.56 | 22,223 | 192 of 192 |
| vLLM | 3 | 30.7 | 30.7 to 30.8 | 42.9 | 42.8 to 43.0 | 160 | 0.30 | 0.29 | 0.49 | 45 | 4.01 | 7.82 | 22,077 | 192 of 192 |
| vLLM | 8 | 24.9 | 24.8 to 25.0 | 93.1 | 92.6 to 93.6 | 339 | 0.33 | 0.30 | 0.56 | 53 | 4.91 | 9.89 | 22,086 | 192 of 192 |
| vLLM | 12 | 21.3 | 21.3 to 21.3 | 119.2 | 119.2 to 119.2 | 419 | 0.36 | 0.31 | 0.62 | 66 | 5.74 | 11.46 | 22,199 | 192 of 192 |
| vLLM | 24 | 14.7 | 14.7 to 14.8 | 162.6 | 162.5 to 162.7 | 556 | 0.45 | 0.47 | 0.93 | 135 | 8.18 | 16.16 | 22,051 | 192 of 192 |
| vLLM | 32 | 12.8 | 12.8 to 12.9 | 186.2 | 185.2 to 187.1 | 622 | 0.52 | 0.50 | 1.00 | 137 | 9.43 | 19.07 | 22,098 | 192 of 192 |

[The bar](#the-bar), each metric over vLLM's, 1.00 or more (order in each cell: `47532952` start 1, 2; `871b818e` start 1, 2): **6 of 6 levels (users who never pause) pass in all 24 starts.** No metric is missed.

| Users | the bar | tokens a second | first token p50 | time a token p50 | time a token p90 | vLLM: starts; tokens a second; first token p50, s; time a token p50 and p90, ms |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | passes | 1.310, 1.309, 1.317, 1.320 | 1.086, 1.084, 1.084, 1.084 | 1.351, 1.351, 1.358, 1.358 | 1.120, 1.118, 1.127, 1.130 | 2; 33.7 to 34.6; 0.232 to 0.232; 27.0 to 27.9; 27.1 to 28.0 |
| 3 | passes | 1.314, 1.322, 1.307, 1.319 | 1.212, 1.213, 1.211, 1.211 | 1.325, 1.341, 1.341, 1.354 | 1.218, 1.205, 1.194, 1.210 | 2; 84.7 to 85.0; 0.285 to 0.286; 31.7 to 31.7; 37.3 to 37.4 |
| 8 | passes | 1.195, 1.194, 1.196, 1.209 | 1.243, 1.241, 1.244, 1.245 | 1.192, 1.184, 1.204, 1.199 | 1.098, 1.084, 1.099, 1.101 | 2; 179.5 to 180.3; 0.298 to 0.300; 39.4 to 39.7; 46.6 to 46.9 |
| 12 | passes | 1.194, 1.194, 1.190, 1.196 | 1.280, 1.279, 1.282, 1.283 | 1.194, 1.184, 1.186, 1.179 | 1.097, 1.096, 1.102, 1.107 | 2; 223.2 to 224.0; 0.307 to 0.313; 46.3 to 46.4; 54.7 to 55.4 |
| 24 | passes | 1.142, 1.137, 1.141, 1.142 | 1.848, 1.849, 1.848, 1.858 | 1.098, 1.109, 1.106, 1.108 | 1.080, 1.055, 1.071, 1.068 | 2; 294.1 to 295.0; 0.464 to 0.469; 68.6 to 69.1; 81.9 to 83.5 |
| 32 | passes | 1.087, 1.097, 1.095, 1.085 | 1.926, 1.919, 1.932, 1.915 | 1.042, 1.066, 1.063, 1.046 | 1.025, 1.019, 1.021, 1.014 | 2; 330.1 to 330.6; 0.494 to 0.501; 79.2 to 80.3; 96.9 to 97.6 |

Slowest 1 of 100 (Coral for vLLM, nearest rank per start, mean of starts; vLLM is ahead in whole answer at 24 users and time a token at 32 users):

| Users | first token, s | time a token, ms | whole answer, s |
| ---: | --- | --- | --- |
| 1 | 0.27 for 0.28 | 27 for 28 | 5.34 for 6.56 |
| 3 | 0.44 for 0.49 | 33 for 45 | 6.34 for 7.82 |
| 8 | 0.51 for 0.56 | 48 for 53 | 8.83 for 9.89 |
| 12 | 0.61 for 0.62 | 66 for 66 | 10.83 for 11.46 |
| 24 | 0.85 for 0.93 | 131 for 135 | **16.61 for 16.16** |
| 32 | 0.81 for 1.00 | **196 for 137** | 18.33 for 19.07 |

**What speaks against it:** at 32 users, the slowest tenth of time per token (p90) leads by 1.4% in the lowest of four starts (1.014 to 1.025, less than 3%), and the slowest one of 100 tokens takes 196 ms vs vLLM's 137 ms; at 24 users, the 99th whole answer is 16.61 s vs vLLM's 16.16 s (at 12 users, the 99th first token is 0.61 s vs vLLM's 0.62 s over four starts, 0.67 s over the first two: level). Against the older build (lowest of four starts against lowest of two), time a token p50 at 8 users is 1.184 vs 1.197 (1.1% lower), p90 at 3 users 1.194 vs 1.204 (0.8%), tokens a second at 3 users 1.307 vs 1.316 (0.7%), p50 at 3 users 1.325 vs 1.332 (0.5%), and four more by less. Only `47532952`'s first starts and first turns (40 questions per level) were scored against the reference model (second turns, second starts, `871b818e`'s starts, and the other questions were not scored), and vLLM's starts are saved runs from another day.

## Gemma 3 27B Instruct, 2 MI210s

Public build (`47532952` starts 1 and 2 at every level; `871b818e` starts 1 and 2 on another machine of the same kind at 24 and 32 users; the two commits differ only in the launcher, its test, and one doc page), mean of 2 starts at 1 to 12 users and 4 at 24 and 32 (467 of 467 requests each), beside vLLM 0.34.0's two saved starts of 29 December (another day). The servers compute 43 to 46 prompt tokens for one answer token. At 24 and 32 users the sessions outgrow the GPUs: both sides' stores in the host's memory are asked. Answers scored against the reference model, public `47532952`'s first starts: 40 requests at each number of users, 21,155 tokens of Coral and 21,164 of vLLM, none of either more than 1 (natural log) under the reference model's best token, the farthest 0.62 and 0.62; no difference between the servers was found. Second starts, the other 427 requests, and `871b818e`'s starts were not scored.

| Server | users | tokens/s, one user | lowest to highest start | answer tokens/s per GPU | lowest to highest start | computed prompt tokens/s per GPU | first token, s, mean | median | 99th of 100 | time a token, ms, 99th of 100 | whole answer, s, mean | 99th of 100 | answer tokens | answers that ended before the recorded length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coral, verified | 1 | 58.2 | 58.2 to 58.3 | 16.6 | 16.6 to 16.6 | 726 | 1.44 | 0.63 | 8.67 | 26 | 3.32 | 12.35 | 51,486 | 77 of 467 |
| Coral, verified | 3 | 23.2 | 23.2 to 23.3 | 26.0 | 25.9 to 26.1 | 1,131 | 1.66 | 0.73 | 9.33 | 178 | 6.37 | 32.42 | 51,521 | 78 of 467 |
| Coral, verified | 8 | 9.7 | 9.7 to 9.7 | 32.0 | 31.9 to 32.0 | 1,398 | 2.54 | 1.05 | 33.09 | 368 | 13.78 | 67.14 | 51,522 | 78 of 467 |
| Coral, verified | 12 | 6.7 | 6.7 to 6.8 | 33.4 | 33.2 to 33.6 | 1,460 | 3.48 | 1.37 | 56.54 | 442 | 19.62 | 94.73 | 51,230 | 78 of 467 |
| Coral, verified | 24 | 4.4 | 4.3 to 4.4 | 34.6 | 33.6 to 35.7 | 1,527 | 13.36 | 3.90 | 135.64 | 551 | 38.26 | 174.10 | 51,528 | 77 of 467 |
| Coral, verified | 32 | 4.0 | 3.8 to 4.0 | 35.4 | 34.4 to 36.1 | 1,548 | 22.73 | 5.59 | 200.56 | 577 | 50.46 | 238.23 | 51,705 | 79 of 467 |
| vLLM | 1 | 39.7 | 39.6 to 39.8 | 12.2 | 12.2 to 12.3 | 538 | 1.73 | 0.81 | 10.40 | 37 | 4.45 | 18.49 | 50,869 | 79 of 467 |
| vLLM | 3 | 19.0 | 19.0 to 19.0 | 21.2 | 21.1 to 21.3 | 923 | 2.04 | 0.98 | 11.24 | 228 | 7.77 | 39.61 | 51,284 | 76 of 467 |
| vLLM | 8 | 8.3 | 8.3 to 8.3 | 27.2 | 27.2 to 27.2 | 1,186 | 2.98 | 1.40 | 39.71 | 538 | 16.13 | 83.66 | 51,334 | 80 of 467 |
| vLLM | 12 | 5.8 | 5.8 to 5.8 | 28.6 | 28.5 to 28.7 | 1,221 | 4.14 | 1.83 | 65.37 | 715 | 23.36 | 115.51 | 52,374 | 76 of 467 |
| vLLM | 24 | 3.5 | 3.4 to 3.5 | 29.6 | 29.1 to 30.1 | 1,288 | 12.55 | 6.92 | 150.06 | 1,327 | 44.23 | 212.75 | 51,716 | 78 of 467 |
| vLLM | 32 | 3.3 | 3.2 to 3.4 | 29.2 | 28.6 to 29.9 | 1,277 | 26.75 | 19.67 | 205.43 | 1,445 | 59.55 | 283.11 | 51,244 | 78 of 467 |

[The bar](#the-bar), each metric over vLLM's, 1.00 or more (order in each cell: `47532952` start 1, 2; at 24 and 32 users followed by `871b818e` start 1, 2): **6 of 6 levels (users who never pause) pass in all 16 starts.** No metric is missed.

| Users | the bar | tokens a second | first token p50 | time a token p50 | time a token p90 | vLLM: starts; tokens a second; first token p50, s; time a token p50 and p90, ms |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | passes | 1.358, 1.355 | 1.297, 1.286 | 1.316, 1.313 | 1.338, 1.333 | 2; 24.4 to 24.6; 0.808 to 0.818; 24.5 to 24.6; 31.7 to 31.8 |
| 3 | passes | 1.221, 1.231 | 1.352, 1.349 | 1.120, 1.091 | 1.195, 1.182 | 2; 42.3 to 42.5; 0.972 to 0.981; 36.5 to 38.2; 109.0 to 111.5 |
| 8 | passes | 1.178, 1.174 | 1.330, 1.302 | 1.103, 1.130 | 1.149, 1.121 | 2; 54.3 to 54.4; 1.344 to 1.462; 104.4 to 106.8; 234.4 to 255.0 |
| 12 | passes | 1.172, 1.158 | 1.357, 1.345 | 1.011, 1.037 | 1.328, 1.279 | 2; 57.1 to 57.4; 1.804 to 1.856; 152.3 to 154.8; 391.6 to 393.0 |
| 24 | passes | 1.152, 1.151, 1.130, 1.148 | 1.657, 1.683, 1.797, 1.974 | 1.237, 1.256, 1.194, 1.270 | 1.495, 1.474, 1.405, 1.413 | 2; 58.3 to 60.4; 6.857 to 6.981; 281.6 to 282.0; 622.6 to 625.4 |
| 32 | passes | 1.188, 1.185, 1.163, 1.139 | 3.447, 3.685, 3.696, 3.362 | 1.112, 1.156, 1.158, 1.070 | 1.348, 1.424, 1.393, 1.395 | 2; 57.0 to 58.7; 19.352 to 19.988; 263.1 to 290.8; 643.0 to 679.9 |

Slowest 1 of 100 (Coral for vLLM, nearest rank per start, mean of starts; vLLM is ahead in none of these):

| Users | first token, s | time a token, ms | whole answer, s |
| ---: | --- | --- | --- |
| 1 | 8.67 for 10.40 | 26 for 37 | 12.35 for 18.49 |
| 3 | 9.33 for 11.24 | 178 for 228 | 32.42 for 39.61 |
| 8 | 33.09 for 39.71 | 368 for 538 | 67.14 for 83.66 |
| 12 | 56.54 for 65.37 | 442 for 715 | 94.73 for 115.51 |
| 24 | 135.64 for 150.06 | 551 for 1327 | 174.10 for 212.75 |
| 32 | 200.56 for 205.43 | 577 for 1445 | 238.23 for 283.11 |

**What speaks against it:** the mean first token at 24 users is behind vLLM in all four starts (13.16, 13.44, 13.42, 13.44 s; mean 13.36 s vs vLLM's 12.55 s) and worse than the older build's 12.85 s, while the median is far ahead (3.90 s vs 6.92 s). Prompts with over 8,192 new tokens wait longer for their first token than with vLLM: at 32 users 61.73 s vs 54.84 s, behind in all four starts (0.831 to 0.942), and at 24 users 33.52 s vs 32.71 s, behind in three of four (0.936 to 1.025; the longest wait of all is level at 32 users and ahead at 24). The narrowest lead of the bar is 1.1% (time a token p50 at 12 users, 1.011 in start 1). Against the older build (lowest start against lowest start; at 24 and 32 users lowest of four against lowest of two), three fell by over 1%: first token p50 at 32 users (3.362 vs 3.620, 7.1% lower) and at 24 users (1.657 vs 1.691, 2.0%), and time a token p50 at 8 users (1.103 vs 1.123, 1.8%), plus seven more by under 1%. Neighbours on the machine's other half: pictures ran beside `47532952`'s 8 to 32 users, Llama beside its 1 and 3 for a part, and another server's start for some 3 minutes beside start 4 at 24 and 32 users. Only public `47532952`'s first starts (40 requests per level) were scored against the reference model (second starts, the other 427 requests, and `871b818e`'s starts were not scored), and vLLM's starts are saved runs from another day.

## Llama 3.1 8B Instruct, 2 MI210s

Public build (`47532952` starts 1 and 2; `871b818e` starts 1 and 2 on another machine of the same kind; the two commits differ only in the launcher, its test, and one doc page), four starts per level (467 of 467 requests each), beside vLLM 0.34.0's two saved starts of 29 December (another day). No level of this pool outgrows a GPU's memory, so neither side's store in the host's memory is asked. Answers scored against the reference model, public `47532952`'s first starts: 40 requests at each number of users, 20,975 tokens of Coral and 15,599 of vLLM (Coral's count is higher because one question repeats itself up to the limit at five of the six levels, and the reference model repeats itself there too), none of either more than 1 (natural log) under the reference model's best token, the farthest 0.24 and 0.39; no difference between the servers was found. Second starts, the other 427 requests, and `871b818e`'s starts were not scored.

| Server | users | tokens/s, one user | lowest to highest start | answer tokens/s per GPU | lowest to highest start | computed prompt tokens/s per GPU | first token, s, mean | median | 99th of 100 | time a token, ms, 99th of 100 | whole answer, s, mean | 99th of 100 | answer tokens | answers that ended before the recorded length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coral, verified | 1 | 227.4 | 226.0 to 228.7 | 52.0 | 51.9 to 52.1 | 2,190 | 0.43 | 0.22 | 2.51 | 8 | 0.78 | 3.03 | 38,013 | 175 of 467 |
| Coral, verified | 3 | 64.2 | 63.5 to 64.7 | 70.2 | 69.1 to 71.1 | 2,867 | 0.50 | 0.28 | 2.69 | 64 | 1.79 | 10.95 | 39,195 | 174 of 467 |
| Coral, verified | 8 | 24.4 | 24.1 to 24.6 | 80.5 | 79.5 to 81.4 | 3,304 | 0.76 | 0.40 | 9.25 | 145 | 4.14 | 23.52 | 38,920 | 173 of 467 |
| Coral, verified | 12 | 16.8 | 16.6 to 16.9 | 83.2 | 82.4 to 83.7 | 3,404 | 1.06 | 0.53 | 14.22 | 195 | 6.00 | 31.28 | 39,181 | 173 of 467 |
| Coral, verified | 24 | 9.2 | 9.1 to 9.2 | 86.7 | 85.6 to 88.1 | 3,536 | 2.37 | 0.86 | 27.39 | 325 | 11.40 | 59.73 | 39,154 | 173 of 467 |
| Coral, verified | 32 | 7.4 | 7.3 to 7.5 | 86.3 | 85.0 to 87.2 | 3,596 | 3.70 | 1.12 | 35.96 | 372 | 14.74 | 81.53 | 38,577 | 173 of 467 |
| vLLM | 1 | 163.6 | 162.7 to 164.6 | 33.3 | 33.2 to 33.4 | 1,385 | 0.74 | 0.40 | 4.77 | 12 | 1.25 | 6.19 | 38,738 | 173 of 467 |
| vLLM | 3 | 39.0 | 38.4 to 39.5 | 41.7 | 41.5 to 41.9 | 1,778 | 0.86 | 0.48 | 5.16 | 110 | 2.91 | 16.65 | 37,756 | 174 of 467 |
| vLLM | 8 | 15.3 | 15.1 to 15.5 | 50.0 | 49.4 to 50.5 | 2,100 | 1.24 | 0.70 | 16.62 | 218 | 6.56 | 39.54 | 38,352 | 171 of 467 |
| vLLM | 12 | 10.2 | 10.2 to 10.3 | 50.9 | 50.7 to 51.0 | 2,134 | 1.68 | 0.91 | 25.76 | 400 | 9.65 | 51.20 | 38,584 | 172 of 467 |
| vLLM | 24 | 5.5 | 5.3 to 5.7 | 53.0 | 51.4 to 54.5 | 2,204 | 3.52 | 1.53 | 51.31 | 722 | 18.52 | 99.28 | 38,939 | 174 of 467 |
| vLLM | 32 | 4.0 | 4.0 to 4.0 | 51.7 | 51.3 to 52.1 | 2,172 | 4.56 | 1.52 | 67.54 | 832 | 24.96 | 140.37 | 38,728 | 168 of 467 |

[The bar](#the-bar), each metric over vLLM's, 1.00 or more (order in each cell: `47532952` start 1, 2; `871b818e` start 1, 2): **6 of 6 levels (users who never pause) pass in all 24 starts.** No metric is missed.

| Users | the bar | tokens a second | first token p50 | time a token p50 | time a token p90 | vLLM: starts; tokens a second; first token p50, s; time a token p50 and p90, ms |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | passes | 1.558, 1.561, 1.567, 1.559 | 1.801, 1.800, 1.813, 1.813 | 1.273, 1.270, 1.279, 1.273 | 1.386, 1.399, 1.401, 1.400 | 2; 66.4 to 66.8; 0.400 to 0.404; 4.8 to 4.9; 9.3 to 9.4 |
| 3 | passes | 1.704, 1.691, 1.657, 1.686 | 1.697, 1.669, 1.651, 1.836 | 1.510, 1.665, 1.558, 1.477 | 1.608, 1.740, 1.654, 1.637 | 2; 82.9 to 83.7; 0.473 to 0.491; 17.2 to 17.9; 53.2 to 53.2 |
| 8 | passes | 1.592, 1.586, 1.625, 1.623 | 1.641, 1.609, 1.848, 1.862 | 1.660, 1.651, 1.671, 1.619 | 1.588, 1.455, 1.505, 1.468 | 2; 99.0 to 100.9; 0.691 to 0.701; 53.7 to 55.1; 117.0 to 118.6 |
| 12 | passes | 1.634, 1.639, 1.614, 1.633 | 1.732, 1.644, 1.830, 1.620 | 1.734, 1.637, 1.750, 1.743 | 1.536, 1.541, 1.522, 1.521 | 2; 102.0 to 102.4; 0.879 to 0.934; 86.8 to 88.6; 171.0 to 175.2 |
| 24 | passes | 1.602, 1.644, 1.626, 1.619 | 1.851, 1.847, 1.954, 1.697 | 1.639, 1.653, 1.620, 1.643 | 1.660, 1.735, 1.709, 1.737 | 2; 103.6 to 109.6; 1.454 to 1.606; 157.7 to 163.6; 337.9 to 355.2 |
| 32 | passes | 1.634, 1.656, 1.660, 1.681 | 1.384, 1.194, 1.426, 1.454 | 1.965, 2.041, 2.073, 2.054 | 1.820, 1.892, 1.868, 1.805 | 2; 104.0 to 105.0; 1.462 to 1.573; 239.3 to 253.1; 462.7 to 469.9 |

Slowest 1 of 100 (Coral for vLLM, nearest rank per start, mean of starts; vLLM is ahead in none of these):

| Users | first token, s | time a token, ms | whole answer, s |
| ---: | --- | --- | --- |
| 1 | 2.51 for 4.77 | 8 for 12 | 3.03 for 6.19 |
| 3 | 2.69 for 5.16 | 64 for 110 | 10.95 for 16.65 |
| 8 | 9.25 for 16.62 | 145 for 218 | 23.52 for 39.54 |
| 12 | 14.22 for 25.76 | 195 for 400 | 31.28 for 51.20 |
| 24 | 27.39 for 51.31 | 325 for 722 | 59.73 for 99.28 |
| 32 | 35.96 for 67.54 | 372 for 832 | 81.53 for 140.37 |

**What speaks against it:** against the older build, time per token is less far ahead at most levels (lowest start against the older lowest start: p90 at 32 users 1.805 vs 2.346, 23.0% lower; at 24 users 1.660 vs 1.911, 13.1%; at 3 users 1.608 vs 1.766, 9.0%; at 12 users 1.521 vs 1.672, 9.0%; at 8 users 1.455 vs 1.562, 6.8%; p50 at 32 users 1.965 vs 2.294, 14.3%; at 24 users 1.620 vs 1.789, 9.5%; part of this compares the lowest of four starts against the lowest of two), tokens a second for one user is lower from 3 users up (7.4 vs 8.5 at 32 users), the 99th time a token is longer (372 ms vs 262 ms at 32 users), and the 99th whole answer is longer at 8 users (23.52 s vs 23.06 s) and at 32 users (81.53 s vs 79.13 s). The longer reading step explains the median (p50) at 24 and 32 users and the slowest tenth (p90) at 12 users (measured side by side, 0.94 of the speed without that step; in exchange, the same step gives the first token 1.2 times sooner in the median at 12 users); at 3 users a second measurement could not decide it; at 8 users, and the slowest tenth at 24 and 32 users, it was not measured. First token p50 at 32 users moves between 1.194 and 1.454 from start to start. Only public `47532952`'s first starts (40 requests per level) were scored against the reference model (second starts and `871b818e`'s starts were not scored), vLLM's starts are saved runs from another day, and the repeat's second starts ran with Gemma text on the other half of the machine while its first starts ran mostly alone.
