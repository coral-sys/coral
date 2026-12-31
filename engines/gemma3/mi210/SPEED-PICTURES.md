# Measured speed of Gemma 3 27B with pictures on two MI210s, 29 December 2026

The claim says nothing of speed. The text server has [a page of its own](SPEED.md).

## The verdict

Main at `6184dd2c60c1` beside vLLM 0.34.0, on new questions: **ahead at all eighteen loads, behind at none.**

## What is not good

- **The questions' form was changed in ways that help Coral or can.** How a load begins was changed after one load had been not shown in the judgement before: its first questions came by a clock and all others at one moment into the free seats, seven or eight at once for Coral and six or seven for vLLM. Now each user asks again as soon as the answer is there. The hard moment stays as a load of its own, the burst. Each user also asks six questions in a row where it was three.
- **The burst is won by its first token alone,** 1.29 times as fast in the mean and 1.27 in the middle. Its tokens a second are within 3 %, the time of a token is not shown ahead (1.003), and its longest wait is level, 1.77 s for 1.78.
- **Beside the burst Coral's longest wait for a first token is longer in the mean,** 1.77 s for 1.63: 1.58, 2.23, 1.55 and 1.70 for 1.69, 1.96, 1.55 and 1.33. Up to 35 questions stand before 32 places then, on both servers. The rule refuses a load only where every start of Coral lies over every one of vLLM's.
- **One picture a question at 32 users has the smallest lead,** 1.043 in tokens a second.
- **One user:** the slowest first tokens come later than vLLM's though the mean comes sooner. Nine of ten are there after 222 ms for 215 with one picture a question and 226 for 212 in chats, where the lead of the mean is 0.5 % at least; the longest wait in chats is 0.56 s for 0.48, and the longest pause inside an answer 33 ms for 28. With 3 users and one picture a question that pause is 198 ms for 184. At all other loads it is shorter than vLLM's in the mean.
- **The middle first token** with two pictures a question at 24 users is not shown ahead, 1.33 [0.91 1.94]. It is over 1.00 at all eighteen loads, 1.04 to 1.72.
- **By the bar of [the performance page](../../../docs/performance-curves.md#the-bar) three loads miss a metric, the time per output token.** One picture a question at 32 users: 0.98 at p50 [0.95 1.01] and 0.97 at p90 [0.95 1.00]. The burst: 0.98 [0.93 1.02] and 0.91 [0.87 0.96]. The questions beside it: 1.01 at p50 and 0.97 at p90 [0.92 1.02]. The other fifteen are over 1.00 at both. These are each play's own p50 and p90, the mean over four pairs, 98 of 100 to each side. Main at `bb2dafda2251` was held once against the same saved starts of vLLM, on the same opened questions: at p90 it stands at 1.04 [1.00 1.07] with one picture a question at 32 users, 1.06 [1.04 1.08] beside the burst and 0.95 [0.90 1.01] in it, at p50 over 1.00 at all three. Beside `6184dd2c60c1` of the same hour its slowest tenth is 1.06 times as fast beside the burst [1.04 1.08], 1.05 with one picture a question at 32 users [0.98 1.12] and the same in the burst, 1.00 [0.90 1.11]. So the burst's change against the row is the hour's, and only beside the burst is a gain shown. The release commit was not played there.
- **Answers that run in a circle:** three of Coral's at 32 chats, all to one question, and none of vLLM's. The client hangs up on them. By chance that is 50 of 100.

## The numbers

Coral over vLLM, 1.00 is level and more is better, with 98 of 100 to each side; the longest wait in seconds is the mean of four starts, Coral's first:

| Load, users at once | Tokens a second | Whole request | First token, mean | Longest first wait |
|---|---|---|---|---|
| one picture a question, 1 | 1.187 [1.180 1.193] | 1.188 [1.178 1.194] | 1.175 [1.133 1.216] | 0.22, 0.22 |
| chats, 1 | 1.132 [1.122 1.143] | 1.237 [1.219 1.256] | 1.038 [1.005 1.072] | 0.56, 0.48 |
| two pictures a question, 1 | 1.197 [1.142 1.233] | 1.197 [1.118 1.233] | 1.080 [1.025 1.105] | 0.39, 0.38 |
| one picture a question, 3 | 1.370 [1.321 1.421] | 1.370 [1.321 1.421] | 1.354 [1.326 1.383] | 0.26, 0.37 |
| chats, 3 | 1.212 [1.192 1.228] | 1.396 [1.359 1.420] | 1.393 [1.338 1.441] | 0.58, 0.80 |
| one picture a question, 8 | 1.193 [1.170 1.217] | 1.193 [1.170 1.217] | 1.342 [1.299 1.386] | 0.40, 0.45 |
| chats, 8 | 1.211 [1.202 1.219] | 1.364 [1.349 1.380] | 1.417 [1.376 1.459] | 0.72, 0.75 |
| two pictures a question, 8 | 1.215 [1.188 1.242] | 1.215 [1.188 1.243] | 1.234 [1.168 1.305] | 1.03, 1.23 |
| one picture a question, 12 | 1.189 [1.148 1.223] | 1.189 [1.137 1.223] | 1.397 [1.287 1.497] | 0.44, 0.55 |
| chats, 12 | 1.232 [1.219 1.245] | 1.373 [1.350 1.395] | 1.408 [1.366 1.453] | 0.82, 0.96 |
| one picture a question, 24 | 1.172 [1.156 1.187] | 1.172 [1.156 1.188] | 1.599 [1.554 1.646] | 0.69, 1.69 |
| chats, 24 | 1.221 [1.205 1.237] | 1.314 [1.291 1.338] | 1.404 [1.328 1.484] | 1.01, 1.48 |
| two pictures a question, 24 | 1.078 [1.054 1.101] | 1.078 [1.054 1.101] | 1.276 [1.168 1.394] | 2.75, 3.37 |
| one picture a question, 32 | 1.043 [1.025 1.061] | 1.043 [1.025 1.061] | 1.501 [1.423 1.584] | 0.71, 0.89 |
| chats, 32 | 1.168 [1.164 1.171] | 1.232 [1.227 1.237] | 1.467 [1.405 1.533] | 1.15, 1.50 |
| chats, users who come at their own times | 1.220 [1.189 1.251] | 1.373 [1.323 1.425] | 1.437 [1.344 1.537] | 0.54, 0.79 |
| one picture a question, 24, beside the burst | 1.060 [1.053 1.067] | 1.060 [1.053 1.067] | 1.436 [1.318 1.564] | 1.76, 1.63 |
| the burst: eight questions at once, three times | 1.028 [0.999 1.055] within 3 % | 1.028 [0.995 1.055] within 3 % | 1.287 [1.174 1.404] | 1.77, 1.78 |

A load is called by its tokens a second, users who come at their own times by the whole request, and the burst by the lesser of its mean and its middle first token.

## How it was run

- **Four pairs a load.** The two servers ran at one time on the two halves of a machine, each with its own warm-up, and changed halves from pair to pair.
- **The load is made up, not recorded:** 2,240 questions, 1,503 pictures drawn by our script, text of SQuAD 1.1. The 864 earlier answers in the chats are recorded ones of another model, the same for both servers. No request told a server how long its answer would be, and each server ended where it ended. The client hung up at 2,048 tokens or on an answer that ran in a circle, by one rule for both.
- **vLLM** ran with prefix caching, its Triton attention, recorded graphs and speculative decoding (`suffix`), by the best start line of those that were tried. Coral started without an option but the one that reports the tokens found again. Neither server kept resting chats in the host's memory. Each found 97 % or more of the text that it had read before in a chat.
- **The rule** was fixed before the first play and opened once; the first opening broke off before any number, and the program that reads the plays was mended with the word of two readers who had no hand in it. A server slowed on purpose was called slower.
- **Read twice:** a second reader took all ninety numbers from the raw records by a program of their own, and they were the same. For leads this large they looked for a fault of the setup and found none: the same questions, all answered, as many open at once on both servers, and vLLM put no request back.
- **By chance:** of the ninety numbers of an equal server about two would be called behind and two ahead.
- **Answers' quality:** the program's own 160 answers lie 0.0037 under the exact model's best token on the average, 0.0053 with two errors; vLLM's 0.0052 and 0.0086. The limit is 0.015.

## Main since then

Main at `bb2dafda2251` has a step of 384 batch tokens with pictures and closes a burst with the requests that stood in it (#26318). **It was looked at alone, against vLLM's saved starts from the judgement above, on the same questions, which had been opened by then: ahead at all eighteen loads.** That is a look and no second judgement. `6184dd2c60c1` ran beside it and gave 1.002 times its own tokens a second of that morning, so the hour did not carry it. A doubt of 2 % or more is asked on top of each bound.

- **The longest wait for a first token** with one picture a question at 32 users is 0.61 s in the mean of four starts, `6184dd2c60c1` beside it 0.75, vLLM 0.89.
- **Tokens a second over vLLM's** with one picture a question: 1.243, 1.238 and 1.105 at 12, 24 and 32 users, where the judged program had 1.189, 1.172 and 1.043; 1.124 beside the burst for 1.060. Chats at 24 and 32 users 1.236 and 1.185 for 1.221 and 1.168. The other loads are level with it.
- **Not better:** two pictures a question at 24 users, 1.081. With one user two pictures a question are 1 % slower than in the judged program, 1.186 of vLLM's, and chats still wait 0.55 s at the longest for vLLM's 0.48. At 32 chats the longest first wait is 1.10 s, 1.08 for `6184dd2c60c1` beside it and 1.50 for vLLM, and two answers ran in circles there, none of vLLM's.
- **A mark that it missed before it landed:** on older questions, where seven or more come at one moment by the form of the load, its longest wait at 32 users was 1.27 s for the 1.24 of the main before it and vLLM's 1.24. With seven questions at one written moment it is sooner, 1.15 s for 1.20; with eight it is not later, 1.28 for 1.29.

## The release commit

`f402a5be9cbf`, the commit of the MI210 release but for three files that no server runs, **missed one of three marks beside `bb2dafda2251`, so it is not shown to be no slower.** The two ran at one time on the two halves of a machine and changed halves, without vLLM, on the older questions: seven loads with four starts of each program, and six with one picture a question at 32 users.

- **Missed:** with one picture a question at 32 users the longest wait for a first token is 1.30 s for 1.22, 1.067 times as long; at most 1.05 was allowed. The first four starts gave 1.05000, over the mark by a hair, and the one replay that the rule allows did not mend it. An equal server misses in 2 or 3 of 100 (simulated).
- **Longer too, without a mark:** that wait is 1.20 times as long with one picture a question at 24 users and 1.11 times in chats at 32.
- **Held:** tokens a second are 1.000 of `bb2dafda2251`'s in the mean of the seven loads (0.995 was asked) and 0.995 at the lowest, one picture a question at 24 users (0.98 was asked).
- **No cause is found.** The likeliest landing (#26590) was tried against the main before it, eight starts each, and does not show: the mean of the longest 5 of 100 waits is 1.002 times as long, with an error of 2.6 %.
- **Answers' quality:** its own 160 answers lie 0.0033 under the exact model's best token on the average, 0.0046 with two errors. The limit is 0.015.

The leads over vLLM above are those of `6184dd2c60c1` and, as a look, of `bb2dafda2251`. They are not carried to this commit.

## Main after the release commit, 30 December 2026

Main at `4a30e2fda0e2` is no slower with pictures than `bb2dafda2251`, by the same three marks that `f402a5be9cbf` was asked. The two ran at one time on the two halves of a machine and changed halves, without vLLM, on the older questions: seven loads, eight starts of each program, four machines.

- **Held:** the longest wait for a first token with one picture a question at 32 users is 0.98 times as long (1.05 was allowed); tokens a second are 1.002 in the mean of the seven loads (0.995 was asked) and 0.999 at the lowest, chats at 32 users (0.98 was asked).
- **Against it, asked by no mark:** that longest wait is 1.05 times as long with one picture a question at 24 users, 500 ms for 477.
- **Not said:** that it is quicker, or why `f402a5be9cbf` missed; the longest wait's ratio is sure to some 6 % only. The leads over vLLM above are not carried to this commit either.
- **Answers:** 160 of its own judged right, 0.0034 where 0.015 is the limit.

## The release R4, 30 December 2026

**By [the bar](../../../docs/performance-curves.md#the-bar) `840fe636` misses one of the 18 loads, the burst, by the slowest tenth of the time per output token alone: 0.934 and 0.980 in its two starts. At the other 17 it is ahead of vLLM in all four numbers, in every start.** `6184dd2c` missed three: one picture a question at 32 users and the questions beside the burst are won now, and the burst's miss is smaller, 0.893 to 0.965 then. Two starts a load side by side, over vLLM's four saved starts of 29 December, the same questions; the lesser start:

| Load, users at once | Tokens a second | First token p50 | Time per output token p50 | p90 |
|---|---|---|---|---|
| one picture a question, 1 | 1.181 | 1.249 | 1.138 | 1.066 |
| 3 | 1.314 | 1.424 | 1.369 | 1.310 |
| 8 | 1.295 | 1.431 | 1.176 | 1.167 |
| 12 | 1.240 | 1.427 | 1.221 | 1.211 |
| 24 | 1.294 | 1.907 | 1.150 | 1.206 |
| 32 | 1.120 | 1.937 | 1.030 | 1.038 |
| chats, 1 | 1.112 | 1.051 | 1.203 | 1.094 |
| 3 | 1.177 | 1.201 | 1.402 | 1.377 |
| 8 | 1.192 | 1.338 | 1.360 | 1.183 |
| 12 | 1.145 | 1.232 | 1.321 | 1.170 |
| 24 | 1.210 | 1.436 | 1.328 | 1.270 |
| 32 | 1.173 | 1.526 | 1.178 | 1.157 |
| two pictures a question, 1 | 1.204 | 1.065 | 1.196 | 1.113 |
| 8 | 1.213 | 1.182 | 1.263 | 1.135 |
| 24 | 1.094 | 1.124 | 1.054 | 1.027 |
| chats, users who come at their own times | 1.048 | 1.318 | 1.336 | 1.274 |
| one picture a question, 24, beside the burst | 1.192 | 1.913 | 1.078 | 1.042 |
| the burst: eight questions at once, three times | 1.237 | 1.236 | 1.018 | **0.934** |

With 32 users `b583181b`, whose steps with pictures are the same, passed too in eight of eight starts a load, its least numbers 1.018 and 1.123.

- **The longest wait for a first token with one user is longer than vLLM's:** in chats at 0.862 and 0.872 of its speed, with two pictures a question at 0.981 and 0.992. In the mean the first token is ahead there, 1.057 to 1.091.
- **The burst is 24 questions a start,** and vLLM's own four starts part there by up to 11 % at p50 and 5 % at p90.
- **The smallest leads lie inside vLLM's own scatter:** 2.7 % at p90 with two pictures a question at 24 users, where its four starts part by 3.9 %; 3.0 % at p50 with one picture a question at 32, where they part by up to 3.5 %.
- **vLLM played on another day and on other machines,** and the questions were made for this table.
- **One question of the chats with 32 users ends in a repeat** in 15 of 22 of our starts and in none of vLLM's four. The exact model repeats there too, depending on the last bit of the scaled picture, and every token inside the repeat is its best one. The client hangs up on it.
- **Answers:** 160 of this commit judged right, on average 0.0036 under the exact best, with two errors 0.0052 where 0.015 is the limit; vLLM 0.0086.

## Why it is as fast

- A step beside decoding requests takes at most 1,024 tokens (#25466), and two MI210s add small results by vLLM's kernel for that and not by RCCL (#25492): the longest pause inside an answer is half of what it was.
- Once five requests wait for image encoding, three images are encoded in a row and read by one step (#26303).
- Since #26318 requests that come later wait for the next step, and a request with a picture and a longer question has a step size of its own, 384 batch tokens.
