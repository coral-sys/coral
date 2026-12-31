# Measured speed of Gemma 3 27B, text, on two MI210s

The claim says nothing of speed. The server with pictures has a [page of its own](SPEED-PICTURES.md). Everywhere 1.00 is level with vLLM 0.34.0, more is better for Coral, unless a table says that it holds one Coral over another.

**In short.** By all four numbers of [the bar](../../../docs/development.md#the-performance-bar) Gemma's text beats vLLM at 1, 3, 8 and 12 users on recorded coding sessions, and at 1 to 32 users on a pool of requests where nobody pauses. **On the sessions it misses one of the four with 24 users, the slowest tenth of the time per output token: 0.77 of vLLM's speed on the two sets of the table, 0.60 on two others.** With 32 users that number is level, 0.96 and 1.08 in two looks. Numbers are of the release R4, `840fe636`, 30 December 2026, over vLLM's saved starts.

## What speaks against it

- **The slowest tenth of the answers is written more slowly than vLLM's with 24 users,** 202 ms a token for 155, in both plays; with 32 users it is not told from level, for the same server gave 0.958 in an earlier look and a start scatters by 15 to 18 %. Beside a crowd of prompts each token waits for a step that reads prompts, some 0.75 s, where a step of answers alone takes 0.06. Coral reads first: its middle first token comes some four times as soon there. On two other sets of 24 chats, over one saved start of vLLM's a set, that tenth stands at 0.60 in the mean of four plays, 0.51 to 0.70; the other three numbers are ahead there, 1.45, 2.42 and 1.17. Steps with prompt tokens make the whole gap: 97 % of the time of these answers goes there, 131 steps an answer of 0.74 s each, for vLLM's 45 of 2.9 s. So all of Coral's writers lose a middling amount and few of vLLM's lose more; the mean of the slowest tenth is ahead, 332 ms a token for 418. By a replay a prompt step 10 % quicker as a whole gives 1.08 there and harms nobody; shorter ones harm the first token. The known pieces of that step together are worth at most 4 %, all of it reckoned and none measured. A rule that gave answers a share of the time cured it and [left main again](#a-share-of-the-time-for-answers-and-why-it-left-main).
- **The mean first token on the pool of 467 requests is later than vLLM's with 24 users,** at 0.94 of its speed, and that of questions with over 8,192 new tokens at 0.92, while the middle one is ahead. With 32 users the mean is ahead, 1.18, and the long questions' is not, 0.84 and 0.96 in two starts. Some 40 to 60 short questions wait half a minute and are passed by later ones. Counted with the real scheduler on simulated GPUs, four of five of them (44 of 54 in two plays) wait for room before they get a place: their earlier text has to come back from the host's memory, the store is full, and questions that need less go past. The rest wait behind earlier ones.
- **vLLM's plays are saved ones,** of 28 and 29 December, and it had the best settings that we tried, which need not be its best. A start's p90 of the time per output token scatters by 15 to 18 % at 24 and 32 users.

## The numbers

By the four metrics of [the bar](../../../docs/development.md#the-performance-bar), the lowest of the four in bold where it is under 1.00.

**Recorded coding sessions, users pause** (14 starts of `840fe636`, 18 plays, held against all of vLLM's saved starts on the same questions, all answers together; the questions that count are those behind each chat's first ones):

| Users at once, chats | Tokens a second | First token p50 | Time per output token p50 | p90 |
|---|---|---|---|---|
| 1, 3 | 1.342 | 1.309 | 1.530 | 1.609 |
| 3, 5 | 1.361 | 1.325 | 1.543 | 1.389 |
| 8, 10 | 1.359 | 1.680 | 1.331 | 1.401 |
| 12, 12 | 1.261 | 1.863 | 1.186 | 1.258 |
| 12, 24 | 1.387 | 1.597 | 1.126 | 1.088 |
| 24, 24 | 1.375 | 3.883 | 1.140 | **0.769** |
| 32, 32 | 1.397 | 4.119 | 1.098 | 1.079 |

**467 recorded requests, nobody pauses** (two starts of `840fe636` a level over vLLM's two, the lesser start in each number):

| Users at once | Tokens a second | First token p50 | Time per output token p50 | p90 |
|---|---|---|---|---|
| 1 | 1.359 | 1.270 | 1.315 | 1.331 |
| 3 | 1.220 | 1.346 | 1.083 | 1.160 |
| 8 | 1.156 | 1.283 | 1.081 | 1.036 |
| 12 | 1.147 | 1.332 | 1.006 | 1.288 |
| 24 | 1.138 | 1.723 | 1.218 | 1.378 |
| 32 | 1.152 | 3.129 | 1.081 | 1.360 |

**Chats with the turns, lengths and pauses of real ones** (the words are not people's) were not played beside vLLM. Beside the release R2 main at `4a30e2fda0e2`, with the text of chats kept, gave whole answers 1.073 times as fast (1.034 to 1.112) with 32 users. Main at `985e0e1b` before it had missed its mark there, 0.977 where 0.98 was asked, and led to the [fault below](#chats-that-lost-their-text).

**Answers,** each token scored by the exact model. 88 of this commit's own at 1 to 32 users on recorded sessions, 24,035 tokens: none lies more than 1 in log probability under its best, 4 more than 0.25, all with 1 user (vLLM: 0 and 5 of 24,948). 40 of the pool's 467 requests at each of six levels, 21,131 tokens: 0 and 9 (vLLM: 0 and 7 of 21,164). All 467 with 32 users, one start, 51,504 tokens: 0 and 26 (vLLM: 0 and 24 of 51,565). 60 of chats that go on from the server's own answers, of `2e18d849` with the same policy, contracts and plans, 27,731 tokens: 0 and 4. No answer is harmed.

## A share of the time for answers, and why it left main

While eight or more answers were written and more than seven prompts with 25,000 unread tokens together waited, steps of answers alone went behind each step with prompt tokens until they took three eighths of its time. It was on main for an hour and a half on 30 December (#27393, out by #27398).

With the rule over without it, more is better for the rule; every row read by two programs, one of them blind:

| Load | First waits, all added up | Whole answer | Tokens a second | Time per output token p90 |
|---|---|---|---|---|
| **467 requests, nobody pauses, 24 users** | **0.500** | 0.967 | 0.935 | 2.012 |
| **the same, 32 users** | **0.586** | 0.985 | 0.949 | 2.184 |
| sessions, 24 users, the sets that chose its numbers | 0.859 | 0.998 | | 1.852 |
| sessions, 24 users, two sets that did not | 0.944 | 1.008 | 1.010 | 1.688 |
| sessions, 32 users, the sets that chose them | 0.943 | 0.991 | | 1.474 |
| such chats, 32 users | 1.015 | 0.997 | | 1.013 |

**Where nobody pauses the crowd never goes.** Eight requests write, the rest wait, reading gets less of the time, and the order gives what is left to the short questions: those with over 8,192 new tokens waited 3.5 times as long, 239 to 245 s at the longest for 167. The bar did not show it: all four numbers passed over vLLM there, 1.065 at the least, while the mean first token fell to 0.46 of vLLM's speed. So a change of the order is asked for the mean first token, the first token of long questions and the time of the whole pool too.

**50 other forms were replayed** on the pool and the sessions at once, and none brings the slowest tenth over vLLM's at 24 users without harm. A bound on what one question may wait for the rule, 5 s, costs the pool a quarter of its first waits: each delay is handed on to the next question. The rule only from 500,000 unread tokens on leaves this pool alone and gives 1.14 at 24 users and 1.37 at 32; it would lock on a pool with longer prompts.

## Tried and not in

Each beside main of its day; so that nobody begins there again.

- **For the slowest tenth of the time per output token:** the rule above, and before it the same without its crowd (#26899: harm to chats by a replay); a limit on a step's time in place of it (a replay: small limits lose 3 to 16 % of the tokens a second, large ones the tenth); short prompts that ride along in the answers' steps (a replay: what the first token gains the tenth gives back); a better price for draft tokens (at most 4.7 % fewer steps).
- **For the first token at 24 users:** nobody passes the first in line that lacks room (four pairs: mean 1.069 where 1.08 was asked, median **0.831**); the pages of the last 1,024 tokens that no conversation goes on from given up first, the longest text copied to the host first, several texts in one copy (counted on simulated GPUs: 17 to 19, 39 and as many questions overtaken as before, 22). A rule of who waits only moves the wait.
- **Draft tokens from the answers of all requests,** as vLLM's `suffix` finds them and DeepSeek-V2-Lite's server here: 1.22 times the tokens a step where nobody pauses, 1.11 to 1.22 on sessions (counted on saved answers), so whole answers some 1.07 to 1.12 times as fast with 1 and 3 users and 1.02 to 1.05 with more (a replay of whole steps). But quicker answers bring the next questions sooner into the line: where nobody pauses the mean first token would come at 0.88 to 0.94 of its speed from 8 users on. Not built. It would also let the time of an answer tell what another user was told.
- **For text read twice:** a request waits while another one reads the beginning that both share (ten pairs: 0.8 points less read again, where 1.5 had been asked).

## Chats that lost their text

From 28 December until #27285 a server lost the text of chats from its 65th conversation on, and every fifth later question read it all again; the release R2 has that fault. The window before a conversation's last prompt kept its place on the host for as long as the text lay on the GPU, so 64 conversations filled that store. Now it keeps it only while the answer is written. Since then 7 of 466 later questions of new chats found nothing, for 86 of 500 before.

## What stands behind these numbers

- **The verdict of 29 December.** Main at `396f680f` was judged faster than vLLM at all seven loads of recorded sessions by a rule sealed before, at 8 and at 12 users with 12 chats on questions that no server had been given: 1.310 to 1.472 in tokens a second, 1.305 to 1.529 in the whole request. The commits since were each held against it and are no slower over all loads by more than 3 %. R4 meets the same marks: whole request 1.007 of its speed, first waits 0.992; with 24 users the whole request leans to 0.960, by two starts.
- **The load of sessions:** runs of public software agents (nebius/SWE-rebench-openhands-trajectories, CC BY 4.0) in Gemma's chat form; lengths, pauses (15 s at the most) and shared beginnings of recorded coding sessions (TraceLab v0.0.1, CC BY 4.0). Each prompt is the recorded talk, word for word, for both servers. No server was told an answer's length.
- **The 467 requests** have the same sources. A user asks the next question as soon as the answer is there, up to the recorded length.
- **The first token** is counted to each server's first packet. vLLM's holds two or three tokens, Coral's one, so Coral looks a little sooner than it is.
- **vLLM's settings:** steps of 8,192 tokens, 3 draft tokens from the text (`suffix`), 160 GiB of host memory for idle chats (200 at 32 users), its own waiting order (`--cache-aware-admission-window 32`, threshold 0), 0.96 of the cards' memory, and a file of this project by which RCCL adds up between the cards. Tried besides: steps of 2,048, 4,096 and 16,384; no draft tokens, 5, and up to 5 with verification that adapts; plain arrival.
- **Coral's start line:** a plain start, with `--enable-prompt-tokens-details on` alone. By itself it kept 1,024 window pages, 122,000 and 4,096 pages of host memory and the ends of prompts there.

## How it was run

- **vLLM** in its official image for ROCm 10.0, with its Triton attention, prefix cache on, at most 32 requests a step.
- **ROCm:** the two servers did not run on the same one. Coral ran on its pinned files of ROCm 10.2.0 and RCCL of ROCm 7.2.0.
- **Machines:** two of the four MI210s of a node with 128 cores on two sockets, Coral alone on it.
