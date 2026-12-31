### The target `mi210-drafter`: Llama 3.1 8B with a draft head from another checkpoint, on two MI210s

This is the model of [`mi210`](05k-target-mi210.md) on two GPUs, from the same weights, with a small network beside it that proposes tokens. What that page says of the weights, the kernels, the attention and
wrong numbers holds here too. This page says what differs.

**In short.** *Claimed and proved:* what holds of every served target. A draft token never becomes a token of an answer because it was proposed; the model itself gives each token that a client is told.
*Only tested:* that its kernels calculate right. Its tokens and its speed were measured in servers on two MI210s (below). The share of right draft tokens and the speed beside the plain target are of commit `40c5e66058c1`, before it was joined with `main`; a second table of its speed is of main at `7535d2f6bd5e`.

**What it does.** After each step the draft head proposes up to three draft tokens for every request that generates. The model's next step runs the request's last token and those draft tokens together, each in
a batch token of its own, and the model's own scores say which stand: those before the first that does not match are accepted, and the model's own token follows them. A rejected draft token costs time and no token.

- **Two sources of draft tokens.** Each request's own prompt and answer are searched first, as `mi210` does. Behind a match of four tokens or more the request takes up to five draft tokens from there; behind a shorter one, or none, the
  draft head's three. Never both in one step. If every running request has its draft tokens from its text, the head proposes nothing and only keeps its cached positions.
- **The draft head is other people's work.** It is one layer of an EAGLE-3 network, EAGLE3-Llama-3.1-8B-Instruct on Hugging Face at `debc7c5b3743475f52d5526facc19917d653d5d4`, by Nebius, under CC BY 4.0. Its authors
  say that it is subject to the Llama 3.1 Community License too, since it was trained on answers of Llama 3.1. It is not in this repository. `tools/drafters/make_drafter.py` makes `drafter.safetensors` from the published file: the tensors
  get other names, its numbers are rounded to 16-bit brain floats, in which the model's stand
  too, and the table of its tokens holds tokens in the place of distances.
- **What it was trained on,** by its authors: the data set Infinity-Instruct-0625, general instructions, with answers by Llama 3.1 8B. Not on the recorded sessions of coding agents by which this server's speed is measured, as far as they
  say. That set is by the same publisher, so whoever reads the speed should know it.
- **The served checkpoint** is the model's folder with that file in it, and with the head's settings under `drafter` in `config.json`. `coral pin` writes the digest of each file down, and a start checks them. Nobody checks that `drafter.safetensors`
  was made rightly: a wrong one costs draft tokens, and so time, and no token of an answer.
- **It attends to the last 2,048 tokens** of a request and no farther. Its authors' code attends to the whole text, but the network was trained on short texts and proposes noise at the end of a long one. Counted with the exact
  model along 53 recorded answers in two halves: 2.68 and 2.60 tokens a step with 2,048, 2.70 and 2.59 with 4,096, 2.42 and 2.25 with 512.
- **At a page's border it sees token 0.** The head's row for a token is made from the next token too. For the last token of a page of 16 that next token is another request's business, since a later one may use the page with another text behind it. So the row is
  made with token 0, which is `!`. The head's first draft token there comes from a pass of its own, which is given the real token, so it is asked at that place too. The kept row still costs right draft tokens, 2.8 % of the head's at 32 users, and no token of an answer. Now and then the head reads that `!` as text and proposes three of them. Eight servers that ask the head at such a place have played on 29 December 2026 (commits `4157ade7` and `2deb58da`), and none refused a pass; what it gains was not measured. The other numbers on this page are of servers that did not ask there, and lost another 5.8 % of the head's right draft tokens by it.
- **It chooses among 32,000 of the model's 128,256 tokens.** One that it does not have it never proposes; the model gives it as it gives any other.
- **Step plans:** the step sizes of `mi210` on two GPUs. Behind each of them stand two plans of the draft head: one that keeps its cached positions and makes three draft tokens, and one that only keeps them, for a step after which
  no request wants a draft token of it.
- **What a draft token may see:** the head keeps keys and values of its own in the pages that requests share. They stay on the card when their page goes to host memory, and are not there when it comes back: behind such a page the head sees
  only the tokens that come after it. That costs right draft tokens, how many is not known, and no token of an answer. A pass reads a request's from the first one that a pass made for this
  text, as on [the page of wrong numbers](05i-wrong-numbers.md). Which token stands behind a cached position of the head is the scheduler's word: a wrong one could cost draft tokens, and no token of an answer.
- **What other requests change of an answer:** as on the other page. Whether a draft token was submitted also decides in which step a token is calculated, so the last digits of its scores can differ from the plain server's, and by them now and
  then a token.
- **Kernels beside the plain target's:** small ones that PyTorch's compiler writes from PyTorch's own operations, for the row that the head starts from, for its input, for the turn of a key, and for the pick of its token. Its attention is
  vLLM's split pair, over a table of the request's last pages that a small kernel of this project makes in front of it (`split_kv_last`). Its products are AMD's library's, and for up to four rows of keys and values this project's kernel for few rows.

What was seen for the rows of the trust base:

| Row | For this target |
| --- | --- |
| `graph-faithful-replay` | Its step plans and the head's may run as captured graphs. Six of the ninety-six plans were compared with their launches made one at a time, on two MI210s, by their hashes in `release/replays/mi210/drafter-two-gpus.txt`, which names the day, the job and the commit of the program (which files of its code of capture and launch have changed since, and whether a reader judged that or a card owes it, stands in `release/replays/mi210/judged`): the target's steps for 24 and for 32 requests with a batch token each and for 32 at 2,432 batch tokens, where AMD's kernel reads the prompts, and the head's passes behind each of the three. Each had 300 rounds of its graph queued by four, 100 one at a time and 100 of its launches without a wait. No byte differed, and all planted differences were seen in every round; the list says of how many kinds. The plans are those of a start with 24,000 pages; a start without an option has more, and other hashes. Not compared: the other ninety plans. Not looked at: the weights, the pool and the block table as a whole, and buffers without a value after the step. |
| `kernel-contracts` | Of this target's 848 contracts 372 had been asked of an MI210 for other targets; 469 more stand in a step or a pass of it, and on 29 December 2026 each of them was asked, at every step size, by the program of `35846b9a3f22`: no fault. The other 7 stand in no step and no pass. Asked were, for the 46 in a step, the memory that they touch, their numbers, the captured graph, and what other items of the step change (44; two have one request alone); for the 423 in the head's passes the memory alone. Those 423 state no number, so no contract says which number would be wrong: a wrong one costs draft tokens, and so time, and no token of an answer, and no judge of tokens sees it. Two step sizes had a text of 131,056 tokens beside them. In 49 contracts of the passes a planted mistake did not show at first: a wrong address of a norm's weight in 37, for all four of those weights are 1 in every place, as their authors published them, and in 12, `last_pages`, which page stands where. Asked once more by a better form of the program, which lays other numbers there, every one was seen, with no fault. Four of the head's kernels (its input's two norms, the turn of a key, its attention, the pick of its token) were held against other arithmetic. Beside arithmetic in 64 bits on one MI210, by the served objects and at the step sizes of the server (29 December 2026), the norms and the turn were off by the rounding alone, and the attention over texts of 1 to 131,072 tokens was off by at most 0.0046 of a row's size beyond the rounding of its result; every page number that `last_pages` writes was right for 930 rows, and with a request's first page moved by one just the 24 rows that it concerns were wrong. The pick of the token, which also reports a row with a number that is not finite, was right for 2,048 rows beside a count on the host, 1,408 of them with such numbers. That does not say that the head is put together as its authors did: how often the server's draft tokens are right beside their code, place by place, is what asks that. Along 919 answers that a server of commit `40c5e66058c1` gave with 1 to 32 users (39,165 steps with the head), its draft tokens were right 0.997 to 1.012 times as often, load by load, as those of their code when it is given what the server gives the head, token 0 at the pages' ends among it (below). Beside their code with the real tokens it is 0.96 to 0.98 times at the places where the server asks, and 0.89 to 0.92 times over all. |
| `device-runs` | Nine starts on two MI210s each (29 December 2026, commits `a5b6070409d0`, `40c5e66058c1` and `c55582293a68`), with 1 to 32 users: every question was answered to the end, no launch was refused, and with the last two commits no draft pass calculated a number that is not finite. |
| `pdl-wait-first` | Does not arise: the instruction is NVIDIA's, and no kernel of an MI210 has it. |

**What was asked so far, without a server.**
- The plan verifier takes every plan of it, as a start gives them, and each kernel is a declared one (29 December 2026, at `289d4a91`).
- The head's graph against its authors' step: 17 tests of 17. Whether the head as served proposes what its authors' code proposes on a long answer was counted with the exact model, not with these kernels.
- **Bare on two MI210s,** its kernels with the queue full, in milliseconds (29 December 2026). No server has these numbers:

| Requests | One pass | Three passes | The part that keeps its cached positions |
| --- | --- | --- | --- |
| 1 | 0.66 | 1.93 | 0.19 |
| 3 | 0.67 | 1.96 | 0.20 |
| 12 | 0.73 | 2.12 | 0.20 |
| 32 | 0.90 | 2.63 | 0.20 |

**Its tokens,** in four starts of commit `40c5e66058c1` beside main's plain target, each against the exact model's scores: 560 answers of each, 200,140 tokens with the draft head and 199,762 without. More than 1 under the exact model's best stood one token with it and none without, more than 0.25 under it three and ten, and no answer was harmed. The one is a token that the plain target has given at the same place too. Judged were 100 short questions four times and 40 of 307 recorded questions at 32 users four times; those with fewer users in the first start alone, 124 answers. Between 36 and 51 % of the tokens on recorded sessions stood behind an accepted draft token of the head.

**Tokens a step of a request,** measured in a server of commit `40c5e66058c1` and in main's plain target beside it: 2.95, 2.76, 2.74, 2.92, 2.90 and 2.82 with 1, 3, 8, 12, 24 and 32 users, for 2.24, 1.82, 1.91, 2.16, 2.04 and 1.93.

**Whether the head still proposes as well,** measured on 30 December 2026 on two MI210s: main at `33688717737b` beside main at `f19fdc33bc97`, two starts of each, 24 users, 467 recorded questions. The model accepted 0.504 and 0.500 of the draft tokens that a step took as input, for 0.502 and 0.504. Of
the steps of a request with draft tokens, the first one was accepted in 0.660 for 0.659, the second in 0.474 for 0.474 and the third in 0.348 for 0.350, each the mean of two starts. The mark, written before, was a fall of not more than 0.02 in each of the four numbers, and it held. **This says that the head's proposals did not get worse between the two commits, and not that its numbers are right.** Draft tokens from the request's own text are counted
in it too, and so is a short warm-up with made-up prompts, the same on both sides. In nine starts of `40c5e66058c1`, on other questions, the share was 0.523 to 0.528; nothing is concluded from the difference.

**A draft pass that calculates a number that is not finite** says so itself: the server then uses none of its draft tokens, and no later request finds the pages of that request.

**The time that the head adds to a step,** by the clients' clocks with 1 user, where nothing else runs: 1.7 ms where the request has no draft token (10.3 for 8.7), 1.3 with three (11.2 for 10.0), 1.0 with five (12.2 for 11.1). A step with 2,432 batch tokens of a prompt takes some 6 ms more, of 260 to 270.

**Its speed beside main's plain target,** MEASURED on 29 December 2026, `40c5e66058c1` beside `2c9b9a522b9d`, recorded sessions, by rules written before each play. What speaks against it first:

- **A client that asks as soon as it has its answer waits longer for the first token:** 0.989, 0.953, 0.870, 0.953, 0.948 and 0.938 times as fast with 1, 3, 8, 12, 24 and 32 users. The questions come sooner, since the answers end sooner, and more prompts wait for each other. With the plain target's arrival times given to both, four rounds, the first token came 0.999, 0.999, 1.014, 1.000 and 1.005 times as fast with 3, 8, 12, 24 and 32 users.
- **The gain lies in the long answers.** Question by question there is none on recorded sessions with 8 users and more (0.97 to 0.99).
- **Whole answers, the seconds of all of them added up:** 1.066, 1.133, 1.065, 1.034, 1.031 and 1.060 times as fast with 1, 3, 8, 12, 24 and 32 users, four rounds, with an error of 0.2 to 3.1 %. On 100 short questions, question by question, 1.42 times with 1 user and 1.30 with 8, in a first reading.
- With the arrival times given, main fell behind them in one round of four with 24 users and in two with 32, so those rounds say nothing of the head's gain.

**On the questions of the judged rows,** main at `7535d2f6bd5e` with the head gave 1.02 to 1.04 times the tokens a second of main at `f402a5be9cbf` without it with 1 to 32 users, and did whole requests 1.02 to 1.13 times as fast; the first token came 0.93 to 0.98 times as soon in the mean wait, 0.87 to 0.98 question by question, and with 24 and 32 users more short questions waited over 3 s for it: [`SPEED-DRAFT-HEAD.md`](../../engines/llama31/mi210/SPEED-DRAFT-HEAD.md). 488 of the
answers with the head were judged against the exact model's scores: none stood more than 1 under its best, one more than 0.25, and no answer was harmed.