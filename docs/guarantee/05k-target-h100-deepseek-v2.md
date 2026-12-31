### The target `h100-deepseek-v2`: DeepSeek-V2-Lite on one H100

This page holds what is said of this target alone. What holds for every served target stands on the pages beside it.

- **Serves** on one H100, and on no other number.
- **Last started on an H100** at commit `985e0e1b`, on 30 December 2026. How a server loads its weights has changed since, and no H100 has run that yet.
- **How fast, beside vLLM:** a sealed curve, its marks and program written down before its first request, on NVIDIA H100 80GB HBM3 cards (driver 580.196.07) on 30 December 2026 with main's server (commit 985e0e1bd8de023f5cc47444571c66a2c3938039), 467 questions of recorded coding sessions whose users never pause, two starts a level; both servers proposed up to five draft tokens.
  **Behind vLLM 0.34.0:** a token of an answer at 8 users (0.999), a token of an answer at 12 users (0.982), a whole answer at 24 users (0.998), a token of an answer at 24 users (0.998), a first token at 24 users (0.994); question by question also a whole answer at 32 users (0.993), a token of an answer at 32 users (0.980). The longest wait for a first token: 2.1 s for 1.3 at 8; 3.1 s for 1.7 at 12; 3.4 s for 2.0 at 24; 3.4 s for 2.7 at 32 users.
  Our two starts lie up to 1.8 % apart in a whole answer, 1.6 % in a token and 4.5 % in a first token: what is nearer to 1 than that is level.
  vLLM played once, on 29 December 2026, on another machine and not beside this server.
  **The answers:** 40 questions a level of both starts were judged, at all six levels, each token by the model's exact scores: 4 of 20,177 and 7 of 20,818 lay more than 1 under the best one, of vLLM's 7 of 20,409, which is level, and no answer is spoilt. On other questions, 320 a level at 24 and 32 users, one start, 10 of 51,239 of this server's did and 15 of vLLM's 50,870, and no answer is spoilt. The first 80 of them gave 6 and 1; the 240 asked after them, by a rule written before their scores, gave 4 of 35,547 and 14 of 36,035. That does not show this server to be the more exact one. At 1, 3, 8 and 12 users these questions were not judged.

  **Its longest wait for a first token is 1.3 to 1.9 times vLLM's from 8 users on,** in both starts: 2.1 s for 1.3 at 8, 3.1 for 1.7 at 12, 3.4 for 2.0 at 24, 3.4 for 2.7 at 32. Each time it is one of the 85 requests that add over 8,192 tokens to their session: this server reads the prompt with the fewest unread tokens first, and one that has waited 2.5 s still has its own reading before it.
  In the mean those 85 wait as long as with vLLM or up to a seventh less.

  **By [the bar](../performance.md#the-bar)'s four metrics it misses at 8, 12, 24 and 32 users,** in both starts by the median time a token. **2 of 6 levels pass in every start.** Missed, by the number of users: time a token p50 0.963 and 0.997 at 8, 0.927 and 0.945 at 12, 0.981 and 0.935 at 24, 0.971 and 0.989 at 32; time a token p90 0.964 at 8, 0.996 at 32; tokens a second 0.985 and 0.986 at 12, 0.966 and 0.983 at 24; first token p50 0.949 at 24, 0.989 at 32. Read after the play by the harness's scorer (`tests/hardware/bench/repro/lib/score.py`) and a second program from the same records, one ratio a start, over 1 Coral is ahead; the last column is vLLM's own.

  | Users | the bar | tokens a second | first token p50 | time a token p50 | time a token p90 | vLLM: starts; tokens a second; first token p50, s; time a token p50 and p90, ms |
  |---:|---|---:|---:|---:|---:|---|
  | 1 | passes | 1.181, 1.197 | 1.412, 1.412 | 1.106, 1.108 | 1.329, 1.339 | 1; 250.1; 0.072; 2.4; 4.7 |
  | 3 | passes | 1.122, 1.130 | 1.391, 1.405 | 1.185, 1.104 | 1.169, 1.103 | 1; 404.2; 0.085; 5.3; 10.1 |
  | 8 | **misses** | 1.007, 1.012 | 1.330, 1.304 | **0.963**, **0.997** | **0.964**, 1.006 | 1; 626.1; 0.108; 9.0; 18.3 |
  | 12 | **misses** | **0.985**, **0.986** | 1.534, 1.491 | **0.927**, **0.945** | 1.027, 1.032 | 1; 712.2; 0.142; 12.0; 24.8 |
  | 24 | **misses** | **0.966**, **0.983** | **0.949**, 1.002 | **0.981**, **0.935** | 1.002, 1.015 | 1; 800.4; 0.223; 21.0; 44.1 |
  | 32 | **misses** | 1.020, 1.009 | **0.989**, 1.021 | **0.971**, **0.989** | **0.996**, 1.038 | 1; 834.5; 0.252; 25.8; 53.6 |

  The time a token behind the first packet alone, which judges nothing, where it parts from the table by over 1 %: p50 at 1: 1.127, 1.130; p90 at 1: 1.355, 1.365; p90 at 3: 1.188, 1.121.

  The same starts by the sum of all times:

  | Users | Whole answer | Token of an answer | First token | The same three by question | Each start | Longest wait for a first token, s, for vLLM's |
  |---|---|---|---|---|---|---|
  | 1 | 1.214 | 1.234 | 1.171 | 1.195, 1.167, 1.236 | 1.215/1.213; 1.234/1.233; 1.172/1.170 | 0.5 and 0.5 for 1.4 |
  | 3 | 1.146 | 1.136 | 1.187 | 1.172, 1.144, 1.284 | 1.136/1.156; 1.130/1.143; 1.161/1.213 | 0.8 and 0.8 for 0.8 |
  | 8 | 1.021 | 0.999 | 1.173 | 1.056, 1.010, 1.309 | 1.016/1.027; 0.991/1.007; 1.187/1.159 | 2.1 and 2.1 for 1.3 |
  | 12 | 1.017 | 0.982 | 1.306 | 1.033, 0.956, 1.411 | 1.013/1.021; 0.976/0.987; 1.315/1.298 | 3.1 and 3.1 for 1.7 |
  | 24 | 0.998 | 0.998 | 0.994 | 1.003, 1.009, 0.972 | 0.996/1.000; 0.998/0.999; 0.985/1.003 | 3.4 and 3.3 for 2.0 |
  | 32 | 1.010 | 1.003 | 1.057 | 0.993, 0.980, 1.054 | 1.004/1.017; 0.996/1.010; 1.053/1.061 | 3.4 and 3.4 for 2.7 |

  vLLM's time over ours, the same questions to the same token, by the sum of all times: over 1 this server is quicker. A token and a first token are the seal's own scores; the whole answer is read by a second program from the same files.

  **Where users pause,** as they did in the recordings, main's server of the same commit was ahead in each sum: 24 and 32 users, 277 and 298 questions, one start beside one of vLLM's on another machine and day. A whole answer came 1.08 and 1.10 times as fast, a token 1.06 and 1.05, a first token 1.23 and 1.48, and the longest wait for one was 3.3 s for 3.5
  and 4.2 for 4.6. First tokens of two starts of one program have differed by 17 % there.
  Of 80 of these questions 1 of 19,534 tokens lay more than 1 under the exact scores' best, of vLLM's 4 of 16,830, and no answer is spoilt. One answer of 2,048 tokens that runs in a circle has two tokens over 7 under the best; copies of the exact model, rounded to 16 bits, choose the same two in 3 of 96 and 17 of 48 tries.
  **Why a token comes later at 12 users:** a step of the answers takes as long as vLLM's, 33 ms, and gives an answer 2.2 tokens for 2.3, counted from the pieces in which the answers came.
  **Changed since that commit, and not played:** how long a small line of prompts waits. It was 50 ms, and is three steps of the answers now (below).
- **Which prompts share a step:** the attention of a step with prompts has a quick form that holds 40,960 tokens of text. Behind the first prompt of a step a piece of more than 512 tokens goes in only if
  the texts of all such prompts fit there together; else it waits, until it fits or stands first, and nobody who came later passes one that has waited for 2.5 s. The order decides who is read when, and no token of an answer.
  Measured on one NVIDIA H100 80GB HBM3 (driver 580.196.07) on 29 December 2026 in an unverified trial with the same rule (commit a64543ba0bfd35e22a9f4d873766370e53291b62), one start, 513 questions of recorded lengths whose users never pause:
  beside the same server without the rule a whole answer came 1.07 and 1.05 times as fast at 32 and 24 users, a first token 1.09 and 1.11, a token 1.06 and 1.04.
  **The 2.5 seconds** were played on that load at 32 users alone (commit 82a1f32dcf4bade4b8f896159f835237e24f95d7, one start beside one with 12 s): the longest wait for a first token fell from 6.6 to 3.9 s, vLLM's was 2.9, and whole answers and the time a token stayed.
  It is a tuned number, chosen on the very load on which it was played, one start; 24 users who never pause were not played with it. On other recorded sessions an earlier replay had 5 s give back 40 % of the first token's gain at 32 users; that was not asked on a card.
  **Where users pause** this rule, the 2.5 seconds and faster attention kernels, which are not in this server, were played together (commit 82a1f32dcf4bade4b8f896159f835237e24f95d7, one start beside one without the three, 277 and 298 questions at 24 and 32 users): a whole answer came
  1.03 and 1.03 times as fast, a first token 1.04 and 1.02, a token 1.04 and 1.03, and the longest wait for a first token was 3.3 s for 3.4 and 4.1 for 4.5. Two equal starts differ by as much, so this shows no loss there, and no gain. What each of the three gives there was not asked.
- **Some of its runs on cards copied in another way.** This server copies each piece of a step's uploads by a call of its own, as the timed build above did. The test builds `60c4758ff`, `471e772e97dc` and `123c638a6829`, and four of those under
  `graph-faithful-replay` (`ac312fd3ca76`, `3e4ee16859d7`, `b6e5a703a364`, `f4db6a537b09`), made the driver's one call for many copies, which gave wrong bytes elsewhere ([what is trusted](50-trust.md)). Whether it did so there is not known.
- **A small line of prompts waits a little:** a step that reads prompts costs the answers beside it some 37 ms more, however little it reads. So while 12 requests or more write and at most 8,192 prompt tokens are unread, answers go on alone for as long as three of their steps take, some 50 ms with 24 writers, and the next step reads more at once.
  The line does not wait once somebody has waited for 0.25 s. It decides when a prompt is read, and no token of an answer. The target `h100-deepseek-v2-drafter` has the rule too; it was never played there.
  Measured on NVIDIA H100s 80GB HBM3 (driver 580.196.07) on 29 December 2026 in an unverified trial with the same rule (commit be9d26effbb117fcb74d3f9fb2bf7849a27abd66), one start, 513 questions of recorded lengths whose users never pause. Against the same server without the rule, by the sum of all times at 24 and 32 users: a token of an answer came
  1.06 and 1.04 times as fast, a whole answer 1.01 and 1.00, a first token 0.71 and 0.77: a token comes sooner and the first one later. **Where users pause** it was played only together with draft tokens from all answers and faster kernels, which are not part of it.
- **Draft tokens:** a request's next step may have up to seven draft tokens proposed behind its last token, found in that request's
  own prompt and answer or in the answers of all requests, finished or running, whichever has the longer match with the end of its text. Without an option the server proposes as many as are worth the longer step, by
  its own times; `--draft-tokens 0,1` proposes none: its rule then takes one token of a request a step. With draft tokens no
  step is submitted before the tokens of the last one are judged. What a draft token is and why none of them becomes a
  token that the model does not give itself stands on [the page of `mi210`](05k-target-mi210.md), whose server does the same.
- **What users may learn of each other by them:** what an answer says is the model's own, whoever's words were proposed; what another request's answer can change is the time, so whoever counts it may learn that somebody was told the same words. The server searches the newest 524,288 tokens of
  answers; no other request's prompt is among them. `--draft-tokens-from own` ends it: then each request's own text alone is searched. One request alone asks for that with `"draft_tokens_from": "own"` in its body, a key that vLLM does not have: then nothing of another's answer is proposed for it, and nothing of its own answer for others. That is tested, not proved. The pages of its prompt are shared all the same. Requests also share the pages of equal beginnings, which tells the same kind of thing about prompts; `--prefix-cache off` ends that.
  **What the answers of others bring** was measured on one NVIDIA H100 80GB HBM3 (driver 580.196.07) on 29 December 2026 in an unverified trial (commit 190566775cd4c44b988a54ed73fdf5a847354a8a), one start beside one without them, 513 questions of recorded lengths whose users never pause: a whole answer came 1.02 and
  1.04 times as fast at 24 and 32 users, by the sum of all times, which is no more than equal starts may differ by. **Where users pause it was not measured alone.** That trial took another answer's words only where the match there was the longer one. This server also lets equally long matches vote for the next token: a trial that did, together with
  other kernels and another order of prompts, gave 2.13 tokens a step at 32 users, and one with the request's own text alone 1.93.
- **Up to seven of them:** the largest build of the kernel that scores the next tokens takes 256 rows, eight of each of 32 requests. A sixth and seventh are proposed where the text agrees for long. The server of the curve above proposed five at the most.
  Measured on one NVIDIA H100 80GB HBM3 (driver 580.196.07) on 30 December 2026 in an unverified trial with the same rule (commit 731a22c0d81f6db4021dd68903bff944238c8a02), two starts with up to seven beside two with up to five, 513 questions of recorded lengths whose users never pause.
  By the sum of all times, at 32 users a first token came 0.98 times as fast, so 2 % later, a whole answer 1.01 and a token 1.02 times as fast; at 12 users a whole answer 1.03, a token 1.02 and a first token 1.09 times as fast.
  Two equal starts differed by up to 2 % in a token and by up to 11 % in a first token, so of these only the tokens a step are beyond doubt: 2.44 to 2.52 for 2.32 to 2.36. Where users pause it was not played. vLLM 0.34.0 proposed up to five in every comparison on this page.
  A client pays for it with two tokens of the longest request.
- **What they cost the next question:** when an answer ends inside a step with accepted draft tokens, a page of 16 tokens that this step filled is not kept, and the chat's next question reads it again.
  Counted on the sealed runs above: the last step filled a page in 11 to 15 of 100 answers that had a next question. No token is wrong for it.
- **What draft tokens change of an answer:** as with `mi210`, how many are proposed decides in which step a token is
  calculated, and steps of other sizes round differently; so an answer can differ from that of a server without draft
  tokens, and between two runs of one prompt alone.
- **On a card, with draft tokens:** main's server ran so for the curve above, with all 24 step sizes. An unverified test build (commit
  a4e94342) with steps of 21 of these sizes, all but those of 4,096, 8,192 and 16,384 batch tokens, ran on an NVIDIA H100 80GB HBM3 (driver 580.196.07) on 28 December 2026, with
  the chat model's weights. With five draft tokens always proposed, by the model's exact scores 5 of 23,153 tokens of its
  answers to 192 questions lay more than 1 under the best one; of vLLM 0.34.0's 23,157, to the same questions, 4 did.
  In answers to recorded coding sessions with 12 users, where the server chose how many it proposes, 17 of 59,996 tokens did
  in two starts, 0.28 in 1,000; of vLLM's with 3 guesses 9 of 35,285, 0.26; of this server's without draft tokens 4 of
  27,099 in one start, 0.15. The rule is that of the run with the chat model's weights below.
- **Step plans:** 24, over 97,329 pages of 16 tokens. Seven take one batch token of each request and no draft token: up to 1, 2,
  3, 8, 16, 24 and 32 requests. Ten take up to 2, 4, 8, 16, 24, 32, 48, 64, 96 and 128 batch tokens, of up to a request fewer than
  batch tokens and of 32 at the most, where a request may have several: its last token and its draft tokens. Seven take pieces of
  prompts, draft tokens, or both, for up to 32 requests with 256, 512, 1,024, 2,048, 4,096, 8,192 or 16,384 batch tokens together. All running requests
  have 1,557,264 tokens together. The start counts the pages: as many as the plans leave room for under the 83,373,326,336 bytes
  that they may need. `--pages` asks for fewer. In 32 starts of test builds with 29 to 31 plans, on NVIDIA H100s 80GB HBM3
  (driver 580.196.07) on 29 December 2026, 0.75 GB at the most lay on the card beside the plans, and the limit leaves 2.15 GB. Requests with the same
  beginning share its pages. Main's server of the curve above ran over all 97,329; every other run on this page is over 61,440 or fewer, but for the one that names 81,920.
- **Longest request:** 163,834 tokens, the prompt and the answer, but for the answer's last token: six fewer than the
  model's 163,840, since a step may judge seven draft tokens after a request's last one, and the session keeps a place for
  each. With `--draft-tokens 0,1` it is the model's 163,840.
- **What reads a prompt is newer than every accuracy run on this page** (28 December 2026). A request with more than 512
  new batch tokens in a step has its cached latents multiplied out to keys and values first, as vLLM does from the same border on;
  all others go by the attention that the steps had. A step takes up to 16,384 batch tokens for 2,048. From 1,024 batch tokens on the
  experts' products run on tiles of 128 by 256 for 128 by 128, and from two batch tokens on the first of them takes the gate
  itself, by vLLM's own text with one switch more. Newer still: in these steps a request with at most 512 new batch tokens has
  its keys read in parts, up to 32, which a launch of its own joins. So the contract of the attention has eleven
  launches, where it had ten.
  - *What ran with the eleven launches,* on NVIDIA H100s on 28 December 2026: a trial server with these contracts
    (commit 60c4758ff, which also takes draft tokens from other requests' answers), started twice, answered recorded sessions at 1, 3, 8, 12, 24
    and 32 users, no step refused. Of the tokens it chose, 0.17 in 1,000 lay more than 1 below the best one by the model's
    exact scores on 192 short questions (vLLM 0.34.0: 0.17), and 0.19 on 120 answers of the sessions (vLLM: 0.30). Its
    captured graphs are in the assumption `graph-faithful-replay` below.
  - *Its memory with a request's keys in parts* was asked on an NVIDIA H100 80GB HBM3 (driver 620.70.06) on 29 December
    2026, on a step of 1,600 batch tokens with a text of 20,040 tokens in parts and a request of 1,400 new batch tokens. In the plan for
    4,096 batch tokens (8 parts) there was no fault, and each of the eleven launches left out was seen. Every pointer that the test
    moved was seen but three, whose move changes nothing: where the attention and the join write the logarithm of their
    sums, which nothing reads, and the list of ones that weights the experts' product. Its numbers were right by the rule
    below: 9,846,784 compared, and all 13 planted mistakes seen. In the plan for 8,192 batch tokens (4 parts) there was
    no fault either, and each launch left out was seen.
  - *What is not shown of the eleven:* a step that fills the plan with keys in parts. For 8,192 batch tokens its numbers, and
    whether the check sees a moved pointer: the machine's driver stopped answering while the test moved one, and why is not known.
  - *What ran with the ten launches, a request's keys in one run,* on an NVIDIA H100 80GB HBM3 (driver 580.196.07) on
    28 December 2026, in the test build with draft tokens (commit 91c42d9cda7f3dc146ddab5b1dfd4fd881b1bbbf): it answered 909 questions of
    recorded sessions, at 1, 3, 8, 12, 24 and 32 users, 32,753 steps, none refused; and 192 questions with prompts of up
    to 7,000 tokens. The experts' contracts were asked at every size: memory, captured graph and numbers right (the graph but for the list that says where each expert's batch tokens begin, which that test did not change). The attention
    was asked in the plan for 2,048 batch tokens, five steps: its numbers right by the rule below, no batch token reached another
    request's, and a planted fault was seen.
  - *The plan for 8,192 batch tokens,* then with a request's keys in one run too, has the launches of that for 4,096 over more batch tokens, with the matrix library's builds for so
    many. On the same card on the same day a test build with it (commit 471e772e97dc6ff8c119dad08592df13579d62fc, which also
    takes draft tokens from other requests' answers) answered 3,636 questions of recorded sessions at 1 to 32 users, and none
    failed. 119 of its answers to 60 questions at 12, 24 and 32 users, 45 of them with more than 2,000 new tokens, were scored by the exact model: 0.32
    of 1,000 tokens lay over 1 under the best, vLLM's 0.30. How many were read in a step of over 4,096 batch tokens was not logged. Beside the same server
    without this plan the longest wait for a first token fell from 1.36 to 1.09 times vLLM's at 24 users and from 1.55 to 1.15 at 32, four starts
    each, in which the order of the loads and the bound of the longest wait differed too.
  - *The plan for 16,384 batch tokens* has the launches of that for 8,192 over more batch tokens, and a request's keys in two parts at the most.
    The matrix library chose a build for each of its eight products on an NVIDIA H100 80GB HBM3 (driver 580.196.07) on 28 December 2026, and all eight
    were right at 8,193 and at 16,384 batch tokens, by their contracts' bounds. A test build with this
    plan (commit 123c638a6829765257af86e1e5f3d3c4f5dae268, which also takes draft tokens from other requests' answers) answered
    recorded sessions at 1 to 32 users, four starts, 344 steps of this plan, and none
    failed. Of its answers to 60 questions at 12, 24 and 32 users, two starts, 0.29 of 1,000 tokens lay over 1 under
    the exact model's best, vLLM's 0.30.
    Its contracts were asked one by one in this plan on 29 December, in one step of 32 requests, 16 of them with 704 new batch tokens: the memory of 13
    was right, and so were the numbers of 12 of them and of the attention. With a text of 20,040 tokens in two parts, in a step of 1,600 batch tokens, the
    attention's numbers were right too: 9,846,784 compared, and all 13 planted mistakes seen. The experts' were right as well: 136,409,088 compared
    in a full step, and all 66 planted mistakes seen. **What it brings:** beside the same server without
    this plan, two starts, the longest wait for a first token was 5, 4, 9 and 10 % shorter at 8, 12, 24 and 32 users, and whole answers, first
    tokens and the time a token were level. Both test builds let a request that has waited 3 s go first; this server did so
    after 12 then. **What it costs:** a step of 230 ms where there were two of 120, so the
    hundredth of the answers that is written slowest took 56 ms a token for 34 at 24 users and 82 for 56 at 32.
  - *What is not shown for 16,384 batch tokens:* its captured graph was not compared with its launches. In the attention's memory check, with a text in two parts and
    without, every run by the contract came back and wrote where it may; then the test moved a pointer that the first launch writes through, the driver
    gave an error (700) and ended the program, so whether the check would see a launch left out was not asked at this size. No server moves a pointer. The memory
    of two products (of the dense layers) and of the three contracts that take only the picked batch tokens was not asked.
  - *What is not shown:* the plans for prompts have no accuracy run of the whole model. For 8,192 batch tokens
    neither the attention's numbers nor the memory and the numbers of the plan's other contracts were judged by themselves.
- **Three joins of small launches are newer than every other run of a whole server on this page** (29 December 2026). In steps of 2 to 96 batch tokens one launch
  of our own (`chosen_order_e64_k6_s2`) takes the six experts of each batch token, adds the two halves of the shared one and lays the entries out by expert, where
  four launches did; the router's product and the experts' own stay. In steps of up to 512 batch tokens one product of the matrix library gives the queries and
  the latent of a layer, where two did. In all steps one launch of our own (`ds_latent_in`, `ds_latent_in_apart`) norms the latent, turns
  it and the queries by position and stores it, where three did. A step of 2 to 96 batch tokens has 159 launches fewer, 386 for 545 with draft tokens.
  - *What a card said:* by themselves, 26 or 27 layers as one graph, on an NVIDIA H100 80GB HBM3 (driver 580.196.07) on 29 December 2026, the first join takes 0.144 ms
    less at 2 and 4 batch tokens, 0.148 at 16 and 0.034 at 96, and is not used at 128, where it was slower; the second, with the third on both sides, 0.10 to 0.13 ms less at 1 to 512. The third takes 0.054 to 0.061 ms less at 16 to 128, quicker at each size and under the 0.07 that was asked of it. The numbers of all three were right there by the trials' own bounds.
  - *A whole server with them:* on two such H100s, four starts a side at commit `c77697bd` beside the main that it stands on, `1fdc2882`, no start broke off. A whole answer came 2.7 % sooner at 24 users (-3.4 to +9.2) and 1.3 % at 32
    (+0.2 to +2.5), so at 24 the runs alone show no sure gain; the steps of answers took 2.8 and 3.2 % less time. SIMULATED on recorded sessions with these steps, a whole answer is 1.03, 1.03, 1.02 and 1.01 times as quick at 8, 12, 24 and 32 users.
  - *Their contracts:* 33 of the 53 new ones were asked by themselves on an H100 (driver 580.196.07) on 29 December 2026, for their memory and their numbers, and none had a fault: all 15 of the launch
    that chooses the experts, 11 of the 14 of the joined product, and 7 of the 24 of the latent's launch, at 1, 8, 32, 128, 512, 1,024 and 16,384 batch tokens. Two mistakes that are easy to miss were planted and seen:
    the last expert of a batch token left out of the sum, in all 15, and the latent's norm without its epsilon, at each of the seven sizes but 1,024, where an older tester was used that could not see it.
    Each was asked in the step that fills its plan and in no other (below, at the runs of its kernels on a card).
    The 20 others are further sizes of the same compiled files. On a pretend card, where no compiled kernel runs, 14 questions about memory and numbers of all new launches at 2 to 512 batch tokens found no fault.
  - *What is not shown:* none of the 24 plans was compared with its launches on a card. Nor was one question put as it should be to 41 of the 327 contracts of today by themselves: whether a captured graph keeps, from an earlier step,
    a list that only launches read, the one that says where each expert's or each request's batch tokens begin. They are 15 `routed_experts_live`, 5 `halved_wide_experts_live`, 3 `halved_sorted_experts_live`, 1 `halved_experts_live` and
    17 `latent_split`. Seven were asked by a test that did not change those lists, the 34 others not at all.
- **In steps of 96 and 128 batch tokens the attention's work is cut for twice the card's cores** (30 December 2026), where vLLM says the card's own 132. The attention's
  build is the same and so is each result but for rounding: only the number and the length of a request's parts change, and the join adds
  them up. Cut for 132, such a step gets a few parts more than there are cores, and those run alone after all others.
  - *What a card said:* on NVIDIA H100s (driver 580.196.07) on 29 December 2026, one start each, an unverified server with this cut took 18.4 ms for the step
    beside 29 answers, and the server without it 20.1 beside 28, with 32 users who never pause. With 32 users who pause it took 17.4 beside 23 for 19.7 beside 25.
    On the questions of the final comparison, without pauses, an unverified server with it, one start, beside main `985e0e1b` without it, two starts, all on such H100s: 128 batch tokens 20.3 ms for 23.5 and 25.6 at 32 users and 19.1 for 23.0 and 24.2
    at 24; 96 batch tokens 20.3 for 23.4 and 22.4, and 18.3 for 20.3 and 20.5, each beside as many answers. At 96 that server's experts ran on other tiles too, so how much is the cut's is not known there.
  - *This change alone* beside main `985e0e1b` on two such H100s, unverified test builds, five starts a side, 513 questions of recorded sessions by users who never pause: at 32 users a step of 128 batch tokens took 18.2 to 18.6 ms for 19.5 to 20.6, and for 24.2 in
    one start of main that had only 21 of them; at 24 users one of 96 took 17.0 to 17.3 for 18.1 to 18.4, each beside as many answers. How many times as fast, mean and standard error of the five pairs at 24 and at 32 users: a whole answer 1.015 ± 0.005 and
    1.008 ± 0.005, a token 1.015 ± 0.009 and 1.027 ± 0.008, a first token 1.001 ± 0.011 and 0.986 ± 0.010, so whether a first token comes later at 32 is open.
  - *What is not shown:* the whole model's accuracy with it.
  - *What was asked on a card:* the number stands in one launch a step, which makes the schedule (`fa3_prepare_varlen_w2`) and has a contract of its own at each size. Both were asked by themselves on such an H100 on 30 December 2026, in the step that
    fills their plan and in every further one: no fault, 1,231,190,052 bytes of memory compared. The contract states no value and holds no request's result, only which range each word of the schedule lies in, so there was nothing to compare for numbers and for a
    neighbour's; whether a captured graph keeps an earlier step's table of lengths stayed open. The attention's own contract is the one of before. With 128 batch tokens it was asked
    on 29 December 2026 in seven rounds, five of them beside a text of 163,824 tokens and two beside texts of many lengths, under six tables of parts from 1 to 32 a request: 2,407,985,664 bytes of memory and 8,519,680 numbers were compared and none was a fault. The number
    nearest to its bound lay at 0.81 of it, and each of the 17 planted mistakes was seen in each round. The run was cut before its further steps, so it has no last word of the test program. For a neighbour's results it was asked on 28 December: no fault, 183,500,800 bytes.
- **What the rest of this page is of:** the eleven plans of the server before it proposed draft tokens, the seven with one batch token
  a request and the four for prompts of up to 2,048 batch tokens. The thirteen others are newer. So are the keys in parts in all
  seven plans for prompts, and the build of the head's product in the four for
  prompts, which now have room for a token from up to eight batch tokens of a request, and that one for 256 batch tokens.
- **The step of 256 batch tokens and the number of pages** are newer than the runs of 27 December 2026 below, which are of ten
  plans, without that for 256 batch tokens, over 30,720 pages. The eleven plans that were served until 28 December ran on an NVIDIA H100 80GB HBM3 (driver
  580.196.07) on 26 and 27 December 2026, in an unverified test build with 14 step sizes over 81,920 pages (commit
  63474539): built for as many pages, those eleven are that build's, each by its digest.
  - *Scores.* That build passed the rule of its day: over all sizes it lay 1.012 times as far from the exact scores as
    vLLM, where 1.05 is allowed. By itself the step of 256 batch tokens, 27,256 tokens, was held to the limits on a size's own
    distance and lean and passed; it lay 1.015 times as far as vLLM. The 2,298 tokens after a prompt that ended in such
    a step were too few to be judged alone. The program that was scored ran the same plans on an older serving loop.
  - *Time.* A step of 512 batch tokens took 0.71 ms longer there than one of 256 (0.65 to 0.78). That is no timing of the same
    work in both, which the server never does: it is the size's part in a straight-line fit of 340 and 178 steps from
    the server's own logs, by their batch tokens, requests and lengths, 17 of them left out as far off. This server with the
    step of 256 batch tokens was not timed beside vLLM.
  - *Not run on a card:* the contracts of the step of 256 batch tokens by themselves. Over 61,440 pages this
    server ran with the chat model's weights (below). No contract says the number of pages: all 389 of the plans before the joins had the same digest over 97,329.
- **Accuracy test of the whole model: PASS,** on 27 December 2026, by two counts, on a test build with those ten plans
  (below). The seven plans that were served before had passed one too, after its check on itself had stopped it once.
  Single tokens were compared with those seven too, and the first such comparison was NOT GREEN (below).
- **Two sets of weights:** those of the base model, DeepSeek-V2-Lite (revision 604d5664), and those of
  DeepSeek-V2-Lite-Chat (revision 85864749), which was trained to answer questions. Their configuration and tokenizer
  are the same files, byte for byte, so both have the same plans and this program serves either; it does not say
  which of the two it was given. **Of the chat model's are: every run of a whole server on recorded sessions, above and
  below; the run with draft tokens above; and the run named next. All other runs of whole servers are of the base
  model's,** the step of 256 rows above and the accuracy test of 27 December among them. For the chat model's, two
  calculations were made, how large a value and how large an attention score can get (below).
  - *The run with the chat model's weights,* on 28 December 2026, on an NVIDIA H100 80GB HBM3 (driver 580.196.07), of
    `main`'s program at 210716c0017897f1d2046cef69bc20c31ad2a542 with the eleven plans of that day over 61,440 pages: 192 answers
    in 64 chats about code, asked 1, 8 and 32 at a time. **Right words: PASS.** By the model's exact scores 2 of its
    23,261 tokens lay more than 1 under the best one, 0.09 in 1,000; of vLLM 0.34.0's 23,157, to the same questions, 4
    did, 0.17 in 1,000. One of ours lay more than 3 under it, and no answer of either had five such tokens among 40 that
    follow each other. With one tensor of a layer in its neighbour's place the same count gave 74 in 1,000, so it hears
    a wrong weight.
  - *Not asked of the chat model's:* prompts of more than 30,675 tokens, the longest of the recorded sessions, and texts
    that are no code. `main`'s own program answered such sessions too and was timed beside vLLM on them (below), but
    before it had draft tokens and the present steps for prompts; its words were scored on prompts of up to 7,000 tokens
    alone. What is newer was asked of test builds only (above).
- **Attention** is taken to be right only up to a scaled score of 7,256; no prompt gives one above 7,068 with the base
  model's weights or above 7,012 with the chat model's, by a calculation (below). Near that size it is believed and not
  shown: of ten further steps one had two numbers outside their allowance (below).
- **Runs of its kernels on a card:** each contract that its plans of 27 December 2026 run was asked on an H100 at the sizes of these plans, up to that day, and passed by the rules of its day, some with a question left open (186 contracts). On 29 December 2026 57 more, of sizes that came later, were asked on an NVIDIA H100 80GB HBM3 (driver 580.196.07) by the program of commit `668eb5e1fb77`: no fault in the memory of the 57, nor in the numbers of the 41 that were judged. These 57, and the 33 of the joined launches above, were asked in the step that fills their plan and in no other: the further steps that the test program has for a plan of several batch tokens a request (three quarters of them; two requests with five; short texts between long ones; seven eighths, nearly all in the last request) were left out by the command. A kernel that goes wrong only in such a step would not have been seen by these runs. Of the 327 contracts of today's plans 146 have both, memory and numbers, by their own digest. No start asks for such a run, and a kernel, a size or a plan that came later may have none ([how a kernel can be tested](50c-how-k-is-tested.md)).
- **Kept rows not named by an input:** 24 of its 327 contracts (`latent_rows_long` 7, `latent_split` 17) let a kernel read a request's last page whole, which can include another request's rows behind the request's end (see "Item isolation" in [what is trusted](50-trust.md)). Read in the source, not proved: none of these kernels loads such a row (`paged_kv.h`, `should_load`; `latent_gather.cu` returns at the length). On an H100 on 28 and 29 December 2026, 11 of the 24 were asked with other finite numbers in those rows and no byte of a result changed; not asked: the other 13, and a NaN or an infinity in any. No fault is known; a narrower contract is prepared and waits for a GPU.
- **How long the texts were in those runs,** counted on 29 December 2026 from the answers that were found: the server takes 163,834 tokens. Of the 41 contracts of the attention an answer tells the length for 13: the three with a request's keys in parts, for steps of 4,096, 8,192 and 16,384 batch tokens, were asked beside a text of 20,040 tokens (what was asked of each stands above), the other ten with at most 443. One of these ten ran with a text of 22,310 too, for its time alone: nothing was checked there. For 28 the length is not known; that is not to say that it was short. An error that grows with the length of the text shows in no run with a short one.
- **Structs:** seven of its kernels take one: the three builds of its attention (FlashAttention-3), the kernel that joins a
  request's parts, the two that prepare their work, and its router (`std/devices/h100/structs.txt`).
- **Tensor maps:** one kernel reads some: the attention over whole keys reads its queries, keys and values by them, and is
  given maps of a new key and value that lead to the same places. The two builds over pages have places for six among
  their arguments, and by the machine code of the builds they read none of them. The kernels inside cuBLASLt were not read for this.
- **Experts:** 6 of 64 a token in all layers but the first (below).
- **Batch tokens sorted by expert:** the contracts of its experts for steps of two batch tokens and more, in 23 of its 24 plans, sort the batch tokens of all
  requests by expert, by `vllm034_moe_sort_i32` from 128 batch tokens on and up to 96 by `chosen_order_e64_k6_s2`, which counts and
  keeps them in the order of the batch tokens at every run. So the experts of the other batch tokens say at which place of a block a batch token is multiplied.
  For these nothing is said of a batch token's number when other batch tokens choose other experts: item isolation leaves it out ([what
  is trusted](50-trust.md), 5.2). What is known: by the source of the product (vLLM's `fused_moe.py`) a place adds up
  its own batch token alone, and one without a batch token is zeros. No source says that a GPU gives a batch token the same bits at each place.
  What follows was tried with the vendor's sort alone. It was tried with the five such contracts of the seven plans before, whose choices came from another launch: on an
  H100 the order inside an expert was another in 500 of 500 rounds of each of ten cases with 512, 1,024 and 2,048 batch tokens,
  in 468 of 500 with 32 and in 131 of 500 with 8, and every compared byte stayed; every round was held against one with
  the same batch tokens and the same experts, of two sets of requests in turn. With the nine of 27 December a program compared the
  captured graph with the launches one at a time, in three steps of each, on 27 December 2026: the order was another in
  3 of 3 steps at 16, 24 and 32 batch tokens and in 2 of 3 each at 8, 512, 1,024 and 2,048, and every compared byte stayed; at 2
  and at 3 batch tokens it was the same in every step, so nothing was shown there. The one for 256 batch tokens was in no such comparison.
- **Other neighbours:** every one of those rounds had the same neighbours. That a request's bits stay when its
  neighbours are others was not shown for the ten. The attention has a way of its own: FlashAttention-3
  cuts a request's keys into 1 to 32 parts by the lengths of all requests of the step
  (`flash_prepare_scheduler.cu`), and the parts' sums are joined at the end. In the steps of 2,048 batch tokens it is up to 16
  parts, in those of 4,096 up to 8, in those of 8,192 up to 4 and in those of 16,384 up to 2, where vLLM takes one in steps of more than 512 batch tokens. So a request's numbers can move with the
  number of its neighbours and with their lengths, as in vLLM, seldom so far that another token comes out. Company also
  decides the size of the step that a request stands in, and another size runs other builds of the kernels. Item isolation
  says nothing of it: it holds the count and the lengths of all batch tokens fixed, and lets the other batch tokens' numbers alone
  differ.
- **Empty batch entries:** one launch gives each batch token the numbers and the weights of its eight experts, the six chosen
  and the two halves of the shared one, and gives an empty batch entry after the last request none (`moe_pick8_live_e64_k6`, up to 96 batch tokens `chosen_order_e64_k6_s2`). It
  reads how many batch tokens are live from the table of where the requests begin.
- **One schedule a step:** in the steps of up to 128 batch tokens the launch that parts the attention's work runs once, in
  front of the first layer, and all 27 layers read the tables that it wrote. In the steps for prompts each layer has its
  own.
- **Batch tokens of two requests:** its plans were not gone through for a contract that has an item with batch tokens of two requests
  ([wrong numbers](05i-wrong-numbers.md)).
- **Zero words:** the full plans are not in the test that goes through the plans for them
  (`tests/plans/tests/zero_words.rs`), only those of its small model.

What was seen for the rows of the trust base:

| Row | For this target |
| --- | --- |
| `graph-faithful-replay` | **None of today's 24 plans was compared.** All that follows is of plans before the joins of 29 December 2026 (above), over 61,440 pages. The plan for 16,384 batch tokens was never compared. Of the 23 others 22 were compared on an NVIDIA H100 80GB HBM3 with their launches run one at a time, on 28 December 2026, Seattle time, at commit `ac312fd3ca76`. The contracts of 17 of them, all but the five for prompts, are these, each by its digest: 30 kinds of step, 28,530 rounds, and no round differed. In every kind 14 to 21 faults were planted, and all 558 were seen; the pages of other requests were looked at once behind each. For several batch tokens the entries that the vendor's sort orders by expert were held as below, with two faults of their own. One of the two, an entry listed twice, could not be planted in the step of one request's last token and one draft token, since its two batch tokens chose no expert in common in the layer that is looked at, so that run's own verdict is not "good"; the fault was seen in the 28 other kinds that sort. The plan for 8,192 batch tokens was compared on the same card and day by the same program at commit `3e4ee16859d7`, in two kinds of step: 1,002 rounds, none differed, and all 40 planted faults were seen. A start asks no such comparison. The seven plans that were served before were compared too: 5,600 rounds on an NVIDIA H100 80GB HBM3 on 26 December 2026, and no round differed, where for 8 requests and more the entries that the vendor's sort orders by expert were held to be the same for each expert and not byte for byte, since their order inside an expert is another from run to run; their lines stood in the H100's list as it is in git at commit `aa7b1e5c9032`. The 24 have other kinds of launch than those: the experts' choices come from another kernel, the attention's work is parted once a step, the gate stands in the experts' first product, and a step with prompts has the ten launches of both forms of the attention. In the plans for prompts that attention has since been changed, to take a request's keys in parts. Five of these, all but those for 8,192 and 16,384 batch tokens, were compared again on an NVIDIA H100 on 29 December 2026 at commit `b6e5a703a364`: 2,504 rounds in five kinds of step, and no round differed. In four of the kinds 78 faults were planted and all were seen. The plan for 1,024 batch tokens was compared once more on another NVIDIA H100 on the same day at commit `f4db6a537b09`: 500 rounds, none differed, and all 21 planted faults were seen. |
| `kernel-contracts` | Launches of the vendor's matrix library. Each is held to its declaration like any other; how far a pointer of it may reach in 32 bits nobody states, so that is believed and not asked: 3,423, 137 in each of its 19 plans of up to 512 batch tokens and 164 in the five others, about a third of all launches. |
| `device-runs` | The launches of the runs of the 186 contracts of its ten plans of 27 December 2026, on 25, 26 and 27 December 2026, ended. |
| `pdl-wait-first` | Its attention (`fa3_fwd_hd64_vd512_bf16_paged_split_full`, `fa3_fwd_hd64_vd512_bf16_paged_split_causal` and `fa3_fwd_hd192_vd128_bf16_causal`), the join of a request's parts (`fa3_combine_bf16_k128_s32`) and its router (`vllm034_topk_softmax_f32_e64`) have the instruction. Every launch of the runs of these kernels up to 29 December 2026 came back, but for tests that moved a pointer on purpose: on 28 and 29 December some of them ended with an error of the driver, and one of 29 December did not end (above). No start asks for such a run. |

**Its reference graph.** DeepSeek-V2-Lite has the test that [what is trusted](50-trust.md) says of the other models,
in `std/models/deepseek2/src/reference.rs`: every exchange of two tensors of one shape is caught; the order of the
experts in its two lists a layer is held at the published size against one written out from the authors' code
(`the_experts_stand_in_the_authors_order`, `std/models/deepseek2/src/tests.rs`); and every greedy token and the last
logits of its prompts also agree with a run of the authors' own `modeling_deepseek.py`, unchanged, on the same tiny
model. Its rotary frequencies are a leaf that no checkpoint holds; the tiny size does not show a wrong `beta_fast`,
which the test of the frequencies at the served size does (`a_changed_yarn_frequency_or_another_rule_is_refused`,
`plan/schema/tests/rope_table.rs`). DeepSeek-V2-Lite has no table of cosines and sines: its turn calculates
each cosine and sine on the card from 32 pinned 32-bit frequencies, which a test holds to the config's words, and that
calculation is part of the turn's own contract.

**The accuracy test.** With the seven step plans that were served before, for up to 1, 2, 8 and 32 requests with one batch token
each and for 512, 1,024 and 2,048 batch tokens, the model was compared in three ways, twice by single tokens and once by its
scores, each on an unverified test build, and each by a rule that was fixed before a token or a score of ours was read.
They follow first. None of the ten plans of 27 December is one of those seven, launch for launch: the experts' choices come from
another launch, and the attention of a step with one batch token a request is parted once. What was asked of the ten stands
behind them.
- *Single tokens, 25 December 2026* (commit 0cd51784, steps of two batch tokens, prompts one token a step, the attention with a
  request's keys in one run, where today's takes them in up to 32 parts; the reference in 32 bits). NOT GREEN: 15 of 672
  tokens after short prompts and 3 of 768 after three long ones were others, and one of each stood farther below the
  best than the rule lets pass, by 0.162 and 0.337. vLLM on the same card turned 17 of the first, and three of those
  stood farther than the rule lets pass (0.127, 0.175 and 0.251). Of the second it turned 3 when it read one token a
  step as ours did, and 1 when it read in pieces; none of those stood farther than the rule lets pass. The limit of that
  rule was too narrow: it had been measured with last scores in 32 bits, where our server and vLLM store them in 16.
  With those in 16 bits the authors' own code turns 15 and 5 of the same tokens, one that led by 0.753 in the very text
  where ours lost one that led by 0.337. In 64 bits it leads by 0.332. Right calculations in 16 bits, the authors'
  layers with the roundings at one place or another, give our token there too: in 3 of 96 that differ, where the lead
  runs from -0.003 to 2.06, none of them with our server's roundings; and in 3 of 12 with those of today's server, where
  every product and norm adds in another order. So rounding alone can turn it. FlashAttention's order of rounding its
  weights was in none of these. On 26 December 2026 an unverified test build with those seven step plans (commit
  96f1ead3; the prefix cache on) was asked the same tokens again, one
  request at a time and 32 at once: the same 1,440 tokens came both ways. NOT GREEN: 15 of the 672 were others, one of
  them farther below the best than the rule lets pass, by 0.175. It is another than on 25 December, when ours had the
  exact token there and vLLM this same other one. Of the 768 one was another, by 0.078, and none too far, and after
  15,124 tokens it gives the exact token. This is told and judges nothing, since the first answers on these tokens were
  already known.
- *Other single tokens, 26 December 2026* (commit 96f1ead3; the
  prefix cache on; limits from two runs of the authors' code in 16 bits). **NOT GREEN.** Of 672 tokens after 33 to 64
  tokens, the mark at a text's start counted, 17 were others, where 49 may be, but two of them stood farther below the
  best than the 0.19 that the rule lets pass: by 0.282 and by 0.594. Of 100 tokens after 8,082 to 15,871 tokens, whose
  best leads by less than 0.5, 7 were others, where 15 may be, and none too far. With 1, 2, 8 and 32 requests at once
  the same 772 tokens came. Of these, 735 to 747, by how many were asked at once, were read after cached positions kept from
  earlier requests, up to 15,664 of them. Not compared for this model: conversations of several turns, and the scores of tokens
  that start from kept cached positions. vLLM on the same card is not green either: 19 and 7 others, and two too far, by 0.210 and
  0.594, the last one the same token as ours. Of the long tokens that one side alone turned, ours has three and vLLM
  three, so no difference is shown. The rule was not changed after that.

  *Asked again of the newer server, 26 December 2026.* Two parts of the server that run on the host were written anew
  after the runs above: the one that fills in each step's inputs (commit c8e08051), and the loop that chooses the steps,
  with the table that says whose the pages are and the prefix cache (`BatchScheduler`, `server/worker`). It was asked of a
  test build of commit cd83a487, this target with its seven plans as it was before it landed, which let in the one
  contract whose line was not there yet; one request at a time, the prefix cache on. All 772 tokens came out the same,
  and each prompt was read in the same pieces, in 784 steps as before. It says little of the new loop: no two requests
  shared a step, no step went on from a token that the server had given, and the plans for 1, 512, 1,024 and 2,048 batch tokens
  ran, those for 2, 8 and 32 did not. What changed in the server after that commit was not asked.

  *Can rounding alone make the two tokens?* Yes. Both stand in one text after an empty line, where the next line of a
  grammar begins. In 64 bits the exact token leads there by the same 0.282 and 0.594, so the reference is not what is
  off. But in five of the 27 layers the sixth and the seventh expert of the batch token after the farther token's text lie so
  close that right rounding decides which one is taken. The tokens were calculated without a server, on MI210s, by the
  authors' layers in 16 bits with a server's roundings and nothing added; within one kind of rounding the passes over
  the 672 tokens differ in the order in which the card adds, and in nothing else. Of 498 such passes 9 give both tokens.
  Eight of them, two with the text cut at another length, are among the 126 with all of our server's roundings that
  are known, and none among 126 that lack one of these, the order in which FlashAttention rounds its weights; 40 of
  168 calculations with it give the farther token, and 1 of 168 without. So that rounding makes our two tokens likelier,
  to about one pass in 16. One is among the 120 with vLLM's roundings but for that one, and none among 126 with it.

  *Why both servers have two tokens too far is not decided.* A rule that was fixed before the passes were read asked
  whether FlashAttention's rounding is the reason for both, and so counted the passes with our server's and with
  vLLM's roundings together. By it that stays open, after the second run that it asks for: 8 of 252 passes with that
  rounding have two or more such tokens, and 1 of 246 without, where 10 were needed. All 8 have our server's roundings.
  vLLM's own pair has come out of a right calculation too, in 2 of 600 passes, both with that rounding, and the
  authors' code with nothing changed has two such tokens in 2 of 40. So each server's pair can be rounding, and that
  both have one is not explained. The limit of 0.19 is narrow for right calculations too: of 72 passes before these,
  with one place of rounding or another, 8 miss it by a token, two of them by the same 0.594.

  *Does the way in which the prompts were cut matter? By calculation this is not decided.* The token test's server took
  the first 32 or 48 cached positions from its store of earlier beginnings and read the rest in one step. Calculated so on an
  MI210, beside the whole prompt with the same order of sums, in 41 orders each, with FlashAttention's order of
  rounding its weights and without it, the exact token's lead moved by at most 0.024 in the mean, and by not more than
  two of its errors. A planted fault, a cached page that holds another one, moved it by 3.4. The ranges for our server's
  own scores had been fixed before: leads from -0.1 to 0.36 after the nearer token's text and from -0.2 to 0.75 after
  the farther one's. One of the 246 leads read in pieces, 0.765, lies above, on the exact token's side; the range was
  not changed for it. By the rule written before, one such lead forbids to say that the cut does not matter. Both of
  our tokens came in one order of the sums in 0 of 82 with the prompt whole, in 3 of 82 with 48 cached positions of the
  farther one's text kept, and in 2 of 82 with 32 kept; too few to say that the cut makes the pair likelier.

  *What our server's own scores are at the two places.* They were read afterwards, by the test build that said the
  texts of the accuracy test (commit 68e75d5a, no reuse of earlier beginnings). After 38 tokens the exact token and
  ours have the same score, a lead of 0, with the prompt read whole, with its last tokens read one a step, and so
  beside 31 others; of two equal ones the lower number is taken. After 57 tokens ours leads by 0.0625, with the prompt
  read whole and with its last tokens one a step; beside 31 others the same token is best, and its lead was not asked.
  No lead that was asked lies outside of its range. **The program that reads the lines says red all the same:** it
  counts three lines as a third token that is best after 57 tokens. They are of a request in which token 38 had been
  replaced by the exact one, so that its score is told, as the run's script had said before; after that token it is
  another text. That these three lines are of it was found after the run. The order of two columns in the program was
  changed too, when a first real line had been seen; no range and no rule was. The Proof Lead ruled on 26 December
  2026, after it was seen, that these three lines do not count: that request was made for the place after 38 tokens
  alone. In the exact arithmetic the exact token leads by 0.282 and 0.594; why our server has other scores there is not
  said by this. After a text of 15,124 tokens, where the token of 25 December leads by 0.337, the same build gives the
  exact token in ten of ten readings, by 1.63 to 1.88 in the five whose lead was asked.
- *Its scores, with its own calculated in 64 bits without rounding:* **PASS, 26 December 2026** (commit 68e75d5a,
  without the prefix cache, which the served program has on). Its seven step plans are, by their digests, those that were
  served until those ten. The test runs over 640 texts from books of the Rust documentation, 200,000 tokens, against vLLM
  0.34.0 on one H100 in both of its attention modes, the nearer one counting. A side's distance is how far its logarithm
  of a given token's probability lies from the exact one, in the mean. Ours may lie at most 1.05 times as far as vLLM's,
  and three planted faults have to be seen. The scores, and the single tokens above, were taken before two parts of the
  server that run on the host were written anew on 26 December 2026: the one that fills in each step's inputs (commit
  c8e08051), and the loop that chooses the steps, with the table that says whose the pages are and the prefix cache
  (`BatchScheduler`, `server/worker`). Equal plans do not show that the same numbers are filled in. That the right ones
  are is proved of the server's code. With both parts the 772 tokens were asked again, one at a time (above). The scores
  of the seven plans were not; those of the ten plans (below) were taken with both.

  With up to 32 texts at once, in three orders, ours lies 1.011 times as far as vLLM, 1.016 with two errors on top
  (0.0215 against 0.0212). Its scores lean by 0.0002, where 0.005 is allowed. Each of the seven sizes of a step was
  judged by itself too, with nine further orders and with 160 of the texts at 8, 2 and 1 at once, over 50,388 to
  2,169,876 places, and holds: 0.0212 to 0.0217, where 0.0319 is allowed. With one text at a time, which does not
  decide, it is 1.024, and 1.035 with two errors. Two judges that share no line of code agree.

  *The planted faults,* over 160 of the texts, each with its distance over vLLM's less two errors, which had to be
  over 1.085: a page of a request that held the page before it, 2.66; the values of one of 16 attention heads made
  50 % too large in layer 0, 1.40; one expert that works with another's weights in layer 1, 1.19. The last two are
  seen by the distance alone. Smaller faults may pass: by a calculation before the test, a head made 5 or 20 % too
  large in one layer, and one expert that works with another's weights in layer 13 or 26. How our own rounding alone
  would do was not calculated for this model. No text has more than 1,667 tokens, so the test says nothing of longer
  prompts.

  *The test had stopped itself once.* Before a score of ours is read, two calculations in 16 bits by the authors' own
  code, with no fault that is known, have to pass as if they were our server. They did not: they lay 1.0615 and 1.0777
  times as far as vLLM. With the results of a token's experts added in 32 bits, as vLLM's kernel and ours add them, it
  was 1.0559 and 1.0796. So a calculation without a known fault could miss this limit, and there the rule stopped.

  *The cause was looked for, and a control of that search missed.* The authors' code and vLLM's kernels do not round
  to 16 bits at the same places. The authors do where vLLM keeps 32 bits: in each norm and in the sum before it, in an
  expert's result and the sum over a token's experts, and one of their two forms of attention in its scores. vLLM does
  where the authors keep 32 bits: in the router's scores and in the table of cosines and sines. And for a token that it
  wrote itself vLLM reads the stored latent as it is, where the authors make keys and values from it and round those.
  A run on 26 December 2026 had these as vLLM has them, in batches of two sizes, and once all but the table of cosines
  and sines. (One place was found later and was in none of them: FlashAttention rounds a key's weight before it
  divides by the sum of the weights, and they rounded it after that.) What would count as shown was written down
  before it ran. The three lie 1.0365, 1.0367 and 1.0351 times as far as vLLM, under the limit. But the same page
  asked that the first two calculations come out again bit for bit, and one did not: 3 of its 19 batches of texts were
  others, 11.4 % of the tokens, by 0.0027 in the mean (read at 12:49 UTC). By that page this is no answer. A further
  check was then written down, after that was seen and before it ran (SHA-256
  149cf0aaed28cb705b2b8ba3b25a502d22befe4bfbbb13d700317f70893d5a7b). It asks that the first calculation, run again
  unchanged, differs from itself by whole batches alone, at most 8 of the 19 (a second note, before the run was home),
  and that the second and the three of that run repeat bit for bit; the Proof Lead approved both. All of it held (read
  at 13:04 UTC): of the judged run and three repeats each two differ, by 2 to 4 of the 19 batches, 8 to 19 % of the
  tokens and 0.0021 to 0.0049 in the mean, and all else repeated bit for bit. So the search is an answer, by a
  condition that was changed after its first form had missed: with the listed places rounded as vLLM rounds them, the
  authors' code passes.

  *What followed for the check.* The Proof Lead then let the two runs with all the listed places, 1.0365 and 1.0367,
  take the place of the first two in the check. No limit on ours was widened: 1.05 stayed, and those on the mean
  distance and on the largest text were made tighter. Ours itself rounds in four places otherwise than vLLM: the
  shared expert is two halves inside the sum of the experts, the router's scores and the cosines and sines are in 32
  bits, and the stored latent is read as it is for a prompt's tokens too.

  *The exact scores were questioned first, and a condition on them was changed after it had missed.* The rule let the
  64-bit calculation lie at most 1.5 times as far from each of two runs of the authors' code in 32 bits as those two
  lie from each other. It lay 3.06 to 4.13 times as far. The condition is now a mean difference under 0.00015 from
  each of them; it was 0.000083 to 0.000095. That was fixed on the same day, after the miss and before any score of
  vLLM or of ours was read. Two checks stand behind it. With the experts that the 32 bits chose, the 64 bits lie
  within 0.001 of them at all 200,000 tokens, and the largest difference falls from 0.28 to under 0.0004, so other
  choices of experts explain it. And on 160 texts that nobody had used the new condition holds, with 0.000052 and
  0.000062; the old one would have missed there too.

  *Ours was read once,* at 13:15 UTC on 26 December 2026, by the Proof Lead's word. A first try at 13:11 stopped
  before a judge ran, because one of the 32 files with our scores was missing; no score was printed. What judged ours
  was fixed before that, by these sums (SHA-256); the second judge is a Rust test, judge.rs of commit bbec5a9d, which
  is not on main. The files lie outside the repository.

  | File | SHA-256 |
  |---|---|
  | `RULE-DS.md` | `9f8726187ee07b4c923b9e8d3483ae3e372c0fdd936fb8a4dc4abe9200985acc` |
  | `RULE-DS-LAYERS.md` | `393deebd55111a51d1911b100c5fd7928a93ef8cf33f95f1a9c77f508fc5f23b` |
  | `GATE.md` | `8a190c2f9e162f7be474e016c3871cc145f4722f96015fe8b3c909992c841adb` |
  | `count3.py` | `23b82a88e93e072406e417479b9d5dabde6ef341afb9907bc25a603dc4152797` |
  | `tight.py` | `a0c4bac013986713fcf95404b8ffa09afe75ced634bc4bed1aedc7fd843ea706` |
  | `after.sh` | `b5b9c2acc2d4e6979a598d80340297e850779f027d6fc0d0f27113763e4cf42b` |
  | `few-texts` | `2725ed9716bcd2a5e2749ec8f8f46b6dbb16bb3e3b2b1e69c2475b884dad9983` |
  | `AGAIN.md` | `149cf0aaed28cb705b2b8ba3b25a502d22befe4bfbbb13d700317f70893d5a7b` |
  | `MEASURE.md` | `15f07be6c9f33c1c5cb445ff4b40a2a256a1c1d86a9f12d7a0ffeba9600f212e` |
  | `CAUSE.md` | `2fc6718792539504d88d949513b4ef7185dd19d901c19ce2e52ded2e7f6ab36c` |

- *The scores of a test build with those ten step plans, 27 December 2026.* **PASS,** by a rule that was fixed before a
  score of them existed, and by two counts that were written apart. Ours ran on an NVIDIA H100 80GB HBM3 (driver
  580.196.07). Asked was the precision of vLLM 0.34.0 on one H100, and not more: over the same texts, how far the scores
  lie from the exact ones, beside how far vLLM's lie in the nearer of its two modes. The limit is 1.05 of vLLM's
  distance. Over 640 texts, 200,000 tokens in each of three orders of the requests, 32 at once, ours lay 1.011 times as
  far (one standard error 0.003). By the size of the step that gave the token: 1.013, 1.015, 1.017, 1.018, 1.013, 1.018
  and 1.012 for up to 1, 2, 3, 8, 16, 24 and 32 requests, and 1.010, 1.002 and 1.020 for 512, 1,024 and 2,048 batch tokens, each
  over 16,101 tokens or more. The tokens after prompts that ended in a step of 512, 1,024 and 2,048 batch tokens: 1.004, 1.011
  and 1.034. No text was harmed (20 of 40 tokens in a row more than 1 off) in any pass without a fault. Three planted
  faults were caught: a wrong page, one attention head's values 50 % too large in one layer, and one expert with
  another's weights in one layer. Over the limit by less than two errors, which the rule tells and does not count, was
  one group alone: the third request where exactly three ran at once, 1.054 by one count and 1.053 by the other, over
  some 5,400 tokens. Six groups of under 5,000 tokens, single batch tokens of a step, were not judged alone. A prompt that was cut
  in two gave scores 1.007 times as far as the same prompt whole by one count and 1.006 by the other. One found again in
  the prefix cache lay 1.001 times as far as when it was new; of its 2,560 scores 64 were not the same, by 0.00055 on
  average over all and 0.229 at the most. The other passes ran with that cache off. The longest text has 1,667 tokens.
  128 longer ones were not judged, since neither exact scores nor vLLM's were there for them, so nothing is said of
  longer texts here. The program that was scored is not the served one but an unverified test build: commit 5b9c85ef
  with 30,720 pages, on the serving loop of that commit, with lines more that say given texts and write their scores. It
  let in the 72 contracts whose lines were not there yet, and plans that nobody had compared on a card. Its ten plans
  are, by their digests, those of the program that ran as a server (below).
- *The served program itself:* the program that was asked for tokens on the H100 is commit
  fd2c3e869c2b2e77505cdd25ccf3f06c9c7e2e41. It started on an NVIDIA H100 80GB HBM3 (driver 580.196.07) on 27 December
  2026 without the option for tests, over made-up lines for the 72 contracts that had none yet. So the start shows that
  this server passes its own checks and answers, and nothing of a contract, of a plan or of a speed. Asked for 772
  single tokens, one at a time and again with up to 32 requests at once, it gave each time the 772 tokens of the test
  build of 26 December 2026 (commit cd83a487), and each of its ten step sizes ran. 32 texts of 64 tokens were then asked
  alone and at 2, 3, 8, 16, 24 and 32 at once: 179 of the 192 answers in company were word for word those that the text
  had alone. 13 left them, at ten places. The test build of commit 5b9c85ef, asked the same on the same card, left its
  own in 12 of 192, at eight places, and alone gave the same tokens in all 32 texts; seven of its eight places and of
  this server's ten are the same. That such places are near ties was not shown, since the server gives no scores. Commit
  af851cb66dbea905a04da638eb62e928a452a03c, with all 186 lines, started six times on three such H100s on the same day,
  and is the program that was timed (below); it was not asked for these tokens. Each of its ten plans and of its 186
  contracts has the digest that it has at the first commit, by a program. What changed since commit af851cb6 up to the
  one that brought the ten sizes to `main` in the code that the server links: 568 source files, one by a proof that was
  cut in two and the others by commit 8a490f89af14b7f1070d33dce2be76a8e7963e65, which brings images to Gemma 3 through
  the engine that all targets share. `main`'s own server starts whole on the pretend H100 and answers: commit
  a702d2cd0065be8c2f6727d455308fc109caed42.

**How fast it is beside vLLM.** On 28 December 2026 this server ran beside vLLM 0.34.0 on NVIDIA H100s 80GB HBM3
(driver 580.196.07): six pairs at each load, two on each of three cards, each start fresh, each server on one card.
The questions were CodeEditorBench's own, published and real text, the same for both, 1,940 in all. No request told
either server how long its answer would be: each carried the room that its prompt left of 16,384 tokens, the same
number to both, and the client hung up at the length of the reference program. So both sides wrote answers of the same
length. A number is the geometric mean of its pairs, with its 95 % bounds in brackets; over 1 is faster than vLLM.

**vLLM may not have been at its best, so nothing is said of who makes more tokens a second.** Every request of both
sides carried `ignore_eos` as true. With Qwen3.6 FP8, on the same release and card, most of vLLM's starts whose requests
carried that had a step some 0.3 ms longer than those without (21 starts, not made to test it). This model was not
asked. Its measured differences are small enough to come from such a thing: 0.6 to 4.1 % in tokens a second and 0.1 to
3.7 % in the time a token. The first token's are:

| Requests at once | First token |
|---|---|
| 1 | 1.277 [1.272, 1.281] |
| 3 | 1.293 [1.288, 1.299] |
| 8 | 1.354 [1.349, 1.360] |
| 12 | 1.429 [1.422, 1.436] |
| 24 | 1.480 [1.468, 1.492] |
| 32 | 1.124 [1.085, 1.164] |

These numbers hold against vLLM in its order of arrival. One setting that moves the first token was not tried on this
model: vLLM can let those waiting questions go first whose beginning it still has (`--cache-aware-admission-window 32`,
threshold 0). The bounds hold for these questions and not for other texts. Recorded sessions were not judged beside
vLLM yet.

**On recorded sessions Coral was behind vLLM in a look on 28 December 2026,** one start of vLLM a load, four of Coral at
12 users and one at 24, on other cards of the same machine: whole answers 0.83 [0.78, 0.88] at 12 users and 0.89
[0.84, 0.93] at 24, neither server guessing tokens. With both guessing vLLM was ahead as well, 0.78 to 0.91. The likely
place is the reading of long prompts: where a prompt brought 3,000 to 16,000 new tokens, Coral's first token took about
twice as long. In the questions of the table above a prompt has some 430 tokens.

**A quarter to a third of the answers are line breaks and nothing else,** by the first 100 letters and the length of
each: 25 to 34 % of the answers of a load and 25 to 38 % of its tokens, on both sides alike. The questions are real,
these answers are of no use to a reader. The likely reason, not shown by a run: these are the weights of the base
model, which was not trained to answer questions. It matters for one setting that was off and had not been tried: vLLM
0.34.0 can guess the next tokens from text that repeats (`ngram`, `suffix`), for any model. On such answers it may be
much faster with it. So the table holds for two servers that do not guess, and for no other.

**What vLLM had.** The settings that trials had found the best for it by then, its guessing not among them, taken by a
program under a rule that was fixed before them: cache blocks of 16 tokens, as Coral's pages have, and 0.90 of the GPU's memory (blocks of 64 and 0.88
were level with them, by 1.0005 and 1.0004 in tokens a second). With 0.92 it had run out of memory in four of seven
starts. PyTorch's setting that gives split pieces of memory back was on. Steps of 16,384 tokens, recorded steps up to
2,048 tokens and 64 GB of host memory had given it nothing on 27 December, when the lengths were told. Neither server
used host memory. One question of 46,180 tokens was left out before any run, since vLLM was started with a context of
16,384. Both found the same share of the prompts' tokens again in their caches, 35 to 29 % at 1 to 12 requests; at 24
and 32 vLLM found 0.2 and 1.1 points more.

**What ran beside it.** Every start was held to its own pace, and none of the 72 loads had a stretch of 20 seconds at
1.25 times its own time a token or more. One pair, the first, was asked again whole, by the rule and before any time
had been read: another program had run for two minutes on the processors of its vLLM. With the first one in its place
all six first tokens still passed the rule of that run, a lower bound of 0.995 or more.

**What that says of `main`'s server.** The program that was timed is commit 07021cebf81f658eadb5e7c0d16d36d5b600628b,
`main` at 3429685429a15f33262e647b0e0f2e5227df24c6 with five requests that have landed since, built as `main` builds
it and without the option for tests. Its ten plans are, line by line, those whose tokens were scored, and so are the
kernel objects. What landed behind it was not timed, the step of 256 batch tokens and the larger pool (above) among it.

**How large its attention scores get.** DeepSeek-V2-Lite's attention is two builds of FlashAttention-3's source: in
steps of one batch token a request the one without a causal mask, and in the ten steps with draft tokens and the seven for prompts
the one with it. Both cut a request's keys into up to 32 parts for another build to join. A request with more than 512 new
batch tokens in a step for prompts goes by a third build, with keys of 192 numbers a head, values of 128 and no parts. A score is a sum of 576 products, 512 of the query with
the cached latent and 64 of the turned parts. Its error is derived for scaled scores up to 7,256
(`std/kernels/h100/kernels/sm90-fa3/README.md`),
and the largest that a run laid for these builds is 7,160. The
program that asked Llama's kernel ([what K says](50b-what-k-says.md)) did not ask these builds how large a score they
bear. No prompt gives one above 7,068 with the base model's weights, or above 7,012 with the chat model's, if every
kernel in front of it keeps to its allowance and a sum that no output shows is off by at most a 64th of each number
(from the published weights of all 27 layers of each;
`coral/tests/plans/tests/deepseek/attention_scores.rs` repeats it). No check at the start holds a prompt to it.

**The turn of its queries and keys.** The rope angles of other models are a stored table. Here the table holds the 32
frequencies, and our kernel multiplies them by the position and takes the cosine and the sine, all in 32 bits. An
angle rounded so is off by up to `2^-8` once it passes 65,536, and a cosine or sine may be off by one unit and `2^-8`
of its row's largest. So at 37 of the model's 163,840 positions, the first at 89,018, a right kernel's cosine or sine
lies outside, by at most 2.2 % of what is allowed (calculated for every position by a program outside the repository).
Neither is stored, and the kernel is right if some allowed pair explains the turned numbers that it stores. One does
at every position, for any numbers, and then at most 0.37 of what a turned number may be off by is used (by a second
program outside the repository). Held against the exact cosine and sine instead, a right kernel can come to 1.004 of
it, at 523 positions after 87,000; so a test that is red there shows no fault of the
kernel. This is a calculation, not a run at every position. Up to position 16,384 the kernel's own cosine and sine use
about an eighth of what is allowed. Its operation is `rotate-pairs`, whose row of the rule has a share of the row's
largest number.

**How much of its allowance a right result can take.** For DeepSeek-V2-Lite's attention, whose row of the rule is
wider, it was calculated with the base model's weights for its 27 layers and three texts of 2,048 tokens, 340 million
results, with a request's keys in one run too. As the roundings fell, a right result took at most a fifth of the
share. With every 16-bit rounding at the worst that a search found, it would come to 1.3 times the share, so there a
right result can miss. With the roundings counted as independent, a right kernel misses in at most one of 1.3 million
such texts. The sizes of a score's terms added up to at most about 70 there. The kernel's error grows with them and the
share does not: above that it is believed, not shown, that a right kernel stays inside. Its steps of one batch token a request,
for up to 1, 2, 3, 8, 16, 24 and 32, take the keys in up to 32 parts as well; that was not calculated.

Ten further steps were asked on an H100 on 28 December 2026. They are for 2 to 128 batch tokens, with several batch tokens a request, and no
server on `main` has them. In one of the tests the numbers are made so large that a score has 7,160 beside its own part,
and the values nearly cancel. In the step of 128 batch tokens two batch tokens lay up to 1.040 times as far out as the share of `2^-6` allows that
the tests had until that evening. In the step of 2,048 batch tokens, whose attention over latents the server has, seven batch tokens did, up to 1.056 times. The share is now 1.25 times that, as measured with room
([wrong numbers](05i-wrong-numbers.md)): what the tests say of this attention is weaker than before by that much.

For DeepSeek-V2-Lite a test (`coral/tests/plans/tests/deepseek/worst_case_sizes.rs`) finds that no prompt can make a norm,
a product of the experts or the logits overflow: the largest sum that it follows is below `2^70`, the squares of the
hidden row after the last layer. It assumes that each stored result is off by at most a 64th of itself and a 128th of
the largest of its row, a norm by a 32nd of itself more, and a result of attention by a 128th of itself and five 256ths of
the largest value that it sums, and that the table is of the checkpoint that is served: there is one for the base and
one for the chat weights, and the sum stays below `2^70` with both. How large a scaled attention score can get is asked
by another test ([what K says](50b-what-k-says.md)).

**Which experts a token takes has play.** DeepSeek-V2-Lite sends each token through 6 of 64 experts in 26 of its 27
layers, the ones with the best scores (`expert-choice`). The router's scores, after its softmax, may each be off by
`2^-16`. So where two experts lie within `2^-15` of each other either may be taken, and a right server can go on with
another expert than the exact model. No order among the chosen is promised either. What follows is judged for the
experts that were taken: their weights, their results and the sum. How often two of its experts lie that close was not
counted. A token that hangs on it is no miss by itself: the claim promises a token picked from acceptable scores, and
never the exact model's token.

**Its kernels and their tests.** The router, the experts' products and their sum, the activations, the write of the
cache and the attention are vLLM's or FlashAttention's texts, built by us; the three norms are texts that PyTorch's
compiler wrote for vLLM, as Llama's are; the matrix products are cuBLASLt's. Our own are the turn by position, the
embedding, the rows that give a token, the sampler, the launch that puts each row's experts together, and in steps of up to 96 batch tokens the choice
of the experts and their order; the turn is one launch with the latent's norm and its store. Its shared
experts run as two more of the routed ones: that launch puts their numbers and weights after each row's six (above).
vLLM has no kernel of its own for the turn: there PyTorch's compiler writes one at the start. The attention takes the
model's weight onto the query and onto the result, and not onto every cached key and value as the authors' code does;
that is the same exact number, and it is judged against the authors' order. In the steps for up to 1, 2, 3, 8, 16, 24
and 32 requests with a batch token each the attention is vLLM's build for such a step, which masks nothing: a batch token sees all of
its request, and is its last. The contract asks that each request has one batch token and in order, and the plan verifier holds
each step to it. That build cuts a request's keys into up to 32 parts, as vLLM does, and a third launch joins them. In
the steps with 256 to 16,384 batch tokens, where a request may have several, it is the build that masks what stands
after a batch token's own position, in parts too, since all heads share one set of keys and in one run a single core of the
card reads a request's whole text: for 20 answers of 6 tokens, each behind 22,000 tokens, one layer took 665 us in one run and 252
in parts (MEASURED on an H100, 28 December 2026). For a request with more than 512 of them it is a third build
there, over whole keys of 192 numbers a head and values of 128, as in vLLM: three small kernels of our own say which
request goes this way and gather its cached latents, and vLLM's product for one expert multiplies them out. There is
room for 40,960 such keys in a step; a request that finds none left goes by the other form.

DeepSeek-V2-Lite's shared expert has no gate: its two halves have the weight 1, and each half's steps are judged as a
routed expert's are. There two numbers are in no buffer: the sum of the two halves and the routed sum. A test
works them out from the unit's inputs, with what the rule allows such a number to be off by. The product that ends its shared expert is one of
those that a plan splits in halves and adds ([wrong numbers](05i-wrong-numbers.md)).

**What the runs of its kernels leave open.** They are no part of the claim. In a single step size some experts were not asked (6 of 64 at 2,048 batch tokens, 56 at
one or two; at 3, 8, 16 and 24 it was not counted), so a kernel of one size that is wrong for one expert number alone would not surely have been seen.
The runs of its attention in the prompt steps of 512, 1,024 and 2,048 batch tokens do not use every entry of the page table, and a planted stand-in that is wrong at such an entry passed
an earlier form of them. No real kernel is known that does either.

**Numbers that are not finite.** That such a number never moves a write was not read in the compiled code of the
H100's kernels; one of them, its turn by position, shows it in its source. Its router gives an expert whose score is a
NaN or an infinity the weight 0 (`topk_softmax_kernels.cu`, and `chosen_order.cu` in steps of 2 to 96 batch tokens), and leaves no trace of it. The scores and the experts
read the same normed batch token, so a NaN in that row reaches the experts' products as well. A finite row makes no such
score: by the calculation of section 05i no prompt gives one above 2^8 in size
(`coral/tests/plans/tests/deepseek/worst_case_sizes.rs`). When a row's squares overflow its three norms
(that of `ds_latent_in` and `ds_latent_in_apart`, `ind_7f95a79b_sm90` and `ind_d10fad7b_sm90`) store zeros, as Llama's do, and the third, which
adds its two inputs first, their sum as always. This was read in their source, not run. By the calculation of [section
05i](05i-wrong-numbers.md) no prompt gives one of them such a row. They compute `h * s * w` with `1e-6` in the place
of `1e-5`. The calculation by hand for Llama's ([section 5.2](50d-non-finite-values.md)) holds for them. By their
machine code no add, product or conversion in them flushes a subnormal number. They can lose a number near zero, as
the target `h100`'s can ([wrong numbers](05i-wrong-numbers.md)). The add in front of a norm was read in its machine
code too, and does not flush. The machine code of its gated activation and of the sum over its experts, the shared one
with them, was not read for it; both are built without fast math.
