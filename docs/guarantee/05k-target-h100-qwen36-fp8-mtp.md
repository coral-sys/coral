### The target `h100-qwen36-fp8-mtp`: Qwen3.6-35B-A3B, text, on its FP8 weights with speculative decoding, on one H100

This is the model of [`h100-qwen36-fp8`](05k-target-h100-qwen36-fp8.md), from the same checkpoint, in a server with
speculative decoding. What that page says of the weights, the kernels, the prompts' second step, Hypothesis U and wrong
numbers holds here too. This page says what differs.

**In short.** *Claimed and proved:* what holds of every served target. A draft token never becomes a token of an answer because
it was proposed; the model itself gives each token that a client is told. *Only tested:* that its kernels calculate right,
by the tokens of a test build with the same step plans and kernels, on one H100 (below). A build of this server of the evening of 29 December 2026 (`2cc3f969ffc4`, with a list for tests) was started on an H100, and its answers were scored; main's own server of the next night (`985e0e1bd8de`) was started and timed there (below). **Beside vLLM 0.34.0, with users that never pause, its first token comes far later from 8 users on, at 12 and more after twice the wait, and its whole answer sooner at every number of users**, by two starts. With users that pause it was timed at 24 alone, by one start: the whole answer level, the first token later in the mean (below).

**What it does.** The checkpoint has a drafter, a small network of its own that proposes the tokens that come next. After
each step the drafter proposes up to three draft tokens for every request that generates. Where the last tokens stood before in the request's own text,
up to five tokens that followed there go on behind the drafter's three. The next step runs the request's
last token and those draft tokens together, each in a batch token of its own. The model's own scores then say which draft tokens match: those before
the first that does not are accepted, and the model's own token follows them. So a step can give a request up to nine tokens. A
rejected draft token costs time and no token.

- **Last started on an H100** at commit `985e0e1b`, on 30 December 2026. How a server loads its weights has changed since, and no H100 has run that yet.
- **Its recurrent and convolution units, beside other requests:** on 29 December 2026 each of its 38, one by one, ran on an H100 (driver 580.196.07), in a build of commit `ad09bef9f985`. That is this server on the main of that evening. One of the 38 (`885944afea59`) was asked in a build of `1655c727ca5c`, which is that commit with one step of the test made larger: in its first play that step, of 3 batch tokens of 2 requests, had no planted fault. With 5 batch tokens the planted fault was caught in each of its six steps. No result of a request followed another request's numbers or the
  tables of another step. Where a later batch token of the same request was not finite, an earlier result of its block was the same or no finite number, as [wrong numbers](05i-wrong-numbers.md) says of the kernel. Each set of changed numbers ran a few
  times, so a fault that comes in one run of many would not show. **The words of its answers,** of the program that this page is about, as users get it (`3c8d9c1bbcae`): 132 of 132 answers on cut chats were scored by the exact model that evening, and 45.5 tokens lay more than 1 under its best (the mean of two scorings) where vLLM 0.34.0's had 32.5: 13 more, one and a half times the
  error of 8.8. By the rule written before, more than two errors fail; this is between, and is told. The same questions gave 33.5 two hours earlier at `2cc3f969ffc4`. In that play 28,156 pages came back from the host's memory, each piece by a call of its own, and no request was lost. At 24 and 32 users `2cc3f969ffc4` brought
  531,037 pages back in one start; of 60 answers chosen before, the 55 that stood at these loads had 0.86 tokens in 1,000 more than 1 under the best, vLLM's 1.41 (10,450 tokens), and none more than 3.
- **Its runs on cards copied in another way.** This server moves the ten pieces of a stored page by one call of the driver, `cuMemcpy3DAsync` ([what is trusted](50-trust.md)), and every other copy by a call of its own. The server of main `985e0e1b` was the first with that call on a card, on 30 December 2026: 24 users with pauses, one start, 172,806 pages back from the host, no copy failed and no request lost. Of eight known questions six had the 64 tokens that the build `2cc3f969ffc4` gave; two went another way after 4 and after 2 tokens, most likely because the experts' sums are taken in another order since in steps of 8,192 batch tokens and more: these two questions have 9,000 and 12,000 tokens, the other six at most 6,000. That change was not tried alone. All its answers to the eight, asked alone and at once, 1,696 tokens, were scored by the exact model: 2 tokens lie more than 1 nat under the best one, the farther by 3.30, for 1 of the older build's 1,696. Of the 24 users' answers the 18 that stood on a list made before were scored, 5,975 tokens: 2 lay more than 1 under the best, for 11 of the 7,482 tokens of vLLM's two starts on the same 18: level within twice the error, and no answer was spoiled. So few find a fault that is common, not one that is rare. The server does not count these calls: that its pages went by them is read from its code. That no copy failed is the driver's word; nobody compared the bytes of the pages in that server. A test program did compare them for the call alone, on the same machine minutes before: 424 rounds, none wrong. What the call gains in time was not measured. The builds that this page names from the evening of 29 December 2026 made a call for each piece. The builds `87dcea6a`, `e8af40bb143c`, `e41764ec6afa`, `bc13140844fb`, `107cc193fbd0`, `70084f27eac2`, `5c2445f78c1e`, `420eb271c964`, whose tokens or times this page tells, made the driver's one call for many copies, which gave wrong bytes
  elsewhere ([what is trusted](50-trust.md)). Whether it did so there is not known.
- **A request's first step, and what its state's place held before.** The place that a new request gets for its recurrent state may hold any bytes of an earlier one. By the source, each unit that can start such a request first runs a small kernel (`state_unit_init`)
  that writes zeros there and does not read what stood there (contracts: `conv_step`, `conv_runs_step`, `gated_delta_step` and `gated_delta_prompt`; with draft tokens beside prompts also `conv_words_and_runs` and `gated_delta_drafts_and_runs`). In a step with draft tokens beside prompts one later kernel (`conv_guess_states`) copies the bytes that the old place held into scratch, which no kernel reads. On an H100, on 29 December 2026, in the server with draft tokens at `ad09bef9f985`, a NaN and then an infinity left in the place that a new request writes, or in the old one, reached no result and no state in any of the six contracts, at one size each: 37 questions of a contract in a step, in two runs, beside texts of up to 262,080 tokens. Other sizes of these kernels were not asked.
- **A start of main's own server on an H100, before that:** the server of commit `33c6fb2de1ee` answered eight known questions there on 29 December 2026, alone and then all at once, 64 tokens each, with the same 1,024 tokens as `2cc3f969ffc4` had given. Then 24 users with pauses sent 270 requests: 161,181 pages came back from the host's memory, no copy
  failed and no request was lost. That load took 238 s, where `2cc3f969ffc4` had taken 217 and `985e0e1bd8de` took 210 the next night, one start each. Why it was slower is not known.
- **Its start:** on an H100 it took 8 to 10 s longer, of some 135 s, than that of an earlier build without draft tokens from the text (`420eb271c964`). Beside the main of 29 December it was timed on a pretend card alone, with weights of zeros on a shared host, two starts
  each: in the stretch before the card is opened it took 70 and 75 s, and main 77 and 88. On an H100 the two were not compared.
- **Step plans:** 20. Seven take requests with draft tokens alone: up to 1, 2, 4, 8, 16, 24 and 32 requests, with four times as many batch tokens as
  requests. They are counted over all requests, so one request may have up to nine of them. One takes one batch token of each of up to 32 requests, a token of an answer or of a
  prompt. Twelve take prompts by pieces, in 64 to 16,384 batch tokens together.
- **Longest request:** 262,137 tokens, prompt and answer together, seven fewer than the plain target's and the model's 262,144. A step may judge eight draft tokens after a
  request's last token, and the engine keeps a place for each. The start says the number, a request that names no length gets the rest of it, and a longer one is refused.
- **Draft tokens beside a prompt:** in the eleven larger ones of those twelve, from 96 batch tokens on, the requests that generate submit their
  draft tokens in the same step as a piece of somebody's prompt. The batch tokens go to those requests first, and the prompt gets
  the rest; the oldest prompt always gets its next piece.
  Prompts are then read in more steps, and the requests that generate wait less for each. Without the option there is no bound.
- **The drafter's plans:** 39. For each step size but one there is a plan that gives three draft tokens, and beside
  it one of a single pass, for a step after which no request wants a draft token. The step with one batch token of each of 32 requests has a single pass alone.
  Up to 128 batch tokens each pass gives a draft token, the first one from all batch tokens of the step. From 512 on the first pass only makes the drafter's
  cached positions, for every batch token, and stops there; then come three passes with one batch token a request, a pass a draft token. The first of
  these reads what the first pass kept of its batch token and writes nothing.
- **A tensor that is not the checkpoint's:** the drafter multiplies by a copy of the output matrix in FP8, `mtp.lm_head.weight` with its scales. `coral pin`
  makes it out of the checkpoint's `lm_head.weight` and writes it into `mtp-lm-head-fp8.safetensors` (508,683,728 bytes,
  800750f49ae3fafaa7a430c9c9d3ffdd3e500dcead37858d95e08d880d0135ad for the published checkpoint; a program outside the repository gives the same sum). That file is pinned like the table of angles: a
  start checks its digest, and nobody checks that it was made rightly. The model's own step multiplies by `lm_head.weight` in 16 bits as before, and no step of
  the model reads the copy. So a wrong copy costs draft tokens, and changes no answer but as any other draft tokens do (below).
- **Recurrent states:** 241 places, for the plain target's 113. A step writes one state after each batch token that may turn out
  to be the last that counts, up to nine for a request, and only the one after the last accepted token stays. 32 belong to the requests that run, 32 are set aside for a step, one for each request, one is
  held free for the next, and one is nobody's. The other 175 (174 with `--host-cache-pages`, since an offload to host memory takes one) are one pool: idle conversations keep their states there, and draft tokens take what is free or has a copy in host memory. In a
  server without host memory at least 109 stay for conversations. Where that is not enough, the scheduler gives each request a first draft token before any gets a second. `draft_tokens_without_state_slot` in `/metrics` counts those held back.
- **Pages:** 19,456 of 64 tokens, for the plain target's 27,648, since those states, the drafter and its plans need room.
  All running requests have 1,245,184 tokens together. The sum of what a start needs is 83.22 GB of the 83.37 that the limit allows, counted from the plans.
  On 28 December 2026 test builds with up to three draft tokens a request and this number of pages started on H100s of 80 GB and answered.
- **Start line:** none is needed. A plain start offloads idle conversations to 72,000 pages and 1,000 states of host memory, 168 GB, where that leaves an eighth of the free memory; to fewer, but no fewer pages than the GPU has, where there is less; else to none. It says which. `--host-cache-pages 0` turns it off.
  As timed it was started with `--host-cache-pages 72000 --max-copy-pages 64`; the plain target's has `--host-cache-states 160` too.
- **Offloads and restores** have a queue of their own, as in the plain target. The drafter's own cached positions are not copied. Pages are
  restored while a step and its draft pass run, and offloaded behind a step's launch ([why](../architecture.d/47-host-memory.md)).
- **What a draft token may see:** the drafter keeps cached positions of its own in the pages that requests share, and each pass reads a request's
  cached positions from the first one that is of its own text (`first_row`, an argument of vLLM's attention kernel that vLLM leaves empty). Cached positions that no pass made for these
  tokens stand before it: when a conversation's pages are restored from host memory, or the session refused a pass, those cached positions are what their places on the GPU held before,
  perhaps another client's, and the drafter does not read them. The cached position at a page's last place is made with token 0 in place of the token that came next, so a
  shared page holds nothing of the text behind it, and a request whose last token stands there gets no draft token in that step. An H100 showed that the kernel leaves
  the cached positions before the first one out, bit for bit as if the request began there. Both cost some draft tokens, and no token of an answer rests on them
  ([wrong numbers](05i-wrong-numbers.md)). Which token stands behind a cached position of the drafter, but for a page's last cached position, is the scheduler's word: the session does not hold it
  against the request's text. A wrong one could cost draft tokens, and so time, and no token of an answer.
- **What other requests change of an answer:** as on the other page. Whether a draft token was submitted also decides in which
  step a token is calculated, so the last digits of its scores can differ from the plain server's, and by them now and then a
  token.
- **One rounding follows vLLM and not the model's authors:** that of the numbers inside each expert, for groups of very small ones, as
  [the other page](05k-target-h100-qwen36-fp8.md) says ("Its reference graph").
- **Numbers that one launch leaves for the next:** as in the plain target its experts sorted by expert
  (`folded_sorted_experts_fp8`, `folded_many_experts_fp8`, and with stated ranges, from 8,192 rows on, `experts_in_two_fp8`) and its attention (`flash_rows`, `fa3_split`, and for the drafter `fa3_split_from`). Beside them four contracts over draft tokens:
  the convolution (`conv_drafts_step`), the gated delta rule by itself and beside a prompt (`gated_delta_drafts_step`,
  `gated_delta_drafts_and_runs`), and the pick of a draft token (`first_largest`). Assumption `kernel-contracts` names them all
  ([what K says](50b-what-k-says.md), "Numbers that one launch leaves for the next"). `gated_delta_drafts_step` also
  finds its states by a table that a launch before it wrote (the same page, "Cached positions of a store that one launch lists for
  another").
- **Kernels beside the plain target's:** twelve. Six are for the recurrent layers over draft tokens: two of this project's own,
  which lay out states and tables (`conv_guess_states_bf16_cd8192_w4_t9_x12288`, `gdn_guess_tables_h32_t9`), vLLM's
  convolution over four inputs (`gdn_conv_upd_v034_bf16_cd8192_w4_s11_t9_x12288`), and three builds of vLLM's gated delta
  rule over draft tokens, of which those for up to four requests run in clusters of two and of four blocks (assumption
  `cluster-launch`). One of this project's own starts the drafter (`mtp_in_bf16`). Two are vLLM's own pick of the
  draft token (`greedy_argmax_partial_v034_v248320`, `greedy_argmax_finish_v034_s61`). One is FlashInfer's FP8 product for the copy of the output matrix
  (`dgswab_n248320_k2048_b128x32_s8_c1`), at every number of batch tokens of a pass. Two are this project's own for the experts' products in
  steps of 8,192 batch tokens and more (`experts_up_fp8_h2048_i512_t128`, `experts_down_fp8_h2048_i512_t128`). An H100 was asked for these two by themselves on 29 December 2026,
  with made-up rows and weights: where all terms of a sum have one sign, the result fell short of the exact sum by 0.010 %, that of vLLM's kernels by 0.007 %.
  Their contract was asked the same day in its own place of the server's steps for 32 requests with 8,192, 12,288 and 16,384 batch tokens: that it writes nothing else, that no other request's or batch token's
  numbers reach a row, its numbers against the contract's formula, and that its captured graph does what its launches do. No fault was seen, and the faults that the test plants were. The longest request of those steps had
  492, 668 and 844 batch tokens. *Not asked of it:* a moved pointer, for none was planted, eight of its facts at their edge, which no batch token of these steps reaches, and a pull of all numbers to one side by less than two roundings to 16 bits, which the test lets pass; the run by themselves above and the
  count of additions in the machine code (assumption `h100-fp8-sums`) speak to that. Beside them stand eighteen
  products of NVIDIA's matrix library: two for the head at more batch tokens, fourteen for the drafter's first product, by the batch tokens of its passes, and one each for the
  recurrent rates and the router in steps of more than 8,192 batch tokens. The three that run at 8,193 to 16,384 batch tokens are the choices recorded for up to 8,192. An H100 was
  asked for each at 8,193, 12,288 and 16,384 batch tokens: the library takes the choice, and the numbers lie within 0.78 of the contract's bound. In six of these nine cases the library itself
  names another choice first; which is quicker was not timed.
  These two steps and the passes behind them run 22 kernels at more than 8,192 batch tokens, `experts_in_two_fp8` among them. 20 of the others were asked on an H100 on 28 December 2026, contract by contract, in a step of 12,288 and in one of 16,384 batch tokens, 42 contracts: their numbers
  against the contract's formula, and that they write nothing else. No fault was seen. One of the 20 stays open in one point,
  `gated_delta_drafts_and_runs`: none of its 72,220,672 numbers at 12,288 batch tokens and 88,997,888 at 16,384 was wrong, but two of the changes that the test plants in its formula were not seen: the rule, and its read of the state,
  without the epsilon in the norm of queries and keys. The longest request of those steps had 668 and 844 batch tokens; one of up to 262,137 tokens beside so many batch tokens was not asked. The other one runs in the drafter's passes alone: of
  its input (`mtp_in_fc`) each of its two launches was asked by itself at 8,193, 12,288 and 16,384 batch tokens. **Not asked: this contract as a whole, the
  passes' own contracts, which run the same kernels at the same sizes with other numbers for the plan's parameters and places, and a whole pass of the drafter, at more than 8,192 batch tokens.** The token that a client gets comes from the sampler, as in the plain server.
- **What is trusted of the gated delta rule leaves out one small term,** as [on the other page](05k-target-h100-qwen36-fp8.md): the kernel that takes the prompts adds 10^-10
  to each forget factor, and the contracts that launch it (`gated_delta_prompt`, `gated_delta_drafts_and_runs`) do not say so in their formula. It changes a factor under 1 / 512 alone. How often one is so small was not counted.
- **Requests with more than four batch tokens in a step:** on 29 December 2026 four starts of a test build (`87dcea6a`) and two of `2cc3f969ffc4` ran on H100s with up to nine batch tokens of a request in a step, under recorded coding sessions and chosen questions; in the scoring of its words 4,528 of the 17,842 accepted draft tokens stood behind the drafter's three. Of this server's 38 recurrent and convolution units 19, the smallest and the largest of each kind with nine places, wrote nothing else
  and had right numbers on an H100, one of them (`885944afea59`) not with a piece of a prompt beside the longest text. Two more are as they were with four places. The memory and the numbers of the 17 sizes between were asked on no card.
  vLLM's gated delta rule over draft tokens is the same object as before. It takes nine batch tokens at the most, and gets ten numbers of states for each request here, nine new ones and the old one; vLLM's own caller never gives it more than nine
  (read in its text). Whether steps without the text's tokens are slower with the larger builds is not known.
- **What an H100 was asked of the smaller steps,** on 28 and 29 December 2026. Of the model's steps of 4 to 8,192 batch tokens 111 contracts, the smallest and the largest size of each group of like ones: that they write nothing else, and of the 100 that
  state numbers also these against the contract's formula. No fault was seen. **How long the texts were,** of the 262,137 tokens that the server takes: with one of 262,080 the attention over the whole text was asked in two steps over draft tokens alone, of 4 and of 128 batch tokens, on 29 December 2026 on an H100 with driver 620.70.06, which the server does not start on: it wrote nothing else, and its numbers were right. In the step of 512 batch tokens beside a prompt it was asked with such a text for its memory alone, and no fault was found. In every other step no text had more than 844, and none more than 636 in the steps of up to 8,192 batch tokens and in the drafter's passes. An error that grows with the length of the text shows in no run with a short one. *Not asked:* the sizes between by themselves, and 22 contracts of the kernels that keep the recurrent state, at up to 8,192 batch tokens.
  Of the drafter's passes 76 contracts behind steps of 4 to 128 batch tokens, for what they read and write alone, since they state no numbers: 71 without a fault. The other five, its experts sorted by expert, left another list of work at each run. A control
  ran each of them five times from the same bytes: the list's order alone moved, which the kernel leaves free, and no number made from it differed. Asked again with that order allowed, the five wrote and read as they say; one more question
  of that test, whether the server's own draft tokens come out, is open for two of them, probably by a fault of the test. The test saw each fault that it plants by itself, a moved pointer or a changed byte. *Not asked of the passes:* a broken
  kernel put into one, and those behind steps of more than 128 batch tokens.
- **Kept rows not named by an input:** 40 of its 761 contracts let the recurrent and convolution units read an old state row for a request that has no state yet, which can be another request's (see "Item isolation" in [what is trusted](50-trust.md)). 14 of the 40 serve steps of running requests alone, where every request already has a state, so no such row exists. Of the other 26, 16 were asked on an H100 on 29 and 30 December 2026 with other finite numbers in those rows (6 of the 16 with a NaN and an infinity too) and no byte of a result changed; 10 were not asked. No fault is known.

What was seen for the rows of the trust base:

| Row | For this target |
| --- | --- |
| `graph-faithful-replay` | Its step plans and its drafter's may run as captured graphs, as the plain target's do. Whether the test build told of below ran them so, its log does not say. **None of today's 59 plans, 20 step plans and 39 of the drafter, was compared whole.** Two step plans of an older form were compared with their launches run one at a time, on one H100 on 28 December 2026: for 32 requests at 512 batch tokens, then of 1,040 launches and today of 921, 31 requests with up to three made-up draft tokens each beside one prompt; and for 4 requests at 16 batch tokens, with such draft tokens and no prompt. 800 rounds of the graphs, and no round differed. |
| `kernel-contracts` | Launches of the vendor's matrix library. Each is held to its declaration like any other; how far a pointer of it may reach in 32 bits nobody states, so that is believed and not asked: 1,574, about one launch in twelve: 71 in each of the 20 step plans, and in the drafter's 39 plans 2 in a pass that gives a draft token and 1 in one that only makes cached positions, 154 together. The contracts that take draft tokens beside a prompt (`conv_words_and_runs`, `gated_delta_drafts_and_runs`) ran on one H100 in the test build told of below, in 317 steps. |
| `device-runs` | Every launch of the test build told of below ended, on one H100. It had this target's own step plans. |
| `pdl-wait-first` | The kernels named on the plain target's page, and vLLM's convolution over draft tokens (`gdn_conv_upd_v034_bf16_cd8192_w4_s11_t9_x12288`). The other nine that this target has alone do not have the instruction. The test build told of below ran them on one H100, the convolution in its build for four batch tokens a request; a run does not show how each of them waits. |

**Its tokens, on an H100.** On 27 December 2026 a test build of commit `f731cc41895793e7da24353d553ea7bc0c924f00` was asked on one H100 for
14,723 tokens: 132 answers in 44 conversations, sent with 1, 8 and 32 at once, the longest judged one after a prompt of 20,185 tokens. It is no verified server, and its log
names the target `h100-qwen36-fp8-guesses`, as it was called then. Its kernels
are this server's, file by file, and its step plans are this server's by their hashes. The checkpoint in 64 bits scored its answers and those of
vLLM 0.34.0, in two passes, and each count is the mean of the two. Tokens more than 1 under the best: 235 of ours and 302.5 of vLLM's, a difference
of -67.5 with a standard error of 24.7: not worse, and by the test's rule level. Answers spoiled: none of ours, 0.5 of vLLM's. The farthest token lay
8.05 under, with 32 conversations at once.

It had 3,072 pages in place of 19,456, on purpose, so that requests had to leave the card: 19,354 pages were restored from the host's memory, and
at most 17 requests ran at once. Of its 2,851 steps 317 had a piece of a prompt beside requests with draft tokens, 122 of them with more than 4,096 batch tokens of it and
one with 8,187. 88 of 88 rounds that were cut went on from a state just before the cut. 15,930 of 24,218 draft tokens stood. No step, request or pass was refused or lost.
*What it does not show:* a start with 19,456 pages, the tokens of an answer to a prompt of over 20,185 tokens, and any time. The engine and the start are newer in this
server than in that build: which texts the host's memory keeps, how pages are copied there, how that memory is locked, and an engine that can submit a step
before the draft tokens of the step before it are known, which this target does not do. No card ran those changes with this target.

**Its tokens, from an earlier test build.** On 27 December 2026 commit `97d0b4ecc5fd0ba717ebf4647acf7cf52d4f626e` was
asked on one H100 for 14,550 tokens of chats, with 1, 8 and 32 at once. It is unverified, submitted three draft tokens also
beside prompts, and had 17 step sizes and 18,432 pages. The checkpoint in 64 bits scored its answers and those of vLLM 0.34.0.
Tokens more than 1 under the best: 230 of ours and 224.5 of vLLM's, a difference of 5.5 with a standard error of 24.0:
level. The farthest token lay 9.3 under. One question of that test was not answered: it was to show chats that were cut
in the middle of a prompt and continued from a cached recurrent state, and none of them did.

**Its tokens beside vLLM's, from a build with the same plans.** On 28 December 2026 commit `e8af40bb143cae45567760ba319214478c698c87` answered on one H100. It is a served build of another commit: its 66 plans are this
server's, number for number, and its scheduler differs in small things. The checkpoint in 64 bits scored its answers and those of vLLM 0.34.0, in two passes each.
In recorded coding sessions with prompts of up to 32,000 tokens 4.14 of its tokens in 1,000 (7,255) lay more than 1 under the best, for vLLM's 3.23 (8,978): 0.90 more, error 0.48; and with prompts of 64,000 to 90,000 tokens, six answers a side, 0.71 for 2.89.
No answer was spoiled on either side.

**The same 132 questions, chats that were cut and went on, were asked of more than one start**, 14,527 tokens a start. Tokens more than 1 under the best:

| Build | Its starts |
| --- | --- |
| vLLM 0.34.0 | 32.5, 32.5 |
| `e41764ec6afa2413d5d5e747983102f965b3deb6`, main of 28 December with these plans | 30.5, 34.5; and 45.5 with 18,000 pages, so that nothing came back from the host's memory |
| `bc13140844fb207ccec08ed9854dfbbae6b5f91b` and `107cc193fbd0cdd684cdf0108bbb9a4bbaf99416`, these plans and two other orders of prompts | 45.5; 34.5 |
| `e8af40bb143cae45567760ba319214478c698c87`, these plans | 52 |
| `70084f27eac27db9bc01757865a01d667543adb0`, up to five draft tokens a request | 43 |

No start fails the test by itself, and main's three are level with vLLM's two (4.3 more, error 4.2). **All seven starts together have 0.57 such tokens in 1,000 more than vLLM's, 1.9 times the error**: a small loss may be there, and is not shown. Its cause is not known;
that pages come back from the host's memory is not shown to cost anything.
**On another text it does not show:** 227 answers a start of recorded coding sessions, at 1, 8, 12, 24 and 32 users, from the first of the two builds named next. More than 1 under the best were 3.41 tokens in 1,000 of 78,322 for vLLM's 3.97 of 71,701: 0.57 fewer, error 0.35.
Both texts together, by a rule fixed before the second: 0.09 more, error 0.23. So the tokens are level with vLLM's as far as shown, and a loss under some 0.55 in 1,000 is not ruled out. One token, in one answer at 32 users, lay 13.5 under the exact best in both starts, the farthest
of this server: the model's own layers in 16 bits choose it too, so it is rounding.

**Its tokens under load.** `5c2445f78c1e2988e8837414d0f42b3ee556455a` and `107cc193fbd0cdd684cdf0108bbb9a4bbaf99416`, two builds with these plans whose order of prompts differs from this server's in details, played recorded coding sessions on 28 and 29 December 2026, and the tokens that they gave to 24 and to 12 users were scored, 65 answers in each of two starts.
More than 1 under the best with prompts of up to 32,000 tokens: 4.03 and 4.24 in 1,000 for vLLM's 3.56 (0.47 more, error 0.64; 0.69 more, error 0.46). With prompts of 64,000 to 90,000 tokens, six answers a start: 0.35 and 0.36 for 1.45. No answer was spoiled where vLLM's was not.

**The steps of 12,288 and 16,384 batch tokens show no loss by themselves**, by a test whose rule was written before it: 318 given texts, 126 and 192 of them read whole in a step of these sizes by this server's plans and kernels, their tokens
scored beside vLLM's and the exact model's. Our scores lie 1.025 times as far from the exact ones as vLLM's at 39,620 places behind 12,288 batch tokens and 1.011 times at 59,685 behind 16,384 (errors 0.011 and 0.010, limit 1.05), and level with
our own steps of up to 8,192 batch tokens at the same places. That test had no draft tokens, no pages or states found again, and no prompt of over 1,132 tokens, so none that fills such a step alone.
*What it does not show:* prompts of over 90,000 tokens, and of over 60,000 more than a few answers; 3 users; and this server's own order of prompts.

**Its speed with users that never pause: the first token far behind vLLM 0.34.0, the whole answer ahead**, on one H100, by two starts of this server (`985e0e1bd8de`) on 30 December 2026. What would be compared, and how, was fixed before the first request. **At 12 users and more a client waits 2.1 to 2.3 times as long for the first token,** at 8 users 1.4 times, at 3 as long.
The longest wait of 467 at 32 users was 31.0 s in one start and 13.1 s in the other, for vLLM's 3.3 s. The cause is the server's order: it writes answers in steps of their own while prompts wait, so each token comes sooner and the next prompt is read later.
**The 93 requests that add over 8,192 tokens to their session wait longer too:** in the mean 0.60 and 0.63 s for vLLM's 0.45 at 8 users, 0.81 and 0.83 for 0.48 at 12, 1.87 and 1.88 for 0.87 at 24, 2.89 and 2.83 for 1.26 at 32, that is 1.3 to 2.3 times as long.

**By [the bar](../development.md#the-performance-bar)'s four metrics it misses at 8, 12, 24 and 32 users,** each time by the first token alone. **2 of 6 levels pass in every start.** Missed, by the number of users: first token p50 0.821 and 0.824 at 8, 0.444 and 0.427 at 12, 0.356 and 0.376 at 24, 0.450 and 0.420 at 32. Read after the play by the harness's scorer (`tests/hardware/bench/repro/lib/score.py`) and a second program from the same records, one ratio a start, over 1 Coral is ahead; the last column is vLLM's own.

| Users | the bar | tokens a second | first token p50 | time a token p50 | time a token p90 | vLLM: starts; tokens a second; first token p50, s; time a token p50 and p90, ms |
|---:|---|---:|---:|---:|---:|---|
| 1 | passes | 1.236, 1.233 | 1.342, 1.332 | 1.233, 1.233 | 1.131, 1.131 | 1; 392.1; 0.076; 1.5; 1.7 |
| 3 | passes | 1.216, 1.191 | 1.129, 1.094 | 1.431, 1.374 | 1.345, 1.299 | 1; 606.7; 0.104; 3.4; 5.8 |
| 8 | **misses** | 1.200, 1.194 | **0.821**, **0.824** | 1.563, 1.575 | 1.551, 1.528 | 1; 823.5; 0.154; 7.5; 11.8 |
| 12 | **misses** | 1.211, 1.185 | **0.444**, **0.427** | 1.980, 1.936 | 1.918, 1.897 | 1; 905.0; 0.191; 10.9; 17.3 |
| 24 | **misses** | 1.213, 1.227 | **0.356**, **0.376** | 2.441, 2.401 | 2.329, 2.326 | 1; 1,021.4; 0.275; 18.5; 29.9 |
| 32 | **misses** | 1.209, 1.239 | **0.450**, **0.420** | 2.330, 2.304 | 2.384, 2.335 | 1; 1,047.8; 0.358; 21.8; 37.1 |

The time a token behind the first packet alone, which judges nothing, where it parts from the table by over 1 %: p50 at 1: 1.300, 1.297; p90 at 1: 1.172, 1.171; p50 at 3: 1.486, 1.413; p90 at 3: 1.393, 1.345; p50 at 24: 2.415, 2.372.

The same starts by the sum of all times:

| Users | Whole answer | Time a token | First token | Longest wait for a first token, both starts, and vLLM's |
| --- | --- | --- | --- | --- |
| 1 | 1.23 | 1.26 | 1.18 | 0.5 s and 0.5 s; 1.2 s |
| 3 | 1.21 | 1.32 | 0.98 | 0.9 s and 0.9 s; 1.0 s |
| 8 | 1.20 | 1.46 | 0.74 | 1.4 s and 1.5 s; 2.4 s |
| 12 | 1.20 | 1.79 | 0.49 | 1.8 s and 1.8 s; 2.0 s |
| 24 | 1.25 | 2.12 | 0.43 | 11.2 s and 9.4 s; 2.9 s |
| 32 | 1.28 | 2.17 | 0.48 | 31.0 s and 13.1 s; 3.3 s |

- vLLM's seconds over ours, summed over the same 467 requests a level, the mean of our two starts, which lie within 3 % of each other; over 1 is better for this project. A second program, written apart, read the same numbers.
- **vLLM's side is one start a level, of the day before and on another machine** with the same kind of GPU and driver. It guessed three tokens a step and was not offered more; this server takes up to eight.
- The requests are public runs of coding agents. Each server ends its own answers; ours have 0.96 to 1.02 times as many tokens. **Of 40 requests a level, chosen before, every token of both starts' answers was scored by the exact model:** 86 of 22,905 and 69 of 22,075 lay more than 1 under its best (the mean of two scorings), for 113 of vLLM's 22,779 in its one start, which is level within the error, and no answer was spoiled. At 12 users alone the first start has more, 22 for 13, within the error too.
- A first try of both starts was stopped in its warm-up, before a timed request: the model ends some prompts of made-up tokens early, and the warm-up had drawn too few others.
- **What main has changed since:** a copy to the host's memory may take a state in the middle of its pages. That was asked in a test build with the same change (`50d7140e`), at 32 users without pauses alone, two starts a side: the first token came 1 % later, which that test's rule calls not decided, a whole answer 5 % sooner and each token 6 %. With pauses, and in this server itself, it was not asked.

**Its speed with users that pause**, at 24 users by one start of `985e0e1bd8de` on 30 December 2026: the whole answer level with vLLM's, **the first token later in the mean**, 1.07 times vLLM's seconds, though question by question it mostly comes sooner. The day before one start of `2cc3f969ffc4` was behind in the whole answer, at 24 and 32 users. At 1, 3, 8 and 12 users no
build with this server's way of copying was timed so. One start gives no verdict: single starts of one build lay 10 % apart at 24 users. Beside them stand four starts of an earlier build of the same design, `87dcea6a`, which copied by the driver's call for many copies: its copies were quicker and could be wrong ([what is trusted](50-trust.md)).

- **The text is the one that these builds were tuned on,** as below, over the same two saved starts of vLLM; the four starts are a look and no judged test.
- The first questions of each chat are not counted, as below.

| Build | Users | Starts | Tokens a second | Whole answer | Time a token | First token, question by question | First token, plain mean | Longest first wait |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| this server, `985e0e1bd8de` | 24 | 1 | 1.053 | 0.998 | 1.143 | 1.330 | 0.937 | 1.00 |
| `2cc3f969ffc4` | 24 | 1 | 1.028 | 0.943 | 1.141 | 1.419 | 0.874 | 1.03 |
| `2cc3f969ffc4` | 32 | 1 | 1.004 | 0.952 | 1.267 | 1.451 | 0.893 | 1.06 |
| `87dcea6a` | 1 | 4 | 1.029 | 1.296 | 1.284 | 1.382 | 1.803 | 0.95 |
| `87dcea6a` | 3 | 4 | 1.028 | 1.056 | 1.273 | 1.219 | 0.975 | 0.99 |
| `87dcea6a` | 8 | 4 | 1.053 | 1.140 | 1.386 | 1.400 | 1.032 | 0.94 |
| `87dcea6a` | 12 | 4 | 1.086 | 1.143 | 1.044 | 1.084 | 1.265 | 0.98 |
| `87dcea6a` | 24 | 4 | 1.057 | 0.994 | 1.068 | 1.306 | 0.967 | 1.02 |
| `87dcea6a` | 32 | 4 | 1.052 | 1.020 | 1.080 | 1.721 | 1.009 | 1.02 |

The numbers are formed as in the table below, but for the plain mean, which runs to each server's own first packet: vLLM's times over ours, over 1 is better for this project, but for the last column, which is ours over vLLM's.

**An older build: not shown to be as fast as vLLM 0.34.0 at every load**, on one H100. Four starts of commit `420eb271c964a1af963c815cb5576dcfa4c066c3` were judged on 29 December 2026 over two starts of vLLM that were saved a day earlier. That build
takes up to three draft tokens a step where this server takes eight, and it copied by the driver's call for many copies. So these are not this server's times.

Against us first:

- **At 12 users the load is not shown**, and the longest wait for a first token alone stops it: 1.07 times vLLM's. A token takes longer there and at 24 users, 0.920 and 0.935 of vLLM's quickness in the mean; behind is shown at neither.
  The lead at 12 users is in the mean alone, from the long answers: question by question the two are level (0.99), and vLLM is quicker in 45 of 100 questions. It is in 45 of 100 at 24 users and in 41 at 32 too.
- **At 3 and 24 users** a whole answer is not shown to be ahead, level or behind.
- **The text is the one that these builds were tuned on:** TraceLab's recorded coding sessions, with words of public agent runs. At least sixteen builds of this project were read against the same two starts of vLLM. The row had a stop at half and passed it, and what passes a stop lies a little high.
- **At 12 users the second two starts were 7 % slower than the first two**, with two other trials on the same machine, and were not played again.
- **With one user** every start had the same 25 questions, so the bound holds the scatter of starts and not that of other questions. Ours wrote 1.26 times as many tokens there; chance gives 0.77 to 2.06.

Numbers are vLLM's times over ours, so over 1 is better for this project, but for the longest first wait, which is ours over vLLM's. vLLM sends its first 4 to 22 tokens together, so the time to a first token is counted to the last of those on both sides, and the time a token from there:

| Users | Verdict | Tokens a second | Whole answer | Time a token | First token, mean | Longest first wait |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | ahead, by 4.2 % at the least | 1.016 | 1.125 | 1.054 | 1.393 | 0.95 |
| 3 | not shown | 1.020 | 1.025 | 1.057 | 1.324 | 1.02 |
| 8 | within 5 %; its lower bound, 1.006, is too little to be called ahead | 1.028 | 1.066 | 1.113 | 1.433 | 0.94 |
| 12 | not shown | 1.072 | 1.136 | 0.920 | 1.050 | 1.07 |
| 24 | not shown | 1.061 | 1.034 | 0.935 | 1.357 | 0.99 |
| 32 | ahead in tokens a second, by 0.5 % at the least | 1.074 | 1.029 | 1.036 | 1.828 | 1.00 |

A verdict is given where four starts beside two can show it with 98 % certainty. 32 users were not named beforehand. In plain seconds the first token comes 1.33, 0.98 and 1.02 times as soon at 1, 3 and 8 users.

**The answers of the first two of those starts** to 65 requests were scored by the checkpoint: 3.66 tokens in 1,000 lay more than 1 under its best, for vLLM's 3.28, error 0.59. None of them was spoiled, and none of twenty long or circling answers of the four starts that were scored besides. Two of 4,200 answers went in circles, and the checkpoint's own do so there too. Five answers behind prompts of 180,891 to 210,790 tokens were not scored, nor those at 32 users one by one.

- **Two numbers of its order are tuned, and no H100 has asked them on other text:** prompts go by arrival while at most 7 wait, and nobody gets a place before one that has waited 30 seconds. Both were chosen on the text of 28 December 2026. On other recorded sessions they
  were only replayed through the scheduler, without pages: without the 7 the longest wait is 1.40 and 1.25 times that by arrival at 8 and 12 users, for 1.03 and 1.06 with it; 20 to 26 seconds in place of 30 change no number by more than 2.5 %. Six rules without a tuned
  number were each worse in one of whole answer, first token, time a token and longest wait. Still to be measured: this server beside one without the 7 at 8 and 12 users, and 20 seconds beside 30 at 24 and 32, on sessions that no order was chosen on.

**The served tests** run on a pretend GPU, where the tokens are made up and no kernel calculates. They ask that each
request gets its own tokens, whatever the draft tokens were: all right, every fifth wrong, or all wrong; beside prompts of up
to 30,000 tokens; and with chats whose pages and states are restored from host memory. They say nothing of a card.
