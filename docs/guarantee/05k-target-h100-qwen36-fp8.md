### The target `h100-qwen36-fp8`: Qwen3.6-35B-A3B, text, from its authors' checkpoint in 8-bit floats (FP8), on one H100

This page holds what is said of this target alone. What holds for every served target stands on the pages beside it.
What the page of [`h100-qwen36`](05k-target-h100-qwen36.md) says of the recurrent states, of the choice of experts and
of numbers that are not finite holds here too, but for its numbers (below).

**In short.** *Claimed and proved:* what holds of every served target, for this model as its checkpoint has it, its
roundings to 8 bits included. *Only tested:* that its kernels calculate right. That was asked of test builds, on H100s,
on 27 December 2026. A build of this server of the evening of 29 December 2026 (`3c8d9c1bbcae`) was started on an
H100, and its answers to one set of questions were scored (below). *Not done:* it was never timed.

- **Speed:** nothing is claimed. This server was never timed, and how it compares with vLLM on real chats is not known
  (below).
- **Serves** on one H100, and on no other number. It serves the model that this checkpoint is; how far that is from the
  model with 16-bit weights is not said.
- **Its recurrent and convolution units, beside other requests:** on 29 December 2026 each of its 17, one by one, ran on an H100 (driver 580.196.07), in a build of commit `ad09bef9f985`. One of them (`56495cf48dc9`) runs one request alone, so it has no other beside it. In the rest no result of a request followed another request's numbers, and in none the
  tables of another step. Where a later batch token of the same request was not finite, an earlier result of its block was the same or no finite number, as [wrong numbers](05i-wrong-numbers.md) says of the kernel. Each set of changed numbers ran a few
  times, so a fault that comes in one run of many would not show. What main changed since in the code around the driver has not run in this server on an H100; in the server with draft tokens it has, on 30 December 2026 (`985e0e1bd8de`). **The words of its answers,** of the program that this page is about, as users get it (`3c8d9c1bbcae`): 132 of 132 answers on cut chats (14,527 tokens) were scored by the exact model that evening, and 34.5 tokens lay more than 1 under its best (the mean of two scorings) where vLLM 0.34.0's had 32.5: 2 more, with an error of 9.3. That run of vLLM guessed three tokens a step; the words are compared, not the speed. In that play 34,751 pages came back from the host's memory, each piece by a call of its own, and no request was lost. No answer under a longer load has been scored on that code.
- **A request's first step, and what its state's place held before.** The place that a new request gets for its recurrent state may hold any bytes of an earlier one. By the source, each unit that can start such a request first runs a small kernel (`state_unit_init`)
  that writes zeros there and does not read what stood there (contracts: `conv_runs_step` and `gated_delta_prompt`; its steps of one token a request refuse one without a state). On an H100, that evening, in the server with draft tokens, a NaN and then an infinity left in the place that a new request writes, or in the old one, reached no result and no state in either of these two contracts, at 64 batch tokens,
  beside texts of up to 262,080 tokens. Other sizes were not asked, nor was this server started for it.
- **Step plans:** 12, for up to 1, 2, 4, 8, 16, 24 and 32 requests with one batch token each, and for up to 32 requests with
  512, 2,048, 4,096, 6,144 and 8,192 batch tokens together, over 27,648 pages of 64 tokens, or fewer where a start asks for
  fewer. All of them run as captured graphs. All running requests have 1,769,472 tokens together, and one request at
  most the model's 262,144. A start adds up what its plans need, and is refused where that is over the target's limit.
  The test build opened with the same sizes and pages on an H100: 80.52 GB planned, of 83.
- **How long the texts were in the runs of its kernels on a card,** counted on 29 December 2026 from the answers that were found: the server takes 262,144 tokens. Of the 20 contracts of the attention over the whole text an answer tells the length for five, which the server with draft tokens has too and which were asked there: that for 512 batch tokens beside a text of 262,080 tokens, for its memory alone, on an H100 with driver 620.70.06, which the server does not start on, and no fault was found; the other four with at most 617. For 15 the length is not known: 86 of the server's contracts were asked on 27 December 2026, and the lengths were not written down. An error that grows with the length of the text shows in no run with a short one.
- **Start line for conversations that continue:** `--host-cache-pages 72000 --host-cache-states 160` offloads the
  pages of idle conversations to host memory, at most 64 in flight at a time unless `--max-copy-pages` says another number, and keeps 160 recurrent states beside them.
  Those are more than the 113 of the card, which leaves places for states inside a cached sequence: a conversation that
  its client truncates can continue from one before the cut, while it is there. Without `--host-cache-pages` a conversation
  whose pages were evicted from the GPU is computed again.
- **A prompt's second step:** where a prompt goes on after its last whole page of 64 tokens, the rest of it takes a
  second step of its own, since a recurrent state can be kept for a later request only as a step leaves it. vLLM keeps
  that state inside the prompt's last step. That second step took 7.9 ms on an H100 for a client alone (the median of
  48, by a test build's record log).
- **One kernel is trusted beyond what was measured of it by itself.** The gated delta rule takes prompts in steps of up
  to 8,192 batch tokens. The state that it leaves was measured up to 8,192 batch tokens, and what it gives out up to 4,096 alone.
  Whole steps of 6,144 and of 8,192 batch tokens were judged by the model's scores, below.
- **Recurrent states:** 113 places, as for the 16-bit weights.
- **Attention** is taken to be right only up to a scaled score of 16,256, for its heads of 256 numbers. The largest
  that a prompt can give is 131, as with the 16-bit weights: a score hangs on the norm weights of the query and the
  key alone, and this checkpoint has the two in 16 bits, equal to those ([what K says](50b-what-k-says.md)).
- **Library:** its serving root names more (`engines/qwen36/h100-fp8-session`): the operators and laws of `h100-qwen36`, the operator that
  rounds a batch token to 8 bits, a rule that splits it over GPUs, and the number formats of codes with scales.
- **Structs:** eleven of its kernels take one (`engines/qwen36/h100-fp8-pins/structs.txt`, which has four more, of
  the server with speculative decoding): its attention, the two kernels that prepare its work, for steps of up to 24 batch tokens and of
  more, the one that joins its parts, its two norms between the layers, its router, the gated delta rule that takes its
  prompts, and the three FP8 products that take fewer than 16 batch tokens.
- **Tensor maps:** every product of FP8 weights takes maps and reads them, and FlashInfer's gated delta rule, which
  takes the prompts, has four. What is trusted of a map's 128 bytes is assumption `cuda-tensormap-encode`. Beside these four
  the delta rule's kernel writes maps of its own into scratch buffers; what is believed of those says assumption
  `h100-processor-slots`. FlashAttention-3's kernel has places for five among its arguments, and by the machine code of
  its build it reads none of them.
- **How the card adds products of FP8 numbers:** what the tests of its FP8 products take for right rests on assumption
  `h100-fp8-sums`, a rule that was measured on two H100s and that NVIDIA does not promise. It is no premise of the claim:
  if it is wrong, a test of such a product says less than it seems to ([what is trusted](50-trust.md), 5.2).
- **Hypothesis U:** this target relies on it. FlashInfer's gated delta rule finds its notes by the number of the
  processor that it runs on. NVIDIA promises neither that this number is below 1,024 nor that it stays as it is. If one
  of them is wrong, the kernel can write outside the buffers of its contract, and the claim says nothing about that run
  ([what is trusted](50-trust.md), 5.2).
- **What is trusted of the gated delta rule leaves out one small term.** At each token the rule multiplies a recurrent state by a forget factor
  between 0 and 1. FlashInfer's kernel, which takes the prompts, adds 10^-10 to that factor before it takes its logarithm, and the
  contract's formula (`gated_delta_prompt`) does not. In the kernel's 32-bit numbers this changes no factor from 1 / 512, about 0.00195, up. Under
  it, at most some 0.0000000001 of the old state stays beyond what the formula leaves. The kernel tests' allowance takes
  that for right, unless the same token makes the state some hundred million times smaller; there the claim says nothing about the run. vLLM's
  kernels for a prompt have the same line. How often a factor is so small was not counted.
- **Experts:** 8 of 256 a token in every layer.
- **Whole numbers that one launch leaves for the next, without a stated range:** four of its kernels do that. Its
  attention over prompts of 2,048 batch tokens and more (`flash_rows`): how long each request is, how its parts lie, and a
  counter of the work given out. Its attention in all shorter steps (`fa3_split`): the counter alone, for the launch
  that joins the parts. And its experts sorted by expert, in steps of 8 to 64 batch tokens (`folded_sorted_experts_fp8`)
  and of more (`folded_many_experts_fp8`).
  Assumption `kernel-contracts` names all four ([what K says](50b-what-k-says.md), "Numbers that one launch leaves for the
  next").
- **Batch tokens sorted by expert:** in steps of 8 batch tokens and more a sort by expert places the batch tokens of all requests, so what other
  batch tokens choose may change where this one is multiplied. Item isolation leaves that out ([what is trusted](50-trust.md)).
- **What other requests change of an answer:** the last digits of its scores, and by them now and then a token ("One
  wrong token" below), in two ways. In steps of up to 512 batch tokens
  the attention cuts a request's keys into up to 32 parts by the lengths of all requests of the step, and adds the
  parts up. And a step with more batch tokens runs other builds of the kernels. Seen on 27 December 2026 in two runs of one
  build with 15 sizes over the same 251 questions in other company, their steps read from the server's log: 41 answers
  had the same parts and sizes in every batch token, and none of them says another token; 210 had not, and 171 of them do, none
  before the first batch token where they part. Of the 41, 16 had other requests beside them in their largest steps, whose
  choices of experts place the batch tokens, and no token followed that. That count is of tokens, and not of digits that moved
  without one.
- **Batch tokens of two requests:** its plans were not gone through for a contract that computes one result from the batch tokens of
  two requests ([wrong numbers](05i-wrong-numbers.md)).
- **Numbers held at 0:** its full plans are not in the test that goes through plans for them
  (`tests/plans/tests/zero_words.rs`).
- **Memory the load holds:** the checkpoint's files (37 GB) until the load is over, and beside them the scales as
  32-bit floats, 8,207,360 bytes. The weights go to the GPU one at a time through a pinned ring of 0.27 GB; the longest
  has 1.0 GB of memory on its way. The host cache is pinned then too, if there is one. So some 38 GB and the host cache
  are held at once (summed from the tensors' and files' sizes, not measured). This target is for hosts with 256 GB.
- **Table:** the one of `h100-qwen36`, `rope.cos_sin`.

What was seen for the rows of the trust base:

| Row | For this target |
| --- | --- |
| `graph-faithful-replay` | All of its 12 step plans run as captured graphs. Two of them, for 32 requests at 512 and at 4,096 batch tokens, were compared on one H100 with their launches run one at a time, on 28 December 2026 at commit `519d9869`: 2,400 rounds of the graph, and no round differed. Before that a test build's plan for 32 requests and 4,096 batch tokens, of 949 launches by that program's count, was compared on one H100 with its launches run one at a time, on 27 December 2026: 1,200 rounds of the graph in three comparisons, and no round differed. The other ten were not compared in the form that this server has, those of 6,144 and 8,192 batch tokens in no build, and the server does not ask it. States and the experts' entries were compared as for `h100-qwen36`. |
| `kernel-contracts` | Launches of the vendor's matrix library, for the recurrent rates, the router and the head of each plan. Each is held to its declaration like any other; how far a pointer of it may reach in 32 bits nobody states, so that is believed and not asked: 852, 71 in each of its twelve plans, about one launch in eleven. |
| `device-runs` | The launches of the test builds told of on this page and of the comparison of one plan, on 27 December 2026, ended. |
| `pdl-wait-first` | Its attention (`fa3_fwd_hd256_bf16_paged_split_causal`), the join of the attention's parts (`fa3_combine_bf16_k128_s32`), its two norms between the layers (`fi_cute_fused_add_rmsnorm_wb1_bf16_h2048`, `fi_cute_rmsnorm_wb1_bf16_h2048`), the two kernels of the convolution (`gdn_conv_fwd_v034_bf16_cd8192_w4_s3_hs32`, `gdn_conv_upd_v034_bf16_cd8192_w4_s3_t1_x12288`), its router (`vllm034_topk_softmax_bf16_e256`), vLLM's rounding to 8 bits (`act8_mn_bf16_e4m3_g128`) and DeepGEMM's products for 16 batch tokens and more (`dg1d2d_..`) have the instruction. Every launch of the test builds told of on this page came back. No start asks for such a run. |

**Speed: nothing is claimed.** This server was never timed. A test build of this target was timed beside vLLM 0.34.0 on
27 December 2026. Its numbers are not told here, for they do not say how either server does on real conversations: the lengths
and pauses were those of recorded sessions, but the text was made up of 27 different tokens, and in a model with experts
the tokens decide which experts work. Each request also named its exact answer length, which that build's scheduler used
to admit requests and vLLM's did not; this server's does not either. No speed of this target against vLLM is claimed
until a comparison on real text, without named lengths, is judged by a rule that was fixed before it.

**Its tokens against the exact model, and which program ran.** On 27 December 2026 three builds with this server's step
sizes were asked on an H100 for answers in conversations that continue from pages in host memory, 14,723 tokens each, and
scored by the checkpoint in 64 bits. Tokens more than 1 under the best: 241.5 in commit
`a30a71c701be665376c064b47916f6f6d30ff203`, a test build started with
`--host-cache-pages 72000 --host-cache-states 160 --max-copy-pages 64`, and 302.5 in vLLM's answers (a difference of -61, standard
error 30.2), and no answer is harmed in either. One token of that build lies 8.7 under; why was not looked into. It differs
from this server in what restores a conversation from host memory. It had trial code there, without proofs: slots for
states that are in flight, a second queue for the copies, how many pages are copied at a time, which old sequence is
evicted for a new one, and equal pages side by side. In this server each of these is there in a form of its own, or not at
all; what an option does here stands in
[host memory](../architecture.d/47-host-memory.md). Scores of whole texts read in steps of over 4,096 batch tokens lie 1.003
times as far from the exact ones as vLLM's (standard error 0.007), and in steps of over 6,144 batch tokens 1.011 times (0.008),
where 1.05 is the limit: 65,356 and 74,917 places, by a scoring twin of a build with these sizes. What is told below is
of older builds with 17 sizes and with 15, whose kernels for up to 4,096 batch tokens are this server's.

**Its reference graph.** The checkpoint has a graph of its own: one rounding (the operator `quant-fp8-e4m3`) before
each product that the checkpoint's `modules_to_not_convert` does not keep, one for products that read the same value,
and one more for the shared expert.
At one place it follows vLLM and not the authors' code: the numbers between the two products of an expert. They are
rounded in groups of 128 with one scale each. The authors' code takes max(the group's largest number, 10^-10) / 448; vLLM's
kernel, which this server runs, takes max(the largest, 1/512) / 448, and so the graph and the contracts of the experts do. For a
group whose largest number is under 1/512, about 0.002, the results differ: numbers under some 0.000000004 become 0. On 29
December 2026 none of 96 million such groups was so small, in all 40 layers over six public agent chats of 4,290 to 14,835 tokens and
some short texts; the nearest had 0.0021. Another text may have one.
FP8 experts split over two H100s have no contract: a kernel for them has to round there with 1/512 too.

**The tokens of the build with 17 sizes.** The program was commit `4d440240f4fa5ab256eb3c4e6dadb490dcfaba6f`, a build for tests, with the prefix cache on.
Every answer was the token that it held to be the best each time. One start had its pool of pages filled first, so that
questions took pages from the cache (6,899 were let go). It answered 251 questions: 1, 2, 3, 4, 5, 8, 9, 12, 16, 24
and 32 at once, with prompts of 48 to 3,600 tokens beside each other and 160 tokens of answer, and prompts of 60 to
7,000 tokens alone with 12. All 17 step sizes ran. Prompts of 8,192 and 20,000 tokens were found again to their last
whole page, also with 300 tokens more after them. Another start answered 48 chats of three turns, 16 of them alone and
32 at once, each turn going on from the pages and the state that the one before had left. Then vLLM 0.34.0, on the
checkpoint's own scales, read each question with our answer after it and said of each token how far it lies under its
own best one there; its own answers were read the same way. By the rule, fixed before, a run is wrong if it has more
than twice as many harmed answers as vLLM (5 of 40 tokens that follow each other lie more than 3 under the best), or if
at some number of requests more than 2 % of its tokens lie more than 1 under, and more than twice vLLM's share.

| Tokens more than 1 under vLLM's best | ours | vLLM's own answers | harmed answers |
|---|---|---|---|
| the 251 questions, with a full pool, 37,348 tokens | 419 (1.12 %) | 445 (1.19 %) | none of either |
| the 48 chats, 7,830 tokens | 63 (0.80 %) | 40 (0.51 %) | none of either |

No number of requests was over a limit; the highest share was 1.71 %, at 24 at once, where vLLM had 1.56 %. The farthest
token of ours lay 8.4 under, the farthest of vLLM's 10.5. In the 48 chats ours has more such tokens than vLLM, 63 for 40,
and in about the same measure where the pages and the state were found again (37 for 23) as where they were worked anew
(26 for 17). Two other builds of ours showed it too on that day, one of them in the same chats, 64 for 45.

The same answers were scored by that checkpoint too, in 64 bits without rounding, twice, with the texts and the
attention cut into other pieces: at some places a number lies on the edge between two 8-bit codes, and the two ways may
part there. Tokens more than 1 under the best:

| | first way: ours, vLLM's | second way: ours, vLLM's |
|---|---|---|
| the 48 chats, 7,830 tokens | 69, 46 | 63, 53 |
| with a full pool, 37,348 tokens | 453, 450 | 483, 487 |
| 192 other chats, 31,320 tokens | 468, 476 | 476, 505 |

The 48 chats had left open whether ours is worse in chats (23 and 10 tokens more, standard errors 10.7 and 11.9). So 192
others were asked of both servers in the same way (ours is `4d440240`, as above), three turns of up to 64 tokens with the
cache on, by a rule fixed before: ours has 18.5 tokens fewer in the mean of the two ways, standard error 29.5. **They do
not bear the 48 out; in chats ours is not shown to be worse than vLLM.** Of those 31,320 tokens 3 of ours and 6 of vLLM's
lie more than 5 under the best in both ways, and none more than 10. One run a side.

This says nothing of the last digits of a score, nor of a fault that changes less than one token in some 20,000.

**One wrong token, looked into.** Another build of this target, with 15 sizes of a step (commit
`7f5b9355457764d7f6309d210fca1306819a6285`), was asked the 251 questions with a full pool on that day too. That run is
red by the rule above and stays so: it has one harmed answer where vLLM has none. That answer is harmed by the exact
scores too, and why was not looked into. Of 3,528 answers a side that builds of this target and vLLM gave in such runs
until that day, 2 of ours are harmed, this one among them, and 1 of vLLM's. What was looked into is the farthest token of
another answer. There the server said a line break; the exact scores are sure of another token, which they put 21 ahead
of the line break. Its steps were made again from its own log, twice: the same 37,348 tokens came out, that one among
them. So it is no accident of that run. Of what such a token could come from, these were looked at in that step or run
and nothing was found: the input token, the page numbers and the places of states on the card, a full page that changes,
and numbers that other requests left. For the last, all pages and states were written over before the request began,
once with noise and once with zeros, and it said the same tokens. The writing over was made once more later in the same
run, while 32 other requests were in the middle of their answers, and all 32 went on with other tokens: so it can be
heard. Then the same steps were made seven times with one change, the grouping in which FlashAttention-3 adds up the
keys for ONE batch token of that request, one to eleven tokens before or at the token itself. The rule was written before: at
least four runs with other scores and the same 131 tokens before; the right token in three quarters of them or more is
rounding, the wrong one in all is a fault. All seven counted, and all seven say the right token, 13 to 21 ahead of the
line break. **So by that rule the token is rounding, at a place that enlarges it**, and what other requests change of an
answer can now and then be a token.

What this does not show: why it lies as far off as it does. The right token's own score lies 15.3 from its exact one in
that run; of 108 right 16-bit calculations the farthest lay 10.6 from it, and none says the line break, the nearest
having it 4.0 behind. (At this token three of eight right calculations enlarged a small difference six to seven times
between layers 12 and 15.) Nor is it explained that our server moved more than a right calculation does: with another
grouping of the keys in the token's own step alone, the right token's score moved by 12.1 there, and in eight right 16-bit
calculations by 9.5 at the most: that is one of the eight, and it left the right token 2.1 ahead of the line break; the
others moved by 5.3 at the most. A line fixed before had asked for 10 to call it explained. That step was not written out layer by layer on a
card and held against the exact one. It is owed. Nor does it show that
no kernel has a fault that shows at one set of numbers alone: of the kernels of that build's prompt steps, of 1,024 and
1,280 batch tokens, a card was asked only whether other requests' numbers move a batch token, and they do not; their values were not
judged. How often such a token comes is not known: it is one of some 315,000 tokens that builds of this target were asked
for on that day.

**The accuracy test.** On 27 December 2026 the model's scores on given texts were held against that checkpoint's own:
each weight its code times its scale, each row rounded to 8 bits where the checkpoint asks for it, and all else in 64
bits without rounding. Beside them stood vLLM 0.34.0 on one H100 in both of its attention modes, the nearer one
counting, told to keep the checkpoint's scales (`VLLM_USE_DEEP_GEMM_E8M0=0`). By default vLLM codes the weights anew
with scales that are powers of two, which makes them another model's; that was not run beside this. The texts are books
of the Rust documentation, 160 of them with 50,000 positions, said with up to 32 at once in three orders, without the
prefix cache, which the served program has on. So 473 of the 480 prompts went in as one piece, where the served program
ends a prompt's step at its last whole page and takes a second step for the rest; no prompt was longer than 1,130 tokens.

*Which program ran.* Not the served one. It was an unverified test build, commit
`0fb03986251b68b06543b7aa548297022b503de3`: the commit whose program answered the questions above
(`4d440240f4fa5ab256eb3c4e6dadb490dcfaba6f`) and one more. That one adds to nine files of the server: it takes the
text's next token in the place of the sampler's, copies the scores out after each step, holds every prompt token that
goes into a step against the text, and can plant a fault. Its kernels, its loop and all 17 step plans are those of
`4d440240`, the plans line by line. So this test judges what a step calculates. That the sampler's token is
passed on is seen by the questions above.

*The rule* was fixed before a score of this build was read. The test fails if a clause lies past its limit by more than
two standard errors: our scores at most 1.05 times as far from the exact ones as vLLM's, a lean to one side of at most
0.005, and as rarely another best token as vLLM; if in one text 20 of 40 tokens in a row lie more than 1 farther from the
exact scores than vLLM's do; if a planted fault is not seen; or if a prompt token was not the text's. It passes if none
of that is so and each clause over all the texts is inside its limit. Two small groups, the first token after each
prompt and the tokens of steps that also take in a prompt, are only told where they lie between a limit and two errors
past it.

*The result:* it passed: nothing failed, and each clause over all the texts was inside its limit. A second program,
written apart from the first and without reading it, counted the same files and gave the same. Our scores lie 1.003
times as far from the exact ones as vLLM's (standard error 0.008, limit 1.05); vLLM's two modes, one over the other,
1.010. Against a second exact calculation, cut otherwise in the batch and in the attention, 1.000, and no clause turned.
Such texts: none in any of the three orders. Prompt tokens that were not the text's: 0 of 384,925. Told: the first token
after each prompt leans by -0.055 (limit 0.050, error 0.028), one token a text; the authors' own layers in 16 bits lean
there by -0.054 on the same texts. An earlier test build, `3e6b8d4b02a09c8aebba6581d56c1ee355be46d9`, was looked at on
these texts that morning, by a rule under which the first tokens also counted: it lay 1.008 times as far as vLLM, nothing
failed, and it was undecided by that one clause, a lean of the first tokens of -0.054. That those tokens are only told was
fixed after that look and before a score of this build was read.

*The planted faults,* over the first 160 texts each: every page of keys and values at one place held the page before it,
in all ten attention layers (planted in the 143 texts that reach it; seen by ten points of the rule, the distance among
them); and one recurrent layer went on, from the first token of an answer, from the state of the request before (in all
160; seen by five points of the rule, the distance among them). No fault of an attention head was planted: that pass,
and 480 more texts, were not run, for want of a card. A smaller fault may pass, and one in another layer was not tried.

*With the prefix cache on.* The same scoring build was asked 640 texts, those 160 among them, three times in three
orders with the cache on, as the served program has it: 600,000 tokens, and 1,034 of 1,920 requests continued from cached pages
and a cached recurrent state. By a rule fixed before, its scores lie 1.003, 1.002 and 1.006 times as far from the exact ones
as vLLM's (standard error 0.005). Over 160 of the texts they lie 1.008 times as far as those of the same tokens after
prompts that went in as one piece (0.008): level. Prompt tokens that were not the text's: 0 of 345,776.

*What it hears, and what not.* The error of the distance is about 0.8 % of vLLM's own distance, so a server that lies
some 7 % farther out than vLLM fails, and one between 1.05 and that does not pass. It sees less than a comparison with
16-bit weights: where 16-bit rounding moves a number over the middle between two 8-bit codes, the 8-bit rounding of the
row goes the other way, so two right runs lie apart by that too, and it stands in every distance here, vLLM's and ours.
Calculated on 672 tokens with the authors' layers in 16 bits: 0.159 from these scores as the model is, and 0.099 with the
8-bit rounding left out on both sides. So the limit of 1.05 lets through about 12 % more 16-bit rounding than vLLM has,
if the two kinds of rounding are independent, where with 16-bit weights it lets through 5 %. A fault in a kernel that we
share with vLLM is not seen.

*Not judged:* each size of a step by itself (of the scored tokens of the first test 86 % come from steps of 25 to 32
requests with one batch token each), 2 to 24 requests at once, one request alone, texts over 1,667 tokens, ordinary prose,
sampled tokens, and a fault of a single attention head. The 672 single tokens of the row's longer test were not asked of
this build, and neither was whether the other requests of a step move a request's scores.

**The numbers on the other page are of the 16-bit weights.** What the page of `h100-qwen36` says of how far its
attention and its states are off, and of the close choices of experts, was calculated or run with the 16-bit weights.
The operators and what each result may be off are the same with the FP8 weights, and so is what a miss takes. The
numbers need not be: the queries, keys and values and the experts' results come from other weights and from rows that
were rounded to 8 bits before the product. That rounding is part of this model, since its authors' checkpoint asks for
it, and no error of a kernel. The attention
alone was calculated with these weights too: over all ten layers, on six public texts of 8,192 tokens and on four one
after the other, 32,768, no result is over what the rule allows, and the nearest has 0.94 of it with every rounding at
its worst. A scale that is wrong by 1 % is 7 to 9 times over it; one wrong by 0.1 % is not seen. No compiled kernel ran.

**One token repeated.** Over a prompt whose rows are much alike the delta rule's kernel needs the wider allowance of
[wrong numbers](05i-wrong-numbers.md) ("Equal rows widen the allowance") with these weights too. For " hello" repeated it
was up to 11.6 % off the exact rule, 4.21 times what one token's rule lets it be, in the first of the ten layers that
were looked at; for " the" 5.5 % and 1.69 times, in the first of all 30. Of 368 tokens 353 were outside of one token's
rule within 64 repetitions. The numbers above were calculated on a processor. On
26 December 2026 one H100 ran the kernel over the first layer's rows of 12 repeated tokens with these weights, about 190
times each in one step. The tokens were picked, so they are no rate: 11 of them were outside of one token's rule, the
farthest, "(String", by 8.7 times, and " hello" by 4.2 times. How near the whole allowance they came, and what was not
kept of that run, stands on [the other page](05i-wrong-numbers.md). How much wider the allowance is on ordinary text was
not calculated with these weights.

**A number next to the middle of two codes.** A small difference can grow at once: rows are rounded to 8 bits before
most products, and where a number lies near the middle between two codes, a change in its last place gives the other
code, 1/15 to 1/8 of the number away. What the rule says of it stands in [wrong numbers](05i-wrong-numbers.md).

**No prompt overflows it.** A test (`coral/tests/plans/tests/qwen36/worst_case_sizes.rs`) finds that no prompt can
make a norm, an attention score, a product of the experts, the state of a recurrent layer or the logits overflow: the
largest sum is below `2^82`, and between the layers below `2^63`. It goes by that checkpoint's own table, assumes the
same as that for the 16-bit weights, and counts in that a row is rounded to 8 bits before most products: the root of
the row's sum of squares then grows by at most 18/17 and a little more. The checkpoint's layer for draft tokens
has a table and a test of its own there, with the same result: its largest sum is below `2^62`. This target
does not run it; [`h100-qwen36-fp8-mtp`](05k-target-h100-qwen36-fp8-mtp.md) does.

**Its kernels.** The norms, the router, the
attention, the recurrent steps, the sampler and the products of 16-bit weights are vLLM's, FlashInfer's,
FlashAttention's and NVIDIA's, and small ones of our own that copy, sample or write zeros. One of ours, `moe_pick9`,
copies a row's eight experts and their weights and writes the shared expert after them as a ninth, with the sigmoid
of its gate as the weight; vLLM writes that ninth itself on AMD's GPUs only, by our reading of its source. The kernels
that read or write FP8 are three families with published texts and one kernel of our own, all built by us:

- the rounding of a row to 8 bits, vLLM's (`per_token_group_quant.cu`). vLLM takes FlashInfer's below 32 rows, and we
  take vLLM's at every size: the two can give a number near the middle between two codes the one or the other. Where
  the row is what a layer's norm has just made, one kernel of our own does both and the sum before the norm
  (`add_rmsnorm_fp8_bf16_h2048`), by the formulas of FlashInfer's norm and of vLLM's rounding. On an H100 (28 December
  2026) not one of 4,582,400 numbers, codes and scales differed from those of the kernels that it stands for;
- the products of the projections, DeepGEMM's. Steps of up to 8 batch tokens run FlashInfer's copy of it, as vLLM does below
  32 batch tokens. From 32 batch tokens on each size of a step runs the build that DeepGEMM's own rule names for that many batch tokens, as
  vLLM does; six of these builds start their blocks in clusters of two (assumption `cluster-launch`). Steps of 16 and of 24
  batch tokens run the build for 32 batch tokens, where vLLM still takes FlashInfer's copy: the two were not compared there;
- the experts' two products, vLLM's, with the shared expert as a ninth of each row by our `moe_pick9`, as above.

By default vLLM codes these weights anew at its start, with scales that are powers of two, and rounds the scale of
each row's groups up to a power of two. This server keeps the checkpoint's scales, and rounds a row by the scale that
the authors' code takes. So the two servers do not run the same numbers on this checkpoint.

**A NaN can vanish before a product.** The router's scores and the experts read the same normed row. With 16-bit weights
a NaN in that row reaches the experts' products as well, and with FP8 weights the shared expert's gate alone. The kernel that rounds a row to 8 bits writes the code of -448 for a NaN and
leaves it out of the scale of its 128 numbers, so the product after it reads finite numbers
(`per_token_group_quant.cu`; read, not run). In Qwen3.6-35B-A3B with its FP8 weights that is done to the row that the
queries, keys and values of both kinds of layers are made from, to the experts' rows, and to what attention or a
recurrent layer gives before its last product. In an attention layer a token whose normed row has a NaN so writes keys
and values that are finite and wrong, and later tokens read them. In a recurrent layer the write gate and the decay
are made from the row before it is rounded, so the state gets the NaN, as with 16-bit weights, and keeps it. But what
a later token reads from that state is rounded before the layer's last product, and its row goes on finite and wrong.
So a later token can show nothing of the fault, where with 16-bit weights its row would be NaN too. What the claim says
is as for every fault: tokens that were computed from it are not covered. A NaN that is in the hidden row itself stays
there for its own token: each layer's result is added to that row, and the shared expert's gate reads it unrounded. An
infinite number is not hidden: its scale is infinite, and the product after it is not finite. The calculation
above ("No prompt overflows it") finds no prompt that makes a NaN, as far as it follows the numbers; then it takes
a kernel that goes wrong. That nothing marks the tokens after such a number can happen more often than with the 16-bit
ones: rounding a row to 8 bits makes a finite number of a NaN, so later tokens of such a request can be ordinary tokens
where with 16-bit weights the request would end with an error ([section 50d](50d-non-finite-values.md)).
