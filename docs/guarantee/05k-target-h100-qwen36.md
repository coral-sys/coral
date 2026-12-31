### The target `h100-qwen36`: Qwen3.6-35B-A3B, text, with its 16-bit weights, on one H100

This page holds what is said of this target alone. What holds for every served target stands on the pages beside it.

**Not served since 29 December 2026.** `coral serve` does not list it. That day a test on an H100 ended badly in units of the recurrent layers of the same model
in the server with draft tokens. Two things were seen, in the plays up to 14:20 Pacific time:

- **The card stopped**, with the driver's error 719, in one play of three at 512 batch tokens (contract `c639001d42cc`), in two of three at 768 (`66eca8b36cd3`) and in one of four at 1,024 (`597e45b5104f`), there after
  12 runs. In the other three at 1,024 the test's own process ended in a segmentation fault.
- **Some results changed when a later batch token of the same request was NaN (not a number) or infinite**, at 96 (`668d8b656a12`), 512 and 768 batch tokens. This was read from the rows that the test marked: in each of its
  four lists they stand as that rule gives them, one by one and in order. With other finite numbers nothing changed. The same test also held whole requests as they were and changed the numbers of all the others, to finite ones, to
  NaN and to infinity: no result of a request followed another's. The plays in which the card or the process stopped have no such verdict, and this does not say why they stopped.
  Nor does it speak of other sizes, of a fault that comes in one run of many (each set ran a few times), or of a write that goes astray. Whether an answer of a server was ever wrong is not known.

**What stopped the card was found the same day: the driver's one call for many copies** (`cuMemcpyBatchAsync`, driver 580.196.07), which the test makes with many pieces of mixed sizes. A script with that call alone, no kernel and
no graph, had the same endings on an H100: error 719 with 600 pieces and more, and with 1,500 at 500 a call, as 1,546 of 8 and 24 KiB in the first round, and twice the end of its process by a segmentation fault. **Twice the call gave no error and wrong bytes:** 5
pieces of 900 (8 and 24 KiB), and 4 of 1,280 (4 and 12 KiB), each in round 50. Other lists went through with every byte right, those of this model's pages and states with FP8 weights among them, and so did the 1,546 mixed pieces by a call for each, 974 rounds.
One unit of a test build with the same recurrent kernel (`3e3173f84613`, 768 batch tokens) had stopped a card in seven of seven whole plays; with a call for each piece it ran to its end in three of three. So in that unit the recurrent kernel is
not what stopped the card. Three units of main's `h100-qwen36-fp8-mtp`, for 512, 768 and 1,024 batch tokens, had stopped a card or the process too; each ran to its end with a call for each piece, once. Main's other units were not played so.

**No server makes that call on CUDA**: the pieces of a stored page go by one call of another kind there, `cuMemcpy3DAsync`, which only the [FP8 server with draft tokens](05k-target-h100-qwen36-fp8-mtp.md) has made on a card so far, and every other copy by a call of its own ([what is trusted](50-trust.md)). None of the builds that this page names made it.

**The marked results fit what is known of the kernel.** It multiplies a block of one request's batch tokens at once, so a NaN in a later one can reach an earlier one ([wrong numbers](05i-wrong-numbers.md)). The call has no part in it: the test
marked such rows in the two plays without the call as well. The mended test allows this also where
other operators stand behind the kernel in the unit: there a result is the same or no finite number, and any other is a fault.

This target's own units hold the same kernel and were not in that test. The unit for steps of 64 batch tokens (`7636dab9e7b4`) was in this test and came out clean; those for 1,280 to 16,384 were not in it. No server stopped in such a unit: three test builds ran 30,354 steps with such units, at 64 batch tokens and up, on H100s that day. That does not clear them. The trust assumption
`h100-processor-slots`, on which this target rests, says of the runs that check it that one that fails withdraws the target; by the same rule it is taken off the list.

**What is owed:** on 29 December 2026 its four recurrent and convolution units came out clean in the mended test, beside other requests and as captured graphs, on an H100 in a build of `eefd4f774958`, in the steps of `h100-qwen36-fp8`, which launches the same ones. On the code of that evening (`ad09bef9f985`)
they came out clean too, and the words of its answers, by the program that users would get, have not been scored on that code. This target comes back when they have passed. What this page says of tests, scores and times was seen before this was found.

- **Served** on one H100, and on no other number.
- **Step plans:** seven, for up to 1, 2, 4, 8 and 32 requests with one batch token each, and for up to 32 requests with 512
  and with 2,048 batch tokens together, over 4,736 pages of 64 tokens. All running requests have 303,104 tokens together, and
  one request at most the model's 262,144. The number of pages was counted from the sizes of the model; a start adds
  up what its plans need, and is refused where that is over the target's limit.
- **Accuracy test of the whole model:** passed with up to 32 texts at once, against its own scores calculated in 64
  bits, on a test build (below).
- **Attention** is taken to be right only up to a scaled score of 16,256, for its heads of 256 numbers. The largest
  that a prompt can give is 131, by the calculation that `coral/tests/plans/tests/qwen36/worst_case_sizes.rs` repeats
  ([what K says](50b-what-k-says.md)). No test holds that number to the one in the kernel's crate.
- **Runs of its kernels on a card:** each contract that its plans of 27 December 2026 run was asked on an H100 at the sizes of these plans, up to that day, and passed by the rules of its day, some with a question left open (133 contracts). No start asks for such a run, and a kernel, a size or a plan that came later may have none ([how a kernel can be tested](50c-how-k-is-tested.md)).
- **How long the texts were in those runs,** counted on 29 December 2026 from the answers that were found: the server takes 262,144 tokens; with how long a text its attention over the whole text was asked is not known, since no answer of it was found that says so. An error that grows with the length of the text shows in no run with a short one.
- **Structs:** six of its kernels take one: its attention over prompts, the kernel that prepares its work, its two
  norms between the layers, its router, and the gated delta rule that takes its prompts (`std/devices/h100/structs.txt`).
- **Tensor maps:** one of its kernels takes them, FlashInfer's gated delta rule for prompts: four, for its queries,
  keys, values and outputs. The driver makes them (assumption `cuda-tensormap-encode`), and the launch gets them by value.
  Beside these the kernel writes maps of its own into scratch buffers; what is believed of those says assumption
  `h100-processor-slots`. FlashAttention-3's kernel has places for five among its arguments, and by the machine code
  of its build it reads none of them.
- **Hypothesis U:** this target relies on it. FlashInfer's gated delta rule finds its notes by the number of the
  processor that it runs on. NVIDIA promises neither that this number is below 1,024 nor that it stays as it is. If
  one of them is wrong, the kernel can write outside the buffers of its contract, and the claim says nothing about
  that run ([what is trusted](50-trust.md), 5.2).
- **What is trusted of the gated delta rule leaves out one small term.** At each token the rule multiplies a recurrent state by a forget factor
  between 0 and 1. FlashInfer's kernel, which takes the prompts, adds 10^-10 to that factor before it takes its logarithm, and the
  contract's formula (`gated_delta_prompt`) does not. In the kernel's 32-bit numbers this changes no factor from 1 / 512, about 0.00195, up. Under
  it, at most some 0.0000000001 of the old state stays beyond what the formula leaves. The kernel tests' allowance takes
  that for right, unless the same token makes the state some hundred million times smaller; there the claim says nothing about the run. vLLM's
  kernels for a prompt have the same line. How often a factor is so small was not counted.
- **Experts:** 8 of 256 a token in every layer (below).
- **Batch tokens sorted by expert:** four of its contracts, for its steps of more than 4 batch tokens, sort the batch tokens of all requests by
  expert (`vllm034_moe_sort_i32`), so the experts of the other batch tokens say at which place of a block a batch token is multiplied.
  For these four nothing is said of a batch token's number when other batch tokens choose other experts: item isolation leaves it out
  ([what is trusted](50-trust.md), 5.2). What is known: by the source of the product (vLLM's `fused_moe.py`) a place
  adds up its own batch token alone, and one without a batch token is zeros. No source says that a GPU gives a batch token the same bits at each
  place. On an H100 the order inside an expert was another in 500 of 500 rounds of one step of 512 batch tokens, and in as many
  of one of 2,048, and every compared byte stayed; every round had the same batch tokens with the same experts. At 8 and 32 batch tokens
  nothing of it was shown.
- **Other neighbours:** every one of those rounds had the same neighbours. That a request's bits stay when its
  neighbours are others was not shown for the four. What was asked is a step of 32 texts beside others of the same
  lengths: the scores had the same six digits (below). The lengths of the other requests do not decide in which groups a
  request's sums are added in its attention: its two prompt steps take a request's keys in one part, and its five steps
  with one batch token a request cut them into up to 16 parts by that request's own length (`triton_unified_attention.py`).
  Company also decides the size of the step that a request stands in, and another size runs other builds of the kernels.
- **Batch tokens of two requests:** its plans were not gone through for a contract that has an item with batch tokens of two requests
  ([wrong numbers](05i-wrong-numbers.md)).
- **Zero words:** the full plans are not in the test that goes through the plans for them
  (`tests/plans/tests/zero_words.rs`), only its small model's.
- **Table:** one, `rope.cos_sin` bf16 `[262144, 64]` (theta 10000000, no stretch; its 33,554,432 bytes
  871287b595a5146646b60c7208535bec836f426dce5766dd3c921a0a6554659c, the file
  6cea9e764c8d78f219bb2e83ca61f9817b85eb6030a8c575dff47b22011688ef, 33,554,528 bytes). `coral pin` makes it by the
  function that makes the other models' tables ([what is trusted](50-trust.md)) and checks every entry with
  `check_rope_table`; both sums were calculated by a program outside the repository, which in 80-bit numbers found its
  worst entry 0.49999997 units in the last place off.

What was seen for the rows of the trust base:

| Row | For this target |
| --- | --- |
| `graph-faithful-replay` | Its seven step plans have 400, 400, 400, 400, 400, 1,600 and 1,200 rounds on one H100, on 26 December 2026. A plan got a line in the H100's list only if no round differed in its comparison. That list is in git, in commit `aa7b1e5c9032`: the card's list of today has a longer plan, of Qwen3.6-35B-A3B-FP8. The states of both sets' requests were compared whole too, and the store's unit 0, which belongs to nobody. The experts' entries that the vendor's sort orders by expert are not compared byte for byte: their order inside an expert is another at each run, so each expert is asked for the same entries, each as often. The tensor maps that the kernel for prompts writes by processor are not compared so either: the program that compared these plans, of commit 810406a0 (tag `graph-order-810406a0`), held them to the addresses of the launches and to the ends of the requests. |
| `kernel-contracts` | Launches of the vendor's matrix library. Each is held to its declaration like any other; how far a pointer of it may reach in 32 bits nobody states, so that is believed and not asked: 1,057, 151 in each of its seven plans, of 5,310 launches of kernels and picks, about a fifth. |
| `device-runs` | The launches of the runs of its 133 contracts, on 25 and 26 December 2026, and of the comparison of its plans, on 26 December 2026, ended. |
| `pdl-wait-first` | Its attention over prompts (`fa3_fwd_hd256_bf16_paged_split_causal`), its two norms between the layers (`fi_cute_fused_add_rmsnorm_wb1_bf16_h2048`, `fi_cute_rmsnorm_wb1_bf16_h2048`), the two kernels of the convolution (`gdn_conv_fwd_v034_bf16_cd8192_w4_s3_hs32`, `gdn_conv_upd_v034_bf16_cd8192_w4_s3_t1_x12288`) and its router (`vllm034_topk_softmax_bf16_e256`) have the instruction. Every launch of the runs of these kernels and of the comparison of its plans, on 25 and 26 December 2026, came back. No start asks for such a run. |

**Its reference graph.** Qwen3.6 (text only) has the test that [what is trusted](50-trust.md) says of the other
models, in `std/models/qwen36/src/reference.rs`, over several steps, so that its two recurrent states go from step to
step; there every greedy token of six prompts, its lead and the last logits also agree with a run of the published
`transformers` code on the same tiny model.

*Of a server that is withdrawn (top of this page). What follows did not show the fault.*

**The accuracy test.** The model was compared with its own scores calculated in 64 bits without rounding, on 26
December 2026, by a rule that was fixed before any score of ours was read. Ours came from an unverified test build
with the kernels of the target `h100-qwen36` (commit bf2924c2), and vLLM was 0.34.0 on one H100 in both of its
attention modes, the nearer one counting. The texts are books of the Rust documentation. The rule has the points of
Llama's tests ([What is not claimed](05g-what-is-not-claimed.md)) and lets the model be served only if all of them
hold with up to 32 texts at once, these three among them: our scores lie at most 1.05 times as far from the exact ones
as vLLM's; they lie at most 1.02 times as far as our own exact calculation of the same launches; and three planted
faults are seen. The first two count with two errors on top. All points of the rule held. On 26 December 2026, before
any score of ours was read, our own exact calculation was changed to follow the kernel that is served for the prompts
now; over the first 200,000 positions the new one lies 0.9950 times as far from the exact scores as the old one, so
the limit of 1.02 is narrower by that much. One text at a time is told and does not decide; a miss is marked in either
row. The longest text has 1,667 tokens with its answer, so longer requests were not compared. The reuse of equal beginnings was switched off, so no score after cached pages or a cached
state was compared; tokens after them were (below).

| Texts at once | Positions | Ours over vLLM's, with two errors (limit 1.05) | Ours over our own exact calculation, first order alone, with two errors (limit 1.02) | vLLM's two modes, one over the other |
|---|---|---|---|---|
| up to 32, three orders | 300,000 | 1.000, 1.006 | 1.002, 1.012 | 1.006 |
| 1, one order | 100,000 | 1.003, 1.016 | 0.992, 1.004 | 1.007 |

- *Each size of a step* that has 5,000 tokens or more is asked by itself how far its scores lie from the exact ones and
  whether they lean to one side. With 32 texts at once nearly all tokens come from the larger sizes, so the rule has
  160 of the texts said again with 8, with 4 and with 2 at once, for this question alone. The six larger sizes had
  enough and held. The size of one batch token had 1,135 tokens there, too few to be asked. With one text at a time nearly all
  tokens, 99,680, come from it, and there it held too, but that part does not decide.
- *The planted faults,* over the same 160 texts each, ten of every book and length of prompt: a page of a request that
  held the page before it, in all ten attention layers (1.72 times vLLM's distance), the delta rule's recurrent state
  of the request before, from the first token of an answer on, in layer 8 (1.55 times; the convolution's last inputs
  stayed the request's own), and the values of one of two key/value heads in layer 39 made 5 % too large (1.07 times,
  and 1.07 times our own calculation). A smaller fault may pass. Layer 39 is the last attention layer. In layers 3,
  11, 19, 27 and 35 a head 5 % off moves nothing that this test sees, and in layer 19 it is seen from about 50 % on:
  calculated on 18,000 positions of other texts, by no server. There the kernel's own test has to see it.
- *Would a server that only rounds pass?* This was asked before a score of ours was read: our own exact calculation,
  then still by vLLM's kernels for the prompts, and two models that only round, each judged as if it were the server,
  lay at 0.997 to 1.009 times vLLM's distance over the first 200,000 positions, with two errors at most 1.019. The
  rule asks it again over all positions that count, with the calculation by the kernel that is served, and does not
  open ours if one of them fails.
- *Is our own exact calculation the one of the served kernel?* In front of every pass FlashInfer's prompt kernel,
  built there from the same files, ran on the card over made inputs, and the calculation was held against them: 1.589
  % of the outputs were other numbers, where 2.5 % is allowed. A first form of this check was red, 4.006 % where 4 %
  was allowed: it took exact decays, and the kernel makes them with the card's fast logarithm and exponential. The
  form, which takes the card's own decays now, and its limit were ruled anew on 26 December 2026, before any score of
  ours was read. The calculation that ours is held against kept its exact decays.
- *Why 64 bits:* calculated in 32 bits the reference itself moved by 0.002 to 0.004 nats in the mean, and at single
  tokens by more than 1, when other texts stood beside it; in 64 bits by less than 1e-11.
- Two experts whose scores lie within `2^-15` of each other may be taken either way ([05i](05i-wrong-numbers.md)).
  Nothing was left out for it, on any side.
- What passes lies under the limit, and is not shown to be as near as vLLM. A fault in a kernel that we share with
  vLLM is not seen by the comparison with vLLM; the other two comparisons can see it.

Of the served program itself only the tokens told of further below were held against the reference's. Six unverified test builds on an H100, with
other sets of step sizes and with other kernels for the prompts than the served one, were each asked for 672 single
tokens, one request at a time, each after the reference's own tokens (25 December 2026): in each 662 were the best token
of the authors' code in 32 bits, and the 10 others stood at most 1.243 below it. The authors' own code in 16 bits
misses the best at 6 of them, by up to 1.243, at the same token. These are small tests, not bounds, and they show no
kernel right. Not measured there: ordinary prose, sampled tokens, and a request that comes back with a longer text.

*Tokens after cached pages and states.* On 26 December 2026 an unverified test build of this target (commit 0eaba7ad),
with the seven step plans that are served, was asked on one H100 with the prefix cache on, by the server's loop of that day, which is not the one that runs now (`BatchScheduler`). The
questions were 57 turns of conversations of public prompts, with 88 to 844 tokens before the answer, and one token at each of
the 32 places of the reference's answer, first one request at a time and then 8 at once. Of the 1,824 tokens 1,795 were
the best token of the authors' code in 32 bits, both times, and the 29 others stood at most 0.79 below it. 93 % and 92
% of the tokens before them came from cached pages and states. After three long prompts and the first 64, 128 and 192
tokens of their answers the next 64 tokens were the reference's, all 9 times. With the cache off every one of these
tokens was the same. The 672 single tokens above were asked of this build too, one at a time and 32 at once: 666 were
the best token both times, and the 6 others stood at most 1.243 below it. The rule was on file before the run. It is a
small test too: a fault that moves the scores by too little to turn a token is not seen by it.

*Answers after a prompt that ran in two pieces were other ones, and why is not known yet. Until it is shown, a cached state is taken for a fault.* On 26 December 2026 two test builds were asked for 100
tokens after each of 160 prompts, one of them (commit ee18c6a1) with the prefix cache on, the other one with it off. Where both ran a prompt in the same steps, 149 of the 160, every answer was the same, and
with its cache off the first one gave all 160 answers of the other. With it on it ran 11 prompts of 1,104 to 1,126 tokens in two pieces, to keep the state at the end of the last whole page, and went on from
that state; 10 of these 11 answers were others, five of them within the first ten tokens. A wrong state would do that, and a step of another size, which rounds otherwise, can turn a token too. The tokens
above, which came out the same with the cache on and off, had 88 to 844 tokens before the answer and were asked of another build. The server that runs now was not asked in either test.

**Main's build chose four tokens far from the best, and the cause is not known.** On 26 December 2026 the served build of commit 0476c4c7 was asked on one H100 for 100 tokens after each of 61 prompts, one
request at a time with the prefix cache on, each prompt new and then at once again. It gave the same tokens both times. Of the prompts 41 have 1,101 to 1,130 tokens, 18 have 1,316 to 2,965, and the other two 1,025 and 1,219. Four of
these 6,100 tokens lie 5.2, 5.3, 16.1 and 23.9 nats under the best token of the authors' code in 32 bits. vLLM 0.34.0 was asked the same, and none of its tokens lies more than 4.9 under. The four stand after
prompts of 1,102 to 1,116 tokens, and since most had about that length, nothing follows from it. **By the rule that was written before the run this is a fault to look for:** eight tokens more than 5 under
against none of vLLM's. Each prompt was asked twice, so these are four tokens, and counted once they stand just on the rule's line. By the rule's other half, the average, the two servers are not told apart:
0.035 and 0.024 under the best, a difference of 0.011 with an error of 0.006.

*What was asked of the four places since, on the same day.* Main gives the same tokens with the cache off and the prompt whole. The server's loop of before gives them too, with main's step plans. With our tokens before a place
given as one prompt main puts the exact best token first at three of the four places; token by token it does so at none. So a step of one token, or what such steps carry on, is the suspect, and it is not shown to be the
cause. vLLM, given the same as one prompt, does not have the exact best token among its first ten at the two worst places. Token by token over our tokens it was asked at two places, those of 16.1 and 5.2, and had
the exact best token first at both; at the other two it was not asked.

*Over more tokens main is not farther than vLLM.* After 200 other prompts of 1,100 to 1,132 tokens, each asked once, the 20,000 tokens of each server lie 0.0059 under the best on average for main and 0.0074 for vLLM.
One token of each lies more than 5 under, the farthest 7.9 and 16.2. By the same rule that is no fault. It is weak evidence: these texts are some five times easier, by how often vLLM itself lies more than 1 under.
And of 100,000 given tokens, one text at a time, the scores of main's step plans, in a test build with the loop of before (commit bf2924c2), are off by 0.0537 on average and vLLM's in its nearer mode by 0.0535;
off by more than 5 are 3 and 5 of them.

**Its recurrent states.** A recurrent layer's state is made from the state before it, so each request computes its
own, or goes on from one that the server kept after the same beginning. The server has 113 places for such states,
and one of them is nobody's. Each request that runs has one place, from when it gets a slot until it leaves. One
that waits for a slot has none. Places that no request has keep states after prompts,
for later requests with the same beginning. The server hands no request another's state, but for a kept one of the
same beginning. No step writes into a place that a running step still uses, or over a state that it did not read. Whose each
place is stands in one map (`RecurrentStatePool`), and the proof rests on it: a step writes into its request's own place, and every record that used that place before is over.

**The state of a recurrent layer may be off a little more at every token.** 30 of the 40 layers of Qwen3.6-35B-A3B
keep a state for each request, made anew at each token from the one before (`gated-delta`). A new state may be off by
one unit in the last place plus `2^-6` of the largest number of its head, from the exact step out of the state that
was stored before. That is allowed again at each token, and over a prompt one part more ([05i](05i-wrong-numbers.md),
"Equal rows widen the allowance"). So of the state after a long text the claim says only that each token's step was
acceptable from the state before it, and nothing of how far that state is from the one that exact arithmetic reaches.

- *What one token moved.* The kernel for a single token was run on one H100 over real rows of all 30 layers, from five
  texts of 2,048 tokens: English prose, a play, Python, French and Japanese. One step moved a state by at most
  `2^-17.7` of its head's largest number away from the exact step, 1/3,300 of what is allowed. A program outside the
  repository measured it.
- *What a prompt leaves.* On an H100 a prompt goes in by pieces through FlashInfer's kernel. That of FlashInfer 0.7.3
  was run on H100s over six texts, 1 to 8,192 tokens in one step, in all 30 layers. In each of 3,870 different runs
  states were found for every head that go from token to token within the allowance. 60 of the runs took over three
  quarters of it, up to 0.98. So there is little room, and on another text a right result may lie outside, which is a
  miss. After a prompt the state was off from exact arithmetic by up to 6.5 % of its head's largest number (64
  tokens, layer 36), by 0.67 % in the middle; one token's allowance is 1.6 %. What the last token reads from the state
  was within its bound in all of 76,260 runs that end at any place, 0.59 of it at the most, and in 59,624 runs that
  went on from a state that the kernel had stored, 0.52 at the most. Where the rows are much alike, as in one token
  repeated, a right kernel can go over that bound; for them the allowance over a prompt has one part more
  ([05i](05i-wrong-numbers.md), "Equal rows widen the allowance"). The server
  launches the kernel of FlashInfer's pull request 10900, not that of 0.7.3. On 26 December 2026 both builds ran on
  one H100 on one of these texts, up to 4,096 of its tokens, in all 30 layers, over 360 steps of 64 to 4,096 batch tokens, and
  none of 5,136,629,760 numbers had another bit. That the other texts would give the same is read in the source, not
  run. A program outside the repository judged these runs. Not shown: other texts.
- *What is read from it may be off by more than 5 %.* The rule for the read (`gated-delta-read`) lets each number of
  the state move by `2^-8` of its head's largest, and a read is a small sum over a large state. In the three steps
  recorded for [What is delivered to a client](05j-what-is-delivered-to-a-client.md), a read with its largest number 5 % too large
  would have passed in most layers. What the card gave there was much nearer: every read lay within one unit and a
  256th of its row's largest number. That is what was seen there; in the steps recorded on 26 December one read lay at
  2.8 of that (below, "Seen on a test build"). The rule asks for neither.
- *What a miss takes.* The next token starts from the stored state. So a miss in a state takes every later token of its
  request, and where the state is kept, every token of each later request that goes on from it. It takes no token of
  another, as long as the kernel keeps the items of its call apart, which is trusted and not proved.

Qwen3.6's gated delta rule on one H100, at every size, for one batch token a request and for a prompt, is the one family that
stores a rounded value and goes on from it in a later step. A test judges the later step over the stored value.

**Which experts a token takes has play.** Qwen3.6-35B-A3B sends each token through 8 of 256 experts in every layer,
the ones with the best scores (`expert-choice`). The router's scores, after its softmax, may each be off by `2^-16`.
So where two experts lie within `2^-15` of each other either may be taken, and a right server can go on with another
expert than the exact model. No order among the chosen is promised either. What follows is judged for the experts that
were taken: their weights, their results and the sum. This is common. On six texts of 381 to 512 tokens 24,850 of
104,080 choices lay that close, about every fourth one, so nine or ten of the 40 layers for each token. Those texts
were made for a trial, of random tokens and long runs of one token. On one public text, an encyclopedia article of 1,024
tokens, the eighth and the ninth expert had the very same stored score at 8,284 of 40,960 choices, one in five; no
other ordinary text was counted. At some places the next token hangs on it. In a calculation that takes the other right
expert at every such choice at once, a token that was the best came to stand 10.7 below the best in the model's scores,
and another one moved from 14.8 below to 1.75. Most other tokens were the best in both calculations. A program outside
the repository made them. Such a token is no miss by itself: the claim promises a token picked from acceptable scores,
and never the exact model's token. The joined experts add in one launch what the eight chosen experts and the shared
one give, each already times its weight and rounded to bf16; that sum of the eight is stored nowhere. Their contract
holds if some number near it fits the row of the experts' sum. Whether one always does was not calculated.

**How much of its allowance a right result can take.** The share that [wrong numbers](05i-wrong-numbers.md) gives for
Llama's attention was calculated for this model's in all ten attention layers: over six texts of 2,048 tokens, two of
them our own and four public, over six public ones of 8,192, and over four public ones one after the other, 32,768.
No result was outside the allowance. With every rounding at its worst, the 32-bit sums too, the largest would take
0.86, 0.89 and 0.90 of it, so in these texts no right result can miss. The pair of launches that serves single batch tokens
was calculated at the two longer lengths, with a request's keys in 16, 32 and 128 parts: 0.89 at most. With 2, 4 or 8
parts it was not. No compiled kernel ran for these numbers. Other texts were not calculated, and this is no proof for
them. A program outside the repository calculated this. A test
(`coral/tests/plans/tests/qwen36/worst_case_sizes.rs`) finds that no prompt can make a norm, an attention score, a
product of the experts, the state of a recurrent layer or the logits overflow: the largest sum that it follows is
below `2^82`, the squares of what a head reads from its state. It does not follow the exponential inside a gate or a
convolution, which may overflow as [wrong numbers](05i-wrong-numbers.md) says. It assumes the three things that the
tests there assume, and one more: that the kernels' rounding makes a state at most a million times larger than the
exact steps can. The accepted error does not say that, since it is allowed anew at each token; nothing checks it, and
a server where it fails is not refused. For its norms it was not calculated whether a number near zero can take a
result over its allowance, and the elementwise kernels that it alone launches were not read for flushing a small
result to 0.

**Its kernels and their tests.** The norms, the router, the experts' products, the convolution, the recurrent steps
and the attention are vLLM's, FlashInfer's or FlashAttention's texts, built by us. One kernel of its experts is our
own, `moe_pick9`, in two builds of one source: it copies a row's eight experts and their weights and writes the shared
expert after them as a ninth, with the sigmoid of its gate as the weight. vLLM's launches then compute nine experts
in the place of eight, in every step. vLLM writes that ninth itself on AMD's GPUs only, by our reading of its source.
The kernel keeps the gate's number in 32 bits, where the authors' code keeps it in the model's 16; the reference graph
says so (row REF). Of the other kernels that only this model's plans launch, three entries are our own, from two
sources, and all three only copy or write zeros: the two builds of the one that makes a request's convolution window
and its state ready before a step, with zeros or by a copy of a cached state, and the copy of the gate's columns out of
a wider row.

**What the runs of its kernels leave open.** They are no part of the claim. The runs of its attention use every entry of the page table, 64 positions
each, up to the 14th in the steps of up to 32 batch tokens, the 7th at 512 batch tokens and the 8th at 2,048. Of a longer request's table five are tried: the first,
the last, the middle and those a quarter and three quarters along. A planted stand-in that is wrong at each of the others passed the cases at 2 batch tokens. No
real kernel is known that does it. The comparison of its scores (above) goes further, to the 27th entry: its longest
text has 1,667 tokens with its answer, and about a third of its places lie after the 14th entry. Of the entries
after the 27th it says nothing. It judges means over all places, so a fault at an entry that few texts reach could
pass it.

Inside a step kernels of ours also copy 32-bit numbers: those of a recurrent state, judged with the new state by that
state's rule, and the weights of a batch token's eight chosen experts (`moe_pick9`), judged with the experts' sum. No contract
shows either copy. No prompt makes its shared expert's gate number larger than 27 in size (by the calculation of
[section 05i](05i-wrong-numbers.md) and with what that assumes, `coral/tests/plans/tests/qwen36/worst_case_sizes.rs`),
so the gates below -88, where an exponential in 32 bits ends, are never reached.

**Numbers that are not finite.** Its router gives an expert whose score is a NaN or an infinity the weight 0
(`topk_softmax_kernels.cu`), and leaves no trace of it. The scores and the experts read the same normed row, so a NaN
in that row reaches the experts' products as well. A finite row makes no such score: by the calculation of section 05i
no prompt gives one above 121 in size (`coral/tests/plans/tests/qwen36/worst_case_sizes.rs`). In its recurrent layers
a NaN in a key or a value goes into its head's state. Every later state of the request is made from that one, and so
are those of a later request that goes on from it where it was kept; the cache lets it go when an output shows the
fault ([50d](50d-non-finite-values.md)). The kernels' norms do as Llama's: when a row's squares overflow they store
zeros, also for the length of a query or a key, and a key of zeros adds nothing to the state at that token. An
infinite number gives a NaN at its place and zeros beside it. This was read in the machine code of the two norms
between the layers and in the source of the others, not run. The two norms between the layers were seen on an H100 not
to flush numbers below `2^-126`; this loss was not calculated for them, and its other norms were not looked at. The
weights of its norms are stored as their distance from 1, but for the one on what a recurrent layer reads, and the
startup refuses one above `2^15` in magnitude there (`check_weight_limits`).

**Seen on a test build.** 21 short prompts were each sent twice at the same moment, and 6 of the 21 pairs got answers
that part within 32 tokens. In each of the 6 one copy came in a moment earlier, and one of its tokens was made in a step
of another size; both tokens stood within 0.44 of the best score. Where both copies went through the same steps, 6
pairs, none parted. Another batch token of a step, or another request beside it, was not seen to change a token there. In three
steps of two batch tokens with the same request in both, recorded launch by launch on a test build of that model, with the
plans of 25 December 2026, every one of 2,112 launches left the two batch tokens equal to the last bit, and every result lay
inside what the kernel tests allow. At two kinds of result, the read of the recurrent state and its gate, that is
wide: the largest number of a result, 5 % too large, would pass in most layers. Held by one stricter measure for all,
one unit and a 256th of the row's largest number, every result stood too, the largest at 0.66 of it. The other batch token was
a copy there and no other text, and the launches of the prompt were recorded and not judged.

On 26 December 2026 21 steps by the seven plans that are served were recorded launch by launch on one H100, on a test
build: 13 of one request alone, five of them where vLLM lies far from the
exact calculation, one by each of the plans for 2, 4, 8 and 32 batch tokens, three by that for 512, and one by that for 2,048,
full and going on from stored states. Two were not full, 3 batch tokens of 4 and 2 of 512. A program outside the repository
held each result of each launch, 86,188 in all, against the exact value of what the GPU itself had stored before it.
None lay outside its contract, and no launch wrote where it does not say so.

Two of the 2,070 recurrent states were near: against the exact rule carried through all batch tokens of the request they lay
at 1.33 and 1.75 of one token's allowance. The contract gives every batch token its own allowance, and by that rule the judge
of the kernel tests found both inside, at 0.71 and 0.84 of what it allows. What is read from the state may be off by
more than one unit and a 256th of the row's largest number: the most was 2.8 times that, in the step of 2,048 batch tokens.
Every other result that was held to that measure lay within 0.89 of it. Nobody looked at how deviations add up over
the layers, at whether a token is the right one, or at a request that goes on from a state that another request left.

Whether the other requests of a step move a request's scores was asked by a test of its own on one H100, on an
unverified test build of commit bf2924c28f17, with prompts of 40 to 3,000 tokens, the reuse of equal beginnings switched
off and no draft tokens. 32 texts were said at once. Then ten more times 16 of them gave way to 16 others of the same
lengths, in five ways of halving the 32, so that beside each text every one of the 31 others was exchanged at least
once. Each time one long request, none of the texts, was sent first and ran alone, so that all 32 waited in line and
started in the same order. As long as a text's own steps had stayed the same, each score had the same six digits, as
printed: at 6,776 places or more in each of the five ways. A planted fault, in which layer 8 went on from the state of
the request before, was seen in 30 of 32 texts by the first way alone. That is a test on 32 texts, and no proof that no
other request ever can. A fault that hangs on the length of a neighbour and not on its tokens is not seen by it. With 32
texts at once no step of 512 batch tokens came up, so it says nothing of such steps.
