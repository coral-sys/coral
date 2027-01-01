### The target `h100-deepseek4-drafts`: DeepSeek-V4-Flash, text, with speculative decoding, on four H100s

**In short.** *Claimed and proved:* what holds of every served target. A draft token never becomes a token of an
answer unless the model itself gives it. *Trusted:* what a kernel's contract says of its rounding, and what this page
says of K on this target alone. *Only tested:* how near its tokens are to vLLM's: single tokens, and its whole answers, which
at commit `985e0e1b` passed a rule written before they were scored: of 15,485 tokens one lies more than 1 under the best one, of vLLM's 15,862 also one (below). This repository's
own server, all 43 layers, has started on four H100s twice, at commit `9a16e78c`, and gave right tokens: of 364 single
ones 330 and 328 were vLLM's, 34 and 36 near and none wrong.

The model's own drafter proposes up to six tokens behind each request's last one; the checkpoint's own number is five. It is the first served target on more than two GPUs. The same model without draft tokens (`h100-deepseek4`) is in the tree and is not served.

- **Last started on H100s** at commit `985e0e1b`, on 30 December 2026. How a server loads its weights has changed since, the making of its experts' weights with it, and no H100 has run that yet.
- **Serve** on four H100s of one NVSwitch, and on no other number. Every GPU holds each page of kept cached positions whole; the
  experts, attention's products and the head are cut over the four.
- **Its runs on cards copied in another way.** This server copies each piece of a step's uploads by a call of its own. The servers of commits `9a16e78c`, `8062fa15`, `b827bd42` and `bdf6d86c`, whose tokens and times this page tells, made the
  driver's one call for many copies, which gave wrong bytes elsewhere ([what is trusted](50-trust.md)). Whether it did so there is not known. The server of commit `985e0e1b` made a call for each copy, on four H100s. What such calls cost in time was not measured.
- **Texts:** a prompt and its answer have at most 524,278 tokens together, of the 1,048,576 that the checkpoint allows: ten fewer than the 524,288 places of a request,
  for a step may judge eleven draft tokens after a request's last token.
  The engine itself refuses a longer request, whichever frontend sent it (proved: `Emitter::admit`). The model's tables of
  angles have a row for each of the 524,288 places, so no text that is taken in reads behind their end.
- **Step plans:** eight: for one request with seven batch tokens, its last token and six drafts, and with twelve, five more from its own text; for up to 8 and 32 with 48 and 192 together, and for up to
  32 with 512, 1,024, 2,048 or 4,096 batch tokens together. Behind each of the eight stand two plans of the drafter.
- **Which prompt is read first:** one that lost its pages in the middle of its answer, or has waited 300 s. Then short
  ones, that together have at most 2,048 new tokens. Behind them goes one that has waited for one and a half times as
  long as reading all that waits takes, by the time of the last step of the largest size, and among such the first that
  came. Then comes a prompt of which some is read, to its end, and then the one with the fewest new tokens.
- **Reading and writing together:** no step is for answers alone while a prompt waits that can be read. While more than
  four such prompts wait, with less than 13.4 s of reading in all by the server's own last step (some 400,000 new tokens), answers have a place in every second step alone: they are
  written more slowly then, and the prompts are read sooner.
- **Pages:** 35,840 pages of 128 tokens in the store that keeps every step's entries.
  Two more stores keep the last 128 steps of a request, and beside them 64 pages for the beginnings that
  later requests share.
- **A chat that ends does not rest in the host's memory:** the plan builder makes no plans for that, since a stored cached position
  stands for several positions here, and a start that asks for it (`--host-cache-pages`) is refused. What the cards'
  pages cannot keep is read again.
- **Accuracy of whole answers:** those of this server at commit `985e0e1b` passed on recorded coding sessions (below, with its speed). Of a test build scored before, beside vLLM's: 1.27 tokens in 1,000 lie far
  under the best one, for vLLM's 0.84. The difference is between one and two errors (below).
- **The model is the authors' but for five named places,** where the graph has the formula that vLLM 0.34.0 computes on
  an H100 (`std/models/deepseek4/README.md`). A claim about this target speaks of that graph. The table below says which five.
- **Runs of its kernels on a card:** its plans, with all 43 layers, have 739 contracts that launch a kernel, and none of them was asked by itself on
  a card: none is in the saved answers of our kernel tester. For 8 of them, that promise facts, a card held those facts for the same
  launch at another size. Of the 152 kernels that no other served model has, 10 were asked under an earlier contract. What ran are whole servers, test builds and this repository's own (below).
- **36 of these contracts the tester could not ask:** nine that go by the number of rows that one GPU has, each in the steps for 512, 1,024,
  2,048 and 4,096 batch tokens. They mix the parallel streams of a layer (`hyper_in_by_parts`, `hyper_out_in_by_parts`, `hyper_out`, `hyper_last`), join
  the rows of the four GPUs (`gather_rows_join`) and begin the drafter's work (`drafter_means`, `fp8_many1`, `norm_by_width`, `quantize_mx_by_group`). Before
  commit `b583181b` the tester gave each GPU 0 rows there, so such a kernel had nothing to compute. It gives the server's own numbers now, and no card
  was asked since. None of their 12 kernels was asked under an earlier contract either. What speaks for them is whole servers alone: the one of commit
  `985e0e1b`, whose answers were scored (below), has the same 36 in its plans. Tokens do not show whether a kernel writes outside its own memory, nor
  how near its numbers are.
- **Kept rows not named by an input:** 80 of its 739 contracts let a kernel read kept rows that no input names and that can be another request's: 63 read whole pages with no limit at the request's length, and 17 read the last row of page 0 (see "Item isolation" in [what is trusted](50-trust.md)). None of the 80 was asked on a GPU; no fault is known.

**Where the graph is not the authors' formula.** The claim says that the server computes this graph, so at these five places it says vLLM's
arithmetic and not the paper's.

| Place | vLLM 0.34.0's formula, which the graph has | The authors' formula | How far apart |
|---|---|---|---|
| 1. The index that picks 512 entries of a long text | the query and each entry are rounded to FP8, one scale a row | each is first spread by a Hadamard matrix, which changes no exact score, then rounded to FP4, a scale for 32 numbers | measured on one text of 8,192 tokens, first 5 layers: behind its first 2,048 about 20 of the 512 entries are others, 49 at the most; another token is best at 1.8 % |
| 2. Attention's result, before the product in groups | rounded to FP8, 128 numbers a scale, none below `2^-42` | not rounded | measured on the same input: one result lies 3 to 5 % from the authors'; by tokens alone not measured |
| 3. What an expert makes inside, before its last product | rounded to FP8 by the scale `largest / 448` itself, none below `10^-30` | the next power of two above that scale | measured with place 4 on the same input: 3 to 5 %; by tokens alone not measured |
| 4. An expert's share | multiplied in behind the last product | multiplied in before the rounding of place 3 | one value with place 3's scale, but where that comes to its least; by itself not measured |
| 5. The input of every other FP8 and FP4 product | no scale below `2^-33` | no scale below `2^-22` | by the formulas only numbers below `2^-28` change, by `2^-32` at the most; not measured |

All five together, with the logits in 16 bits, have another best token than the authors' formulas at 3.7 % of 8,192 places with the first 5
layers (4 texts), and at 6.51 % of 3,071 places with all 43 (one text). The authors' own program in its 16 bits has one at 3.3 % and 6.19 %.
No other text was measured at 43 layers.

**What has play.** The claim takes any result that the operator accepts, and three operators of this model accept more
than one.
- *Which experts a batch token takes:* 6 of 256 a token, in all layers but the first three, where a table names them by the token.
  They are the best by scores that may each lie `2^-12` from the exact one (operator `routed-choice`). vLLM's kernel, the one
  that is served, takes the softplus in 32 bits as `log(1 + exp(x))`, so a score is 0 for every logit below -16.6. The
  shares of the chosen experts go by the same scores. Where all six logits lie so low the shares are others than the
  exact formula's, and six scores of 0 give six shares of 0. No number of the claim says how far off a share is.
- *Which entries a token reads.* Behind 2,048 tokens the model reads 512 of the text's entries, one a block of 4 tokens, in
  21 of its 43 layers. The claim takes any 512 that are the best by scores near the exact ones of vLLM's index
  (operator `block-choice`): it rounds queries and entries to FP8, where the authors' code rounds to FP4. So a right server
  may read other entries than the authors' program does. Up to 2,048 tokens every entry is read, and nothing is chosen.
  Even beyond 2,048 tokens, the value guarantee counts every closed block's entry as an input to later tokens, including entries the index did not choose. A missing, non-finite, or wrong finite number in an unchosen entry therefore makes the value guarantee silent on later tokens of that request and of any later request sharing its cached prefix, though the attention did not read that entry and the tokens are not shown wrong.
  Each card searches a quarter of the entries. The choice is made in two steps: of each of the four parts the best 512, and
  of these the best 512 (proved, `lemma_choice_of_parts`: nothing becomes possible that one search would not allow).
  How near vLLM's pick comes to the authors' over all 43 layers is not shown. A rule written before its run was not
  met at two points: in 8 of the 21 layers it could not tell vLLM's index from one with a planted fault, each entry
  with its neighbour's scale; and over the whole run vLLM's index lay 1.05 times as far from an index without rounding
  as the authors' does, with a range up to 1.11, where 1.1 was the limit. 0 of 3,705 tokens with a clear lead moved;
  prompts up to 2,048 tokens do not use the index.
- *Which token is drawn,* where the settings are not greedy, as for every model.

**What a drafter proposes is claimed by nobody.** Up to six tokens are proposed behind a request's last one, and behind them up to five with which the request's own text went on where it stood before. The
model itself judges each: a draft that is not the token that the model picks there is thrown away, and no told token
rests on it (`release_claim`). The drafter's plans state no value. The plan verifier holds them to that, and to leaving
every kept value alone. A fault in the drafter costs time and no token, as long as each of its calls keeps to its
bytes. The host puts in every token that a step reads; no step reads one that only the GPUs have. Behind the last step
of an answer no pass of the drafter runs, so up to 6 cached positions that the drafter alone keeps of an answer's end may be those
of draft tokens. A conversation that goes on there may get worse draft tokens, and no other answer.

**What rests on K here and on no other served target** ([what K says](50b-what-k-says.md)):
- *Cached positions that one launch lists for another.* Attention finds the window's cached positions, and the entries it reads, by a list that
  an earlier launch of the same contract makes from the plan's tables (`v4_block_list_i32`). That the list names cached positions of
  the request alone is an exit fact of that launch: trusted, proved by nobody. If it is false a request can read another
  one's cached positions, and the claim says nothing of such a run.
- *How many entries a token reads* is counted by an earlier call, for blocks of 4 and of 128 tokens.
- *A copy of a choice.* Each card's best 512 entries go to all by a message, and so do the experts that GPU 0 chose for the
  drafter. Nothing says that a copied number of these two is in range: the entries go as floats, and each GPU makes the last choice
  from them behind the message; and the drafter's plans state no value at all. A kernel behind the message leaves out a number that
  names no expert, and one that names no entry, so the address stays inside; the result is then not right.
- *One choice on four GPUs.* In a step of the model each GPU chooses the experts itself. Two choices may both be right and differ, and
  then the parts of one sum are of two choices. So the step ends with a comparison of the four lists of every layer, and the engine
  gives out no token of it before each count of what differs is 0. If one is not 0, the server ends and says so. That the plan
  compares every such choice, and that the counts are read first, is checked at the start and proved. That a count is right rests on K (`lists_alike`, `one_list_alike`).
  Each copied expert of these lists is a number from 0 to 255. That is proved (`lemma_copy_in_range`) from two things that are
  trusted: each GPU's router leaves such numbers, as its contract says, and the message copies them exactly. A start refuses a plan that copies
  such a list without a range of its maker, or writes it in between (`check_copied_lists`). It is a fact of values: no address rests on it.
- *A batch token whose six choices all name no expert.* There the kernel leaves in the batch token what an earlier step left, where the
  model has nothing from the experts (vLLM's `moe_fused_mul_sum.py`). In every step of the model the experts' contract asks that each of
  the six numbers be from 0 to 255, and the start refuses a plan unless an earlier launch leaves that fact: each GPU's router, or the
  kernel that reads the table of the first three layers. That those two leave numbers in range is trusted. In the drafter GPU 0 chooses
  for all and GPUs 1 to 3 read a copy (`expert_ids_join`); no call over several GPUs states a fact at its end, so nobody checks the
  copy's range. The drafter's plans state no result of any kernel, so nothing false is promised: the kernel's first launch leaves out a
  number that names no expert, so no address goes wrong, and any worse guess is judged by the model's own step. One contract serves both the model's steps and
  the drafter's, with this range ask marked as needed for the stated result alone (`requires_for_value!`). At the start, the server
  compares each plan with the contract: a plan that states a result must keep the ask, a plan that states none must omit exactly the
  marked asks, and any other plan or missing unmarked ask is refused; even without the marked asks, the start checks that each view lies
  inside the buffer length stated by the contract. Trusted: with numbers that name no expert, the launch still touches only what the
  contract says it touches, and still leaves the whole-number facts that the contract states (`v4_live_choices.cu` writes `-1` for any choice out of range, and every launch behind it reads that list).
- *The experts' tables.* In the first three layers a table of the model's file names a token's experts. The kernel that
  reads it (`router_by_token`) is right for numbers from 0 to 255 alone. As a server starts it refuses a file with any
  other (number format `i64-within`). In the published one all 2,327,040 are in range (counted on 27 December 2026).
- *The experts' stored scales.* The products of FP4 weights are right only for scales whose exponent, less 117, is 1 to
  12. At startup, the server checks each stored scale in the model files and refuses any other. The host then writes those
  scales less 117 for the GPUs: it is proved that for scales passing this check, the host program writes only values from 1 to 12, and the experts read
  them in a number format that admits no other value.
- *A tensor map past the end of its tensor.* The projection of the mixing for 33 batch tokens and more and the products of FP8
  weights store boxes that reach past the tensor's last row or number. That the GPU drops
  what lies outside is trusted (assumption `cuda-tensormap-encode`). It was measured on an H100, and NVIDIA's text does not
  promise it. If it were false the sums of one batch token would fall on the next one's: finite wrong numbers.

**Batch tokens sorted by expert.** `sorted_fp4_experts` sorts the batch tokens of all requests by expert in every step, so the experts of
the other batch tokens say at which place of a block a batch token is multiplied. Item isolation says nothing of a batch token's number when other
batch tokens choose other experts ([what is trusted](50-trust.md), 5.2). Beside that, where one tile of a product has four parts
or more, all but the first are added in the order in which they end. So the last bits of a batch token are not the same twice,
and two equal batch tokens of one step can differ. Nothing here says that a request gets the same bits in other company.

**Between the GPUs.** These values go from GPU to GPU, each by a call of NCCL: the sums of a batch token's four parts,
the token scores side by side, the chosen entries, the lists of experts that a step compares, and in the drafter the first GPU's choice of experts; and the proposed tokens too. A sum runs by a kernel of
our own in place of NCCL's: `coral_sum_four_own` up to 32 batch tokens and `coral_sum_two_stage` above. That it adds the four
parts in the order of the GPUs, with the same bits on each, is trusted (assumption `std/drivers/cuda`, its words on the sums of four H100s).
In a step of 512 batch tokens and more each GPU mixes the copies of its own quarter of the batch tokens alone. So behind the experts and
behind attention the first half of the sum gives each GPU the rows of its quarter (`coral_rows_scatter`), and the second half brings the mixed
and normed rows of all four to each (`coral_rows_gather`). They are kernels of the same plug-in, trusted by the same assumption to give the bits of
the whole sum. How many batch tokens of its quarter are live is a number that the host gives for each GPU. That each GPU's rows are read
by another only once they have been made and brought is asked of the plan and proved like every read. This has run
on four H100s in one start of a test build (its draft tokens and its order on cards, below); nobody timed it alone in a server.
In a smaller step the GPUs mix all batch tokens, each the same, and the plan takes what they made for one value: it rests on
equal bits from equal inputs ([what K says](50b-what-k-says.md)).
In a sum each GPU waits for the others. A server that lives ends such a wait after 60 s. If the server was killed in the middle of a step,
the kernel itself ends it after 75 s: its launch fails, and no number of it counts. That the wait ends by itself was seen
on pretend cards alone. The waits of NCCL's own kernels have no time limit: a server that lives ends them
by its abort, and behind a killed one only NVIDIA's driver can. Whether it does was not tried.
Behind a fixed number of captured sums a further one goes to NCCL, which may add in another order. A session has one
record in flight. What was seen of an abort and of a GPU that comes late, on two MI210s, was not tried on four H100s
([several GPUs](05h-several-gpus.md)).

**Structs and tensor maps.** Attention, its planner, the kernel that joins a request's parts, the index's choice of the
best and six matrix products for few batch tokens take a struct (`engines/deepseek4/h100-pins/structs.txt`). Of its 139 kernels 71
take a tensor map and read it: DeepGEMM's products and the mixing's, the experts' products, attention and the index's
scorer. The kernels inside cuBLASLt, of whose products it opens 85 builds, were not read for this. How an H100 adds
products of FP8 numbers is not promised by NVIDIA (assumption `h100-fp8-sums`, no premise of the claim).

**What was seen on cards.** Runs on four rented H100s on 27, 28 and 29 December 2026, all of the published weights and of
unverified test builds whose plans are not those of today; two runs, `9a16e78c`, were of this repository's own server,
by the start for tests, since the target was on no list yet. Each asked for single greedy tokens behind up to 2,047
tokens of three public texts. **At all 43 layers they were held against the tokens of vLLM 0.34.0 on four H100s, and
against no exact calculation;** at 5 layers against the authors' own code with a card's roundings. Another token than
the reference's is *wrong* where its best leads by more than 1.5, and *near* where it leads by less. Of 55 places that
one such run of vLLM asked, 22 have a lead over 1.5: at the others a wrong server could pass.

| Commit | What | Tokens | Right | Near | Wrong |
|---|---|---:|---:|---:|---:|
| `7d657bd4` | 43 layers, no drafts | 175 | 170 | 5 | 0 |
| `019bc38f` | the same, sums by our own kernel | 175 | 168 | 7 | 0 |
| `6e32a79f` | 43 layers with drafts | 173 | 171 | 2 | 0 |
| `22768c9d` | the same, later kernels | 173 | 169 | 4 | 0 |
| `6a0e3ea8` | the same, drafts behind every step | 173 | 171 | 2 | 0 |
| `88f9ca92` | the same, texts up to 524,288 tokens | 175 | 160 | 15 | 0 |
| `ffac008e` | the same, at 1, 3, 8, 12, 24 and 32 requests at once, behind a load of recorded sessions, first start | 364 | 334 | 30 | 0 |
| `ffac008e` | second start | 364 | 337 | 27 | 0 |
| `8062fa15` | the same six numbers of requests, the build that was timed on 28 December 2026 | 364 | 333 | 31 | 0 |
| `9a16e78c` | **this repository's own server**, 43 layers with drafts, the same six numbers of requests, 28 December 2026 | 364 | 330 | 34 | 0 |
| `9a16e78c` | second start | 364 | 328 | 36 | 0 |
| `b827bd42` | another order of reading prompts, the same six numbers of requests, 29 December 2026 | 364 | 333 | 31 | 0 |
| `bdf6d86c` | the same with six draft tokens, those from the text, and each card's own rows mixed alone, 29 December 2026 | 364 | 338 | 26 | 0 |
| `82757b6f` | the first 5 layers alone, behind up to 4,094 tokens | 442 | 428 | 14 | 0 |

**One place where the answer changes.** Behind one prompt of 17 tokens another token than vLLM's came in 18 of some
6,700 asks, over five starts: 6 and 4 in the two of this repository's server, 1, 4 and 3 in those of the timed build.
vLLM's token leads there by 1.39, so by the rule above such an answer is near and not wrong. Attention here computes
four neighbouring batch tokens of a prompt in one block of threads; whether that has a part in it was not asked, and neither
was how often vLLM itself changes there.

**How near its whole answers are.** The answers that the timed build `8062fa15` and vLLM 0.34.0 gave in the judged
runs of 28 December 2026, two starts a side, at 8, 24 and 32 users with draft tokens on, were scored by the authors'
program at all 43 layers, in 32-bit numbers and with vLLM's roundings where the two differ. The rule was written
before any score was read. A token counts as far where it lies more than 0.5 under the best one there.

| Whose answers | Tokens | Far, in 1,000 | More than 1 under, in 1,000 | Farthest |
|---|---:|---:|---:|---:|
| the timed build, two starts | 18,131 | 1.27 (23 tokens) | 0.33 (6) | 2.81 |
| vLLM 0.34.0, two starts | 16,728 | 0.84 (14) | 0.06 (1) | 1.46 |

The difference is 0.43 and its error 0.30, so it is between one and two errors: that build is not shown to be as
accurate as vLLM, and not shown to be less accurate. By the rule that is told and stops nothing. No answer of either
side was harmed (many far tokens in a row). Two planted faults were found by the same rule: one matrix of one layer in
another's place gave 5.0 in 1,000, and an index that always takes the latest entries 95.5. The mean distance of all
tokens from the best one, computed afterwards and no part of that rule, was 0.00242 for the timed build and 0.00193
for vLLM, 1.25 times as much. The far tokens make that difference: without them it is 0.97 times. Between two equally
accurate servers 1.25 or more would come by chance in some 15 of 100 such comparisons. What the scores do not speak
of: this server's own program, which was not scored beside vLLM; prompts over 40,000 tokens, which were 317 of the 375
questions of a start; and the index, for the scoring program picks as vLLM's does. Of this server's own first start 62 chats about public source code, with
prompts of 500 to 124,000 tokens, were scored alone: 3.9 in 1,000 far, 0.7 more than 1 under, none harmed. Those are
other questions, and vLLM's answers to them were not scored, so the two numbers cannot be held against the table.

**Behind long texts** one question was asked, of `88f9ca92` alone: a fact hidden far back in a text of 2,048 to 499,968 tokens
was found 96 times of 96. That shows an index that finds what is there; how near its pick comes to the authors' it does not show (above).
Not tried at all: scores given by the server, more than 32 requests, sampled tokens.

**The rows of the trust list that send the reader here.**

| Row | For this target |
| --- | --- |
| `graph-faithful-replay` | **None of today's 24 step plans was compared whole.** One of an older form was: the plan for 32 requests at 2,048 batch tokens with all 43 layers, then of 9,540 launches over the four cards; today's of that size has 9,068. It ran on four H100s as captured graphs and as its launches one at a time, on 29 December 2026 in the test build `bdf6d86c`, which had 21 step plans (`231ea472`, the line `step set` of a start; today's is `e4610ec2`): 501 rounds, and no round differed (the graph 300 times with four queued and 100 times alone, its launches 100 times with no wait between them, each against the launches made one at a time; and once the pages of other requests). 13.7 GB were compared a round, and each of 68 planted faults was seen in every round of its own (job `g43b`). The day before, a plan cut to four layers, of 938 launches, gave the same (job `v4-cmpl3`). That the graphs of today's plans act as their launches, the drafter's sixteen among them, is believed and not seen. |
| `kernel-contracts` | Launches of the vendor's matrix library, for the router, the entries of blocks of 4 and of 128 tokens, the index, the head and the drafter's own head. Each is held to its declaration like any other; how far a pointer of it may reach in 32 bits nobody states, so that is believed and not asked. The startup opens 85 of its products beside 137 kernels. |
| `device-runs` | The launches of the test builds and of this repository's own server told of below, and those of the comparison of the plan, on 27, 28 and 29 December 2026, ended. |
| `pdl-wait-first` | The join of a request's parts (`flashmla_combine_bf16_s160`) has the instruction, by its manifest. Every launch of it in the test builds told of below came back. No start asks for such a run. |

**How it was compared.** The model had all its layers and the drafter, over the published files. The experts' weights
were thinned so that at most one part of a sum is not 0, for with the published ones two runs of the same launch
differ in their last bits: so whether the kernels add several parts rightly is asked by their own tests and not here.
The texts had up to 2,051 tokens, where the index leaves nothing out. The index's sorted list stood in another order
in every round, as it may; its entries were compared by the rule that the assumption states. The plan stands in
`release/replays/h100/four-gpus.txt`; what the code that captures and launches has changed since is said in
`release/replays/h100/judged`.

**Its draft tokens and its order on cards: one mark was missed, so nothing over vLLM was played.** On 29 December 2026
two builds ran on the same four rented H100s in one hour, one start each, on recorded sessions of 32 and of 8 users:
`b827bd42`, this server before its last changes, with five draft tokens, none from the text and each card mixing all rows, and
`bdf6d86c`, a test build with six, those from the text and each card mixing its own rows, as this server has them now. With drafts a step gave 1.14 times as many tokens; the page written before
asked 1.15, and by it the comparison with vLLM that was to follow was not played. The request's own text gave 0.53 and
0.35 tokens a step where some 0.9 were to be had: that build indexed a chat's text only once the answer had begun, and short
answers were over by then (read from the steps of that run). This server indexes a prompt while it is read, which no card has timed. The second build's times over the first's at 32 and
8 users: a mean whole answer 0.91 and 0.83, a token 0.81 and 0.85, the longest wait for a first token 0.92 and 0.93; a step of
4,096 prompt batch tokens took 140.6 ms for 153.2. How much of it each change gives was not timed. Another server ran on two other
cards of the machine beside the second build. No single token of either was wrong, of the 364 in the table above.

**Its speed with users that never pause: a token of an answer 3 % behind vLLM 0.34.0 at 3 users, the whole answer and the first token ahead at all six numbers of users,** on four H100s, by one
start of `main`'s server (`985e0e1bd8de`) on 30 December 2026. What would be compared, and how, was fixed before the first request; the second start at 3 users was decided once the first had been read, and stands beside it.
**The longest wait for a first token is longer than vLLM's at 8, 24 and 32 users.**

**By [the bar](../development.md#the-performance-bar)'s four metrics it misses at 1, 3, 8 and 12 users,** each time by the time a token; at 8 and 12 the sums below hide it. **2 of 6 levels pass in every start.** Missed, by the number of users: time a token p50 0.995 at 1, 0.972 and 0.952 at 3, 0.917 at 8, 0.973 at 12; time a token p90 0.937 at 1, 0.998 and 0.923 at 3. Read after the play by the harness's scorer (`tests/hardware/bench/repro/lib/score.py`) and a second program from the same records, one ratio a start, over 1 Coral is ahead; the last column is vLLM's own.

| Users | the bar | tokens a second | first token p50 | time a token p50 | time a token p90 | vLLM: starts; tokens a second; first token p50, s; time a token p50 and p90, ms |
|---:|---|---:|---:|---:|---:|---|
| 1 | **misses** | 1.064 | 1.378 | **0.995** | **0.937** | 1; 287.7; 0.120; 1.7; 2.1 |
| 3 | **misses** | 1.034, 1.042 | 1.272, 1.274 | **0.972**, **0.952** | **0.998**, **0.923** | 1; 459.3; 0.170; 3.5; 7.7 |
| 8 | **misses** | 1.040 | 1.339 | **0.917** | 1.077 | 1; 608.2; 0.274; 8.2; 16.6 |
| 12 | **misses** | 1.067 | 1.290 | **0.973** | 1.204 | 1; 660.6; 0.332; 12.4; 23.8 |
| 24 | passes | 1.064 | 2.130 | 1.095 | 1.162 | 1; 730.8; 0.572; 21.7; 38.7 |
| 32 | passes | 1.008 | 2.829 | 1.081 | 1.143 | 1; 763.2; 0.784; 27.5; 44.8 |

The time a token behind the first packet alone, which judges nothing, where it parts from the table by over 1 %: p50 at 1: 1.022; p90 at 1: 0.957.

The same starts by the sum of all times:

| Users | Whole answer | Time a token | First token | Longest wait for a first token, ours and vLLM's |
| --- | --- | --- | --- | --- |
| 1 | 1.06 | 0.99 | 1.14 | 1.1 s, 1.1 s |
| 3 | 1.03 | 0.97 | 1.16 | 2.2 s, 2.2 s |
| 3, a second start | 1.03 | 0.98 | 1.17 | 2.2 s, 2.2 s |
| 8 | 1.05 | 1.01 | 1.18 | 5.4 s, 4.7 s |
| 12 | 1.07 | 1.06 | 1.10 | 6.8 s, 6.9 s |
| 24 | 1.07 | 1.08 | 1.05 | 14.7 s, 13.9 s |
| 32 | 1.05 | 1.06 | 1.03 | 18.9 s, 18.3 s |

- vLLM's seconds over ours, summed over the same 467 requests a level; over 1 is better for this project. Two more programs, written apart, read the same numbers.
- **vLLM's side is one start a level, of the day before and on another machine** with the same kind of GPUs and driver. How far its own starts lie apart is not known here, so a ratio within 2 or 3 % of 1 says
  that the servers are level: a token at 1 and 8 users and the first token at 32.
- The requests are public runs of coding agents. Each server ends its own answers; ours have 0.98 to 1.01 times as many tokens, so a whole answer that is 1 or 2 % quicker for being shorter is in these numbers.
- **The answers:** of 40 sessions a level, chosen before, every token was scored by the exact model. At 1, 8 and 32 users together, by which the verdict was to be given, 1 of 15,485 lay more than 1 under its best,
  for 1 of vLLM's 15,862; at 3, 12 and 24 users 0, 0 and 2, for 0, 1 and 0. No answer was spoiled. The mean distance was larger than vLLM's at four of the six levels, up to 1.8 times at 12 users, which was told and not judged.
  More than 0.5 under lay 10 of ours and 11 of vLLM's at the first three.
  **What this does not say:** the 40 prompts had 7,298 to 34,259 tokens, none over 40,000; the index's own choice was not asked, for the scoring program picks as vLLM does; and the second start's answers at 3 users were not scored.

**With users that pause** the same server had one start at 32 users, over two saved starts of vLLM, on 144 questions: a whole answer came 1.62 times as fast, a token 2.23 times, and the first token after 14.4 s in the mean for vLLM's 21.3; without the 30
opening questions after 1.7 s for 5.9. The longest wait was 164 s for 193. Those questions had been played by this project's trials for two days, so they are no fresh test, and the answers were not scored. At other numbers of users nothing beside vLLM was played so.

**The order in which it reads prompts: answers pay for the first token.**
On 29 December 2026 unverified builds with this order, whose steps of 4,096 prompt batch tokens are 10 to 25 % shorter
than this server's, had one start each on four H100s, with 32 users who never pause. Without steps for answers alone the
first token came after 1.9 s in the mean, with them after 3.0 (467 questions; the first build's prompt step was 10 %
shorter besides). The short prompts before the late ones and the answers in every second step were turned on and off on
one server (426 questions):

| 32 users who never pause | with the two rules | without them |
|---|---:|---:|
| first token, mean | 1.05 s | 1.59 s |
| first token, the longest wait | 11.5 s | 13.5 s |
| whole answer, mean | 3.55 s | 3.30 s |
| the whole load | 48.5 s | 48.0 s |

There a token of an answer came 0.68 times as fast with them. **Not measured:** what each of the two rules gives by itself,
on this server or where users pause between their questions. By a replay of recorded sessions with this server's step time, over the
order that the times below are of (over 1 is faster; for the longest wait under 1 is shorter):

| Users | Whole answer, no pauses, pauses | First token, mean | A token | Longest wait |
|---:|---:|---:|---:|---:|
| 1 | not played, 1.00 | 1.00 | 1.00 | 1.00 |
| 3 | 1.04, 1.01 (worst load 0.90) | 1.40, 1.34 | 0.95, 0.69 | 0.67, 0.92 |
| 8 | 1.08, 1.12 | 2.71, 1.35 | 0.82, 0.74 | 0.76, 1.00 |
| 12 | 1.09, 1.07 | 3.54, 1.98 | 0.78, 0.53 | 0.79, 0.86 |
| 24 | 1.06, 1.07 | 3.98, 1.27 | 0.61, 0.79 | 0.71, 0.93 |
| 32 | 1.03, 1.07 | 3.55, 1.14 | 0.58, 0.86 | 0.68, 1.01 |

The replay told the price that an answer's token pays too low on the card: 0.89 where 0.68 came. The factor of one and a
half, the four prompts and the 13.4 seconds are chosen numbers.

**Its speed on three recorded loads, with the order of that day, one start, no judged verdict.** Of this server at commit
`9a16e78c`, on recorded sessions on four H100s in the evening of 28 December 2026: the mean whole answer, both sides cut to equal length, took
0.62 and 0.64 of vLLM 0.34.0's time at 8 users, 0.65 and 0.61 at 24, and 0.66 and 0.65 at 32, on these recorded loads,
against two starts of vLLM. vLLM's side is its saved runs of the same evening, on the same cards and load. Told with
it: it was one start of ours; at 24 users our whole load ended 7.8 % later than vLLM's quickest, where the rule
written before the run allows 8; the longest wait for a first token was 53, 180 and 194 s at 8, 24 and 32 users, since
by that order a few very long prompts waited behind shorter ones; the texts had been played before, and nobody tuned on them. In this
start too none of 364 single tokens was wrong (328 right, 36 near). The plans of `706f5098`, the commit from which
`coral serve` runs this target, are those that were timed: 40 of 40 the same, contract by contract and launch by
launch, and all 137 kernels and 85 library products too. What stands around the plans, the scheduler and the HTTP
side, changed between the two commits and was not timed again.

**The judged speed, of a test build with that same order, on the same three recorded loads.** On these sessions, whose texts were held out
until then, the mean whole answer of an unverified build, both sides cut to equal length, was at least a tenth shorter
than vLLM 0.34.0's at 8, 24 and 32 users: on these recorded loads it took 0.62 to 0.73 of vLLM's time, in two pairs of
starts for each number of users. By the check of answers that every timed run is asked today, 8 users would not be
judged: in each of the build's two starts one of the 92 answers repeated itself up to the limit of 2,048 tokens and held
12 % of that start's tokens, where the check allows 10 %. With that question left out on both sides the ratios there move by 0.001 at
the most, and no answer of the start above repeated itself so. Told with it too: one user was not judged, since there the build was behind vLLM in the
trial before; vLLM's adaptive verification, which its own guide writes for this model, was not tried; at 24 users our
whole load ended 5 and 7 % later than vLLM's; and our longest wait for a first token was longer than vLLM's in every
pair. That build is commit `8062fa15` and not this server. They differ in four things, none of which was timed by
itself: a step is one graph on each card here and two there, the same launches in the same order; a step for tokens
alone has 126 launches fewer here; the drafter reads a copy of the cached positions that it keeps, which costs a launch more in
each of its layers; and the start reads the files by several threads. The queue, the products, the index and the
attention are the same. In the start above this server took 0.90 to 1.01 of that build's time for a whole answer. In
one start each, over the same prompts with one user, it took 149.4 ms for a step of 4,096 prompt batch tokens where that build
took 149.7, and 11.2 ms for a step of tokens alone where it took 11.5.

**Its reference graph** was read and tested, not proved. Tiny models with another weight in every role run through it and
through the authors' own program, in which another hand put vLLM's formula at the five places; with those places put
back in the graph it agrees with that program unchanged (`tests/plans/tests/deepseek4`). How far the five
places lie from the authors' formulas is in the table above.
