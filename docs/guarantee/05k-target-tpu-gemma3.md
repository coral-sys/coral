### The target `tpu-gemma3`: Gemma 3 27B, text, on eight TPU v6e chips

**Not claimed, not served, and no program of it with the model's layers has run on a chip.** Only a build for tests starts it, and that build says of itself that nothing served is verified. This page says what is proved of its plan and its programs, what is believed, what was only tested, and what nobody has shown. Pictures are [a target of their own](05k-target-tpu-gemma3-pictures.md).

It stands beside [Llama 3.1 8B on the same chips](05k-target-tpu-v6e.md). What is said there of the chips, the library and the checks of a start is meant to hold here too, once it starts. What ran there is of Llama.

**In short.**

| | What |
| --- | --- |
| **Proved** | That the plan is a right form of the model's graph, cut over eight chips, over exact numbers. That a merged step reads the rows that the step itself stores, also through a window. That a step into two stores goes by each store's own page table. That a page which left the window is given to nobody to write while a step may still read it |
| **Believed** | That the contract of each kernel says what the kernel is to do, that each of the 16 programs' texts does what its contract says, and that the twelve texts of the attention's kernel do what is written below |
| **Only tested** | The attention's kernel by itself on one chip. A small Gemma, whole, on simulated chips |
| **Not shown** | Anything of a whole step of this target on the chips: right words, a server, and that the requests of a step stay apart there |

#### The target
- Eight v6e chips of one machine, and no other kind or number. Each chip is one rank of the plan.
- **Two stores of pages.** Ten of the 62 layers read the whole text. The other 52 read the last 1,024 positions, the *window*, and have a store of their own.
- A request may have 131,072 tokens, prompt and answer together. Up to 64 run at once, with 1,441,792 tokens together.
- A step has at most 1,024 rows, since it may not have more rows than the window. The plan verifier refuses a larger one by name.
- 16 programs. A step of 32 or 64 rows is one program. A larger one is a program for all layers and one for the head behind it. Each that chooses tokens is there with the sampler and without it.
- One step is under way at a time. A start that asks for two is refused, until a run on such chips has shown two beside a window.
- Short prompts are read before long ones, as on [Llama's target](05k-target-tpu-v6e.md#what-a-client-gets). No proof speaks of this order.
- Left out: draft tokens, and pages in the host's memory.

**The cut over the chips.** Each chip has an eighth of the embedding's rows, of the feed-forward layer's inner numbers and of the head's words, and 4 of the 32 query heads with 2 of the 16 key heads. The norms and the sums with a layer's input are a whole copy on each. That the parts make up the whole follows from laws that are proved for any number of parts, over exact numbers.

#### What is believed of the attention's kernel
It is the published kernel of vLLM's TPU project, in twelve pinned texts, each for the pages of one layer, compiled with its bounds checks off. In steps of 128 rows and more it also writes the pages. The full words stand in [the trust page](../../trust/assumptions/xla-program-contract.md) under `xla-emitted-text`. In short, and only where the tables are as its contract asks:
- Each row gets the attention over its own request up to its own place, by exact numbers: in the store of the whole text over all of it, in that of the window over the last positions that the window holds.
- The storing form puts each row's key and value at the row's own place and leaves every other element as it was, to the bit.
- **A number that is none spoils rows.** Where a request still lists, before its window, a key or a value that is no number, its rows can become none. The kernel gives that place the weight 0 and multiplies. No start and no step looks for such a place.
- Of a request with more rows in a step than the window nothing is believed: the kernel leaves the first of them unstored, without a word.
- A row's scores have to lie in the range that [Llama's page](05k-target-tpu-v6e.md#the-attention) names. No start checks it, and the proofs do not ask it.

#### What is new beside Llama, and how it is known

| What | How it is known |
| --- | --- |
| A row sees the last 1,024 positions of its request, those that the same step stored among them | The plan and the merged contract: proved. That the kernel masks by the same number: believed of its text. The start knows the kernel by its digest alone |
| Two stores in one merged step | Proved: each byte that a step stores goes by a fact over the page table of the very store |
| **Every value that a request still lists before its window is a number** | **Neither checked nor proved.** A request lists whole pages, so it may list up to 127 positions that its first row does not see. No theorem carries "an earlier step stored a number" from step to step. Whether a claim needs it is not settled |
| No request has more rows in a step than the window | The step's size gives it, and the plan verifier refuses a larger one |
| A page that leaves the window is given to nobody to write before the last step that may read it has ended. Others who hold it, or the prefix cache, keep it | Proved |
| Every other byte of a store stays as it was | Believed of the kernel's text; seen on one chip in every step that was asked |
| Two key heads a chip, both keys and then both values | Believed of the text. Both orders have one shape, so no check of a shape tells them apart |
| The gate by the tanh form of GELU, computed as `x / (1 + exp(-2z))` | Believed to keep the declared bound. Not shown with the real weights |
| The embedding scaled, scores divided by the root of 168, norms of queries and keys | Each contract is held against a second text that was written apart. Nothing was shown of the programs with the real weights |
| The sums over the chips have the same bits on all eight | Believed (`xla-equal-copies`). What was compared on chips had shorter rows than this model's |
| The graph with a window is the published model | Not proved. Proved is that our attention gives the same value over the last positions as over all with the window's mask. The graph was tested on small models and not on the 27B |

**From the texts to a session.** A check that is itself proved took all 16 texts, over the plans that a start makes. It is run outside the server, and no start makes it. Of the numbers of nearly every step its yes says nothing, whatever the weights are, and how near they come is tested; of its bytes it says that it writes nowhere but where its contract lets it write, what it only copies is exact, and the facts on whole numbers hold that the contract gives afterwards, and not which row's key or value lies at which of these places. Tested, and no part of what it promises: it refused texts with one constant changed, and plans that show a row the page of another request. The theorem on [Llama's page](05k-target-tpu-v6e.md#what-stands-behind-a-programs-text) speaks of this target too, with the same limits. No session of this target was ever opened on a chip, and its premises together are shown of none.

#### What was seen
- **The attention's kernel by itself,** on one v6e chip with made-up numbers: every check against a plain attention was right, and every planted fault was seen, the two key heads exchanged and a page of another request among them. Ten of the twelve listed texts ran from their files. The two others ran as the kernel built from its source.
- **Requests apart, by itself:** with one request's numbers none, all others kept every bit. With all others changed, one request kept every bit in the form that only reads. Both were asked of the kernel built from its source, and not of the files.
- **A small Gemma on simulated chips,** with both stores. Plain functions stand there in the place of the pinned kernels, so it speaks for the step around them and not for them.
- **Four of the 16 texts have run,** once each, compiled at another time: heads with the sampler, in a trial server whose words nobody judged. Twice asked, half of its prompts got other words.
- **Two forms of a step did not agree.** In a trial with other programs, a step written out in one text was held beside the form with a program a layer, with the real weights. Most stored numbers differed, and in a few steps a token did. That run had asked for the same bits, so it failed. Rounding alone can move a stored number as far, as a run on another processor showed. That it was rounding is not shown, and cannot be shown any more, since the numbers were not kept. A check by the largest difference clears neither form: it missed two faults that were planted.

#### What nobody has shown
Without these there is no claim.
- **A program with the layers, on a chip,** and so any word of this target.
- That a step repeats bit for bit, and that a request in it keeps every bit when all others change, with ordinary numbers and with numbers that are none. A kernel by itself does not answer that.
- The storing kernel with one request kept and all others changed; with a sick request of one row. The reading texts with a value that is no number before the window, on a chip.
- The pages and the weights read back; a full store; a request that is set aside; a conversation whose window pages are gone.
- **Accuracy.** A rule was set before any answer existed: over the answers to 128 texts a token may lie on the average at most 0.015 under the best one of the authors' code in 32 bits, with two standard errors added, once for all tokens and once for those behind position 1,024. The authors' code in 16 bits has to pass the same, or there is no verdict. The rule took the place of an earlier one, which had refused the authors' own code in 16 bits over answers to pictures; this one lets it pass over the same answers. No answer of this target existed then. The accuracy test that other targets have was not made either. A pass would say that the words are good. That the window's pages are right it would not say: a rehearsal with planted faults showed that. Those are asked by a count in the server's own record.
- The memory that is used under load, and what the host needs.
- No time and no speed is told.

#### How to check it yourself
- The plans, the cut and the wrong slices: `tests/plans/tests/mesh_gemma.rs`; the merged steps: `gemma_joins.rs` and `gemma_declared.rs`.
- The texts: `tests/plans/tests/mesh_gemma_texts.rs`. The proved check over a folder that [tools/tpubuild](../../tools/tpubuild/README.md) makes: `gemma_pinned_texts.rs`, a tool that `cargo test` does not run.
- The small servers: [tests/tpu-sim](../../tests/tpu-sim/README.md).
