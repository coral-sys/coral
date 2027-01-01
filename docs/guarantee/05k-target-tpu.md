### The target `tpu`: Llama 3.1 8B on eight TPU v5e chips

**Not claimed yet of the server that this tree builds: no v5e chip has run it.** What was seen on the chips was seen of earlier builds, which are not in this repository, with the same seven compiled programs that this tree pins. Until a chip has run this tree's server, read this page as what is proved, what is believed, and what nobody has shown.

**In short.**
- *Proved, from what is believed:* what holds of [every served target](05-what-is-claimed.md).
- *Believed here and not on a GPU:* that the text of a program made of several kernels does what its contract says. A step is a chain of calls, about one for each layer; the layers between the first and the last share one program.
- *Not shown:* the list [at the end](#what-nobody-has-shown). No speed is told here.

The same model on v6e chips is the target [`tpu-v6e`](05k-target-tpu-v6e.md), with other programs. What is said there of those programs is not said of these.

#### What a client gets
- 32 requests run at once. One request may have 8,192 tokens, prompt and answer together, where the model itself allows 131,072. All running requests have 262,144 together, 2,048 pages of 128.
- A running request never lacks a page with these plans. A new one can wait for pages.
- **Nothing here promises the same words twice.** The number of neighbours decides the size of a step, and another size runs other programs. Where a request stands in a step changes its numbers a little too.

#### What is believed
The claim says: if ten assumptions hold of a run, what a client got is what the model allows, but for tokens that were computed from a wrong or faulty result. What *wrong* means is said on [the page of `tpu-v6e`](05k-target-tpu-v6e.md#what-is-believed). It is proved that the record of a session on these chips can be written down as a run of which the ten hold, from a few things that are believed (`v5e_session_is_a_run`, [tests/witness/tpu-root](../../tests/witness/tpu-root/README.md)). They are the same as for `tpu-v6e`, and [its page](05k-target-tpu-v6e.md#what-is-believed) has the table and what the theorem does not say. What the seven programs do is among them. That one request's results hang on nothing of another's is an assumption too, as for every kernel of a GPU: *item isolation* ([section 5.2](50-trust.md)).

**The seven texts are the weakest place of this target.**
- What they mean is believed, by reading them and by the runs below. An older form of the emitter wrote them, no proved check has taken them, and there is no chip at hand to judge new ones. The emitter of this tree writes others, and what is said or proved of it is not said of these seven.
- Six of the seven do the work of several kernels. The attention in them is the published kernel of vLLM's TPU project; everything else is our emitter's own.
- **That the attention's kernel keeps the requests of a step apart is part of this trust.** No proof can see a breach inside a kernel. It is compiled with its bounds checks and its wait checks off: that every index stays inside and that no wait is missing is believed by reading.
- That a compiled file is of its text is the word of the tool that built it. Two builds of one text differ in their bytes, so nobody can check it by building again.

**What one chip has and another has not.**
- The rows that pass from one program to the next lie on each chip as that chip's own value. The contracts ask that each is right, rounding aside, and nobody compares whether the eight are alike. If one chip went another way within its rounding, no check would say so.
- The drawn token is one value, stored on eight chips. That the eight are the same is believed. The host reads the first chip's and gives it back to all.

#### What the start checks, and what it does not see
It checks the digests of the library, the texts and the compiled files; the first lines of each text against every launch; the cut over the chips, as for several GPUs; and that the plan's contract is the one that the parts of a program have together. All of that is checked code.

- **No single check catches every wrong cut.** Each wrong cut that was planted is refused by one of three.
- Two chips' shares exchanged in a program's data and in the first lines of its text alike pass all of these and would give wrong words. The check of which chip makes each value refuses them.
- It does not compile, and it does not build the texts anew.
- **A contract asks nothing impossible:** shown by proof, at the last count, of all the contracts that the chips run but two, the heads with the sampler. For those a search found words, which is no proof. The copies from the host are not in the count.
- The list of pinned programs is a constant in plain code. The ranges that a contract declares for its counts are not compared.
- **Rows that nobody has.** In some tables nothing bounds their words. By reading the seven texts, what comes of them goes to places that nobody has.
- **The library.** Not every sentence that we need stands in its interface. Which ones were only measured, and which nobody has shown, stands in [pjrt.md](../../trust/assumptions/std/drivers/pjrt.md). Some variables that it reads are let through, and what it does with them is not known. The version of the machine's own driver is not asked. What else is loaded in the process is looked at twice, as the chips are opened and once the first program is loaded, and not later. That a failed copy to a chip is never taken for a value no test shows.
- **Memory of the chips and of the host** is added up by plain code, and no proof rests on it. The size of a chip is a constant that the library told once.

#### Other limits of this target
- **Small numbers.** These chips turn 16-bit floats smaller than 2^-126 into 0. So a copy passes a program as whole numbers, and the bound for [numbers near zero](50d-non-finite-values.md) is not shown here.
- **The attention's scores** have to lie between -32,768 and 32,768. Beyond that the kernel's rounding can leave no number, and where all scores lie near the lowest 32-bit float it gives weight to places that it should hide. By a calculation from its weights this model stays below 15,000. No start checks it, and the proofs do not ask it.
- **Two requests in one batch token.** That no contract of its plans has that was read, and not proved.
- An error of the library ends the server, since nothing after it is believed.
- It serves on eight chips of one machine and on no other number, one server at a time. `--host-cache-pages` above 0 is refused.

#### What was seen on the chips
- *The words:* of some 25,000 words in the largest run one lay far behind the best one of a plain forward run, and a rule set before the run allows 35. With the weights of two layers exchanged hundreds did.
- **That one word is known, and how it comes is not.** When 32 copies of one prompt ran at once, some of them gave a word 3.293 behind the best one; alone the prompt gave the right word. In the runs in which all other requests were changed the kept one kept every bit; that was not asked with this prompt. In a plain run of the model, adding the eight parts of each sum in another order turned the same word in some copies, and nothing else had been changed. So the order of a sum can do it. That it was the order on the chips was not followed step by step, and which copies get the word changed from try to try. Whether that prompt is among the words that were judged on v6e chips nobody has looked at.
- *Each program by itself,* beside its parts run one after the other: all seven within a limit that was derived before. The inputs were made up and not the real weights, and a row full of numbers that are none was not tried in three of the seven.
- *One step again and again* gave the same bits; no changed bit was planted to see that the run would tell. *One request kept, all others changed:* it kept every bit, in all seven programs. Both were asked with 30 or 32 requests in the step, in the first program of 512 rows with one a row, and not with fewer; six requests were kept, one after the other. The page lists, the lengths and the sampler's settings stayed as they were. Steps filled as the server fills them, many running requests and then a prompt, were not asked.
- *The bytes that a program may not touch* kept every bit in the kernels one by one. No store by a program of several kernels was asked.
- *A second request with the same beginning* used its pages again and got the answer of a fresh server.

#### What nobody has shown
- The server that this tree builds, on a TPU.
- The accuracy test of the whole model that other targets have, and any run longer than some minutes.
- The memory that the chips and the host use while this tree's server loads and serves, and where each weight lies on the chips. An earlier build's weights were read back once.
- A running request that is set aside for want of pages. On simulated chips, with a smaller pool, requests that want more pages than there are had their words; whether one was set aside was not asked.
- Whether a faulty number in a later row of a request spoils an earlier row of the same one. That was asked on v6e chips, of other texts.
- The attention near its limit of 32,768, on a real chip.
- Each planted fault of this tree, asked of this tree.
- Drawn words. No run is known in which the words that were judged had been drawn.
- How much code has to be trusted for this target, in lines.
- Why the first request after a start is slower than the next ones.

**The rows of the trust list that send the reader here.**

| Row | For this target |
| --- | --- |
| `device-runs` | No TPU has run this tree's server. The launches of the runs told of above ended, on eight chips of one machine. |
| `kernel-contracts` | What the seven texts do is believed of them (above). A program is given whole arrays and no address, so no limit of 32 bits on a pointer applies. |
| `graph-faithful-replay` | Nothing to see: this device captures no graph, and each program is launched by itself. |
| `pdl-wait-first` | Nothing to see: no program has the instruction, which is one of NVIDIA's. |

#### How to check it yourself
- The proofs: [verification.md](../verification.md).
- The start, the plans and the wrong cuts: `tests/plans/tests/mesh/main.rs`, `mesh_slices.rs` and `mesh_targets.rs`. The list of the seven texts: `tests/plans/support/mesh_targets.rs`.
- A small server on eight simulated chips: [tests/tpu-sim](../../tests/tpu-sim/README.md).

How a step becomes programs: [compiled steps](../designs/compiled-steps.md).
