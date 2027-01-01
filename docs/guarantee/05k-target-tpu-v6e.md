### The target `tpu-v6e`: Llama 3.1 8B on eight TPU v6e chips

**Not claimed yet of the server that this tree builds: no TPU has run it.** An earlier build, which is not in this repository, started on eight v6e chips and answered seven short prompts. Every other word that was judged came from a build before that one, with the same 26 compiled programs and the same calls to the library. This tree pins those 26 programs too, and it is proved and tested in the same way. Until a TPU has run its server, read this page as what is proved, what is believed, and what nobody has shown.

**In short.**
- *Proved, from what is believed:* what holds of [every served target](05-what-is-claimed.md), but for what [is not claimed](05g-what-is-not-claimed.md) of a server that takes tokens on the device.
- *Believed here and not on a GPU:* that the text of a large program does what its contract says. One program does the work of a whole step when every row gives a token, and two do it when a step reads prompts. On the GPUs most kernels are programs that others wrote and use, and each does one thing.
- *Not shown:* the list [at the end](#what-nobody-has-shown). No speed is told here.

#### What a client gets
- A request may have 131,072 tokens, prompt and answer together, and 256 requests run at once. All running requests together have 1,638,400 tokens, 6,400 pages of 256.
- A request beyond the 256 waits in a line, however long that takes. It is told to try again only if the next place would go to one that came more than 300 seconds after it. A server that has no room for more requests refuses a new one at once.
- If no page is free, the request that arrived last gives its pages back and goes on later. The words that it has got stay; those after them may differ within rounding, since steps of another size compute them.
- Short prompts are read before long ones, and a request that has waited 2 seconds before all others. While more than 256 wait, the one goes first of whose prompt the most is still kept. This order is the server loop's alone: no proof speaks of it. It changes who waits, and not what an answer may be.
- **Nothing here promises the same words twice, also not with a seed.** The number of neighbours decides the size of a step, and another size runs another program. Where a request stands in a step changes its numbers a little too.

#### What is believed
The claim says: if ten assumptions hold of a run, what a client got is what the model allows, but for tokens that were computed from a wrong or faulty result. *Wrong* is what the measure that one takes refuses ([wrong numbers](05i-wrong-numbers.md)). The server's own measure takes every finite number of a result that is rounded, if the result has the right length, so by it alone two rows exchanged in such a result are not wrong. For this target the ten need not be assumed. It is proved that the record of a session can be written down as such a run, **if the following holds** (`v6e_session_is_a_run`, [tests/witness/tpu-root](../../tests/witness/tpu-root/README.md)). After a panic that lost the session's state nothing is said.

| Believed | Row |
| --- | --- |
| A program changes nothing but what its contract names, and leaves the facts about whole numbers that it promises | `xla-program-contract`, `xla-untouched-bytes` |
| It hands whole numbers on exactly, where the start has checked the copy | `xla-copies-exact` |
| It takes and gives the arrays that its data name | `xla-program-kinds`, `xla-program-data` |
| What it gives depends on no byte that its contract does not name, with one exception for the attention (below) | `xla-reads-what-is-named` |
| What all chips compute alike has the same bits on each: a sum over the chips above all | `xla-equal-copies` |
| The library told of each end that the record knows, and an end that it told is one | `observe-done`, `pjrt-done` |
| A program waits for those that make its arrays, and for those that still use an array which it takes for good. The library's interface does not say it; it was measured | `pjrt-order` |
| What the host reads out of a slot is what was last put there, and its work ran as noted | `record-op`, `run-host`, `runtime/submission` |
| Each call to the library does what our binding says of it | [`std/drivers/pjrt`](../../trust/assumptions/std/drivers/pjrt.md) |

**What the theorem does not say.**
- That a program's numbers are right. That is believed of its text (`xla-emitted-text`). The claim has no bound for how far a rounded number may be off.
- Which values a program computed inside.
- **Anything of the tokens behind a wrong result in a step of 32 to 256 rows.** One program does such a step whole, and what it computes for a row counts as one: if the measure refuses a result of it, the choice of the token included, nothing is said of any later token of that request, nor of any token of another request that goes on from a kept page with that row in it. In larger steps the head is a program of its own, and a wrong choice there takes one token; a wrong result in the program of the layers costs the same as in a small step ([what a miss takes](05i-wrong-numbers.md)).
- Anything of the one or two steps that the host has not read yet, or of what a chip did after a fault. An error of the library ends the server.
- That some session has all of the premises together. They are shown true together of one run that is written down, and of no session.

#### What stands behind a program's text
There are 26 texts. Eight are a whole step, for 32, 64, 128 and 256 rows. Six hold all layers of a step that reads prompts, of 512, 1,024 or 2,048 rows. Twelve are heads, which choose the tokens. Each program that chooses tokens is there twice, with the sampler and without it, for steps in which nobody draws. That both find the first of the largest logits is believed of the text.

**What the start checks.** It holds the digest of every text and every compiled file against its pin. It holds the first lines of each text, which say what arrays the program takes and gives and on which chip each lies, against the contract of every launch. It computes the one contract that the parts of a program have together, and that has to be the plan's. It does not compile, and it does not build the texts anew.

**What the start does not see:** an operator taken for another, a row handed to the wrong layer, two requests mixed, a part that one chip leaves out, or a stored row that never reaches its attention. No single check catches every wrong cut over the chips either.

**What a proved check says of these texts.** A check that is itself proved takes a text only if it is the printed form of a program that meets its contract (`check_text`, [std/lowerings/stablehlo](../../std/lowerings/stablehlo/README.md)). It took all 26. Read its yes with these limits:
- It is run outside the server, and that it was run is the word of the tool that runs it.
- It holds if the plan's tables of operators and number formats mean what they are believed to mean, and for launches whose arrays lie where the plan says and whose facts on whole numbers hold. Those facts are checked elsewhere, and not by this check.
- Of a row that has a number that is none among its inputs it says nothing. Nor does it say what a program does with bytes that it is handed and its contract does not read, such as rows past the live ones.
- **Of the program's bytes it says three things, for every step:** it writes nowhere but where its contract lets it write, what it only copies is exact, and the facts on whole numbers hold that the contract gives afterwards. **It does not say which row's key or value lies at which of these places, nor which token was chosen.** That belongs to the half about the other numbers, of which the next point speaks, so for nearly every step it is believed. That one request's results hang on nothing of another's was never taken from this check. It is an assumption, here as for every kernel of a GPU: *item isolation* ([section 5.2](50-trust.md); assumptions `kernel-contracts` and `xla-reads-what-is-named`), and what was asked of it on chips is told further down.
- **Of the other numbers of nearly every step it says nothing, whatever the weights are.** It speaks there of runs that leave each exact number in the bytes of its result. Two bytes tell at most 65,536 numbers apart, and a step of several rows stores more. So that a step computes the contract's numbers, in exact arithmetic too, is believed of these texts, and how near they come is tested.
- Tested, and no part of what it promises: it refused texts of these programs with one constant changed, and programs that draw without the bounds of their settings.
- Of a drawn token it says, where it speaks of the numbers at all, that the request's settings allow it, if a 32-bit float is read as its format is, and but for a temperature above 0 and below 2^-126. The server reads a temperature below 0.00001 as 0, and no session takes a request with such a one.
- It rests on what is believed of the ten pinned attention kernels that the texts call.
- That the whole text means, over exact numbers, what the program means that it was printed from is proved line by line and put together by reading.

A theorem goes one step further: if the check took every text of a session, if each file was compiled from its text, if the chips did what the lines say, if the pinned kernels do what is believed of them, and if the data name the kinds of arrays that each file takes, then it is concluded, and not believed, that each program keeps to its contract in what it does with bytes: it writes nowhere but where its contract lets it write, what it only copies is exact, and the facts on whole numbers hold that the contract gives afterwards (`v6e_session_by_its_texts`). Still believed are which row's key or value lies at which of these places, and that its results hang on no byte but those that the contract names (`xla-reads-what-is-named`). Of the other numbers it concludes nothing. What it concludes of the session asks besides that the library told of each end and that a slot gave back what was put there. No server carries the check or the theorem, and all of its premises together are shown of no session.

**That a compiled file is of its text** is the word of the tool that built it (`xla-file-of-text`). Two builds of one text differ in their bytes, so nobody can check it by building again.

#### The attention
It is the published kernel of vLLM's TPU project, with block sizes of our choice. Everything else is written by our emitter.
- **That it keeps the requests of a step apart is trust.** No proof can see a breach inside a kernel. A script follows its loads, stores and waits for a buffer that is used again too early and finds none. The script reads the kernel's source, and no chip.
- **That it stays within the fast memory which it declares** is believed. By the compiler's plan nothing else lies there; on a chip this was asked of small programs alone.
- **It is compiled with its bounds checks and its wait checks off,** so neither an index outside a buffer nor a missing wait is refused. That every index stays inside and that no wait is missing is believed by reading. For the indices it rests on facts about the page lists, the lengths and the first rows, which checked code holds of every step before its launch. What keeps a request in its own pages is one of them, its length.
- **In three programs it also writes the keys and values**, those for prompts of at most 32 requests. Believed is that it writes each row at the place that the tables name and nothing else. That each answer is then right needs one fact more, that no row's place is one that a request had before the step. Checked code holds this too; without it another request's answer can be wrong though the pool is right.
- **In the other eleven programs with layers our own text stores them,** and promises the compiler that no two rows go to one place. That the promise follows from the contract is proved of the store by itself (`xla-kept-promise`).
- **The exception:** a number that is none, or an infinity, in a later row of a prompt can make an earlier row of the same prompt, in the same block of 256 rows, no number. That it is never another finite number, and that within the step it never touches another request's answer, is believed; every run that was asked agreed. What such a row stores may be no number, and a later request with the same beginning that goes on from that page reads it.
- **Scores have to lie between -32,768 and 32,768.** Beyond that the kernel's rounding can leave no number, and where all scores lie near the lowest 32-bit float it gives weight to places that it should hide. By a calculation from its weights this model stays below 15,000. No start checks it, and the proofs do not ask it.

#### A token that stays on the chips
Two steps are under way at once, so a step may take the token of the step before where the chips keep it.
- That no answer gets another one's token is proved over the contracts. That the text does what its contract says is believed, and tested.
- The program does not check the number of the kept entry. That it is right rests on the table, which checked code writes.
- Beside the kept tokens lie seven arrays, one on each other chip, which may hold tokens of other requests. Each chip reads its own and puts 0 in its place. That no result rests on them is believed. So the sentence on isolation says less for this target: it would not refuse a text that takes a number from there.
- A step of fewer than 256 rows gives the older kept tokens back unchanged. That is believed of the text. No row goes on from an older one: the session refuses it.
- A drawn token is one value, stored on eight chips. That the eight are the same is believed. In the texts it is computed once, and the host and the next step read the same array; what the compiler makes of that is believed.

#### Other limits of this target
- **Small numbers.** These chips turn 16-bit floats smaller than 2^-126 into 0. So a copy passes a program as whole numbers, two such logits count as equal, and the bound for [numbers near zero](50d-non-finite-values.md) is not shown here.
- **Sums over the chips are added in 16 bits.** The contract asks for no less rounding than that.
- **Rows that nobody has.** In some tables nothing bounds their words. What each text does with such a word was read by people, and a test holds the list.
- **Contracts that ask nothing impossible.** Most are shown by proof to be possible. For the others, which promise whole numbers, a search found an example, which is no proof. The ranges that a contract declares for its counts are not compared.
- **The chips' memory.** The start adds up each chip and refuses the fullest one by its bytes. That is plain code, and the size of a chip is a constant that the library told once.
- **The host's memory.** The start asks whether the load fits. That is plain code, and what the server itself needs was reckoned from other runs.
- **The library.** Its bytes are pinned. Which further variables it reads, and the version of the machine's own driver, are not asked. What else is loaded in the process is looked at twice, as the chips are opened and once the first program is loaded, and not later. That it lays an array in the order that the programs expect is compared as a program is loaded, by tested code. That a failed copy to a chip is never taken for a value no test shows.
- **The list of pinned programs** is a constant in plain code.
- **Two requests in one batch token.** That no contract of its plans has that was read, and not proved.
- **Options.** More than two steps under way, `--running-tokens` and `--prefix-cache off` have never been run on these chips. `--host-cache-pages` is refused.
- It serves on eight chips of one machine and on no other number, one server at a time.

#### What was seen on the chips
All of this was seen with the 26 compiled programs, by themselves or in an earlier build of the server.
- *One step again and again* gave the same bits, and the same token on all eight chips.
- *One request kept, all others changed:* no token and no stored row of the kept one moved, in any program. The others held ordinary numbers.
- *Other valid tokens in the seven arrays* that stand beside the kept ones: no result moved, in each of the 14 programs that read them.
- *The attention alone,* on one chip: with the others full of faulty numbers the request that was watched kept every bit. Each request was read to its last place and, but for one of 131,072 tokens, whose list ends there, not one further.
- *The store:* each new row was written and every other place kept its bits. In whole programs which place a row went to was asked of the last row of each request.
- *Words:* none of those judged lay far behind the best one of a plain forward run, all 26 programs among them, with prompts of up to 30,000 tokens and a few of up to 127,000. Most prompts were short.
- In each of these runs planted faults were asked as well. Two were not seen at first: a wrong place in a table that three programs do not read, and a page list read wrongly for a long request, which shows in few words. The rule that judges all other words refuses the second; it was applied to it only after the run.

#### What nobody has shown
- The server that this tree builds, on a TPU. The earlier build answered seven short prompts, and a second start of it was cut off when the machine went away. Why it went away is not known.
- The accuracy test of the whole model that other targets have.
- Drawn words, and requests that draw beside requests that do not. The drawing programs were asked with one word to choose from.
- Many requests at once, each with a code of its own, and no code in another's answer.
- A run made for a full pool, and that pages which were given back and filled again show no other request's numbers.
- The weights read back from the chips.
- What lies on the eight chips between the two programs of a step. If one chip went another way within its rounding, no check would say so.
- A whole step beside the same step in programs of single operators.
- A whole step in which the other requests hold no numbers, infinities or the largest numbers. In the six programs for the layers alone six or seven places of a request were watched, and not all.
- What the store leaves of the smallest numbers and of numbers that are none, in a program of all layers on eight chips. On one chip, in a part of one program, both became what the product in front had already made of them.
- The attention's numbers for long requests: the derived limit is wide from some thousand tokens on, and says nothing from 65,536 on. The attention inside a whole step, and two faulty numbers in one prompt, were not asked.
- More than a few words behind the largest step for more than 32 requests.
- The most that the host's memory holds while this target loads, and whether two steps under way hold their inner values twice on a chip.
- How much code has to be trusted for this target, in lines.
- Each planted fault of this tree, asked of this tree.
- A call-by-call trial of our binding on v6e chips. It was made on v5e chips.

**The rows of the trust list that send the reader here.**

| Row | For this target |
| --- | --- |
| `device-runs` | No TPU has run this tree's server. Each answer told of above came from launches that ended, in earlier builds with the same 26 programs. Of the start that was cut off it is not known. |
| `kernel-contracts` | What is believed of the 26 texts stands above. The sentence on isolation says less here, since a step may take a token that stayed on the chips. A program is given whole arrays and no address, so no limit of 32 bits on a pointer applies. |
| `graph-faithful-replay` | Nothing to see: this device captures no graph, and each program is launched by itself. |
| `pdl-wait-first` | Nothing to see: no program has the instruction, which is one of NVIDIA's. |

#### How to check it yourself
- The proofs: [verification.md](../verification.md). The theorems named here stand in `tests/witness/tpu-root`.
- The texts: `tests/plans/tests/mesh_rank_texts.rs` makes the 26 texts anew and holds each to its pinned digest. `cargo test` runs that; it writes them out only where `CORAL_MESH_TEXTS` names a folder. `tests/plans/tests/pinned_texts.rs` runs the proved check over them. It is a tool and is not run by `cargo test`: it wants a folder with the texts and their compiled files (`CORAL_PINNED_PROGRAMS`), which [tools/tpubuild](../../tools/tpubuild/README.md) makes.
- The start and its refusals: `tests/plans/tests/mesh_v6e.rs`, and `mesh_slices_v6e.rs` with the wrong cuts.
- A small server on eight simulated chips: [tests/tpu-sim](../../tests/tpu-sim/README.md). None of the 26 compiled programs runs there, and its small model stores and attends by plain operations.

How a step becomes one program: [compiled steps](../designs/compiled-steps.md). The same model on v5e chips: [`tpu`](05k-target-tpu.md).
