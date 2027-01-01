# Serving on a device that runs compiled programs

A GPU is given kernels, with addresses. A TPU is given whole programs, compiled ahead of time, and arrays.
This page says how Coral serves on such a device with the session, the plan verifier and the release claim that it has for GPUs.
The device is a host with eight TPU chips, reached through PJRT, the C interface of Google's library `libtpu`.

To click through the code, start with [the walkthrough](tpu-walkthrough.md).
Read [the three graphs](../architecture.d/10-three-graphs.md) first: G1 is the model, G2 the model as it is cut and rewritten, G3 the execution plan.

**Words used below.** *Proved*: by Verus. *Checked*: verified or tested code refuses the wrong case. *Trusted*: believed, with a file in `trust/assumptions/`. *Open*: nobody has shown it yet.

## The design in six sentences

1. **A compiled program is a kernel.** One unit of a plan is one launch, and one launch is one call of one program on all chips.
2. **The eight chips are one device**, and the plan has eight ranks on it. The cut over the chips stands in G2, where Coral checks it as for several GPUs.
3. **A program is named by the digest of its text**, written in StableHLO, the portable input of the XLA compiler. The text is made from the unit's contract.
4. **Memory stays what the session knows**: ranges of bytes. The backend lays whole arrays over them.
5. **Speed comes from larger units**: several operators are merged into one program, and checked code computes the contract that they have together.
6. **Nothing of the engine is copied for this device.** One backend is new; the session, the claim and the models are the same.

```mermaid
flowchart TD
  G1["G1: the model"] -->|"cut over 8 ranks, a checked certificate"| G2["G2: the model in parts"]
  G2 -->|"planner, checked by the plan verifier"| G3["G3: the plan, one operator a unit"]
  G3 -->|"units merged, checked against the parts' contracts"| M["G3: the plan, one layer or one whole step a unit"]
  M -->|"emitter"| T["StableHLO text, named by its digest"]
  T -->|"compiled ahead of time"| F["compiled file, pinned"]
  M --> S["the session (the same as on GPUs)"]
  S -->|"launch: digest and pointers"| B["backend: arrays over ranges"]
  F --> B
  B --> D["driver over PJRT"] --> C["eight chips"]
```

## Where the code is

| Part | Where | What it does |
| --- | --- | --- |
| Program data | [`plan/schema/src/program.rs`](../../plan/schema/src/program.rs) | what a program takes and gives: slot, type, shape, chip, donated or lent, in place or new |
| Merging of units | [`std/planners/lm/src/merge`](../../std/planners/lm/src/merge/mod.rs) | puts neighbouring units of a plan into one; untrusted |
| Emitter | [`std/lowerings/stablehlo`](../../std/lowerings/stablehlo/README.md) | writes the text of one unit from its contract, and refuses a contract that it does not read exactly |
| Kernels | [`std/kernels/tpu`](../../std/kernels/tpu/README.md) | the contracts of the programs, over eight ranks |
| Build tool | [`tools/tpubuild`](../../tools/tpubuild/README.md) | compiles the texts, and refuses a program that casts or copies a kept array as a whole (small stores of whole numbers apart) |
| Start | [`std/devices/tpu`](../../std/devices/tpu/README.md) | holds files against pins and each program's data against its launch, before a chip is opened |
| Backend | [`std/backends/compiled`](../../std/backends/compiled/README.md) | the device that the session sees: memory, launches, records, ends |
| Driver | [`std/backends/pjrt`](../../std/backends/pjrt/README.md) over [`std/drivers/pjrt`](../../std/drivers/pjrt/README.md) | the calls of the vendor's library |
| Model of the device | [`std/backends/compiled-model`](../../std/backends/compiled-model/README.md) | what such a device is to the claim; proofs alone |
| Applications | [`engines/llama31/tpu`](../../engines/llama31/tpu/README.md); and not served, for tests alone: [`engines/gemma3/tpu`](../../engines/gemma3/tpu/README.md), [`engines/deepseek2/tpu`](../../engines/deepseek2/tpu/README.md), [`engines/deepseek4/tpu`](../../engines/deepseek4/tpu/README.md) | a model on this device |
| Tests without a chip | [`tests/tpu-sim`](../../tests/tpu-sim/README.md) | the whole server on eight simulated chips that evaluate the emitter's own texts |

## 1. A program is a kernel, not a captured graph

A value that a program computes and does not return lies nowhere in memory. A kernel's contract has a word for that: a node of its body without an output. A captured graph has none: it would list launches that nobody made, at addresses that never exist.

So a unit has one launch. The launch names the program by the SHA-256 of its text and lists pointers into the session's memory. The device has no captured graphs and no communicators, and [`EagerBackend`](../../runtime/plugin/src/plugin/eager.rs) makes a whole backend of it.

## 2. The cut over the chips is checked

The certificate of G2 cuts an operator into parts (`Partition`) and copies (`Replicate`), as it does for several GPUs. The plan has one rank for each chip, and all ranks are on the one device.

- **One program computes an operator for all ranks.** Its contract has the eight arrays of a role side by side. A sum or a row of the parts is a node of the same contract.
- **Every array that a program leaves lies on one chip.** What all chips need is eight results, one for each. Only what the host alone writes, such as a table, may be one buffer on all chips.
- **A choice is made once.** The token, or the experts of a row, is chosen in one node and given to all chips as whole numbers. Nobody has to believe that eight chips choose alike. There is one exception: in DeepSeek-V4's step of 1,024 rows the chip that has a row chooses its experts for all chips, by its own copy of the scores, and that this copy has chip 0's bits is believed ([`xla-equal-copies`](../../trust/assumptions/xla-program-contract.md)).
- **Which chip an array is on stands in the program's data and nowhere in the plan.** The start holds it against the contract of every launch. Without that, two chips' weights exchanged would give wrong words in silence.
- **One value may lie on the first chip alone: the token that the step before chose.** The next program gives it to all chips, so it does not go to the host and back. The start takes this form for that token and for a choice of experts, and for nothing else. Whether the text gives the value to all chips it does not see.
- **Beside that token lie seven arrays**, one on each other chip. They may hold tokens of other requests. Checked is that a contract names no other array so. That no result rests on them is believed ([`kernel-declarations`](../../trust/assumptions/kernel-declarations.md)).

**This holds of three of the four models over ranks**: Llama 3.1, Gemma 3 and DeepSeek-V4. DeepSeek-V4 is in the tree for tests alone: its three programs are built and pinned, none of them has run on a chip, and only a build for tests starts it.
**DeepSeek-V2-Lite has another form:** what all chips need is one node, which each chip computes for itself, and equal bits are believed of it ([`xla-equal-copies`](../../trust/assumptions/xla-program-contract.md)). Its pages are dealt to the eight chips, and the one attention over them needs each row as one value.

A plan whose cut lies inside each program would be trusted with the program. Such a target can never be claimed, and the serving root refuses it. [How the split is made and checked](split-over-chips.md) has the detail. Inside a program each chip runs the same text, and `all_reduce` and `all_gather` join the parts. XLA's own partitioner takes no part.

## 3. Larger units

One operator a program is right and slow, since each call costs the host time and a step has hundreds of operators. So units are merged.

| Form of the plan | Who has it |
| --- | --- |
| One operator a unit | test builds |
| One layer a unit | the target [`tpu`](../guarantee/05k-target-tpu.md) |
| A whole step | the target [`tpu-v6e`](../guarantee/05k-target-tpu-v6e.md), for steps in which each row gives a token. A step that reads prompts is one program for all layers and one for the head behind it |

**A merged unit is checked, not believed.** Checked code takes the declared contract of each part and computes the one contract that they have together ([`joined`](../../plan/devices/src/declared/joined.rs)). The plan's contract has to be that one, word for word.

- A value that one part stores and the next one reads is handed on inside the program, and stored only if somebody outside reads it.
- An attention may read a pool in which an earlier part of the same unit has stored this step's rows. Its operand then goes on from the old rows with the program's own values. The check asks that the store writes only free places, and that each row stands where the table has its position. That old rows and new ones together are the rows that the table names is proved over the memory (`lemma_goes_on`, `lemma_joined_goes_on`). Both speak of rows, places and bytes, and not of numbers. Any other read of more than was handed on refuses the unit.
- What stays trusted is one sentence: the program that the target names for these parts does what the joined contract says.

**What nobody sees in a large text.** A whole step has some 4,000 operators, and what passes between them lies in no array that anybody could look at. The start knows the text by its digest and its shape by checked code. It does not see an operator taken for another, a row handed to the wrong layer, two requests mixed, or a part that one chip leaves out.

**A step has two programs of one meaning.** Where every request of a step asks for temperature 0, a program without the sampler takes it. Its contract gives the first of the largest logits, which is what the sampler's contract gives there. One request that draws sends the step to the full program. A note that is wrong costs a refusal and then the full program, never a wrong word.

**A step goes to the smallest plan that holds its rows and its requests.** What does not fit waits for a later step; it is never cut short in silence.

**The store of keys and values** promises the compiler, on v6e, that no two rows go to one place. That this follows from the contract is proved of the store by itself. That a launch hands the store such places is believed (`xla-kept-promise`); for the programs of `tpu-v6e` a proved check, run outside the server, shows it. Where a pinned kernel stores the rows instead, nothing is proved of that.

## 4. Memory: arrays over ranges

The session names memory by ranges of addresses. The library knows arrays. The backend stands between.

1. **The newest array wins.** A byte of a range is the byte of the newest array laid over it, and zero where none was. An array is freed when no byte is its own any more.
2. **A result is in place or new.** *In place*: the array was given for good (donated), comes back in the same range, and all bytes that the contract does not name stay as they were. *New*: the contract names every byte of it, padding too.
3. **A kept array has whole numbers as its elements**: `ui16` for 16-bit floats. The chips turn the smallest 16-bit floats into 0 as they copy them, and whole numbers keep every bit.
4. **An argument is one whole array** with the type, shape, chip and length that the program's data say. Anything else is refused before the call, since the library itself takes a wrong type of the same size without a word.
5. **What only the host has written, the host's copy says.** A step's tables lie in one upload block; the backend cuts a table out and sends it as an array of its own.
6. **Nothing is written into a part of an array on a chip.** The library's call for that does not wait for a running program.

## 5. Launches, ends and faults

- **An array that is given for good is moved into the call**, so no code can name it afterwards.
- **Only the driver's own refusal leaves everything as it was.** An error of a library call may have come after the work began: the device ends, no later end is told, and no byte is read.
- **Ends are told in order.** A call has ended only when every earlier one has ended without an error.
- **A program may be sent before the one that makes its arrays has ended.** The arrays give the order. That the library keeps it is measured and not promised (`pjrt-order`).
- **A call that never comes back ends the process**, by a watch in a thread of its own, as on the GPUs.

## 6. What is checked at the start

Before a chip is opened:

1. The library, the texts and the compiled files are those that the application pins, by their digests.
2. The plan is right: the plan verifier, the cut of G2 and the slice of every weight, as for every device.
3. Every contract of the plan is a declared one, or the join of declared ones.
4. Every program's data fit the contract of every launch that names it: each pointer once, every byte that is read, results in place, whole numbers for copies, the number format, and the chip of each array.
5. A server's plans mean the same array by one place in the memory that they share.
6. The fullest chip has room. Plain code; no proof rests on it.
7. The host has the memory that a load holds at once. Plain code; no proof rests on it. If the free memory cannot be read, the start says so in its log and goes on.

As each program is loaded, the driver asks the library how the program's arrays lie on a chip and how an array from the host lies there, and refuses the program if the two differ.

Each check has planted faults that it has to refuse: [the server's](../../tests/tpu-sim/tests/merged_faults.rs), [the data's](../../std/backends/compiled-fit/tests/fit.rs), and those of the plan verifier.

## 7. What is proved, checked and trusted

| Link | How it is held |
| --- | --- |
| Request to plan, plan to G2, G2 to the model | **Proved**, the same theorem as for every device |
| The plan's contracts are the declared ones | **Checked** at the start, by proved code, for a merged unit too |
| The backend keeps the session's memory, record and ends | **Proved** over the driver's promises |
| The assumptions about the device hold of such a device | **Proved** of the run that the record of a session writes down, from a few things that are believed (`v6e_session_is_a_run`, `v5e_session_is_a_run`) |
| A program's data are those that its text begins with | **Checked** at the start, by proved code |
| The first lines of a text say truly what the program takes and gives | **Trusted**, the word of the emitter |
| The text computes what the contract says | **Trusted**, as a GPU kernel's declaration is. The emitter's proofs cover how a text is built, and the operators that [proofs/README.md](../../std/lowerings/stablehlo/src/proofs/README.md) lists as proved, each by itself. For a text that is given, a proved check covers the whole unit in its bytes, if the pinned kernels do what is believed of them: it writes nowhere but where its contract lets it write, what it only copies is exact, and the facts on whole numbers hold that the contract gives afterwards. Of which row's key or value lies at which of these places, and of the numbers of nearly every step, its yes says nothing. It is run outside the server, and no start makes it. [The page of `tpu-v6e`](../guarantee/05k-target-tpu-v6e.md) says what its yes means and what it leaves open |
| A pinned kernel keeps the requests of a step apart | **Trusted**. No proof sees inside a kernel |
| The compiled file came from that text | **Trusted**, the word of the build tool. Two builds of one text differ in their bytes |
| The library and the chips do what the calls say | **Trusted**, each sentence marked as promised by the interface, measured, or not shown |

What is believed is written in [pjrt.md](../../trust/assumptions/std/drivers/pjrt.md) and [xla-program-contract.md](../../trust/assumptions/xla-program-contract.md). The binding of the library has nothing to prove.

**The claim** is the one of every target ([what is claimed](../guarantee/README.md#what-is-claimed)): if the device and the host did what the log says, and each program kept to its contract, then every word that a client got is one that the model allows for that client's own prompt. Two targets on this device are on the served list, both of Llama 3.1 8B. Neither is claimed yet of the server that this tree builds, since no TPU has run it; that stands first on the page of each.

## 8. What would overturn this design

- A byte of a kept whole-number array that a program did not write and that comes back changed. Where it was asked of the programs of the targets in this tree, none was seen. That a kernel writes the right request's numbers where it does write is another question, and is trusted (section 7).
- Copies of one value that differ between chips after an `all_reduce`. None was seen where it was asked; inside the large programs nobody compares them.
- A whole step in one program that stays slower than a program a layer.

## 9. Open

- **How a pinned kernel is tested.** By itself against a plain form, and inside its merged program: that has to make one step again and again, and once more with all other requests changed. Right words alone would not show one request's numbers in another's answer. Not every kernel in this tree has had that.
- **The second program of a prompt's step.** The rows that give a token are other items than the step's rows, and no rule joins a part over other items. So a step with more rows than requests stays two programs.
- **What a whole step makes coarser.** A number that is none, in any layer, loses the row in all layers, and with it the later rows of the same request in that step. That no other request of the step is touched is believed, as of every kernel (item isolation, [section 5.2](../guarantee/50-trust.md)). A request that goes on from a kept page with that row in it loses its words too.
- **The proof that a text computes what its contract says,** rounding and all.
- **Not every planted fault of the shared crates** has been asked of this tree, and some checked crates have none.
- Not covered: more than eight chips, several hosts, pages kept in the host's memory, a machine that is taken away while it serves.

---

## Appendix. Details for those who change the code

**Element types.** Each byte has one element type, the same in every program of a plan, and the backend compares types for equality. It is a whole-number type if a program copies from it or to it, or gives it back in place. A program casts what it took out of a kept array and never the whole array: XLA would carry out the cast of a whole pool as an operation of its own, with a second pool in memory. `tpubuild` follows each kept array through the compiled program and refuses that.

**Uploads.** An upload has ended when the backend holds its bytes. Sending them belongs to the first call that takes the array, which fails if the copy fails. The weights are the exception: each is sent as its last piece is uploaded, and the load is over only when all have come. So a chip without room refuses the start, by its name and the array's size. That everything is on the chips before the first request is tested, not proved. Proved is that no byte of the memory becomes wrong by sending early.

**Reading back.** A part of an array is read by reading all of it and cutting on the host. So a small read out of a page pool costs the whole pool, and no plan should have one.

**Contracts for this device.** No numbers are passed to a program beside its arrays: counts are in tables. Pointers stand at fixed offsets. The pages of a layer are one array `[pages, positions, 2, heads, length]`: a position's keys, then its values. DeepSeek-V2-Lite keeps one row of 640 numbers a position instead: a latent, 512, the turned part of its key, 64, and 64 that are left free. DeepSeek-V4 has stores of its own.

**Two programs with one text** would have one name. So a text begins with its own data, in comments that the compiler does not see, and two that differ only in where their arrays lie have two digests.

**Pinned calls.** The attention of Llama 3.1, of Gemma 3's text and, under a table of ours, of its steps with a picture is the published kernel of vLLM's TPU project, turned into one StableHLO function and included byte for byte, with its digest ([`std/lowerings/stablehlo/calls`](../../std/lowerings/stablehlo/calls)). One form reads the pages, and the other also stores the step's rows in them. That other form writes the pages with its bounds checks off, and that it writes nowhere else is believed ([trust](../../trust/assumptions/xla-program-contract.md)). DeepSeek-V2-Lite's attention over dealt pages is a kernel of our own, and no list of believed kernels has it ([its page](../guarantee/05k-target-tpu-deepseek2.md)). DeepSeek-V4's is written by our emitter in plain operations, with no kernel. Its experts are a kernel of our own; no chip has run its texts, and no list of believed kernels has them.

**The sigmoid** is written as `1 / (1 + exp(-x))`, since the v5e chips' own operation is far off where a gate is nearly shut.

**Limits.** A library call has 60 s beyond its own wait, and 60 s more before the process ends. A step that is late but comes back is not told of.

**What a merged unit changes in the claim.** A result that the model does not allow takes the later words of its own request out of the claim. In a merged unit it takes everything with it that its row made in that unit, also keys and values that were stored before it. Another request loses words by it only if it goes on from a kept page with that row in it. A number that is rounded is such a result only by a measure that refuses it: the server's own takes every finite one, if the result has the right length ([wrong numbers](../guarantee/05i-wrong-numbers.md)).

**A merged step through a sliding window** is taken under the same rule. Each attention goes on from the rows stored before the step, from the first one that its window reaches, with the step's own rows. A step that may have more rows than the window is refused by name, unless a word of the host's tables says how many of the rows that it reads were there before the step, as in DeepSeek-V4's plans. A page that leaves the window with a step is given to nobody before that step has ended. Where a model has window layers alone, a result that the model does not allow takes more later words of its request out of the claim than a program a layer would.

**A whole step in one program** reads pages that it has just written. Its contract reads them as they were before the program, and takes the step's own rows from the program's values. Both are the same only if no row writes a position that another request still reads as an old one. The contract of a store asks this, and the session shows it for each step.
