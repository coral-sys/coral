## What is claimed

This section is the one informal statement of the claim; other documents
link here instead of restating it.

**The one theorem to read first is `theorem_served`** (`runtime/serving/src/claim.rs`). It speaks of a running session and of a
client whose stream was read. The release claim holds of what the session did (`claimed`), its record tells every token that went
out, and what this client read is its answer (`answered`). It asks only what the session's own calls ensure; the assumptions about devices,
host and kernels stand in what it concludes, by name. The two statements below say in words what `answered` says of values. For our own server, which never
holds the session and a stream together, `RunningSession::answers` says the same of every client
([what is delivered to a client](05j-what-is-delivered-to-a-client.md)).

A *token* is the piece of text that a model reads or writes at once, often a part of a written word. A *word* is a
number in memory, such as an error word. A *record* is one plan invocation as the proof describes it (`PlanInvocation`).
What a client was *told* is its client output (`ClientOutput`): its tokens, in order, and whether the decode rule ended its request.

Coral runs the reference model graph or an optimized graph whose operators are split or regrouped by
laws proved for exact numbers. The reference graph is written by hand after the program that the model's authors published, and that it is their model is
trusted (row REF of [what is trusted](50-trust.md)). **Where it has another formula than theirs, the claim speaks of the graph's formula and not of
theirs.** DeepSeek-V4's graph has that of vLLM 0.34.0's kernels for an H100 in five places, which that row names. An untrusted planner proposes the execution plan. The verified plan verifier
checks the plan against the model and checks that its kernel contracts come from the served library.

**First, for any admissible result relation. Anyone can choose a relation that says which results of an
operator are acceptable, before or after the run. The predicate `fits` requires
four conditions** ("The claim holds for every measure" below). **If every kernel of the run gave results that this relation accepts, then
each token that a client was told, with no missing or non-finite number behind it, was picked from the scores of one evaluation of this graph, on the client's
own prompt, the tokens before it and the model's weights, in which every result is acceptable by this relation for the values that it was computed from.**
Of an operator that a kernel rounds the relation can ask the exact result, a result within a tolerance, or what somebody proves of a
kernel later (`contract_right`). So the claim names no bound for how far a result may be from the exact one. Nor does one wrong result end it. **A finite
number that the relation refuses takes the claim by it from the tokens computed from that number, and from no others, as long as every call of the run
kept to its bytes, left its integer facts and copied exactly.** The kernel tests use one such relation, and
in this section a *wrong* number is one that the relation taken refuses. A failed memory, integer or copy assumption takes the value claim
from the whole run, as when a copy stores a wrong number. An *item* is one place along the first coordinate of a call, such as one batch token. It has a numerical fault if
an input is missing or non-finite or a stored result is non-finite. It is a *miss* if it has no fault, its stored copies
of one input agree, and a result still has the wrong length, is not what was stored, or is refused by the chosen relation. A kernel can overflow inside while it computes one
request's item, and store a wrong finite number. The claim then says nothing about the
values of the tokens computed from that item: most often every later token of that request,
and the tokens of a request that shares that token as a prefix. Every other token keeps the
claim. What a token behind a wrong number of a kernel that rounds still keeps is the second statement, below.
The server does not see such a number, and nothing marks the tokens it reached.
"What a wrong number costs" below says this exactly, with the failures that still take the
claim from the whole run. "An overflow hidden in a kernel" says which kernels can do this
and what is known about each served model. A kernel can also store a wrong finite number
without any overflow, where the terms of a sum cancel ("Cancellation can make a correct
kernel miss" and "The allowance of attention goes with its inputs", below).

**Second, a corollary on token provenance, with no assumption on how right a kernel is. Take any token emitted to a client with no missing or non-finite number and no wrong choice behind it. Each number on the way to it from the prompt and the weights, but for choices and for what the server computes on the host, is the exact one, or one that a kernel of this
run computed from exactly the numbers that the graph gives that step.** This is the first statement, for the relation that accepts
just these results. It is no definition of a right answer: a kernel that returns all zeros satisfies it, also one that should only move numbers, such as the
lookup of a token's row. "Computed from" says which numbers stood in the call's input places when it began. What a call loaded no host sees, and nothing says that it used them all. So for no number behind the token did the server hand
the call a wrong page, another request's row or another step in place of what the graph reads there, unless that had the very values of the
right one, or the call gave a number that is exact or that a call on the right values gave too. **This says what each item of a call was
handed, not what its kernel took.** One call serves the items of many requests, and the bytes that it may load are those of all of them
together (`event_ok`). A kernel that by itself takes a neighbour's item of the same call keeps to its bytes, and this statement accepts its
number. That a kernel keeps the items of one call apart is one named condition, item isolation ([section 5.2](50-trust.md)): wherever it gives
results for an item, it may give the same ones whatever finite numbers the other items hold, at the same lengths, page tables and addresses
(`lemma_given_is_the_items_own`). It is trusted, not proved, and no server asks whether a kernel was tested for it.
Whether a kernel gives any result for the item may hang on the others: then the item faults, and the claim says nothing of a token that was computed from it. Where
that reaches the scores of a token the request ends with an error ([section 50](50d-non-finite-values.md)); before that nothing marks it
([wrong numbers](05i-wrong-numbers.md)). The condition does not say that a result is right, nor that an item does not fail beside others.
Under it, each number that a kernel computed on the way to such a token is one that the kernel could have given whatever other finite numbers
the other items of its call held, at the same lengths, page tables and addresses, unless it would have given nothing then (`lemma_each_number_alone`). Without it the first statement still holds, and a number taken from a neighbour is one like any
other: the relation accepts it or refuses it. Section 5.2 says in full what the condition leaves out. The two that matter most: what a launch may read and no
input of the contract names, such as what stood in a scratch buffer; and, where a kernel sorts the items of a call by expert, an item's number when other items
choose other experts. A target's own page says whether it serves such a kernel. Some kernels do several steps in one call and store the last result
alone. A number that a kernel has only inside itself, or that it leaves out for an item, is a witness in the proof and nothing more: nothing ties it to the call's inputs or to what the call
stored. Which bytes a call stored is a fact of the run too that no host sees. The statement is of the run as it was: of the numbers that the kernel
really had, and of the bytes that it really stored.

Both are proved of a running session, under conditions on the devices, the host and the kernels ("What the claim rests on" below). By both, a result of another
length, or stored copies that differ, leaves a token out too. A kernel that skips writing an output that it should compute leaves there what stood in memory before, such as another request's
numbers. By the second statement, choices aside, such a number is computed by nobody, and it leaves the token out unless it is the exact one or another call computed it from
the right values. By the first, and for a choice by both, it is a number like any other: the relation accepts it or refuses it. Nothing marks the tokens that are left out.

**Main serves these targets and no other.** Each has a page of its own, `05k-target-<name>.md` in this folder: its
step plans and sizes, and what was seen for it on a card.

- `mi210`: Llama 3.1 8B on one MI210, or on two of one node, in a server that tries draft tokens from each request's own text; no draft token becomes a token of an answer unless the model itself gives it. Test builds without draft tokens passed its accuracy test on one and on two with up to 32 texts at once
- `mi210-drafter`: the same model on two MI210s of one node, and on no other number, in a server that tries draft tokens from each request's own text and else from a small network by Nebius that is trained for this model; no draft token becomes a token of an answer unless the model itself gives it. What it gains, and what it costs a client that asks at once, is measured on [its page](05k-target-mi210-drafter.md).
- `mi210-gemma3`: the text part of Gemma 3 27B on two MI210s of one node, and on no other number, in a server that tries draft tokens from each request's own text, as `mi210` does. Test builds without draft tokens passed the accuracy test, in a form with one store of pages, which is served no more, and in the form with two
- `mi210-gemma3-pictures`: Gemma 3 27B, text and pictures, on two MI210s of one node, and on no other number, in a server that tries draft tokens as `mi210-gemma3` does, but in no step that reads a picture; an earlier test build without them passed the accuracy test with pictures, all drawn at the size that the model reads; its text alone was not scored
- `h100`: Llama 3.1 8B on one H100; it passed its accuracy test with up to 32 texts at once and missed it with one
- `tpu`: Llama 3.1 8B on eight TPU v5e chips of one machine, and on no other number. **Not claimed yet: no v5e chip has run the server that this tree builds.** All of its programs but the attention in them are texts of our own emitter, each of several kernels; no accuracy test of the whole model was made ([its page](05k-target-tpu.md))
- `tpu-v6e`: the same model on eight TPU v6e chips of one machine, and on no other number, for up to 256 requests at once, with two steps under way, in which the published attention kernel also writes the pages in three of 26 programs. **Not claimed yet: no TPU has run the server that this tree builds.** No accuracy test of the whole model was made ([its page](05k-target-tpu-v6e.md))
- `h100-deepseek-v2`: DeepSeek-V2-Lite on one H100, in a server that tries draft tokens from each request's own text and from the answers of all requests, else as `mi210` does, so what an answer says is the model's own and its time may tell what another request was told; without draft tokens it passed its accuracy test with up to 32 texts at once, which had stopped itself once
- `h100-deepseek-v2-drafter`: the same model on one H100, in a server that tries draft tokens from each request's own text and else from a small network by Momorami that is trained for this model; no draft token becomes a token of an answer unless the model itself gives it. What it gains, and which build that was measured with, is on [its page](05k-target-h100-deepseek-v2-drafter.md)
- `h100-qwen36-fp8`: the text part of Qwen3.6-35B-A3B from its authors' checkpoint in 8-bit floats (FP8) on one H100; test builds passed its accuracy test, this server was never timed, and it relies on something that NVIDIA does not promise (Hypothesis U, [what is trusted](50-trust.md))
- `h100-qwen36-fp8-mtp`: the text part of Qwen3.6-35B-A3B from its authors' checkpoint in 8-bit floats (FP8) on one H100, in a server with speculative decoding; no draft token becomes a token of an answer unless the model itself gives it. A test build passed its accuracy test on an H100. Beside vLLM 0.34.0, with users that never pause, its first token comes far later from 8 users on, and its whole answer sooner at every number of users, by two starts ([its page](05k-target-h100-qwen36-fp8-mtp.md)). It relies on something that NVIDIA does not promise (Hypothesis U, [what is trusted](50-trust.md))
- `h100-deepseek4-drafts`: DeepSeek-V4-Flash on four H100s, with speculative decoding by its own drafter; the whole answers of an early test build were scored beside vLLM's and are not shown to be as accurate, nor to be less, those of main's server of 30 December 2026 passed their rule; single tokens of test builds were compared with vLLM's, and so were those of main's own server in its two starts there. On recorded coding sessions of users who never pause main's server of 30 December 2026 was held against vLLM 0.34.0: a token came 3 % later at 3 users, the whole answer and the first token sooner at every number of users; vLLM's side is one saved start of the day before, on another machine ([its page](05k-target-h100-deepseek4-drafts.md))

One more target for Qwen3.6-35B-A3B on one H100 was served and is not since 29 December 2026: `h100-qwen36`, with its 16-bit weights. A test stopped the card in units of the model's recurrent layers; the driver's call for many copies did that, and no server makes it on CUDA any more ([what is trusted](50-trust.md)).
Its units have been asked on an H100 since, on the code of that evening, and came out clean; the words of its answers are still to be scored. Its page says it in full.

`coral serve` opens a GPU directly when neither `CORAL_GPU_LEASE` nor `SLURM_JOB_ID` is set
(unless `CORAL_REQUIRE_GPU_LEASE=1` is set); inside a Slurm job (`SLURM_JOB_ID` set),
`CORAL_GPU_LEASE` must equal `SLURM_JOB_ID`. Coral does not prove or enforce that nobody else
uses the GPU. A TPU has no such lease: the vendor's library lets one process have the chips. It starts the running session
(`ExecutionState`, through `coral-runtime-serving`) and serves it over HTTP. What it gives out rests on what is proved of a running session (`release_claim`, below), and so on what
that statement assumes ("What the claim rests on"): that the devices, the driver and the host
did what was submitted, and that each kernel kept to its bytes, left its integer facts and
copied exactly. The claim about a token's values asks besides that every result that the token
was computed from is right. It rests as well on the
plain code that this section names (the frontend, the serving loop, the target), which is
tested, not proved. That a request is answered is not claimed. How good the answers
are is not claimed either.
Whether the whole model was compared with a reference of higher precision, and whether it passed, is on its target's
page. The H100's attention is taken to be right only up to the scaled score that the target's page names, which
nothing checks at the start ([section 50](50b-what-k-says.md)).

A step plan runs as one captured graph a GPU, or launch by launch where it is not captured. All step plans of every served
target are captured, but for the one that makes a picture's tokens ([its target](05k-target-mi210-gemma3-pictures.md)), and those of the targets `tpu` and `tpu-v6e`, whose device captures none. The server asks no list of plans: each captured graph is read back and held to the plan, call by call, by a proved check (of a call into the vendor's library its place and its kind, and not its operands), and that a card
runs such a graph as its calls one at a time is trusted (assumption `graph-faithful-replay`), with one comparison on each card and number of GPUs as its evidence.
A target says on which numbers of GPUs it serves, and any other number is refused. Its plans, its pages and its longest request are on its page. A request waits in one line, for a request slot, and no number says how many may wait: the server takes in what its connections (5,120 at most, some of them kept free) and 2 GiB for bodies and prompts hold, of any model, and tells a further one at once to try again. One that waits is told so too where the next slot would go to a request that came more than 300 seconds after it; time alone refuses nobody. The H100's startup takes one build of
NVIDIA's driver, 580.196.07, and refuses every other, unless its operator gives `--allow-untested-driver`: **for a server on a driver that is not on the list nothing on these pages is claimed** ([how it starts and what it says](../../server/devices/h100/UNTESTED-DRIVER.md)). The TPU's takes one build of Google's library, libtpu 0.0.55, refuses every other, and has no such option. Every unit of these plans that a GPU or the TPU runs is held, as the server starts, to the target's own declaration of its kernel (below), and the verified startup refuses a plan with a unit that is not what the declaration gives. The operators that a
plan may name are one list for each serving root: the dense models' (`coral_op_dense::operators`), for FP8 weights the same with one more in front, and DeepSeek-V4's own. The lists also hold operators of models that are not served: a
place in a list serves nothing by itself, since a kernel of the target has to be declared to compute the operator,
and a plan that names it has to pass the verified startup. No target serves a block
diffusion model. `coral serve` refuses a target while it has a stand-in (code in place of a
verified piece) or a premise row that holds it is open. It refuses every build made
for tests too, such as one with a recorder or a fake around the devices.
A decode rule from outside this repository is refused only for engine-wide open items and any open
items its own target lists; the server cannot check that an external target's list is complete.

**What each kernel does is declared, and that the declaration is right is trusted.** A kernel's declaration says which code it is, what each of
its arguments is, which bytes each launch reads and writes, which whole-number facts it needs and leaves, what it computes from what, and for which sizes all of this is said. A plan
only names a kernel and offers buffers. When a server starts, checked code asks of each unit of each plan that it is what the target's own declaration of its kernel
gives at the places that the plan offers: the code, the launches and their order, each argument in its slot, the sizes, the number formats and the ranks (`all_declared`,
[what the plan verifier checks](05d-what-the-plan-verifier-checks.md)). That these places are the right ones, this request's
pages and this layer's weights, is what the plan verifier's other rules ask from the graph. A copy and work of the host have checks and proofs of their own. No flag of a server lets another unit in.

**No server asks whether a kernel was ever run.** That the kernel keeps to the bytes of its declaration, leaves the whole-number facts that it states and copies
exactly is trusted for every size that the declaration allows, also for those that nobody tried. That the numbers it computes are as its operators say is expected, for ordinary numbers, and no premise
states it ([wrong numbers](05i-wrong-numbers.md)). A test on a card can show that a kernel is wrong. That some tests passed says nothing of the calls that nobody made, so no part of this claim rests on one
([how a kernel can be tested](50c-how-k-is-tested.md)).

**What stays fixed.** The specification (sections 2, 3 and 4.1 to 4.4) defines
a correct answer without reference to any engine. It is the target the engine
is proved against.
