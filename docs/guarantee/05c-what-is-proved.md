**What is proved of a running session** is the release claim (`release_claim`,
`core/spec/src/claim.rs`) of what the session did, as its own record has it (`ExecutionState::trace`).
It is proved of the session that a server runs, and nothing is asked of the caller
(`CheckedExecution::serves`, `runtime/session/src/execution_state/theorem.rs`). It holds after the start
and after every call, as long as the session's state is there (a panic inside a call loses it). What it
says of values and of physical safety is about the records that the session has collected.
Beside it `CheckedExecution::serves` says that the weights which the record names are those of the files that
the session was opened from, each file by its pinned SHA-256 (`weights_of_files`). Every call of
`coral-runtime-serving` that may change the session, `close` aside, hands the release claim on, with every token
that went out (`RunningSession::all_claimed`). All of this is said by every measure of an acceptable result
that fits, not by the library's alone (`claimed_by_any`, "The claim holds for every measure" below). What the claim says is under "What the claim in the core
says of a client's tokens", and what one client has of it under "What one client's answer is".

**The end-to-end theorem of a run** says of a run much of what the release claim says of a session.
It says nothing of what a client was told: that is the release claim's alone. Two things that
`CheckedExecution::serves` says come by way of it, neither on a condition: in the release claim, the link to the
reference model; and beside the claim, that the weights are those of the files. The rest does not go
through it. The request table, for one, comes from the session's own record of what it admitted. The
session's proof shows what the core asks of an engine (`shown`, by `theorem_claim`), and the core's own
theorem makes the release claim of it (`theorem_release`).
`coral-runtime-execution` states the theorem of a run as `theorem_e2e`
(`runtime/execution/src/session.rs`). One of its premises, that every operation
stayed in its event (`ops_in_events`), is close to what physical safety
concludes. It is not to be assumed: the session's lemmas prove it from what is
trusted. The theorem has no precondition of its own: each
conclusion is stated under its own set of premises, so a premise that fails
voids only the conclusions that name it. It calls the core theorems, which are
proved in `coral-theorems` with no assumed step. Physical safety and serving
speak of a run read between records: records 0 to k have finished, and a later
one may be half submitted; they are about records 0 to k (`cut(r, k)`), and
for a finished run that is the whole run. Nothing is claimed of the record in
flight, neither that its operations are safe nor that they leave the finished
records' memory alone, until it finishes; a run that stops in its first record
gets no claim. The memories of records 0 to k that the conclusions speak of are
those of the run without the later records. They agree with the real run's on
every byte these operations consult, by ownership (`lemma_cut_op_start`); the
theorem does not state that agreement. `request_dependencies_and_leaves_valid` also speaks of records 0 to k,
with the request table cut there (the requests whose first output step is in the
cut, each with its own steps there). The conclusions:

- **Physical safety.** Every device operation of records 0 to k met its
  integer precondition, read and wrote only defined index words, stayed inside
  its plan's buffers, left other memory alone, and no two conflicting accesses
  among them were unordered.
- **Serving.** One valuation of the optimized graph, the same for all requests,
  explains records 0 to k and names the value of every emission of those records.
  Every *clean* emission equals that valuation at its node. An emission is clean
  (`clean`) if nothing it was computed from is a fault or a miss of the run: not its
  weights, its inputs or a step it shares. A value is a *fault* if the kernel item
  that computed it read an input that is missing or not finite, or stored a result
  that is not finite. It is a *miss* if the item did not fault and its result is still
  not an acceptable one, for example because the kernel overflowed inside and stored
  a wrong finite number. How large a finite number is does not matter. A fault or a
  miss takes nothing from the emissions that do not rest on it. The theorem does not
  say that a run has none, and nothing marks an emission that is not clean. "What a
  wrong number costs" below has the conditions that are still of the whole run.
- **The reference.** Under exact arithmetic, wherever the optimized graph has
  a clean value at a node it keeps whole, the reference model's graph has the
  same value. Under two shape facts the plan verifier checks for each plan, the
  reference graph also names every such value. A model can leave a choice open: which of several experts
  with close scores a batch token takes, or which token is drawn under settings that are not greedy. Both
  sentences are said for every way to settle such choices that the library's relation accepts, the same
  way in both graphs (`choices_valid`, `core/spec/src/model/eval.rs`). A way goes by the operator and its inputs.
  So for two batch tokens with the very same numbers that broke a tie differently, these two sentences say
  nothing. No rewrite may replace a choice: the plan verifier refuses one that does.
- **The weights.** Every weight leaf of the reference graph holds the decoded
  elements of the tensors its weight row names, one tensor after another in the
  row's order, read from files whose SHA-256 matches the pinned digests. The
  row gives each tensor its own shape; they differ at most in the outermost
  dimension, and it names no tensor twice. A row may name a
  tensor of scales beside each of its tensors; then an element is what the
  row's number format reads in the code and the scale of its block (for FP8 their
  product as real numbers), and the size of a block is the model's word (of the served
  checkpoints the FP8 one of Qwen3.6-35B-A3B alone has scales).

**The claim holds for every measure of an acceptable result.** Which results of an operator are
acceptable is a relation. The linked library gives one by the operator's class (`acceptable`,
`graph/ir/src/plugin/op.rs`). An operator that only moves values accepts its exact result alone. One that
chooses, a token or an expert, says itself which choices it accepts. One that rounds accepts any result of
the right length where it has an exact one. So no number for how close a result has to be stands in the
library or in a proof. The release claim does not hang on that choice: `theorem_release_any`
(`core/theorems/src/serving/any_relation.rs`) proves it for every relation that fits
(`claimed_by_any`, `core/spec/src/serving/any_relation.rs`), from what `theorem_release` asks of an engine
and nothing more. A relation fits if:

- it accepts every exact result;
- where the host itself computes an operator, it accepts what the library's relation accepts;
- at a choice with no single exact result, such as which experts a batch token takes, it accepts nothing that
  the library's relation refuses;
- where a step takes a token on the device, what it accepts for that token it accepts too for the same token
  from the host, since the claim reads the run as if the host had fed it (`join_right`, `core/spec/src/serving/seen.rs`).
  This asks nothing of a server whose decode rule takes no token on the device, as no target on a GPU does today.

Which operators the host computed can grow as a session goes on. A relation that keeps to the second
condition wherever a plan gives an operator to the host keeps to it at every moment of the session.

A result that a relation refuses is a miss by that relation, and the claim by it leaves out the tokens
computed from it. If every contract that the plans run is right by a relation that fits (`contract_right`, below), nothing of the run is a miss by it
(`theorem_right_contracts_any`). So every token without a missing or non-finite number behind it has the claim by it, since only a miss or such a number leaves a
token out (`lemma_clean_taint`, `core/theorems/src/execution/run/run_miss.rs`). That is the first
statement of [What is claimed](05-what-is-claimed.md). A relation that asks the exact result of every operator that a kernel rounds, and what the library accepts everywhere else,
fits too. Four more of the relations that fit:

- *The one that the kernel tests use, read as a relation*: a result of an operator that rounds may lie from
  the exact one by what one rule allows (`tools/coral-oracle/src/policy/mod.rs`). By it a wrong number is
  a miss. The other sections tell the claim by it. The tests calculate the rule in 64-bit numbers. That
  this gives the same answer as the rule over the real numbers is not proved.
- *The library's own, the loosest where a kernel rounds.* By it no wrong number of a kernel that
  rounds is a miss. Only the form can miss there: a result of another length, or stored copies that
  differ. So a token whose only wrong numbers behind it are of operators that round keeps this much: it lies on
  a valuation of the graph that the plan runs (the model's, or the model's with some operators split or regrouped by proved laws) over this request's own prompt and history and the model's weights,
  in which every other operator and every choice is still held to its relation. The valuation alone does
  not say that a rounded number was computed from its inputs. That each call read the values that the
  graph names stands beside it (`inputs_named`, with its limits in [section 05i](05i-wrong-numbers.md)).
  Taken alone this case says nothing about whether a kernel is right. It explains the result of a wrong
  mask too, and finite numbers that stood in a row before, where the kernel skipped to write it.

- *The run's own.* A result is acceptable if it is the exact one, or if some call of this run computed it, as the result
  of this operator, from exactly these inputs (`run_accepts`, `core/spec/src/serving/any_relation.rs`). A call is a witness only if what
  its record says that it computed stands in its outputs at the end, if the call itself stored each byte of it, and if the record has each value that the result was computed
  from (`item_whole`, `output_written`, `operand_there`), and if the same holds of each item that this one goes on from in the call (`item_chain_whole`). For a choice, and for an operator
  that the server itself computes on the host, the library's relation stands. By reading `std/kernels/host` our code there cuts weights, copies them, and lays the FP4 codes of whole experts and their scales in
  another order, each scale less by one whole number: all in whole numbers, so nothing is rounded; no theorem says so, and nothing would refuse a host operator that rounds. By it no number that
  a kernel computed and stored whole is a miss, since the call is its own witness, unless an item that this one goes on from was not whole. Then nothing
  vouches for the numbers of this one. Each of them was computed from a value that is not there (`lemma_no_number_after_a_lost_item`) in a kernel each node of which goes on from the item before, as in every declared one
  (`tests/plans/tests/unread_cells.rs`). A skipped write is no witness: the number that stands there is a miss, if the operator is no choice and the output no copy of an input (`copies_exact` holds those), unless it is the exact one or another call computed
  it from the right values (`control_skipped_write`, `control_skipped_item_missed`). A number is refused that was computed only from other values than those that the
  graph names there, and is not the exact one. So of each number that a clean token was computed from it is proved that it is exact or was computed by a call of
  this run from exactly the values that the graph names, and that these are numbers of the same explanation, so the same holds of them, back to the prompt
  and the weights (`lemma_each_number_computed`, `core/theorems/src/serving/run_measure.rs`). The graph is the one that the plan
  runs: where two GPUs share an operator, each part is an operator of it. This is the second statement of
  [What is claimed](05-what-is-claimed.md). It is no definition of a right answer: a kernel that returns all zeros satisfies it. What it does not say:
  - whether a kernel is right. It accepts the result of a wrong mask, and on a GPU the result of a wrong lookup or a wrong join of two halves too, although
    these operators only move numbers and the library's relation accepts their exact result alone.
  - that a kernel used its inputs. They are the numbers that stood there when the call began. That the kernel loaded them is not asked.
  - that a kernel stayed in its bytes. If the server gives a call another request's page, the number is refused. If a kernel strays by
    itself to a page that is none of the call's, only the condition `device_safe` stands against it. If it takes the item of a neighbour in
    the same call, that condition holds too, since the bytes that a call may load are those of all its items (`event_ok`), and this
    relation accepts what it computed. The next one refuses it.
  - where a value was read. Inputs are compared by their values, so another page with the very same numbers is no miss.
  - anything that ties a number which a kernel has only inside itself, or which it does not store for that item, to the call's inputs or to what the call stored. It is stored nowhere, and
    the record vouches for its length alone. But what is proved holds however these numbers are filled in, so also with the ones that the kernel really had. So
    in a kernel that does several steps, a wrong page that reaches the stored result only through such a number is refused for the real numbers, and not for
    any that somebody makes up. Each way of filling them in is a run, with a relation of its own.
  - which bytes a call stored, to anybody who looks. If a byte kept its value, no host can tell a store of the same number from no store. What is
    proved holds of every run that the record can be, so also of the one as it was.

- *The run's own, row by row.* As the run's own, and the call that computed the number could have given it from every memory that has the same
  bytes where this item reads and other finite numbers in the other items, at the same lengths, page tables and addresses, the items among them that an earlier
  call left past the last live one, or gives
  nothing for this item from that memory (`item_isolation_accepts`, `core/spec/src/execution/item_isolation.rs`). It fits with no condition, so the claim holds by it; for a server that feeds tokens on the GPU it asks that the served relation holds every exact result and takes a token alike from either side (`library_joins_tokens`). A number that a kernel took from a
  neighbour's item is a miss, unless it is the exact one or the kernel fails for this item wherever the neighbour holds another number
  (`witness_whether_it_fails_is_left_open`).
  If each tested kernel keeps the items apart (`kernel_items_isolated`, `kernel_results_allowed`: item isolation, [section 5.2](50-trust.md)), then under the
  conditions on the devices, the host and the kernels it accepts, choices and the host's operators aside, just what the run's own relation accepts
  (`theorem_release_items_isolated`): no token is lost by it. What a kernel gave is asked of the items that are whole with each item that they go on from, so a request's
  row that failed takes the later rows of that request in the call with it, and no other request's (`witness_beside_a_lost_item`). A contract that mixes its items costs the numbers that its own calls computed, and no others
  (`theorem_one_contract_apart`), but a token that was computed from such a number is not clean by it either, so one such contract can cost many tokens. What a kernel may give is `pinned_gives`, a function of the digests of its launches that nothing defines: it stands for
  what the code with these digests computes. If it accepted everything the condition would hold and say nothing (`control_gives_everything`).

If a kernel stored a finite result other than the exact one, from inputs that were all there and finite, then some relation fits and refuses it. By that one every output computed from it is left out
(`lemma_wrong_result_leaves_out`, `core/theorems/src/serving/response/wrong_result.rs`; not for an operator that the host computes).

The claim by the first says what the others leave open, and all hold of the same run. Nobody learns
from this which tokens are clean by a given relation. What a decode rule says in its own words, such as
which tokens a logits row allows, holds by the library's relation and by every other that fits and
accepts, at the rule's own operators, nothing that the library's refuses (`accepts_no_more`). A running session has the claim in this form. `CheckedExecution::serves` proves it, each call that
hands on the release claim hands this on with it, and the gate asks for both before a token goes out
(`Gate::release_token`).

**What a proof of a kernel would add.** No kernel is proved right today. `contract_right`
(`core/spec/src/execution/run/device_assumptions.rs`) says of a kernel's contract that no call under it that ran in this run
has a miss. If every contract that the plans run had that, a token would be left out only for a number that is missing
or not finite (`theorem_right_contracts`, `core/theorems/src/execution/right_contracts.rs`; by any relation that fits,
`theorem_right_contracts_any` with `lemma_clean_taint`). Nobody shows
it of any contract; it is the place where such a proof would enter, and it asks nothing new of the server.

**What the claim rests on.** `CheckedExecution::serves` has no premise. Some of its conclusions
stand under conditions, ten in all: the nine facts about what the devices and the
host did (`execution_assumptions`, in the session's own proof `ran_physical`), and that each declared kernel kept to its bytes, left its integer facts and
copied exactly (`device_ok`); "The engine's own runs" below names them. That a kernel's result is right is none of the
ten. The claim about a token asks it only of the results that the token was computed from ("What a wrong
number costs"). Each has one row in `core/spec/premises/`. All ten are `Trusted`,
which means assumed, with no plan to prove it, and disclosed in the trust assumption that it names; none is
proved. No condition stands over what the claim says of the reference, the checkpoint,
the request table, what each GPU was sent (`calls_ok`) and the one
group that the GPUs joined (`handles_cover_collectives`, `calls_joined`).

The core's theorems ask far more, and so does `theorem_e2e`. For a running session each of those
premises is proved:
the plan verifier proves what concerns a deployment's plan data (the certificate, the
law environment, the plans' form, order and conflicts, the two shape facts, and that
the graph and the weight rows are the model's); the verified startup checks, by their SHA-256, that the weight
files are the pinned ones; and the session's invariant, kept by every call, gives the
rest. So these are no rows.

A row that is still `Unresolved` is a gap that no condition of the claim states.
None is left. For the token rule, with draft tokens and without, and for the block rule it is proved that every session state of a
stated form has a run that meets every condition at once. That a session reaches such a
state is seen in a test on the CPU backend, not proved ("One small session" below). For the
token rule with draft tokens it is a run in which a draft token is refused, with a second
client beside it. That run is written for a rule of four steps a record alone (`tests/witness/one-gpu/src/draft/size.rs`), and
no target has that number: `h100-qwen36-fp8-mtp` has nine, `h100-deepseek4-drafts` twelve, `h100-deepseek-v2` eight, and `mi210`, `mi210-drafter`, `mi210-gemma3`, `mi210-gemma3-pictures` and `h100-deepseek-v2-drafter` six, by the same rule and the same theorems, proved for any
number of steps. No such run is written for one of these numbers. That no row is open about the
block rule does not mean that it is served. No target declares the kernels that
its plans need, so its verified startup would refuse them, and no committed list names its plans as
compared. There is no such target.
That the pinned digests are the published model's is checked by a reviewer of the target
that lists them, not proved.
