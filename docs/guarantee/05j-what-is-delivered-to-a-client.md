**What the sampling operator says.** Under greedy settings (temperature 0 or
top-k 1) the `Sample` op in `std/ops/dense` accepts one token only: the exact
argmax of the logits row the run computed, the lowest token id on a tie. That
row need not equal the reference's, so neither need its argmax. Under any other
settings the op states top-k exactly, and top-p and min-p up to a band of
`2^-15` (one over `SAMPLE_CUT_BAND_INVERSE`). It never accepts a token whose weight is below
min-p's threshold by more than that fraction of the threshold, nor one for
which the tokens ranked above it already hold top-p plus `2^-15` of the weight
of the tokens min-p and top-k leave. What is proved is this: a token
with no fault and no miss behind it, the sampler's own among them, is one that the op accepts, on the scores that its
explanation has and on the request's own settings (`SampleOne::lemma_answer_read`, for the rule of one token a step).
If the sampler, without a fault, picks a token that the op does not accept, that is a miss, and nothing is said of that token's value.
That the sampler kernel keeps to the op is expected, not proved: no premise states it, no proof uses it, and nothing in the
server checks it. The judge of the tests (`tools/coral-oracle`) is
checked just inside and just past the band. The op says which
tokens may be drawn, not how likely each is.

Nor does it say which of them the draw picks. Its relation (`Sample::rel`)
reads the logits and the temperature, top-k, top-p and min-p, but no value of
the seed or the position, so any allowed token meets the claim: also
of a kernel that applied the temperature in its cuts and not in its draw. The judge of the tests
does not check the draw. In a few batch tokens of each run of the sampler it is asked beside it that a
token chosen beforehand, or one of a chosen group of equal ones, is drawn. Seed and position are still inputs of the op.
The step rule puts the request's own seed (the client's, else one drawn at
admission), split into the two halves of the random stream, and a flag for a
client seed into the settings (`settings_words`), and the step's depth into the
position (`token_place_leaf`). That these values reach the kernel's inputs is
proved of the session's runs (`leaves_ok`).

**The same prompt can get another answer.** A prompt that runs beside other requests can get
other tokens than when it runs alone, and a prompt can get other tokens on two GPUs than on one, also under greedy settings;
and in a server that chooses by its own times how many draft tokens it tries (`mi210`, `mi210-gemma3`, `mi210-gemma3-pictures`, `h100-deepseek-v2`), when it runs alone twice. Kernels can round
differently in a batch of another size, and the differences add up through the layers. Where
two scores lie close together, either may win. A request can also begin with cached positions of K and V that an
earlier request with the same first tokens computed, in steps of other sizes or at another batch index of a step (the
prefix cache, which is on unless `--prefix-cache off` is given). Those cached positions can be rounded otherwise than its own
would be. So which request came first can change a later request's tokens. Of a token that no fault and no miss reached,
the claim says which scores it was picked from: those that the run computed for that request. It does not say that two runs compute
the same scores, nor how far apart they may be.

**What one client's answer is.** `one_client` (`core/spec/src/serving/response.rs`) says it of one
client and its own request, for every decode rule at once. If the client read a token, or was told
that its answer is finished, there are outputs, each from a step of its own request, and what it
read is the start of an answer made of tokens of these outputs, in order, cut as its decode rule
says. (A block model has outputs that the client is not shown.) Each of these outputs that is clean
has an explanation by the graph that the server runs, a rewrite of the reference model: the model's
weights, that one rewrite, the same for all outputs, the whole prompt, the outputs before it,
and the values that the rule puts in for this request. No batch, no cache and no other request
stands in an explanation. In exact arithmetic the two graphs have the same values; of rounded ones
nothing says so. This is section [4.2](40-statement.md) for the clean outputs. For Coral,
which answers are allowed is fixed by the model, the decode rule and the rewrite that this
deployment chose. So one model on one GPU and on two has two such definitions, and nothing proves
that they allow the same answers.

**The claim is made output by output.** Where some outputs of a response were computed from an item that
faulted or missed, nothing is said of those, and each other output of the same response keeps its
explanation. One tainted output excuses no other. A later output that was computed from a tainted value
is tainted too. One whose step got the earlier output from the host does not count as computed from it: it can be clean, and
is explained on the outputs before it as they were, right or wrong. (It is the same where the next step
took the output on the device, as `tpu-v6e` does, once the host has read that token. Until then the step counts as
computed from it, and no client is given a token that the host has not read.) That is so where the program that chose the wrong token
stored nothing that a later step reads. Where one program does a whole step, as in the smaller steps of each TPU target but `tpu`,
what it stored for that row counts as wrong with the token, and each later output of the request is tainted,
as is each output of another request that goes on from a kept page with that row in it
([which tokens a miss takes](05i-wrong-numbers.md)). The client is not told which outputs are tainted.

**An answer none of whose outputs is tainted.** `outputs_untainted` (`core/spec/src/serving/response.rs`)
says of all outputs of an answer, those that the client is not shown too: no value that one of them
was computed from is of an item that faulted or missed. An item *faulted* if an input of it was missing
or not finite, or a result that it stored is not finite. It *missed* if it did not fault, its copies of
one input agree, and it is still wrong. The two are apart (`outputs_fault_free` and
`outputs_kernel_contract_miss_free`, `core/theorems/src/serving/response/untainted.rs`), and `lemma_untainted_iff_fault_free_and_miss_free` proves that
together they are the whole. No code of the server asks it, since no host can see a miss, and an output
that is tainted may still be right. For such an answer
[the narrow serving specification](../serving-specification.md) says what is allowed, as an interface
that stands by itself (`coral_spec::serving::response_semantics::answer_allowed`). `lemma_answer_iff` proves it
equivalent to `answer_explained` of all outputs.
`theorem_response_untainted_witness_allowed` has, on the conditions of the client theorem, a way
to put the client's output together in which each clean output is explained; and each way that is so
explained and has no tainted output is an answer that the specification allows. This last part follows
from the definitions alone. That *every* way to put the output together is untainted is a stronger
condition, `answer_untainted`, and what it gives is `lemma_untainted_answer_allowed`.

Two proof methods of a session say more, for every run that fits its trace and meets the
execution and kernel assumptions. `CheckedExecution::retained_inputs`
(`runtime/session/src/execution_state/theorem/retained.rs`): each stored entry fact that did
not come in from outside has, point by point, a source in an earlier record.
`CheckedExecution::attribute_uncovered_output`
(`runtime/session/src/execution_state/theorem/fault_attribution.rs`): for an output that is
not clean it gives one tainted value that the output was computed from, with the record, unit, item
and contract body node that made it. That is a fact for proofs and no diagnosis of a running server.
Neither has an effect at run time, and nothing on `main` calls them.

**An optional corollary says it by the model alone**, for deployments whose rewrite only splits, copies
and joins operators (`plain_splits`): one rewrite of that form, the same for all clients of a session,
allows each of their untainted answers (`session_by_model`, `core/spec/src/serving/by_model.rs`). No
part of verified serving rests on it. A session asks its own plans (`CheckedExecution::splits_plainly`); one
that is outside is served and has the release claim as every other, and is told so by name. Which
served targets are inside, and what the corollary leaves out, is in
[the serving specification](../serving-specification.md).

**All clients of a run have one valuation in common.** `all_clients_on`
(`core/spec/src/serving/response.rs`) says it, and `theorem_all_clients` proves it, on the conditions below.
The valuation is chosen once for the run, before any client is named. The explanation of each clean output,
of every client and every decode rule, is a part of it, over the steps that this client was told from. So
where two clean outputs were computed from one value, both explanations have the same number for it: two
tokens of one answer, or the tokens of two clients that read the same cached cached position. It says that such numbers
exist, each acceptable on the ones before it. By the run's own relation each one, but for choices and what the server computes on the host, is the exact one or was computed by a call of
this run from exactly the ones before it ("The claim holds for every measure" in [What is proved](05c-what-is-proved.md)). By another
relation nothing says that they are the numbers that the GPUs stored, but for the outputs that came back to the host. The valuation is one for the record that the session has at a moment. It
is not chosen once for the session's life: after a later call the claim may stand on another. Nor is it
one for all measures: each measure of an acceptable result, and each run that the record can be, has its own.
`one_client` follows from it.

`theorem_one_client` (`core/theorems/src/serving/response/join.rs`) proves it from the release
claim, under the claim's conditions on the devices, the host and the kernels, and from what the
startup checks of the graph (`graph_fits`). One of these checks is for a rule by which a step may take its token on
the GPU, before the host has it. No token of the request then stands in that step's input leaf. So each node that
reads the leaf must read the output of the step before beside it (`leaf_read_with_output`). That the operator
of such a node uses that output is checked at the start and is not part of this statement. No served target has such
a rule. The conditions are two, and both are assumed. `execution_assumptions`:
the devices and the host did the work that was submitted, in the order asked, kept to the buffers
given, and reported and logged it truthfully. `device_ok`: each kernel, collective and copy
kept to the bytes of its contract, left the integer facts that it states and copied exactly, also
where an item faulted or missed. That a computed value is right is not assumed: a wrong one is a fault or a
miss ([wrong numbers](05i-wrong-numbers.md)). Both are asked of the whole run, also of records after the last token
that the client got, though safety and values are concluded only up to the last record collected
([what is not claimed](05g-what-is-not-claimed.md)). The words for it are in `answer_explained`
(`core/spec/src/model/explanation.rs`). By itself `answer_explained` promises nothing about a value: it takes
the set of clean outputs as given, and that set may be empty. `one_client` fixes the set
(`clean_outputs`). It does not say:

- anything about the value of an output that is not clean, that is, one with a fault or a miss
  behind it. The server cannot make the first one of a run: before anything is lost, a
kernel stored a wrong or non-finite number from inputs that were there ("Whose a fault can be" in
  [wrong numbers](05i-wrong-numbers.md)). The client is not told which outputs are clean;
- anything to a client that read nothing, or only an end that is not a finish, not even that
  its request was admitted.

**It holds of every client of our own server's session.** `RunningSession::answers`
(`runtime/serving/src/running.rs`): all that the session's gate let out to a client is that
client's answer, under the same conditions on the devices, the host and the kernels, and by every measure
of an acceptable result that fits (`answered_by_any`, `core/spec/src/serving/all_runs.rs`). So a reader who
takes a measure that refuses some result has the tokens computed from it left out, whatever the library
itself accepts, and every other token explained by that measure. By each measure the answers of all clients lie on one
valuation (`all_answered_by_any`, in the same file). It asks nothing
of whoever holds the session, and nothing has to be called before. So it holds of the session that
our server runs, after each of its calls, as long as the session's state is there.

- *Let out* is what the gate gave to the client's queue, read or not. The way of a token from there to
  the client's socket is plain code of the server. It is tested, not proved.
- What a client's stream reads is the start of what the gate let out. The stream gives a note of what
  it read and of what its client asked, on any thread and with nothing asked for it
  (`RequestStream::let_out`), and `RunningSession::answers_read` says of the note of a stream of this
  session that it is the answer so far to that client's own question. So no thread has to hold the session and a stream together.
- After a panic inside a call the session's state is lost, and `answers` says nothing. The gate then
  lets nothing more out, and each token that was out before had passed it.
- Closing a session can still send a client an end, by the same gate: never a token, and never an end
  that calls the answer finished.
- It speaks of the model and the weights that the session's own record names. Which files these are is
  said beside it ("What a server says it opened" in
  [Where the claim begins and ends](05b-where-the-claim-begins-and-ends.md)). That they are the ones
  named on the command line is the word of the plain code that starts the server.

For whoever holds a running session and the stream of one of its clients together there is more:
`theorem_served` (`runtime/serving/src/claim.rs`). After a call of `claim_for_stream` on
the two, what this client read up to then is its answer, by the model and the weights of the files that
the server was opened with. On no condition it says besides that the session let
this client in with the question that it asked, and that what the client read is what the session's
record tells it, also if it read nothing (`heard`). Beside `claim_for_stream` it asks only what the session's
calls ensure, and that the tokens are the answer stands under the same conditions on the devices, the
host and the kernels. It is a proof alone, and no code that runs calls it.
`claim_for_stream` is for such a caller from outside; our own server does not call it
([Where the claim begins and ends](05b-where-the-claim-begins-and-ends.md) says why).
`theorem_tokens_read` and `theorem_blocks_read` (`tests/witness/root-caller/src/read_back.rs`) say this answer in the words
of the token rule and of the block rule, by the library's measure and by every other that fits and accepts
nothing more at the rule's own operators.

**What a token request's client is told.** It is read from `one_client`
(`SampleOne::lemma_answer_read`, `std/decode/rules/src/token/sample_one/answer.rs`). The client got one
token a chunk, none after a stop token and no more than it asked for, and its answer is called finished
exactly when it is whole. A server with draft tokens may send several tokens in a chunk;
all else is said of it too (`tokens_in_order`). This holds whatever the numbers are. Each clean token is one that `Sample`
accepts on the logits of its explanation, with this request's own settings, seed and position. Of a token
that is not clean nothing is said; no premise says
that every token is clean, so a value that is wrong or not finite in one request is
never every request's premise.

**What a block diffusion request's client is told.** It is read from `one_client` too
(`BlockRefine::lemma_answer_read`, `std/decode/rules/src/block/refine/answer.rs`). Each chunk is the
whole block that a round gave, in round order and no round twice, and only the last round's block is
final (*settled*). It has no mask left in it. The answer is called finished exactly when
that block was sent. Each number of a block is an id of the vocabulary: a round whose kernel stored
another one, as it does where a logit is not finite, ends its request as a fault, and no client gets
that block. This holds whatever the numbers are. Each clean block is explained round by round:
it is the one that the model defines for its round, from the request's whole prompt and the block of the
round before, also when a later block of the request is not clean. Of a block that is not clean
nothing more is said of its values, nor of those of the rounds after it; other requests keep theirs. That the claim
is not empty for this rule rests on a test: checked code (`block_reaches`, `tests/witness/block`)
builds the plan data of a small deployment and opens it, and a real session on the CPU backend
reaches a state of which the claim is proved, with a run that meets all ten assumptions. It is
proved that such a state exists if `block_reaches` answers `true`. That it answers `true` is observed
in a test. It is not proved from the deployment's data, and no run written by hand stands in for that
proof ("One small session" above says what the example leaves out).

*Block diffusion is not served on a GPU.* The block rule is checked by the proof of its
claim and by tests on the CPU only: whole requests of a two-layer model with fixed
weights run on a simulated device, and each round's block is compared with a separate
program (`tests/plans/tests/block`). In one of these tests the engine's own session serves
that model. It proves nothing: its kernels are made up. No GPU kernel for the rule's own operations is on
`main`, and no target of `coral serve` serves the rule. No target of `coral serve` serves a block
diffusion model on a GPU. It serves none on the CPU either: what is
shown there is the rule over a real session, proved for one made-up operation and tested for the tiny
two-layer model, and no server.

**How this section changes.** A change to the theorem, its premises or its
trust base rewrites this section. That is a claim change: it lands through
normal review and is disclosed in the review of the change.
