**Where the claim begins and ends.** Plain Rust (the HTTP frontend, the serving
loop, the server and the target) reaches the checked engine through a root (`engines/shared` or `engines/<model>/<card>-session`), a crate
that only fills its picks into the one session of all roots (`runtime/root-session`). That session only wraps
`coral-runtime-serving` (`runtime/serving`), and passes it plain data only.
What the next paragraphs call proved is proved of `coral-runtime-serving`'s calls and of the
root's: each call that a root makes of the session ensures all that `coral-runtime-serving`'s
call promises, of the session that the root wraps. The promise has one name for each
call (`<call>_says`, `runtime/serving/src/says.rs`). That each call of the root has
its line, and that the contracts of the queue, an answer and a client's stream, which
the root copies by hand, leave nothing out, is read, not checked by a tool: a later
change could take a line out, and what sees it is the Core lead's sign, which every
change of a root's contracts needs. Two lines are counted by a test in every call that
may change the session (`runtime/root-session/tests/gate_stays.rs`): that its gate stays,
and that every token which went out is claimed. The server calls a root through traits, and
the contract stands on the trait's own function, so nothing passes a call on unproved. Read,
not proved, is also what a function without a contract does, such as a stream's `stop`. The release claim is proved
of the session that `coral-runtime-serving` owns, which is the session that `coral serve`
starts.

- *The request* of the claim is the wire request (`RequestWire` of `coral-runtime-requests`) as
  that plain code gave it to `Intake::ask` (it is received, `Recv`, when the session
  takes it out of its queue). That the engine is asked for the same request, field by
  field, is proved.
- *What a client was sent* is what a root's `LmStream::try_next` gave out, and nothing
  else: this is what the server's plain code read. That it is the item which
  `RequestStream::try_next` of `coral-runtime-serving` gave, each one and in order, is proved. That it reaches the client
  unchanged is the frontend's part (below). A token that plain code learns in another
  way, or never reads, is no output that the claim speaks of.
- *The model* is the reference model that plain Rust gave to the root's `open`. That
  the engine's model has the same fields is proved.

Outside the claim, audited and tested, not proved: that the wire request says what
the client's HTTP request said; which connection reads which stream, and that it
is sent what it read; and that the `config.json` of the served directory is the one
of the model the operator meant.

**What a server says it opened.** `ServingSession::opened_with` gives the SHA-256
digests of the reference model, the weights, the kernels and the
libraries, and the GPUs. Checked code computes them, from the converted model and
from the same bytes that it then uses; the server prints them. What the pinned
vendor libraries make of those bytes in the process has no digest: on an MI210,
ROCm unpacks hipBLASLt's kernels from their pinned files and compiles a few kernels
of its own, anew at each start (trust assumption `std/drivers/hip`); on an H100, cuBLASLt brings its compiled
kernels, and the driver loads its own compiler libraries, which are pinned with it (not on a driver that the operator
allowed with `--allow-untested-driver`: its files are hashed and printed, and nothing is claimed). For the target's
own files it gives the pins that their bytes matched, one for each pinned group;
that is by the code, not in the call's contract. It also names, and this its
contract says, every operator of the opened plan that no node of the model's graph
computes. A rewrite may put such an operator in the place of the model's: one with the
same exact value, and the claim then speaks of the operator that
ran. An operator is its id and its numbers: these hold the result's number format and
the length of a row. The server prints a
line for each id: whether the model has this operator with other numbers, as for half of
a matrix product on each of two GPUs, or for each half of DeepSeek-V2-Lite's shared expert on one; the library's words for it, or that
nothing states an error bound for it, as nothing does for any; and all the numbers that the plan gives it. This names
operators, not places: an operator with the id and the numbers of one that the model
computes at another node is not named. On two GPUs that is so for the sum that joins
the two halves of a product: it is `add` with the numbers of Llama's own residual sums. So it is on one H100 for the sum of the two halves of DeepSeek-V2-Lite's shared expert. It gives no digest of the plan. A
plan is a proposal: `verify_deployment` checks it from scratch and refuses a wrong
one, so the claim does not name it.
The plan builders, the contracts' text with the macros that write it, and the plain data types between the crates have no proof either: checked
code judges what they make of a plan. It cannot judge whether a kernel does what its contract's text says; that is trusted (assumption `kernel-declarations`).

The session's one gate is made of a seal that names the same files, each by its
digest: the checkpoint's, by the SHA-256 of their pieces' SHA-256s, and the model, by its SHA-256. The seal's maker
(`OpenSeal::of`) asks that the weights are those of the files named. The kernels' declarations are no file: they are part of the server's
own code, and the verified startup promises that the deployment was held to those of the target and no others. That the gate's files are the ones that the server was opened
with is part of `opened_for` (`pins_are`). The session keeps the target that it was opened
for, and every call keeps it (`RunningSession::target`). What `opened_for` says of that very
target (`opened_by`): the plan is the configuration's and suits the target's files, the code of
each launch is loaded on its device, and the plan's units are instances of the target's own declarations. That the session's own record names the same deployment, weights
and rule as its gate is what `CheckedExecution::facts` ensures
(`gate_right`).
None of this says what the devices computed: that one evaluation of the graph that the server runs,
at these weights, explains them, but for values with a fault or a miss behind them, is part of
`release_claim`, and rests on the rows about the devices
and the kernels. `Gate::release_token` asks that claim of every token.

**Every token, and every end of a stream, passes that one gate.** The session puts a token
into its client's queue in the middle of a call; the queue keeps it back until a call that hands
tokens out shows the claim for it. For our server that is a later call. Mostly it launches the next step first and
then hands out all tokens of the last one (`deliver_tokens`); with more than one step under way, as on `tpu-v6e`, a step
that brings a request's first token is handed out before the next launch. A client whose thread holds its queue just then
gets its tokens at a later such call. After a fault or a shutdown the ends go out the same way.

**Of our own server:** after every call of the session, every token that went out through its
gate, to any client, is what the session's own trace tells that client, and the release claim
holds of that trace. Each call of `coral_runtime_serving::RunningSession` that may change the session,
but `close`, ensures it (`all_claimed`), and so does each call of a root (`LmRunningSession`), so
the server calls nothing for it. The same calls ensure that the tokens with which the session
ends its communicators are those of its own GPUs' handles (`tokens_held`).

Whoever holds a stream and the session together can name the tokens in their hand too
(`RunningSession::claim_for_stream`, `lemma_client_tokens_claimed`; of a root, `LmRunningSession::claim_for_stream`, which also hands
on the witness that somebody looked at the devices' trusted records, `LmSeen`; it is of the moment
of that call: once a later call has sent something to a device, it says nothing of the new state):
- the release claim holds of this session's own trace, and the trace's world is what this
  session's own device handles and hosts hold, and nothing beside it (`world_is`);
- the trace is of the files that the server was opened with, each by its digest
  (`lemma_opened_from`), and the session has as many devices as the configuration names;
- the client was let in with the question that it asked, also before it has read anything, and
  two streams of one session are of two requests (`RequestStream::apart`);
- the items are a start of what the session made for that client, in order, none left out;
  they are all of it once the end was read.

This call is for a checked caller from outside, such as a third party's server (built from a checkout today: `coral-runtime-serving` is in no registry package). Our own server does not call it: none
of its threads holds the session and a stream together. The call has no precondition, so what it says of a session and
a stream holds of our server's too; only the witness needs the call.

It does not say:
- that a token comes, or soon, or that nothing is left behind in a queue. The tokens of a step wait there on purpose until the server hands them out, and so does an
  item whose client holds its queue. That the server asks again until all are out is tested, not proved;
- anything of a client that waits to be let in, or was refused. Its refusal does not pass the gate;
- that device handle `i` is the GPU of the ordinal that the configuration names at `i`. That is the target's word (`ServedTarget::openers`);
- anything new once the session is closed. When the server stops, a client may still read tokens that lay unread in its queue. The claim was asked of them
  at the gate before the session closed; `claim_for_stream` does not speak of them, since no session is left to ask. A caller that wants it to calls `shutdown`,
  reads, calls `claim_for_stream`, and closes then;
- why an unfinished answer ended;
- that each client hears of the end. When the server stops, a client whose thread holds its queue, or the place of its answer, at that moment is asked again, 2,000 times
  a millisecond or more apart; then the server ends without telling it (`ASKS`, `runtime/executor/src/seam.rs`);
- that the server ends at all once it is told to stop. The engine and the server share short locks with the clients' threads, and a client's thread that the system
  does not run may be inside one. At the end the server only tries for them, some two seconds for each, and goes on without: this is tested, not proved. Known to be waited for without a
  limit are the lines of the record log, when it is on, which only a test's server has;
- anything new once the session's state is lost, by a panic inside a call: `all_claimed` is ensured while the state is there (`whole`), and `claim_for_stream` then
  gives nothing. Each token that went out before the panic, also in that very call, was covered when it left: `Gate::release_token` asks the claim of the
  trace that tells it. A token that `Gate::release_token` has not let out does not go out;
- what plain code does with a token after a root gave it out. There the claim ends.

**What plain code can do to a session.** No call of a root or of `coral-runtime-serving` has a
precondition, so no caller in safe Rust can break one by what it passes.

**The parts that a session is made of are another matter.** Whoever writes a root picks them (`RootPicks`): the prefix
cache (`PageReusePolicy`, with its tree `PrefixMarks`), the device (`ServedTarget`) and others. A crate that names `coral-runtime-serving`
can write such picks in plain safe Rust and open a session with them, also through the types that our roots export
(`LmSession::open`). The compiler accepts it. What the traits promise is then checked by nobody, and the checks that run at the start and later do not catch every broken promise. **Such a
session can give a client wrong tokens, and the claim does not hold of it.** Runs on a tiny made-up model showed it, on a
branch whose two files of the cache's traits are main's: a cache that named the pages of another text gave wrong tokens in 39 of 40 pairs of texts, and a
device that left launches out and said that all went well gave wrong tokens too. So the claim is of a session whose root, and every part
that the root picks, was checked by Verus or is one of the trusted parts that [section 5](50-trust.md) names.

The sessions that `coral serve` starts are such: no plain crate that a server links may write one of these traits or
depend on `coral-runtime-serving`, and our lints refuse one that does. They read this repository alone, so of a crate from outside its reader must check it
([policies from outside](70-extensions.md), section 7.10).

Outside the FFI crates (`std/drivers`), the compiler refuses `unsafe` code
written in our workspace crates (for an outside plugin crate, its reader must
check that). That does not refuse `unsafe` emitted by an outside library's macro,
and safe Rust in edition 2021 can still mutate process state such as environment
variables. That every third-party library linked into the server (macros and build
scripts included) is sound for safe Rust callers and leaves the server's process
and device state alone is trusted (row TC); that our own plain crates make no
process-wide side effect that breaks the claim is trusted as well.

Verus does not model a panic. One inside a call on the session loses the session:
its state is taken out for each call and put back at the end, so every later call
refuses. No GPU memory is freed before the GPU's work has ended (if waiting for
that fails, never). That order of frees is tested on a fake driver
(`tests/fake-driver/tests/panic.rs`), not proved, and has not been run on a GPU.
In the calls on a stream or on an answer no step can panic; that is read from the
code, not proved (`runtime/serving/README.md` says why). A panic in one
connection's task ends that connection and its own request, and no other; that is
read from the code, not tested.

The session's calls that name a step, a readout or a request by an ID are proved against
their contracts (`runtime/session/src/execution_state/calls.rs`). The loop of our server names a running request by its slot, and it names no page and no
token: the session hands each token to the request that had the slot when the batch was submitted (`deliver_completed_tokens`), and the pages belong to the request slots. An outside crate with a root of its own
can still name each step itself and take the tokens by name (`submit_plan`, `readback`, `deliver` of `CheckedExecution`). Each ID carries its session's number, and each call refuses, by name and by
proof, an ID that is given twice, used up, stale or of another session.
