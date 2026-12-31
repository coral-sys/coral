## 4. The correctness statement

Fix the parameters of [What is claimed](05-what-is-claimed.md): reference
`M`, output rule `Rule`, an admissible relation family `ρ` (2.2), law library
`L`, admitted requests `Adm`, the request size bound `L_max` and the context
length. For a log, request `id` received as `Recv(id, q)` with prompt `p`,
and event index `i`, let `y` be the outputs of `id` before `i` and `n` the
number of positions they commit (`|y|` for tokens). `Stream-OK(log)` holds
when every event of the log is allowed by 4.1 to 4.4, each judged against
the log before it.

No code on `main` states `Stream-OK`; its names below are this section's
notation. The code states another thing instead. The release claim (`release_claim`, `core/spec/src/claim.rs`) says of
each client that the tokens it was told are tokens of its own request's outputs,
in order, cut as its decode rule says. Every token and every end of a stream
passes the gate that asks the release claim, and the calls of a running session
hand it to their caller. The [appendix](90-appendix-formal.md) says which parts
of this section have a definition today. `one_client` says 4.2 for the outputs behind
which no fault and no miss stands, and `all_clients_on` that one valuation serves them all
([What is delivered to a client](05j-what-is-delivered-to-a-client.md)).

### 4.1 Stream shape

- Each identifier is received at most once, and every event of a request,
  including a client's `CancelIn` or the frontend's `StopIn` of it, follows its `Recv`.
- No event of a request follows its `End`.
- A request's outputs commit at most its token limit of positions, none
  follows an output that ends on a stop token, and its prompt length plus
  the positions its outputs commit never exceeds the context length.

These make each request's events `Recv · Tok* · [End]` (requirement 3), with the
client's `CancelIn` and the frontend's `StopIn` events in between.

### 4.2 Outputs

`Tok(id, t)` at index `i` is allowed when the request is admitted, no `Fault`
precedes it (4.4), and the output condition holds: `t` is an output the rule
allows at the output value of some explanation of the request's inputs
(section 2.4). For text, the token rule (2.3) allows `t` after `y` at a logits
row the run computed, which is the row some explanation of its input gives:

```
t ∈ Allowed(θ_q, y, row),  row = logits(E) for some explanation E of p ++ y
```

Under greedy settings `Allowed` holds one token, the exact argmax of `row`.
Otherwise it holds every token the filters leave, and the statement does not
say which one the seeded draw picks. For a block model `t` is the block the
reference commits after `p ++ y`.

This is the per-output refinement (requirements 1 and 2): each output
is explained by the reference on its own request's history as the client saw
it, with its own explanation. Different outputs of one request may have
different explanations, so different restructurings for different positions
are allowed (requirement 1). Because
the rule allows nothing once the finish condition holds or when the row it
reads holds an error, no output follows a finish (requirement 3) and no
output comes from an erroneous value (requirement 1).

### 4.3 Ends and refusals

`End(id, why)` at index `i` is allowed only with one of these causes
(requirement 3). The code on `main` is coarser: an admitted request's stream
ends in one of `Done`, `Cancelled`, `Shutdown`, `Unserved` or `Fault` (`End` in
`runtime/plugin/src/plugin.rs`), where `Unserved` and `Fault` both count as
fail, and a refusal is an error of `submit` (`SubmitError`), so it has no
stream.

| Cause | Allowed when |
| --- | --- |
| finish: stop (`Done(Stop)`) | the request is admitted and its outputs so far end on a stop token of `θ_q` (stop tokens remain in the stream) |
| finish: length (`Done(Length)`) | the request is admitted and `n` equals the token limit |
| finish: context (`Done(Context)`) | the request is admitted and the prompt length plus `n` equals the context length |
| finish: stop string (`Done(StopText(k))`) | the request is admitted and a `StopIn(id, k)` precedes it (the frontend found stop string `k`; sent as that stop string) |
| refused: invalid (`Refused(Invalid)`) | `q ∉ Adm` (malformed, an unauthorized model pin, a prompt token at or past the model's vocabulary, or settings the deployment does not serve) |
| refused: too large (`Refused(TooLarge)`) | the prompt length plus the token limit exceeds `L_max` |
| refused: busy (`Refused(Busy)`) | always. The engine says that it has no room for the request when it is received; the log does not show how much room there was |
| cancel (`Cancel`) | a `CancelIn(id)` precedes it |
| shutdown (`Shutdown`) | a `ShutdownIn` precedes it |
| fail (`Fail`) | always |
| fail: not served (`Unserved` on `main`) | always, as every fail. The server ends one request so when it cannot go on with it, and says why on stderr: it needs more pages or positions than one request gets, the engine refused a record (one batch of steps for the devices) that held this request alone, nothing runs and no record can be made and it came first, a token of it cannot be handed out, nothing has run for more than a minute because clients do not read and it is one of theirs, or no part of the loop has it any more (`server/worker/src/batch_scheduler.rs`, `step_loop.rs`). The server and the other requests go on |

A `CancelIn` may come from the server, not the client, for example when it finds
that the client is gone, or when the client takes no byte of its reply for as long as the server's limit allows. The log
holds no time: that limit shows as the `CancelIn` that it causes. On `main` the engine ends a request as `End::Cancelled`
when the reader of its stream has left (`runtime/output-streams/src/emit.rs`).

A refusal is further restricted (requirement 3): `n = 0`, and only receives
and other refusals lie between the request's `Recv` and its `End`, so the
refusal is decided when the request is received. On `main` a request can wait in
the intake queue first. `Recv` is the moment at which the session takes it out,
not the moment at which the client sent it, so a refusal can come later than
other requests' outputs. A request that still waits in the queue when the
session stops was never received: its client is told by the answer to its ask,
not by an `End` in the log.

An admitted request has no refusal cause afterwards. If the engine has no room
for a request when it is received, it may refuse it as busy. Once a request is
admitted, running out of capacity is the engine's to absorb (by letting it
wait), invisibly (requirement 1). No engine that is served today takes a
request that has given an output off the devices and computes it again. A
refused request has no
stream and changes nothing for the others.

On `main`, the decode rule says which requests it admits (`StepRule::admits_ok`),
and `Emitter::admit` refuses every other one as `SubmitError::Invalid`, whatever
frontend sent it. Both the token rule and the block rule admit only a prompt
whose every token is below the rule's vocabulary (`prompt_tokens` in
`std/decode/rules/src/token/shared.rs`, `prompt_ok` in
`std/decode/rules/src/block/rule.rs`). A token that the number format of the
graph's input cannot hold is refused before that, as `SubmitError::OutOfRange`,
which names its position. The HTTP frontend also compares the prompt with the
vocabulary, so its client has the answer early; the engine does not rely on it.

On `main`, `submit` refuses a request as `SubmitError::Busy` when the engine
already holds a live request in each of its request slots, or has used up its
request numbers. That a refusal of any kind gives no stream, and leaves the
admitted requests, their places and the engine's state as they were, is proved
(`Emitter::admit`, `admit_request`). That `Busy` comes only when the engine is full is read
from the code, not proved. A client of the HTTP frontend reads status 503 and may
ask again.

A request that can never fit must be refused as too large when it is
submitted: once admitted, it has no refusal cause left. On `main` a session is
opened with a number of *places*: the positions that one request may take, its
prompt included. This number is the deployment's `L_max`. Two checks use it, and
a client of the HTTP frontend reads status 400 from either:

- The HTTP frontend refuses a request when the prompt length plus `max_tokens`
  exceeds the places, as the table says.
- The engine (`Emitter::admit`, `runtime/output-streams/src/emit.rs`) refuses a
  request, as `SubmitError::TooLarge`, when `max_steps + width - 1` exceeds the
  places. `max_steps` is the most steps the request can have, and `width` the
  most steps that its decode rule adds in one record. A token request has at most
  the prompt length plus the token limit minus 1 steps, since the last token is
  not fed back.

The decode rules of all targets but eight have `width` 1. So for a token request the engine's check is
one position looser than the table there, and refuses nothing that the table does not allow it to
refuse. The token rule has the `width` that its row names, 1 where it names none: 9 for `h100-qwen36-fp8-mtp`, 12 for `h100-deepseek4-drafts`, 8 for `h100-deepseek-v2`, and 6 for `mi210`, `mi210-drafter`, `mi210-gemma3`, `mi210-gemma3-pictures` and `h100-deepseek-v2-drafter`, which take draft tokens.
Under it the check is seven positions tighter than the table in the first, ten in the second and four in the others, so these targets refuse some requests
that the table allows.

Both checks count positions, not memory pages. The server's loop
(`server/worker`) refuses to start when the page pool cannot hold a request
with as many places as the session admits, in the stores that keep every page of a
request. That is plain code, tested, not proved. A store of which steps read only the
last ones may let a request's old pages go. For it the start proves (`windows_said` in
`runtime/serving/src/start.rs`) that no step reads farther back than the store was
said to keep, and that one request which goes on one step a record has its pages there,
if its old ones leave as soon as they may. A request beside others, or with a piece of a
prompt in one record, may have to wait for a page or be refused; no token is wrong by it.

**Per-request failure.** Any request may end with cause fail at any time,
with no `Fault` before it. This lets an engine stop one request (an
erroneous logits row, a guide automaton that allows no token, a failed check
on that request's own data) without stopping healthy ones. It costs the
claim nothing about outputs: a failed request receives no output after its
end (4.1), and every output it received before is explained (4.2). That a
request ends in fail only for a justified reason is a stronger property
(`no_arbitrary_fail`, 4.5), not part of the base statement.

### 4.4 Fail-stop

A `Fault` stops the run: no `Tok` of any request follows it (requirement 3).
Open requests may then end with cause fail, or stay open; nothing requires
either. A run may also stop with no `Fault` logged (the process dies): the
log is then a prefix and satisfies the statement by prefix closure.

A selection with no allowed token (an erroneous logits row, 2.3) has no
output: the engine ends that request with cause fail, or logs a `Fault` and
stops the run. What counts as a fault is fixed in section 5.1 (T-observe). An
output is allowed only if it is explained (4.2); a deployment that cannot
tell whether the work behind an output completed without a fault must not
emit it. Silent corruption (a kernel that reports success while violating
its contract) is not a fault. The claim says nothing about what was computed from a
wrong result. If the kernel left its bytes, broke an integer fact or changed a copy, that
falsifies hypothesis K, and the claim says nothing about the run (section 5).

### 4.5 Stronger properties

The base statement is the weakest form every correct engine must meet. A
design may also prove standard stronger properties, each a separate predicate
over the same client log. An engine that claims one states it beside the base
statement in its top theorem; properties compose by conjunction, and an engine
that claims none pays nothing. The names in the table are for reference, and no code on `main` defines them.
One is proved in other words, for the clean outputs alone: `all_clients_on` gives what `per_segment` asks,
with the whole run as the one segment, and for all clients together. No code claims any of the others:

| Property | What it adds | Data the engine supplies |
| --- | --- | --- |
| `server_fail_stop(log)` | a request ends in fail only after a `Fault`, so any failure stops the whole run (the base statement before per-request failure) | none |
| `no_arbitrary_fail(sy, log, unselectable)` | an admitted request ends in fail only after a `Fault` or when its row at that point has no allowed token | `unselectable(id, k)` |
| `per_segment(log, seg, explains)` | one explanation covers every output of a run segment (the outputs between two preemptions), not one per output | `seg(id, n)`, the segment of the `n`-th output; `explains` |
| `batch_invariant(l1, l2, seed)` | two runs' requests with the same request and random key get the same outputs, whatever else ran with them; a determinism premise on the kernels, which no relation family can express | `seed(q, id)` |
| `bounded_starvation(sy, log, step, w, b)` | an admitted, unended request gets its next event within `b * w(q)` engine steps while no fault occurs | `step(k)`, `w(q)`, `b` |
| `bounded_wait(sy, log, step, gap)` | no admitted, unended request waits `gap(q)` engine steps for its next event while no fault occurs; for an engine with `d` steps in flight, `gap(q) = b * w(q) + d - 1` gives `bounded_starvation` with `b + d - 1` in place of `b` | `step(k)`, `gap(q)` (from `w(q)`, `b`, `d`) |
| `oldest_first(sy, log, step, d)` | the oldest open request gets its next event within `d` engine steps while no fault occurs; with admission in arrival order, a request the scheduler preempted resumes once every request received before it has ended (an engine whose fit serves the oldest first and never preempts it claims it at its pipeline depth `d`) | `step(k)`, `d` |
| `bounded_cancel(log, step, depth)` | a received, unended request that the client cancels ends within `depth` engine steps of its `CancelIn` while no fault occurs (`depth`: the steps a cancel waits behind in flight, plus the one that acts on it) | `step(k)`, `depth` |
| `tenant_isolated_prefix(log, tenant, reuses)` | a request reads cached KV or recurrent state computed for another request only when both have the same tenant id | `tenant(q)`, `reuses(c, p)` |
| `verified_usage(sy, log, usage, hits)` | the prompt, completion and cached position counts reported with each end match the log and the request's reuse hits (a claim also needs a rule for `hits(id)` when a preempted request is admitted again with a second hit) | `usage(id)`, `hits(id)` |

No property judges why a `CancelIn` was logged. A request the server
cancels (4.3) ends `Cancel`, not fail, so `no_arbitrary_fail` does not judge
it, and `bounded_cancel` bounds only how soon the cancel acts.

Where a property needs data the client log does not carry, it takes that
data as a parameter, and the engine that claims the property supplies it
from its own state.

A design may also prove internal properties (step-level refinement, rules
between successive internal states). Those are theorems of the design, not
part of this specification, and the specification does not depend on them.

### 4.6 The theorem an instance proves

> For every run of the deployed artifact that passed its boot checks, and
> every admissible relation family `ρ` (2.2) that the deployed kernels
> satisfy, if the trust base (section 5) and every named hypothesis of the
> deployment hold on the run, then every prefix of the run's log satisfies
> `Stream-OK(M, Rule, ρ, L, Adm, L_max, context)`.

`ρ` is quantified, not fixed: one statement covers every family, with
its condition that the kernels satisfy `ρ` and its conclusion at the same `ρ`. That
condition stands in the sentence above alone and is no part of hypothesis K, which names no family
([section 5.2](50-trust.md)). A looser family does not give the claim at a tighter one.

In the code the relations are part of the policy (`OperatorSemantics` in
`core/spec/src/model/eval.rs`): for each operation, `rel` says which results are
acceptable and `exact` gives its exact function. `theorem_e2e` takes the policy
as a parameter and holds for every policy that meets its premises. Of a session's record
`theorem_release_any` says it for all of them at once: the release claim holds by every relation that fits
([What is proved](05c-what-is-proved.md)). It does not ask that the kernels satisfy one: by each it leaves out the
tokens computed from a result that the relation refuses. Kernels that
are exact are the special case `corollary_exact`. A deployment's policy is the
one its linked operation library gives (`operator_semantics_of`), not one chosen as the
tightest its kernels meet;
[What is not claimed](05g-what-is-not-claimed.md) says what that leaves to review.

An instance must also: name every parameter; list its hypotheses (kernel
contract rows, undocumented vendor behaviour relied on, section 5.2) and its
open premises (own code still unproved); and tie the running artifact to the
proved program (a reproducible build, and the served path checked to enter
the verified code). The claim covers a run only when every open premise is
closed or holds on it.

**Properties.** The statement is prefix-closed: each clause reads only
earlier events (requirement 3). It quantifies per request and relates no two requests
(requirement 2). It names no batch, step, cache, schedule, device or drafter (requirements 1 and 3): a
speculative engine's accepted tokens are tokens, each explained at its own
history like any other. It is not vacuous (1.1): an engine whose kernels meet
an admissible family satisfies it, and since the statement holds at the
tightest family the kernels satisfy (their actual behaviour), a token
computed from another request's page, a stale buffer or a wrong mapping has
in general no explanation: the kernel's output on the wrong inputs is not its
output on the explanation's inputs. That holds of what the engine hands a
call. Of values that a kernel mixes by itself between the items of one call it
holds under item isolation, which is trusted, not proved
([section 5.2](50-trust.md)).

**Non-vacuity of a deployment.** The previous paragraph is a property of the statement. A
deployment's theorem is also conditional on its own premises, so each
deployment shows that they can hold together: at its instance (on the
configuration and bytes it serves) and abstractly (one constructed run of its
model that meets every premise). Neither shows that a hypothesis (5.2) or a
trusted clause (5.1) is true; the instance lists those as evidence or trust.

### 4.7 Example

One request is decoded on two devices. The reference computes `o = W x` for an
output projection. The deployment splits `W` by columns into `W1`, `W2` and
`x` into `x1`, `x2`, computes `W1 x1` and `W2 x2` on the two devices, and sums
them with an all-reduce. The law `W x = W1 x1 + W2 x2` rewrites `U(h)`; the
regions are the two partial products (each related to its exact product on
its stored inputs) and the reduction (related to the exact sum of the stored
partials). A valuation of the optimized graph that meets the three relations
gives a logits row, and the streamed token must be in the rule's set for it.
If device 2 used the previous step's `x2`, the partial product it stored is
the kernel's output on the stale input, which the kernel's relation on the
current `x2` does not admit in general, so no valuation exists.

A mixture-of-experts layer is checked the same way after the law
that unfolds it: each slot's gate/up product, its SiLU-and-multiply and its weighted down term are regions, each
related to its exact op on the values before it, and the layer's output is related to the exact sum of the terms.
The terms live only in the call's scratch, so they are witnesses of the valuation, not stored values.

Take an engine that preempts the request after its sixth token, discards its
state and recomputes it later; no engine that is served today does so. The
recomputed values round differently. The seventh
token is explained by a new explanation of `p ++ y[..6]`; the first six keep
their own. The new values' logits at earlier positions need not select the
six tokens already sent, which is why the base statement is per output, and
one explanation per run segment is a stronger property (`per_segment`, 4.5).
