# Narrow serving specification

The narrow serving specification defines which observed client response streams are permitted for a request under a fixed semantic interpretation. It is a pure mathematical interface in `coral_spec::serving::response_semantics` (using only `vstd`), independent of Coral's reference model graph, optimized graph, execution plan, scheduler, codecs, and hardware drivers.

For a plain-language walkthrough of the specification and its engineering implications, see [understanding-serving.md](understanding-serving.md).

## Interface

A caller supplies three types: a request `Q`, a single model output `V`, and a client chunk `C`.

- `Event<C>` is one observed stream item: `Chunk(C)` or `End { done: bool }`.
- `Response<C>` is a full response: `chunks: Seq<C>` and `done: bool`.
- `ServingSemantics<Q, V, C>` fixes the interpretation:
  - `admits(q)`: whether the serving rule admits request `q` (in Coral, this includes checking that any auxiliary inputs fit the prompt).
  - `valid(v)`: whether one model output is well-formed.
  - `seed(q)`: an optional request-pinned RNG seed.
  - `explains(q, seed, y, i)`: whether output `i` of `y` is explained for request `q` under `seed`.
  - `cut(q, r, y)`: whether full response `r` is a valid chunking of model outputs `y` for `q`.
  - `output_tokens(v)` and `chunk_tokens(c)`: fixed token projections for `V` and `C`.

From these, five predicates define permitted streams:

1. `prefix(events, r)`: every `Chunk(c)` at index `i` equals `r.chunks[i]` with `i < r.chunks.len()`; an `End { done }` appears only as the final event at index `r.chunks.len()` with `done == r.done`.
2. `answered(events)`: `events` contains at least one `Chunk` or a completed `End { done: true }`.
3. `ordered_tokens(s, r, y)`: there is a strictly increasing map from every token position `(chunk, offset)` in `r` to an in-bounds token position `(output, offset)` in `y` with the same token ID. Omission is controlled by `cut`, so invisible rounds (such as the rounds of a block model) are permitted.
4. `allowed_by(s, q, events, y)`: `q` is admitted, every `y[i]` is valid, some full response `r` satisfies `prefix(events, r) && ordered_tokens(s, r, y) && cut(q, r, y)`, and some `seed` (equal to `z` when `s.seed(q) == Some(z)`) explains every output `i < y.len()`.
5. `answer_allowed(s, q, events)`: `events` is a valid prefix of some response, and if `answered(events)` holds then some `y` satisfies `allowed_by(s, q, events, y)`.

Empty observations (`[]`) and interrupted empty streams (`[End { done: false }]`) are allowed even when `admits(q)` is false. A completed empty stream (`[End { done: true }]`) counts as answered and requires admission and a valid cut. Any event after `End` fails the outer `prefix` guard regardless of admission.

## What it proves

For Coral two facts stand behind an allowed answer, and they are two:

1. **The rewrite keeps the reference.** Under exact arithmetic, and for every way to settle the choices that the model leaves open, the graph that the server runs has the reference model's values (`rewrites_keep_reference`, `reference_names_full`). It is said of any rewrite that the laws prove, whatever its form, and of no run.
2. **The server runs that very graph faithfully**, under the declared contracts of its kernels: on the request's own inputs, each operator on the values that the graph names, and the tokens are those of its outputs (`release_claim`, `run_serves`, `one_client`).

Neither says how far a rounded number is from the exact one, and no sentence here claims a common bound on that over all ways to compute a model.

When instantiated with Coral's fixed reference model (`reference_of(t.opened)`) and serving rule, `answer_allowed` is equivalent to `answer_explained` of every output of `y`. Specifically, it establishes that:

- Every observed chunk matches the rule's cut in full (whole-chunk identity, including offsets and metadata, not only token IDs).
- Every emitted token comes from an explained model output in strictly increasing order, with no invented, duplicated, or reversed token positions.
- Request admission (including auxiliary inputs) and request-pinned seeds are enforced.
- All outputs of `y` are explained under one fixed model interpretation and one seed.

Two proof methods of a session say more, for every run that fits its trace and meets the execution and kernel assumptions. `CheckedExecution::retained_inputs` (`runtime/session/src/execution_state/theorem/retained.rs`): each stored entry fact that did not come in from outside has, point by point, a source in an earlier record. `CheckedExecution::attribute_uncovered_output` (`runtime/session/src/execution_state/theorem/fault_attribution.rs`): for an output that is not clean it gives one tainted value that the output was computed from, with the record, unit, item and contract body node that made it. That is a fact for proofs and no diagnosis of a running server. Neither has an effect at run time, and nothing on `main` calls them.

## What it does not claim

- **Not every answer of a server as a whole.** Coral's claim is made output by output: in a response where some outputs are tainted the others keep their explanations (`one_client`). `answer_allowed` speaks of the whole, and Coral's theorems give it where no output of `y` is tainted (`outputs_untainted`): no value that one was computed from is of an item that faulted (an input was missing or not finite, or a stored result is not finite) or missed (it did not fault, its copies of one input agree, and it is still wrong). A claim about some set of explained outputs, with nothing said of which, would be met by the empty set and accept made-up tokens (see `core/theorems/src/serving/response/refused.rs`).
- **Nothing about hidden outputs from what was seen.** The condition is about all outputs of `y`, also rounds that the client is not shown and outputs after what it has read. Good chunks do not show that a hidden output is untainted.
- **No identical floating-point outputs across rewrites.** This is a semantic interface plus an implementation-specific interpretation. It does not prove that two different rewrites, execution plans, or kernel implementations produce bit-identical or numerically identical floating-point outputs. For Coral, which answers are allowed is fixed by the model, the decode rule and the rewrite that this deployment chose. So one model on one GPU and on two has two such definitions, and nothing proves that they allow the same answers. For rewrites of one simple form the optional corollary below covers both.
- **No automatic causality for arbitrary plugins.** The generic `explains` predicate receives the whole sequence `y` at each index `i`. Causality (that output `i` depends only on the prompt and earlier outputs) is a property of the chosen interpretation, not enforced by the generic signature alone.
- **No single valuation shared across outputs.** Two outputs of one answer may rest on different valuations of the reference model; a single valuation shared across outputs and clients is `all_clients_on`'s job.

## An optional corollary: a session's answers by the model alone

**Nothing rests on this section.** The statement of verified serving is the release claim with the rewrite that the server runs, and `answer_allowed` over it, as above. This corollary is for deployments whose rewrite is of one simple form. A deployment outside it starts, serves and has the release claim as every other. So a new model or a new way to compute one (attention over latents, a softmax worked out on the way, a recurrent algorithm, a fused collective) never has to be added to the form below in order to be served.

`answer_allowed` has the rewrite in it that this deployment chose: which operators are split over which GPUs. `session_allowed(ways, s, answers)` speaks of all answers of a session and names no deployment: **some way `x` out of `ways`, chosen once and before any client is named, allows every one of them**. A server that computes one client's answer in one way and the next one's in another is refused, although each answer is allowed by some way.

Coral's instance is `answers_by_model(m, lib, rules, within, answers)` (`core/spec/src/serving/by_model.rs`). A reader fixes these first, before looking at any server:

- `m`, the reference model: its graph, the names of its operators, its weights and number formats.
- `lib`, what each operator means **by its name**: its kind, its exact result, which results are acceptable (the reader's measure), and whether it accepts the exact result alone.
- `rules`, the decode rules, and `within`, the rewrites that the reader accepts.

A rewrite brings the names of the operators that it adds, its laws and its certificate. It brings no meaning, and no node, length or weight. `admissible` asks of it what verified startup and the release claim have of the served one: the data check of the certificate, exact laws, and that in exact arithmetic the reference's values are kept.

**`within` is never the set of all rewrites.** The laws are exact, but an operator that a rewrite adds may round once more. A law may add any number of operators ("times 2, times one half", again and again), or two alone whose roundings are blown up ("times 2^-100, times 2^100"). By a tolerance for each operator any token would then be allowed under one fixed rewrite. So the sentence is said over **`plain_splits`**, a set that names no deployment. For each node of the model such a rewrite does one of three things:

- nothing;
- copies it, for several GPUs;
- splits it into at most `most` parts. Each part is computed by **the same operator by its name**, or by one that the reader lets stand for it (`stands_for`), from inputs that are cut out of the operator's own. The results are joined by an operator of the class that accepts the exact result alone, as the cuts are too; or they lie along the axis that it sums over or its experts, and **one** operator of the list `sums` adds them.

A result is judged by the name of the operator that computed it. So whoever lets one operator stand for another has to say how he judges that one too; else a loosely judged operator could compute a node of a strictly judged one. The same holds inside one name: a part has the operator's id and other words, since it has other sizes, and with some operators one word is a number format. The operator that adds the parts has one too. The laws that Coral links keep the format, but the form does not ask it, so a reader's measure must not be looser for one format or size than for another. And the class that accepts the exact result alone is the library's (`OpClass::Exact`, `graph/ir/src/plugin/op.rs`): a reader who relies on it reads which operators are in it. Not all of them only move numbers: one turns a number that is no token of the vocabulary into 0 (`FeedToken`), one takes a number off a byte (`Fp4Scales`), both exactly.

How often a number is rounded under such a rewrite, in words: where parts are joined, once, by the operator or the one that stands for it, as on one GPU. Where parts are added, once in each part and once in the sum, and a part is a sum of the operator's own terms. Nothing else is added. This is no bound on the error of an answer, and nothing here claims a common one over other ways to compute a model.

`theorem_session_by_model` proves the sentence of every deployment whose rewrite is in `within`, for all untainted answers of a session together. `theorem_session_by_model_any` proves it by every measure that fits the session, with the same rewrite. `CheckedExecution::answers_by_model` (`runtime/session/src/execution_state/theorem/by_model.rs`) gives both over `plain_splits` for the session that a caller holds, **on one condition: that the session's own rewrite is of that form**. `CheckedExecution::splits_plainly` answers whether it is, by a proved check of the plan's tables (`check_plain_splits`, `plan/ir/src/plain_splits.rs`), and if not it names what is outside the corollary (`OutsideCorollary`). That is no error of the session. These served targets are inside, with eight parts at the most, the dense library's add as the one operator that adds, its attention over rows of queries standing for its attention, and its look-up in a run of a table's rows standing for its look-up (both accept the exact result alone; a GPU without the row gives zeros, and the add joins them): `mi210` on one GPU and on two, `mi210-gemma3`, `mi210-gemma3-pictures`, `h100`, `h100-qwen36`, `h100-deepseek-v2`, `h100-qwen36-fp8` and `h100-qwen36-fp8-mtp` (`the_named_targets_only_split_copy_and_join`, `tests/plans/tests/served/served_rules.rs`). A target need not be in this list to be served. A test starts a session whose plan has a law of its own: it serves the right tokens, has the release claim, and is told by name that it is outside (`tests/plans/tests/tiny/own_law.rs`).

An answer is untainted if, in whatever way the client's output is put together, no value that an output was computed from is of an item that faulted or missed (`answer_untainted`). **Which items those are is judged by the operators of the served rewrite**, by any measure.

**What it says less than `answer_allowed` over the served rewrite**, which stays beside it:

- It does not say which rewrite the server runs, nor on how many GPUs.
- That an operator of `sums` adds its inputs, each once, is read in the library and not proved here.
- By the library's own measure a rounded result may be any numbers of the right length. What refuses a wrong number is a stricter measure. Which measures fit is a fact of the session, since an operator that the host computes keeps the library's.
- Two sessions may have two rewrites. Nothing says that they allow the same answers.

## External example

An independent Verus example and negative-control suite lives in [`tests/external/serving/`](../tests/external/serving/README.md). It exercises the specification on a tiny deterministic two-output model, an invisible-first-round rule, a seed-sensitive rule (`Some(0)` vs `None`), and seven negative controls without importing Coral's internal crates. `one_rewrite.rs` has two honest servers that round differently, which one sentence allows, and five lying ones that it refuses: a rewrite that changes between clients, between two moments or inside an answer, a rewrite of another model, and an added operator that accepts every result. `form_of_rewrite.rs` has two more: a wrong token that passes by many added roundings, by two alone, or by further additions behind an honest sum, and one that passes by a part of another name; a form as that of `plain_splits` refuses each.
