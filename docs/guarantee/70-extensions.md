## 7. Extensions

Each feature below is expressed by instantiating a parameter of the statement
(`M`, `Rule`, `ρ`, `L`, the request, or the log), never by a new clause
(1.1, generic parameters). Section 7.1 needs no extension at all.

### 7.1 Scheduling features

Continuous batching, chunked prefill, preemption with recomputation, prefix
caching, pipelining and speculative decoding change no clause. Each is
correct exactly when the tokens it produces meet 4.2: a cached prefix value
is a region output of an explanation of the longer history (causality, 2.1);
a recomputed request starts a new run segment (4.5); a speculative engine's
draft model is outside the claim, and each accepted token is explained at its
own history like any other. Four served targets have a drafter:
[`h100-qwen36-fp8-mtp`](05k-target-h100-qwen36-fp8-mtp.md) and [`h100-deepseek4-drafts`](05k-target-h100-deepseek4-drafts.md) the checkpoint's own small network, and [`mi210-drafter`](05k-target-mi210-drafter.md) and [`h100-deepseek-v2-drafter`](05k-target-h100-deepseek-v2-drafter.md) one that is trained for its model.

### 7.2 Approximate references

A quantized or otherwise approximate deployment is claimed against a pinned
reference *variant*: `M` with explicit quantize operations at named sites,
inserted by a pinned recipe (weight quantization of the checkpoint, activation
or cache quantize-dequantize pairs). The variant is the reference; its
quantize operations have exact meanings and relations like any other, so the
deviation is part of the reference `M`, not of `ρ` (1.1, non-vacuity). Two rules keep
the claim meaningful:

- No realization stores a value in a narrower format than the reference value
  it holds, unless the variant says so.
- A dynamic scale is computed per token or per block within a row. A scale
  over a whole step reads other requests' batch tokens and violates locality (2.2,
  requirement 2), so it is never claimable.

**Block-scaled weights need no variant.** In a block-scaled format (GGUF's Q8_0
and Q4_0, MXFP4, NVFP4) each element stands exactly for its block's scale times
its code. The quantized checkpoint is then itself the reference's weights, so
serving it adds no quantize site. How far it is from a higher-precision
checkpoint is the model authors' choice, outside the claim.

**Inputs that the model quantizes are part of its graph.** Some checkpoints
state that a linear layer's input is quantized at every step (Qwen3.6 FP8
does). The reference graph must then say so, with every rounding included, as
Qwen3.6's does (`std/models/qwen36/src/graph.rs`).

**Rotations are exact, not approximate.** An offline rotation of the
residual stream (QuaRot's form: every residual buffer holds `x Q` for an
orthogonal `Q`, with `Q` folded into the adjacent weights) is a law, an
identity over the reals, not a reference variant. Quantizing the rotated
values would be a variant like any other.

Of these one is served: Qwen3.6-35B-A3B from its authors' FP8 checkpoint, on one H100 (`h100-qwen36-fp8`, and `h100-qwen36-fp8-mtp` with speculative decoding), as the model that this checkpoint
is, its roundings included. How far it is from the model with 16-bit weights is not said. `main` states what FP8, MXFP4 and NVFP4 elements mean
(`std/formats/tensor/src/quant.rs`). Its loader reads weights in bf16 and in f32, and
weights of FP8 E4M3 codes with their scales; it refuses a weight in any other of these
formats. `main` has no law for
a rotation of the residual stream, and no plan stores its cache in another
format than the model's.

### 7.3 Discrete operations inside the model

Routing in mixture-of-experts models and other discrete operations are
reference operations. Their relations are exact (2.2), but for the choice of
experts (the operator `expert-choice`, `std/ops/dense/src/experts/choice.rs`). Its scores
are computed, a softmax of the router's logits, and two scores can lie closer than a
kernel's rounding can tell apart. So the selected experts are exactly the top-k of
*some* scores that each lie within `2^-16` of the exact one: `k` different experts,
and none left out scores more than a selected one by over `2^-15`. Where the scores
after the first few are all smaller than that, any of those experts is an
acceptable choice. `2^-16` is a chosen number. That a kernel keeps to it is expected, not
proved, and no premise states it: of the experts that it selects, its contract says only that they are in range and different.
The weights, the products and their sum are held to the experts that were selected.
Whether the plans of a served target have experts is on its page. `main` has plans with experts for H100s too, of
targets that are not served.

Two consequences follow from the definitions, with no extra clause. Copies of a continuous value on
several devices may differ, each a duplicated node meeting its own relation
(a duplication law). A discrete operation reads one value, so copies that feed
one discrete choice on several devices must be equal, or the run has no
explanation; how equality is obtained (moving data, or a U hypothesis with
litmus) is the design's choice, visible in its hypotheses.

### 7.4 Sampled decoding

Temperature, top-k, top-p and min-p are parameters of the token rule (2.3). A
request that names no temperature has temperature 1, the OpenAI API's default,
and temperature 0 is greedy decoding; the front end applies that default
(`coral-frontend-openai`'s `admit::sampling::settings`), and the claim reads the
parameters the request then carries.

The claim says the sampled token is one the filters leave at a logits row of
some explanation. It does not say which one: that the pick follows the seed, and
how likely each token is, are not claimed
([what the sampling operator says](05j-what-is-delivered-to-a-client.md), section 6).

The draw's key is built from the request's seed: the client's when the request
names one, else a number drawn at admission. A flag for a client seed is among
the settings the kernel reads, and the MI210 sampler puts it in its random
counter, so a seeded and an unseeded request with the same number use different
random words. The settings have no word for several samples of one request, and
the front end refuses `n` above 1.

### 7.5 Composition across processes and nodes

Disaggregated prefill and decode, multi-node parallelism, out-of-process
drafters and data-parallel replicas are compositions of processes. Each
process proves its own theorem over its own observations and messages; the
composed theorem is conditional on the communication model CM (5.1, 1.1).
Values moved between processes (a request's cache, a draft) are region outputs
in the sender's explanation, delivered intact under CM, so an explanation of
the receiver's history uses them unchanged. The composed log is the log at the
front end that clients see; the statement of section 4 applies to it
unchanged.

### 7.6 Values beyond tokens

The specification is generic over the output type: a tensor output stands for the reference tensor
entrywise under `ρ`. No claim states a tensor output today: no model class
whose output is a tensor is specified or served.

For text models, log-probabilities are claimable as values of the same
explanation that produced the token: a `Tok` event may carry extra values,
each the output of regions of that explanation with their own relations
(for example a log-softmax of the logits row). No text deployment claims
them yet; where reported, they are unverified measurements.

### 7.7 Per-request reference parameters

A request may name a reference parameter (an adapter or a model variant) by
its weights' digest. The reference becomes `M(param_q)`, and 4.2 quantifies
over explanations of `U` of that reference. Cache reuse across requests is
then sound only between requests with the same parameter, which follows from
the definitions: a cached value computed under another parameter is not a
region output of the explanation.

No adapter is claimed. The operation library has no adapter operation, and the
OpenAI frontend refuses a request that names one (`server/frontends/openai/src/admit/mod.rs`).
The claim has words for one: a value for the whole request is a kind of value of the
rule's links (`GhostAuxiliaryInputKind`, `core/spec/src/serving/aux_inputs.rs`), and each step reads the auxiliary input of
its own request.

### 7.8 Constrained decoding

Grammar-constrained output is not part of the token rule today: the rule has
no guide automaton. The extension: the request names a guide automaton
(`guided_fsm`, a transition table over token ids that restricts each pick to
the tokens its state allows next), the server's registry supplies its
transition table, and the table is part of the rule's parameters `θ`. The rule runs the automaton
over the tokens generated so far and selects only among the tokens the
reached state allows, so the mask is a function of the automaton and `y`,
not a logged input. Compiling a grammar or JSON schema
into the automaton is outside the claim: the claim is relative to the
automaton the registry holds. A state that allows no token gives no pick,
and the request ends with cause fail (4.3). `main` has no such registry,
and the OpenAI frontend refuses a request that names one. A plugin alone cannot bring
it in the form that carries the automaton's state from step to step: that state starts from
what the request asked and is read by each later step, so its leaf is refused as an
adapter's is (7.7). A mask worked out anew at each step from all the tokens before is not
refused by that rule, and nobody has tried one.

### 7.9 Operators and number formats from outside this repository

A server's author may link an operator or a number format from a crate of their own. An operator or a number format from
outside this repository writes the digest of its own meaning. Our tool compares the digests of our own operators and
formats with their text and does not look at others, so for such an operator or format the server's author vouches that a
kernel's test speaks of the meaning that the operator or format has.

### 7.10 Policies from outside

A cache policy (`PageReusePolicy`) names the tree in which a session finds the
beginnings that requests share (`PrefixMarks`). It holds no part of the engine
and no page: the session asks the tree, and the engine alone moves pages. The
calls that only the session makes, such as saying that a record's outputs came,
do not exist for it: the compiler refuses them, in a crate from outside too.
A session that runs with such a policy is built from a checkout today
([what a registry crate can do](../architecture.d/21-platform-and-ecosystem.md)).

When a request starts from a cache hit, the engine still checks at run time
that the found step's tokens match the request's prefix (`Lineage::check_input`)
and, for a model with a recurrent state, that a cached state is offered for that very
step (`Stores::begin_state`, by `RecurrentStatePool::resume_from_state`). Of each page that the
tree reports as leaving, the pool checks that it was cached (`PagePool::uncache`).
Nothing checks at run time that the page numbers the tree returns for a hit
(`PrefixMarks::way`) hold that step's chain, or that a faulted request's pages were
removed from the tree (`PrefixMarks::invalidate`). What is proved of a request
that reads cached pages therefore rests on the tree's `PrefixMarks` contract.

Verus checks that contract for every tree in this repository. A tree from
outside that nobody checks with Verus could return another text's pages, free or
live pages, or faulted pages, and a request could then produce a wrong token.
Only our lint (`ghost-trait-impls`, with `no-verifier-external`, `ghost-cfg`,
and `tcb-external-body`), which reads this repository, keeps an unchecked tree
out of our own servers. We serve checked trees alone.
