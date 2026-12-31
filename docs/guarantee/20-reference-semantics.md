## 2. The reference semantics

### 2.1 The reference model

The specification has four parameters: the reference `M`, the type of one
input position, the type of one output, and the output rule. A position is a
token id or a placed input item (for example an image patch's encoder
output), compared by exact content. An output is a token (autoregressive
text), a block of tokens committed at once (block diffusion), or a tensor
(an encoder's embedding, a diffusion model's image); the claim reads an
output only through how many positions it commits and whether it ends on a
stop token.

The reference `M` is a graph of operations over uninterpreted scalars,
together with a checkpoint, both pinned by digest (requirement 1). `M` is the
graph that Coral has for the model. Where that graph rounds by another formula
than the program of the model's authors, `M` has the graph's formula: row REF
of [section 5](50-trust.md) names each such place, five of them in
DeepSeek-V4. Each
operation `op` has an exact meaning `⟦op⟧`, a function over rows of numbers.
A history `h` is a sequence of positions. `U(h)` is `M` unrolled over the
positions of `h`: one copy of the graph per position, whose cross-position
edges read the positions that position may read. The positions are split
into *commit groups*, contiguous spans the model reads bidirectionally; a
position reads every position of its own group and of earlier groups, and
nothing after. The layout of groups is part of the
reference: one group over the whole input for an encoder, one group for the
prompt then fixed-size blocks for block diffusion, a bidirectional prefix
(such as an image span) then single positions for a prefix language model.
The *output node* of `U(h)` is the value the output rule reads: the logits at
the last position for text, the block's logits for a block model.

The inputs of `U(h)` are exactly the history items of `h` and the
checkpoint's parameters. This is the source of requirement 2: a value of
`U(h)` is a function of `h` and the weights, so no other request's data can
occur in it.

**Causality.** An autoregressive reference has commit groups of size one:
the value at a position depends only on positions up to it. Causality is a
property of such references, not a requirement of the specification. It is
what makes two serving features sound: an engine may stream each output as
soon as it is chosen, because later positions never change the values an
earlier output was chosen from; and values computed for a prefix belong to an
explanation of every extension of it, so a cached prefix may be reused. The
specification does not require any engine to reuse them. A block-causal
reference has the same two properties at group granularity: a whole block is
sent at once, and a prefix of whole groups may be reused.

### 2.2 Values, errors and contract relations

**Values.** A value is a row of elements, each a real or the error value `⊥`.
Every exact meaning is strict in `⊥`: an output element whose exact value
reads an erroneous element is `⊥`. A stored element denotes the real its
format encodes; a stored non-finite element denotes `⊥`, never a number
(requirement 1). Attention masks and similar structure are predicates of the
reference, not `-∞` values, so no correct reference value is `⊥`.

**Contract relations.** Each operation kind `k` an engine realizes has a
contract relation `ρ_k`: `ρ_k(v, x)` holds when stored value `v` is an
acceptable result of `⟦k⟧` on the stored inputs `x` (requirement 1). A kind may be one
reference operation or a region of several realized together (a fused
kernel); a region's relation may constrain its interior nodes as well as its
outputs. Together the relations form one family `ρ`, and the statement holds
for every family that meets the constraints below and that the kernels satisfy.
That they satisfy one is no part of hypothesis K ([section 5.2](50-trust.md)): the release claim leaves out the tokens
computed from a result that the family refuses.

In the code `ρ_k` is `rel` of the operation's `OpSpec`, and the family is part
of the `OperatorSemantics` that `theorem_e2e` takes as a parameter. Its premise
`policy_env_ok` asks that the exact result is always acceptable
(`exact_in_rel`) and that each law and partition is exact. `theorem_release_any` says the release claim for every family that fits
([What is proved](05c-what-is-proved.md)). A deployment's
family is the one its linked operation library gives (`acceptable`, `graph/ir/src/plugin/op.rs`), by the
class of the operation. One that only moves values relates its exact result alone, a decision the choices
that it names, and one that rounds every result of the right length where it has an exact one. So the
library states no rounding error. How close a result has to be is what a family adds, and the claim holds for
each. The kernel tests use one family, by one rule for all operations that round, on each operation's own
inputs, never for the served numbers against the reference's
([What is claimed](05i-wrong-numbers.md)). The constraints:

| Constraint | Statement | Forced by |
| --- | --- | --- |
| reflexive | `ρ_k(⟦k⟧(x), x)`: the exact result is always acceptable | non-vacuity (1.1): a relation that refuses the exact result makes the conditional claim vacuous |
| local | the relation for an output element reads only the stored input elements that the element's exact value reads | requirements 1 and 2: a batched realization constrains each request's elements by that request's inputs alone, so no batch invariance is needed |
| exact where discrete | data movement (copies, gathers, layout changes), index computation, masks, discrete selection (argmax) and greedy token selection relate only `⟦k⟧(x)` (`lemma_discrete_acceptable`); a sampled token relates to every token the settings allow (2.3), and a choice of experts to every one that is exact for some scores within `2^-16` of the exact scores (7.3). DeepSeek-V4's two choices have wider rooms ([its page](05k-target-h100-deepseek4-drafts.md)): its experts by scores within `2^-12`, and the 512 entries of a long text that a word reads by scores within `2^-10` of the largest size that a score of that text can have | requirements 1 and 2: a relaxed copy or choice would admit another request's data or a different structure |
| error-strict | an output element whose exact value reads an erroneous input element is erroneous | requirement 1: a relation that maps `⊥` to a finite value launders errors into tokens. An acceptable result is expected only of an item whose inputs are finite, and hypothesis K promises none (5.2). A kernel may store a finite number for any other item; such a value counts as erroneous, and an output computed from it is not covered |

Rounding, evaluation order and tiling inside a kind are allowed by its
relation and are not separate operations (requirement 1).

**Two halves, kept apart.** The structural theorem above says which values
reach the stream, under whatever relation each kernel satisfies; it says
nothing about how large a kernel's error is. That is a matter of
tests, offline and independent of Verus: a kernel can be run on a card against an f64 reference (`tools/coral-oracle`), and a whole model
can be compared with another server. Nothing requires the first of a kernel that is served ([section 50](50c-how-k-is-tested.md)); what was seen of the
second is on each target's page.

### 2.3 The output rule

The output rule says which outputs the value at the output node allows. For
a block model it is part of the reference: a block is the tokens the model's
unmasking rule commits. For text the rule is a request parameter, the *token rule*, described next.

The token rule is the request's decode rule: the decode node's sampling op
(`Sample`, `std/ops/dense/src/sample.rs`) with the finish condition. Given
the logits row computed after the request's earlier tokens `y` and the request's
decoding parameters `θ` (stop set, token limit and sampling settings, 7.4), it
says which next tokens are allowed (requirement 1):

- **Greedy settings:** one token, the exact argmax of that row; on a tie, the
  lowest token id.
- **Any other settings:** every token that top-k, top-p and min-p leave, top-p
  and min-p up to a tolerance band
  ([what the sampling operator says](05j-what-is-delivered-to-a-client.md)). The rule does not
  say which of them is picked.

The kernel makes the pick from the request's seed and the step's position. Both
are inputs of the op, but its relation reads neither value. The rule's laws:

- What it allows depends only on `θ`, `y` and that row (requirements 2 and 3).
- It is defined on every row. A row containing `⊥`, or settings that leave no
  candidate, allow no token, and then the engine ends the request with cause
  fail or stops the run (4.4) (requirement 1).
- It gives no output once the finish condition holds on `y`: a stop condition
  over token ids, the token limit, or the context limit (requirement 3).

### 2.4 Explanations

**Laws.** The law library `L` is a set of pairs of graph patterns with equal
exact meaning over the reals: splitting a contraction into partial
contractions and their sum, reassociating a sum, merging partial softmax
results by log-sum-exp, duplicating a node, rewriting a routed region as its
experts (requirement 1). A *rewrite* of `U(h)` is the result of finitely many law
applications. No law and no split replaces a decision, such as the choice of experts or the draw of a token
(`computed_kind`, `core/spec/src/optimization/preservation.rs`). Laws act on the unrolled graph, so different positions or
blocks of positions (a prefill chunk, a decode step) may be rewritten
differently.

**Explanation.** An explanation of history `h` is a rewrite `G'` of `U(h)`, a
partition of `G'` into regions each of a kind `k`, and a valuation `V` of the
nodes of `G'` such that:

1. every input node takes its exact value (the history item, or the pinned
   checkpoint parameter);
2. every region satisfies its relation: `ρ_k(V(outputs and interior), V(inputs))`.

The explanation's output value is `V` at the output node: the logits row for
text. Every stored value is thus related to the exact meaning of its own operation on its own stored
inputs, and every unstored value is a witness that the relations constrain.
A node may be read both ways: a launch that stores a value rounded may also use
it unrounded for a later node it computes. That is the node duplicated (a law):
one copy stored, one evaluated in place by its own operator over its parents'
actual values, and only for a node that depends on it. Every other reader, and
the output, reads the stored value.
An engine need not compute any explanation: it is the semantic object the
claim quantifies over.

### 2.5 What the relation family makes the claim mean

The claim is structural: every output is the output rule's choice from the
output value of the reference, restructured only by real-arithmetic laws, with each
operation related to its own inputs by whatever relation the deployed kernel
satisfies. Beyond that relation, numeric accuracy is outside the claim
(requirement 1). Two readings show what the
quantification over `ρ` gives. If every kernel were exact, equality with the
exact meaning is an admissible family the kernels satisfy; then `V` is
unique, laws change nothing, and the claim is *reference equivalence*: each
output is admissible at the exact reference value of its own history. For
real kernels, the claim holds at the tightest family they all meet, so each
step deviates from its exact result on its own inputs only as that one family
allows (one family covers every kernel, so its allowance is the loosest any
kernel needs); deviations compose
across layers without a global bound, which is why the claim is not
numerical closeness to any evaluation. Approximate references are reference
variants (section 7.2).
