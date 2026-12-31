## 1. Requirements

A correct LLM server meets three requirements. Every element of sections 2
to 4 serves one of them, and each cites it by number. They state needs, not
mechanisms, so any engine design can meet them.

**Requirement 1. Structural refinement with relational kernels.** Every
output is explained by the computation the reference prescribes: the
reference's operations, on the right inputs, composed as the reference
composes them. The engine may restructure that computation (shard it,
reassociate a sum, fuse or split operations, batch, reuse a cached prefix,
speculate) only by laws that are identities over the
reals. Each kernel is not a fixed function but is related to its reference
operation by a stated relation between what it stores and the exact value of
the operation on its stored inputs. A relation, unlike a function, holds for
fast kernels whose rounding changes with batch composition, tiling and
device count, and whose results differ between launches. Data movement and
discrete choices (copies, gathers, top-k, routing, the token pick) are
related only to their exact result, and an erroneous (non-finite) value
never yields an output. Numeric accuracy is not part of this requirement:
it is trusted, no start asks for a test of it
([section 50](50c-how-k-is-tested.md)), and a whole model was
compared with float32, on test builds ([What is not claimed](05g-what-is-not-claimed.md)).

**Requirement 2. Per-request value isolation.** Each output of a request
is explained by that request's own inputs (its prompt, the outputs already
sent to it, its parameters) and the pinned weights, and nothing else. No
value computed from another request's data can enter it. The claim relates
no two requests, so it says nothing about how they are batched or ordered.
How far that is reached: the engine proves which values each item of a kernel
call is handed; that the kernel does not mix the items of one call is a named
condition, trusted, not proved (item isolation,
[section 5.2](50-trust.md)). It leaves out some things that it names; one is
that, where a kernel sorts the items by expert, the experts that another
request's item chose may move this item's number.

**Requirement 3. Observational, fail-stop stream safety.** The claim is
about what a client observes at the engine's boundary (the event stream of
requests, outputs and ends), not about internal state. It is a safety
property of every prefix of that stream: each request's stream has the
right shape, each end names a cause the stream itself justifies, and a
request is refused only when it is received, for a stated reason. The engine
may stop a single request, or the whole run, at any point; after the run
stops it sends no further output. Progress, completion and fairness are not
claimed.

### 1.1 How the statement is checked

Four further properties are standard practice for any verified system
rather than needs of LLM serving. They shape how the statement is written,
not what it says:

- **An explicit trust boundary.** What the claim assumes is a short, named
  list (section 5): others' documented behaviour (vendor code, the platform,
  the toolchain, the reference's authors), our thin byte-level plumbing, one
  premise linking host observations to the hardware's run, collision
  resistance wherever a digest stands for content, and, for several
  processes, one swappable communication model. Whatever decides which data
  enters which computation, or which output is sent, is proved, checked by
  proved code, or listed as an open premise.
- **Non-vacuity witnesses.** A correct engine can satisfy the statement, no
  parameter can be chosen so that every output is allowed without that
  choice being visible, and each deployment shows its own premises can hold
  together (4.6).
- **Generic parameters.** The reference, its input and output types, the
  output rule and the relation family are parameters (section 2), so new
  models, output kinds (token blocks, tensors), decoding rules and quantized
  references are instances, not new clauses (section 7).
- **Stronger implies weaker.** The statement is the weakest form every
  correct design must meet. A design may prove stronger properties (4.5);
  each implies the base statement, so proving one never changes the claim.
