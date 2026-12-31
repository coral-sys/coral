## 2. What is verified and what is trusted: the scientific question rule

A minimal trusted base does not mean verifying everything in the binary. Coral answers one scientific question:
does the serving engine run exactly the right model operations on exactly the right data for every request? Code
that answers this question is verified. Code orthogonal to it is plumbing: it lives in narrow, audited modules and is
not verified, so no proof effort or solver budget goes to it.

**Must be verified**, because it answers the question:

- which model operations run, in which order, on which weights (the certified plan and program, and the weight
  placement);
- which state each request reads and writes: its KV cache pages, recurrent state, staged step tables and peer windows
  (memory safety, and request isolation up to the items that one kernel call is handed);
- which inputs each request's operations read and what it emits: its prompt token ids and decode parameters in, its
  token ids and ends out, each token read back from that request's own logits row (exact token-transcript fidelity);
- every serving, scheduling and memory decision that can change any of the above: admission, preemption, slot and
  page ownership, rank agreement.

**Belongs in the audited trusted base**, not in Verus, because it is plumbing:

- HTTP and TCP transport;
- OpenAI JSON request parsing and response formatting;
- command-line and server-configuration parsing (the model's own `config.json` is read by `ConfigReader`, plain Rust; the
  reference graph built from it is the specification, read and tested, not proved: trust row REF);
- logging, metrics and diagnostics;
- raw vendor FFI wrappers, one vendor call each;
- GPU kernels: what is trusted of each, never proved, is the memory it touches, its integer facts and its exact copies.

**How plumbing is kept.** Each plumbing module is narrow and audited: a trusted crate (`runtime/submission/`, `support/sha256/`, `support/real-axioms/`, or under `std/drivers/`) with its trust
assumption, or plain Rust outside the theorem's statement (the theorem is stated over token ids). It forbids `unsafe`
(`#![forbid(unsafe_code)]`) unless it wraps FFI. It meets the verified core at a tight, typed boundary: verified code
receives typed values (a typed request, a leased runtime) and hands out typed values (a window of logged events), and
never relies on plumbing for a fact about the question.

**Both errors are architectural defects**, and a review flags either one:

1. Logic that answers the scientific question (serving, scheduling, memory correctness, weight placement) left
   unverified, in the trusted base or in plain Rust whose output no verified check accepts. Plain Rust whose output
   verified code certifies, such as a lowering, is not this defect.
2. Plumbing dragged into Verus proofs, such as HTTP or JSON parsing, which spends proof effort and solver budget on a
   question the claim does not ask.

Moving code across this line changes the trust base, so the move lands through normal review with its updated trust assumption and is disclosed in the guarantee documentation.

**A premise serves every conclusion.** What is proved of a running session (`release_claim`) has no premise: each of its conclusions stands
under its own conditions (`fact ==> conclusion`). So it is in every theorem under it: a fact that only one conclusion
needs is a condition of that conclusion, never a premise. Otherwise a false or unproved fact about one property, such as one request's numeric range, would
void every other property, physical safety included.
