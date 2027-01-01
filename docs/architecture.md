# Coral architecture

Coral guarantees that for every request admitted to a running serving session, every token placed into that request's output stream is explained by the pinned reference model on that request's own prompt, prior outputs, and decode settings, with nothing from any other request's conversation, up to kernel floating-point rounding and subject to the trust assumptions below. It maintains this guarantee while leaving optimization, scheduling heuristics, and GPU kernels free to run at full speed.

## Structure and responsibilities

Coral separates untrusted optimization and scheduling from a small verified core that checks plans at startup and manages request state at runtime:

![Coral four-stage verification pipeline from reference graph to optimized graph, execution plan, and serving runtime](assets/coral-pipeline.svg)

*(Rewrites split, copy, or replace individual operators; having one kernel compute several operators at once is decided in the execution plan and checked there.)*

- **Reference model graph (trusted, tested):** a hand-written whole-tensor operator graph defining one model step for a single request, paired with pinned weight files. It is the model specification and is tested against the model authors' code rather than proved.
- **Rewrites and rewrite checker (untrusted proposal, verified checker):** untrusted optimization code proposes rewrite steps that split, replicate, or replace operators with algebraically equal subgraphs. A verified checker replays each step against laws proved for exact numbers to derive the optimized graph.
- **Planner and plan verifier (untrusted planner, verified checker):** an untrusted planner lowers the optimized graph into fixed-shape execution plans (concrete sequences of GPU kernel launches, fused kernels, buffer bindings, memory offsets, and optional captured graphs). The verified plan verifier checks every plan at startup against the optimized graph and kernel contracts.
- **Serving session, page stores, prefix cache, and output streams (verified):** the verified runtime core that owns active request state, allocates fixed-size key-value (KV) cache pages and recurrent state units, consults the verified prefix cache, validates steps, orders stream waits, tracks completion, and places each picked token into its request's output stream.
- **Scheduler (untrusted, free):** decides which active requests share a step, which prompt runs first, which verified plan to run, and when to evict or offload. It has no call that names a physical page.
- **GPU kernels and their contracts (trusted):** production vendor libraries and compiled GPU kernels, each behind a trusted contract declaring its memory bounds, integer invariants, exact copies, and operator meaning.
- **Plain server around the session (trusted, audited):** HTTP framing, connection handling, and the serving loop that routes each network connection to its request's output stream.

## From the reference model to GPU launches

Before accepting traffic, Coral verifies that the GPU launches the server will submit carry out the reference computation:

1. **Deriving the optimized graph.** Untrusted optimization code emits a sequence of rewrite steps over the reference model graph. The verified rewrite checker replays them against algebraic laws proved for exact numbers. If a rewrite drops a cross-GPU reduction or splits a tensor with a gap or overlap, startup refuses it.
2. **Lowering to execution plans.** An untrusted planner lowers the optimized graph into fixed-shape execution plans, including fused kernels that compute several graph nodes in one launch, scratch buffer assignments, weight bindings, and optional captured graphs.
3. **Startup verification.** The verified plan verifier checks each plan's dataflow, shapes, weight bindings, and live buffer lifetimes against the optimized graph and kernel contracts, refusing any plan that overwrites a live buffer or binds the wrong weight. Verified startup also pins weight files by hash and checks that the load plan places every weight where the step plans read it.

Because every accepted plan passes these startup checks, every row of that plan computes the optimized graph's operators (which equal the reference model's values in exact arithmetic) under the kernels' contracts, independent of which request occupies that row at runtime.

## Isolation across batch changes

Live serving packs changing subsets of requests into each step as requests arrive, finish, or are compacted into new batch slots. Coral isolates requests across these changes through request-keyed state, verified memory stores, and completion tracking:

- **Request identity vs batch row index.** A request's token history, KV-cache page table, recurrent state unit (stored separately from KV pages in a state store), decode settings, and session output stream are tracked by request identity, never by batch row index. Row numbers are assigned anew on every step. When a batch is compacted or requests join and leave, a continuing request's state and page pointers move with its identity to its new rows, while finished requests leave their old rows behind.
- **By construction vs checked before a step.** By construction, each request holds at most one place in a batch, with one or more rows (one row per token for prompt chunks or draft tokens), and advances to its next valid position: the scheduler does not say from which earlier step a request continues and has no call that names a physical page, while the verified session tracks positions and builds step page tables from its verified stores. Before submitting a step, the verified session checks that every scheduled request is active, that the batch fits the chosen verified plan, and the facts about the step's tables, refusing any invalid batch before the GPU sees it.
- **Prefix sharing, page reuse, and host offload.** The page stores and prefix cache are verified parts. The verified session gives a request another request's kept entries as its own past only when its own text so far begins with the exact text they were made from. A page or state unit that is later returned and reused may still hold old bytes from an earlier request; what is proved is that a model step's tables never name those old bytes as the new request's past (that a kernel lets no result depend on them is part of the kernel isolation assumption below). A running request's own last page can be appended to step by step. What waits for an observed completion of every in-flight invocation using it is reassigning a GPU page to another request or writing a host staging slot again (including across host offload and restore). The verified session orders required stream waits and logs every call.
- **Readback and token emission.** On the GPU, the model graph's decode node picks each request's next token from its own logits row. Only after the session observes that readback has finished does verified code read each picked token, check any speculative draft tokens so that no draft token becomes part of an answer unless the model itself gives it, and place each token into that request's output stream. Plain Rust has no access to the raw readback buffer; that the plain HTTP layer hands each network connection its own stream is audited and tested (trusted), not proved.

## The boundary of trust

Coral proves the **running serving session** from typed request to output stream: rewrite soundness over exact numbers, execution-plan refinement under kernel contracts, and the session control plane covering batching, KV paging, prefix caching, host offload and restore ordering, draft-token checking, buffer lifetimes, and readback synchronization.

The trust boundary sits at narrow kernel contracts so production vendor libraries and compiled GPU kernels can run at full speed today, while external kernel verifiers can discharge those contracts over time without changing session proofs. Narrow plumbing outside the serving question, such as HTTP transport and one-call driver wrappers, stays audited rather than proved.

Five published limits apply:

- **Kernel memory, integer facts, and copies are assumed; right numerical results are expected, not assumed.** Each kernel binary is assumed to stay within its declared memory bounds, uphold its integer invariants, copy bytes accurately, and match its contract text. Numerical accuracy is not a premise: if a kernel returns a wrong finite number, only tokens computed from that value lose the value guarantee, while unrelated tokens keep it. Tests on a GPU can show that a kernel is wrong, but no server asks for one.
- **Row isolation inside a batch is assumed, not proved.** Coral proves the host hands each request the right pages and row indices, but assumes each kernel binary does not mix rows within a batch (some contracts allow a kernel to load a cache row that belongs to another request). For kernels that sort tokens by expert (all three H100 targets), even this isolation is not assumed when other tokens choose other experts (see "Item isolation" in [trust assumptions](guarantee/50-trust.md)).
- **A numerical fault can escape detection.** A kernel can overflow internally and store a wrong finite number that the server never detects, silently affecting tokens computed from that value.
- **Floating-point rounding can vary with batching.** Because kernels can accumulate differently across batch shapes, a request batched with others can round differently than when run alone.
- **Safety, not liveness.** The claim says what an answer is, not that or when it arrives.

Outside the kernels, Coral trusts the hand-written reference model graph and weight mapping (tested against the authors' code), kernel contract declarations, audited HTTP and one-call driver wrappers, vendor drivers and collective libraries, OS process isolation, hash collision resistance, and the compiler and verifier toolchain.

## Where extensions fit

Coral's core is model- and hardware-agnostic so most extensions plug in with verification effort proportional to the change (a few known cases still require editing the core; see [platform and ecosystem](architecture.d/21-platform-and-ecosystem.md)):

| Extension | Where it plugs in | What it brings |
| --- | --- | --- |
| **Model** | Reference model graph | Hand-written reference graph and weight layout; checked at startup with no new proof when built from existing operators |
| **Scheduler** | Untrusted side of the runtime | Batching, ordering, and eviction or offload timing heuristics; no new proof. A new **prefix cache policy** is a verified part and brings its own proof |
| **GPU kernel** | Execution-plan boundary | A trusted contract for memory bounds, integer invariants, and operator meaning; checked at startup (tests on a GPU can catch a wrong kernel, though no server asks for one), with no new proof when the engine already checks its table and state layout |
| **Operator or rewrite rule** | Graph refinement stage | For a rewrite rule, one local proof of exact-number equivalence; for a new operator, its exact meaning and a local proof that its checks and code agree with it |
| **Device backend** | Below the execution plan | One local backend proof for submission, memory, and synchronization, plus audited one-call driver wrappers |

**Coral on TPUs**, where a compiled program is a kernel: [a walk through the code](designs/tpu-walkthrough.md) and [the design](designs/compiled-steps.md).
Llama 3.1 8B has two targets there, `tpu` and `tpu-v6e`. Neither is claimed yet: no TPU has run the server that this tree builds. The page of each says what is proved, believed and not shown ([`tpu`](guarantee/05k-target-tpu.md), [`tpu-v6e`](guarantee/05k-target-tpu-v6e.md)).

## Where to go deeper

- **Design rules, vocabulary, and review guidance:** [architecture.d/README.md](architecture.d/README.md), [architecture.d/00-terms.md](architecture.d/00-terms.md), and [principles.md](principles.md).
- **Formal claim and trust assumptions:** [understanding-serving.md](understanding-serving.md) (why comparing outputs is not enough, and what the specification allows), [the guarantee ("What is claimed")](guarantee/README.md#what-is-claimed), [serving-specification.md](serving-specification.md), and [trust/README.md](../trust/README.md).
- **Running, verifying, and building on Coral:** [getting-started.md](getting-started.md), [serving-reference.md](serving-reference.md), [verification.md](verification.md), and [development.md](development.md).
