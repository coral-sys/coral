## From the model to the GPU: three graphs

The model is a graph of operators; the GPU runs launches on streams. Coral goes from one to the other over three graphs, all plain data, and
proves each step down. A `Deployment` (`core/spec/src/execution/plan_verifier.rs`) holds them.

```text
 the authors' code, config.json
        |   by hand: trusted (row REF), tested
        v
 G1  reference model graph    Deployment.reference_graph : OperatorGraph
        |   Deployment.cert : RewriteCert, untrusted, checked by check_admissible
        v
 G2  optimized graph          optimized_graph(d) = derive(d.reference_graph, d.cert) : OperatorGraph    never written, only computed
        |   contracts and bindings, untrusted, checked by verify_plan
        v
 G3  execution plans         Deployment.plans : Seq<ExecutionPlan>           one a plan
        |   the session submits plan invocations and logs every call
        v
 a run                        Run : step graph, records, logs, device trace

 along G1 and G2: StepGraph, which steps exist and which one follows which
```

**The step graph is not a fourth level.** G1 and G2 say what one *model step* computes, for a text model one token position of one request (and one step loads the weights); neither has a loop.
Which steps exist at run time, and who is whose parent, is the `StepGraph` (`core/spec/src/model/graph.rs`), which the session grows as it
serves (`Lineage`, `runtime/session-tables`). It is the axis along which a graph is evaluated: a value is one node at one step
(`ValueId { step, node }`), and an input says how far back along which kind of parent it reads (`DepWindow`), so attention reads all earlier
positions and a recurrent layer the one before. The window also says which steps of its range it takes (`Pick`): each one; each one and all of the
reader's own *group*, the steps that are computed together, those after the reader too, as the positions of one image are; or those that end a block of `k`,
counted from the chain's first step. What memory keeps follows from the windows; it never allows a read. The plan verifier takes a plan that reads the ends of
blocks (`reaches`, `plan/units/src/key_forms.rs`); it asks there that the read has the cell of a kept value's own fact and that the plan names an earlier unit which writes there (`closed_blocks_stored`, `plan/dataflow/src/closed_block_reads.rs`), and verified startup asks that this unit writes by the slots of that store (`block_written`, `runtime/execution/src/session/names/step_write.rs`). Verified startup takes a graph that reads groups only for a rule with a kind of value whose batch tokens are computed together (`VerifiedStartupError::Group`, `runtime/execution/src/session/startup.rs`). G1 and G2 are evaluated over the same step graph, and lowering never changes it.

**Model step, plan invocation, scheduler iteration and graph capture are four different things.**

- A *model step* (`StepId`) is one node of the step graph, as above.
- A *plan invocation* runs one execution plan; in the proof, `PlanInvocation` says what that run was. A batch can cover many model steps, including those of several requests, and
  several of one prompt. A copy between GPU and host memory (`InvocationKind::Copies`) and a table update (`InvocationKind::Update`) are plan invocations too, and run
  no model step.
- A *scheduler iteration* (`Scheduler::schedule`, `server/worker`) is one pass of the serving loop's scheduler (`Scheduler`), in plain Rust. It may launch no plan invocation, one or
  several, and may wait for one in flight.
- *Graph capture* (`Backend::capture`) records the launches of an execution plan in a graph object of the vendor. It runs nothing;
  sending the captured graph (`Backend::replay`) is another way to submit a plan invocation, as described below.

**G1, the reference model graph.**

- *What it is.* The model as its authors define it. Its nodes are operators on whole tensors. Each has an exact meaning over the real numbers
  (`OperatorSemantics::exact`), but for those that leave a choice open, such as the choice of experts and a sampler that is not greedy: for these the model says which
  results are allowed (`OpSpec::decides`, in the core `OperatorSemantics::rel`). Its leaves are the weights and what the client sends; the request's decode node is one of its nodes ([section 4.3](50-purity.md#43-invariant-o-the-output-is-a-node)).
- *Who produces it.* `ModelSpec::reference` of a model plugin (`std/models/<family>`), written by hand from the authors' code. It reads the checkpoint's `config.json`.
- *What is checked.* That it is well formed (`operator_graph_wf`), that the graph and the operator meanings of a plan are the model's own, and that the plan reads and
  writes the weights, what the client sends and the outputs in the model's number formats (`check_model`, which gives `model_matches`). So a plan builder cannot put another model in its place.
- *What remains trusted.* That it is the authors' model: trust row REF ([section 5](../guarantee/50-trust.md)). It is the specification, so there is nothing above it to prove it against.

**G2, the optimized graph.** Comments in the code also say "rewritten graph"; that is the same graph.

- *What it is.* What the plans compute: G1 with some nodes split into parts, for example over GPUs, computed more than once, or replaced by an equal small graph
  (`Rewrite`: `Partition`, `Replicate`, `ProvedLaw`). A node of G1 keeps its id and its full value; what a rewrite adds has ids of its own.
- *Who produces it.* Nobody writes it down. The plan builder writes a certificate, `RewriteCert`, with a rewrite for each node that changes, and G2 is `derive(g1, cert)`.
- *What is checked.* `check_admissible` gives `admissible_data`: parts cover their range once, lengths are whole, laws read every input of the node they replace, G2 is acyclic, and no
  decision (`OpKind::Discrete`, such as the sampler or the choice of experts) is split, copied or replaced. Each law (`std/rewrites`) is proved once, in its plugin, to
  be exact over the reals; the library check at the start gives that for the laws that the certificate uses (`policy_env_ok`). Both together are `admissible`.
  `derive_expansions` computes G2's nodes for the later checks and is proved to agree with `derive`.
- *What carries over from G1.* Evaluated exactly, G2 has G1's value at each node of G1, wherever nothing behind that value is missing or wrong (`rewrites_keep_reference`), and
  G1 has a value there too (`reference_names_full`). The second also needs that each node of G1 has the length that its operator gives (`check_exact_lens`) and that no
  slice is of padded values (`check_pad_slices`). Both hold for every way to settle what the model leaves open, such as which of two equally good
  experts a batch token takes, the same way in both graphs. Both are part of `release_claim`.
- *What remains trusted.* Nothing of its own but the few facts about real functions (assumption `real-functions`).

**G3, the execution plan.** There is one for each size of plan invocation, for example a batch token each of up to 8 requests, one that loads the
weights, and those that update the block tables.

- *What it is.* An `ExecutionPlan`: units in the order in which they are submitted, the number of streams, the sync edges between units, what has to hold in memory at entry and what
  holds at exit (`MemAssert`), and the argument frame: the range of each parameter and the place of each buffer. A unit runs one kernel contract, and
  its `Binding` says which nodes of G2 it computes and which values its ports hold. One unit may compute several nodes, as a fused kernel does.
- *Who produces it.* A plan builder, from G1 and the device's kernel catalog. It is untrusted.
- *What is checked.* `verify_plan` checks every plan as the server opens. The table below lists the checks that tie it to G2. `verify_deployment` also asks that every contract is
  an instance of the target's own declaration of its kernel.
- *What carries over from G2.* If the entry assertions hold and each unit keeps to its contract's bytes and copies exactly, the plan invocation ends with its exit assertions, and what it stored are
  the values of one evaluation of G2, except those that depend on a missing, non-finite or wrong number (`lemma_compose`).
- *What remains trusted.* That each kernel keeps to the bytes of its contract and copies exactly (assumption `kernel-contracts`), and that the declaration from which the contract comes is right (assumption `kernel-declarations`). That a
  kernel keeps the items of one call apart (item isolation) is trusted as well. That a computed result is right is expected. Neither is a premise of the claim: by each
  measure of an acceptable result that refuses a number, only the tokens computed from it fall out of the claim ([what is proved](../guarantee/05c-what-is-proved.md)).

| From, to | What ties them | Checked by, once at the start | Proved |
| --- | --- | --- | --- |
| G1, G2 | every rewrite is a law exact over the reals | `check_admissible` and the library check; for the second lemma also `check_exact_lens` and `check_pad_slices` | `lemma_rewrites_keep_reference`, `lemma_reference_names_full` |
| G2, G3 | *bindings*: each unit computes the nodes it names, from the inputs that G2 gives them (`bindings_static_ok`) | `check_static_bindings` | `lemma_compose` |
| | *reaching definitions*: each value or index that a unit reads was stored before, and nothing wrote over it since (`reaching_defs_ok`) | `check_reaching_src`, `check_reaching_int`, `check_values` | `lemma_compose` |
| | *conflicts and frame*: every access lies in the plan's buffers, and of two accesses to one byte, one of them a write, one is ordered before the other (`plan_accesses_safe`) | `check_accesses_in_frame`, `check_conflicts` | `theorem_physical_safety` |
| G3, a run | every call that a GPU was sent is a launch of a plan invocation's plan, sent once (`calls_ok`): on no condition. If the devices and the host did what the log says (`execution_assumptions`), each call was also ordered after what it waits for (`submission_prefix_rules`) and each plan invocation found its integer entry facts true; with `device_ok`, its stored values too | the session, as an invariant that each of its calls keeps | `theorem_serialization` (overlapped launches act as one after the other), `theorem_serve`, `theorem_physical_safety` |

`theorem_release` puts the chain together as `release_claim`, and `CheckedExecution::serves` gives it for the running session. The submission log (`runtime/submission`, trusted) is what ties the last
row to the calls that were made. What the devices and the host did with them is trusted (`execution_assumptions`: they ran what the log says, in its order, and each kernel stayed in its contract's bytes), and so is that
the kernels copied exactly and left the integer facts that their contracts state (`device_ok`).

**A captured graph is not a level either.** A backend may record the launches of an execution plan in a graph object of the vendor (`Backend::capture`) and send them by one call (`Backend::replay`). It is another
way to submit G3. That each replay is of the launches that the plan names is proved from what the capture recorded (`replays_match`); that the vendor's object
acts as those launches, and that the capture and the log recorded what was captured and sent, is trusted (assumptions `graph-faithful-replay`, `simt-capture-replay`,
`record-capture`, `graph-edges`, `record-replay`), and it is believed of a graph of any length: a card has to compare the longest plan of each number of GPUs with its launches, and the lists in `release/replays/*` name the plans that were compared.

**A device that runs compiled programs has the same three graphs.** On a TPU a unit is one launch of one compiled program, and its contract may be that of several kernels, one after the other: a value that passes from one to the next is a node of the
body and lies nowhere in memory. The chips of one host are one device of the plan. The cut over them is a cut of G2 as over several GPUs, with one rank for each chip, but one program computes all ranks, so the plan has no collective and no second device. On which chip an array lies stands in the
program's data, and the start holds that against the contract of every launch ([the design](../designs/compiled-steps.md)).

**The limits of the chain.**

- G1 is written by hand and trusted. An error in it is an error in the specification, and no proof sees it.
- Numbers are related only up to each kernel's rounding. In a run each operator's result has to be *acceptable* for its inputs (`OperatorSemantics::rel`), not exact, and for an operator that rounds
  that is a loose condition. Nothing says how close a kernel's result is to the exact one; no bound on the whole model is proved.
- That a kernel keeps the items of one call apart is a named condition (item isolation: `kernel_items_isolated` and `kernel_results_allowed`), trusted, not proved. So the chain alone does not say that a number
  of one request is independent of another request's in the same call.
- The link from G2 to G1 is proved for exact arithmetic. It says that G2 computes the same function as G1, not that a served number is the number that G1 gives.
- That a captured replay does what its launches do was compared on a card and is not proved.

## Why the IR is shaped this way

### 1. Why a static acyclic DAG instead of a general control-flow IR?

The forward pass of a language or diffusion model has a layer structure that is known when the server opens. The loop over steps is the engine's; each step is a straight-line DAG, and which step follows which is a DAG of its own, the step graph above. On a static DAG, proofs by induction over the graph, about data flow, the order of collectives, and memory, are cheap in Verus: no loop invariant has to be found for arbitrary control flow.

### 2. Why ops on whole tensors instead of MLIR or StableHLO?

Coral verifies that the server runs the right operations on the right weights and each request's own state. Each kernel's numeric accuracy is expected, and no part of that. So an op stands for a whole tensor operation (`Matmul`, `Attend`, `RmsNorm`, `GatedSilu`, `Rotate`, `Lookup`, `Sample`; `std/ops/dense`), not for the loops inside it. A production kernel often computes several ops at once, such as an add and a norm. Its contract then lists those ops as its body, bound to the nodes of the optimized graph that they compute, and an all-reduce is a contract whose body is a sum. This keeps proofs small, and no proof goes into a kernel's loops.

### 3. Why is the set of ops closed when a deployment is built?

A closed set gives exhaustive matching in Verus, one binary encoding, and a verifier that refuses what it does not know. Who closes it is the purity rule of [section 4.1](50-purity.md#41-what-core-and-the-serving-engine-never-contain): Core holds the interface of an op (`OpSpec`) and statements generic over it. The list (`OpList`) is built in a plugin, so a new op family is a plugin with its own lemmas.
