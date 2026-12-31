# external-planner

**Nothing runs here.** The kernels' contracts and code digests are written by hand and held against no kernel and no declaration, there are no weights, and no number is computed. What is
proved of a run assumes that each kernel keeps to its contract.

## Role

A planner written outside Coral, in ordinary Rust. From a model's graph it decides alone in which order and on which streams the kernels run, where each value lies in memory and what waits
for what (`src/schedule.rs`), and writes that down as Coral's plain data (`src/contract.rs`, `src/plan.rs`). Coral's plan verifier then says whether the plan is one of the model. The planner
is not trusted: a wrong plan is refused, whoever wrote it. `src/model.rs` has two shapes of models with work that nothing orders, and `check/` the client that asks, its proof and the tests.

One helper of Coral's is used, `coral_plan_schema::pieces`. It runs after order, streams, waits and places are fixed and chooses none of them: for a read whose source is stated with other bounds,
here each weight's, it writes the hint by which the verifier finds the source. A wrong or missing hint is refused.

## What is proved

By Verus, for every plan of every planner (`check` in `check/src/lib.rs`, by its `ensures`). A yes says that the plan's graph is the model's (`model_matches`), that its rewrites keep the model's
values (`rewrites_keep_reference`; here they are the identity, so this says little), and that the plan `gives` the token: it has units, one of the host's reads the token, and at the end of each run
the host's memory holds, where that unit reads, the token of one valuation that explains every value by the graph. That the unit read these very bytes is Coral's `output_fact::lemma_read_to_exit`, which
`check` does not call. That holds of a run on two conditions: every unit kept to the bytes of its contract and copied exactly, and what
the plan states at its start was true. A value that a kernel got wrong or reported as failed is named (`marks`), not excluded. An empty plan gets a no. Two schedules of one model need no
second proof.

## What is tested

`check/tests/plans.rs` reads all this from the data that the verifier accepted, for one value of the model.

- Two orders of two branches are accepted: each branch to its end (1,536 bytes of working memory), or both side by side (2,304). Each node of the model has a unit of its own.
- On two streams no unit of one branch is ordered against one of the other, so they may overlap in time. The places of one are not free for the other: 2,816 bytes.
- Twelve graphs drawn by a seed are accepted in all three ways, and each has two orders.
- One thing changed in an accepted plan is refused, by rule, place and cause: two units exchanged, a wait left out, a value put where another is still read.

## What it does not show

- **`verify_plan` is not enough to serve.** `verify_deployment` also holds each contract against the declarations of the target's kernels, and only its result opens a session.
- The verifier says that a plan is right, not that it is fast.

## Crates of Coral's, and why

The planner: `coral-plan-schema`, the plain data. The client: `coral-plan-verifier` (`verify_plan`, `output_fact`), `coral-plan-ir` and `coral-plan-dataflow` (the types and the bound of a library that it takes),
`coral-op-dense`, `coral-format-tensor` and `coral-decode-rules` (operators, number formats and the rule of one token a step, which the verifier asks for), `coral-spec` (the words of the statement) and
`coral-theorems` (`lemma_compose`, which carries a checked plan to its runs).

## Trust

None: test code outside the claim.

## Entry points

`planned` (a model and a `Strategy` to a deployment), `schedule::choose`, and `check` of `external-planner-check`.
