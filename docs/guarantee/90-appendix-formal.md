## Appendix. Formal definitions

Where each part of the specification is defined in the code on `main`. The
theorem over them, for a run, is `theorem_e2e` (`runtime/execution/src/session.rs`); what is proved of a running session is
the release claim, `release_claim` (`core/spec/src/claim.rs`), of that session's record (`ExecutionState::trace`):
`CheckedExecution::serves` (`runtime/session/src/execution_state/theorem.rs`), by `theorem_claim`
(`runtime/session/src/execution_state/theorem/shown.rs`). Every token that a server sends, and every end of a stream, passes the one
gate that asks it (`Gate::release_token`, `runtime/plugin/src/plugin/serving/gate.rs`). Each call of a running session that may
change it, but `close`, hands the claim to its caller (`RunningSession::all_claimed`, `runtime/serving/src/running.rs`).
A part with no definition says so.

| Specification | Formal definition |
| --- | --- |
| operations and their relations (2.1, 2.2) | `OpSpec` (`graph/ir/src/plugin/op.rs`): `exact` is the exact function, `rel` the acceptable results; `operator_semantics_of` gathers a deployment's operations into one `OperatorSemantics` (`core/spec/src/model/eval.rs`). An erroneous value is `Outcome::Fault` or `Scalar::NonFinite` |
| the reference (2.1) | `ModelSpec::reference` (`plan/schema/src/config.rs`), an `OperatorGraph` (`core/spec/src/model/graph.rs`) unrolled over the steps of a `StepGraph` |
| token rule (2.3) | the `Sample` op (`std/ops/dense/src/sample.rs`) for which tokens one logits row allows; `token_cut_ok` (`std/decode/rules/src/token/shared.rs`) for the stop tokens and the token limit |
| laws and rewrites (2.4) | `LawSpec` (`graph/ir/src/plugin/law.rs`), `RewriteCert` and `LawEnv` (`core/spec/src/optimization/rewrite.rs`, `core/spec/src/model/graph.rs`), `admissible` and `policy_ok` (`core/spec/src/optimization/preservation.rs`) |
| explanation (2.4) | `explains` (`core/spec/src/model/eval.rs`): every value a valuation names is an acceptable result of its operation on the values before it, or belongs to an item that faulted or missed (`run_taint`, `core/spec/src/execution/run.rs`). `serve_holds` (`core/spec/src/execution/run/emissions_explained/serve_holds.rs`) says one valuation explains the run and names the value of every emission, and every clean emission equals its value in that valuation. `clean` (`core/spec/src/model/eval.rs`) says that nothing the emission depends on is in a set: the faults (`run_faults`, by `item_faulted` of `core/spec/src/execution/kernel_contract.rs`) and the misses (`run_misses`, by `item_missed`). A rule asks both of a token (`lemma_clean_taint`). `request_dependencies_and_leaves_valid` (`core/spec/src/serving/request.rs`) says whose values a step reads |
| event stream (3.1) | not defined. `Deliveries` is the engine's delivery history, `OutputLog` the chunks sent |
| `Stream-OK` (4), tokens (4.2) | not defined as one statement. For one client and its clean outputs: `one_client` (`core/spec/src/serving/response.rs`), in the words of `answer_explained` (`core/spec/src/model/explanation.rs`), proved of a session's record by `theorem_one_client`. For all clients together, on one valuation: `all_clients_on` (`core/spec/src/serving/response.rs`), by `theorem_all_clients`. What it says in a decode rule's own words is `lemma_answer_read` of that rule: for tokens `std/decode/rules/src/token/sample_one/answer.rs`, for blocks `std/decode/rules/src/block/refine/answer.rs` |
| ends and refusals (4.3) | `End` and `SubmitError` (`runtime/plugin/src/plugin.rs`). The release claim covers only whether a request ended as `End::Done` (`client_may_have_read`, by the rule's cut) |
| where the numbers behind a token come from (the second statement of 05) | `run_accepts` (`core/spec/src/serving/any_relation.rs`), by `lemma_each_number_computed` and `theorem_client_by_the_run` (`core/theorems/src/serving/run_measure.rs`) |
| every admissible family (2.2, 4.6) | `claimed_by_any` and `fits` (`core/spec/src/serving/any_relation.rs`), by `theorem_release_any` (`core/theorems/src/serving/any_relation.rs`); where every contract that the plans run is right by it, `theorem_right_contracts_any` (`core/theorems/src/serving/run_measure.rs`) with `lemma_clean_taint` (`core/theorems/src/execution/run/run_miss.rs`) (the first statement of 05). For one client: `answered_by_any` (`core/spec/src/serving/all_runs.rs`), by `theorem_client_answered` (`core/theorems/src/serving/response/any.rs`) |
| fail-stop (4.4), stronger properties (4.5) | not defined, but for what `all_clients_on` says of `per_segment` |
| the physical run (5) | `Run` (`core/spec/src/execution/run.rs`); `physical_safety_holds` (`core/spec/src/execution/run/physical_safety/holds.rs`) |
| hypothesis K (5.2) | `device_safe`, `device_ok` and `contracts_declared` (`core/spec/src/execution/run/device_assumptions.rs`), of the contracts that the target's declarations give and of the checked copies (`declared_by`, `plan/devices/src/declared.rs`). That the items a token was computed from did not miss (`run_misses`, `core/spec/src/execution/run.rs`) is no part of it: the claim asks it of each token |

The conditions of `release_claim`, and what no condition states, are listed in
`coral/core/spec/premises/` (one file per row), and the trust assumptions in `coral/trust/assumptions/` (one file
per row), with `coral/trust/README.md`.
