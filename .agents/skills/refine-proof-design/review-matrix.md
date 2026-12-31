# Coral proof-design review matrix and examples

Lookup table of review areas, cross-area failure combinations, and worked investigation probes for [`SKILL.md`](SKILL.md). Examples describe probes to run without claiming every listed configuration is served today.

## Area matrix (top-down vs. bottom-up)

Assign matching scopes to top-down and bottom-up passes, rotating combinations as evidence changes. Include runtime cost in every pass.

| Area | Top-down (derive what must hold) | Bottom-up (establish what happens) | First distinguishing case |
| --- | --- | --- | --- |
| Specification | Derive allowed observations from [`docs/guarantee/README.md`](../../../docs/guarantee/README.md) | Expand release conclusions and assumptions | Can a legal request always fail? |
| Model | Derive ops and positions from reference code and checkpoint | Trace graph through rewrite certificate and plans | Mixed prefill and decode with unequal lengths |
| Kernel | Derive effects and preconditions from kernel source and manifest | Match packed fields, strides, and specialization to kernel declaration | Non-dense stride where last row touches an extra byte |
| Verified startup | Enumerate what each op needs independently | Trace declarations, plan-verifier checks, and reachability | Omit a required state entirely |
| Memory and KV | Derive who can read a shared prefix and when storage can be reused | Trace leases, allocations, generations, and outstanding readers | Diverge after sharing, cancel one request, reuse its slot |
| Dataflow | Derive the exact writer for each live operand | Follow group members, record offsets, and read proofs | Same bytes from the wrong member after a nonzero prefix |
| Sampling | Derive permitted picks from logits, settings, and random input | Trace row selection, transfer offset, completion, and delivery | Correct pick with an old completion event |
| Speculation and recurrence | Compute retained state after partial acceptance | Trace draft writes, snapshot indices, and rollback | Accept part of a draft across ring wrap, then decode again |
| Distributed | Derive joint operation and ownership across ranks | Trace peer reads, communication, ordering, and local proofs | In-place gather with unequal launch indices, then swap ranks |
| Expert routing | Derive token-to-expert assignments and reductions | Trace padding, permutation, dispatch, and combine | Uneven load with an empty expert and a padded row |
| Plugins | Derive what an external plugin must supply | Follow it through root library, startup, and shared theorem | External recurrent model with two state widths |
| Performance | Predict critical work, bytes moved, and overlap for target hardware | Inspect actual kernel choices, synchronization, replay, and timings | Compare optimized overlap with a serial baseline on identical input |

## Cross-area combinations that break despite local success

Fix one configuration, input, and event history across all passes; label hypothetical schedules clearly.

- **Startup x kernel x model:** compare source-required fields, declared fields, and checked fields, including declarations hidden by an unbuilt plan. Verify the plan's contract matches the launch.
- **Dataflow x memory x sampling:** run two dependent tokens with staging reuse, then two requests with equal intermediate bytes; change only the writer or event and check read-back and client delivery separately.
- **Speculation x recurrence x grouping:** vary a draft token while holding target input fixed; follow a non-first group member across wrap and rollback and compare its next incoming state with the accepted prefix.
- **Distributed x expert routing:** place an empty expert on one rank; keep local results valid while omitting one joint contribution and check whether the serving theorem requires the joint evidence.
- **Performance x correctness:** replay a captured graph with overlapping submissions; verify intended order from comparable events and confirm verification did not silently switch kernels or insert a global wait.

## Example Coral investigations

Confirm every premise against the pinned revision before acting.

- **Packed kernel operands:** suppose a checker accepts an empty operand list for a kernel with pointers packed into one argument. Derive expected effects from kernel source and manifest independently of the declaration, and find where fields disappeared (if the planner dropped them, a stronger lemma over the plan cannot recover them). Compare keeping typed fields and strides once in the declaration against reconstructing them per consumer; test the hardest non-dense pitch, a present optional buffer, and a legitimate absent buffer.
- **Component (recurrent state):** for a gated delta net, derive incoming state reads and outgoing snapshot writes from model and kernel arguments. Compare with `KernelContract` ([`core/spec/src/execution/kernel_contract.rs`](../../../core/spec/src/execution/kernel_contract.rs)), plan arguments, plan-verifier checks, and startup checks. Remove one state-role tag in a fixture to test whether an independent check catches it rather than an earlier shape refusal masking it.
- **Boundary (binding vs. rename):** keep executable and contract fixed through a harmless internal rename (must open), then alter one relevant argument binding while preserving shape (must be refused against the kernel's own declaration, not the plan's copy).
- **Distributed execution:** match every participant to the same logical collective (`collectives_on_whole_joined_groups` in [`core/spec/src/claim.rs`](../../../core/spec/src/claim.rs), [`runtime/runner/src/runner/record/comm_calls.rs`](../../../runtime/runner/src/runner/record/comm_calls.rs)). Test unequal local launch indices for a valid group, and swap two participants' contributions in an ordered gather (a commutative sum can mask the swap).
- **End-to-end claim trace:** start from a real deployment and verified startup; trace two dependent steps through kept KV reads, sampling, read-back, and client delivery. Work backwards from `theorem_served` ([`runtime/serving/src/claim.rs`](../../../runtime/serving/src/claim.rs), asking `all_claimed`) through `CheckedExecution::claimed` and `CheckedExecution::serves` ([`runtime/session/src/execution_state/theorem.rs`](../../../runtime/session/src/execution_state/theorem.rs)) and `theorem_claim` to `theorem_release` ([`core/theorems/src/end_to_end/release_claim.rs`](../../../core/theorems/src/end_to_end/release_claim.rs)); for Coral's own server, which never holds the session and a stream together, `RunningSession::answers` states the same of every client. Confirm the run the proof describes is the run actually submitted.

## Worked overlap probe

Where submission overlap is supported, submit step B before step A completes, preserving A's state and reusing a staging slot only when allowed with a new generation. Record comparable submission and completion events (submission overlap alone does not prove concurrent GPU execution):

1. Confirm the optimized path reaches read-back and delivery; keep a serial baseline that passes correctness and fails the overlap condition.
2. Substitute an earlier writer with identical bytes, and separately substitute a completion event from the old generation; check rejection at each consumer (if an earlier check refuses first, test the later check directly and label that evidence local).
3. Report fake-device runs ([`tests/fake-driver/`](../../../tests/fake-driver/)), startup pass/refusal, real GPU results, Verus verification, and measured throughput separately. Retain the passing case and smallest failing controls in tests without adding synchronization merely to make the witness pass.
