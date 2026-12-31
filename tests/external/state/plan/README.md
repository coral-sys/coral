# external-state-plan

## Role

What the plan verifier says of a graph that reads a value of an older step alone. The graph's own words can say it: an input with an edge and the distances `lo` to `hi`. The test takes the plans of the
outside Mamba-2, whose states are read one step back, and moves these reads further back, in the model and in the plans alike. One step back is accepted. Exactly two or three back is refused, and so are the last three without the step's own, by the
rule on keys (`PORT_KEY`), and by nothing else that comes before it.

The plan keeps Mamba-2's keys, which name the step before. So the test shows that this plan is refused. That no other key would do is by reading and not by this test: each form of a port in
`coral_plan_units::key_forms` (`reaches`) reads from the step itself on, exactly one step back, or all steps before the record.

It is apart from `external-state`, which is proved: this crate is plain Rust, a test run of a proved check. The kernels are made up by `coral-test-plans`, a crate of
Coral's own tests, which this crate may use by name, as the outside Mamba-2 does.

## Trust

None: test code outside the claim.

## Entry points

`read_back` in `src/lib.rs`; `tests/three_back.rs`.
