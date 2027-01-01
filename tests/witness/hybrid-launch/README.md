# coral-witness-hybrid-launch

## Role
A launch over two stores of state in one piece of memory, as a hybrid model has them, written as an engine and a model's author would write it and checked by Verus against `support/slot-ownership` (leases that carry the value of a region: `Free`, `Writing`, `ReadShare`) and `runtime/plugin`'s `step_state` (how a launch binds a store, and the one door for a store's own calls). The stores keep no value of their own: what a request slot holds is the value of the leases it lists. It shows that the interfaces fit together end to end (`example::example_run`): two stores launched with one step of the clock; a prompt piece (several positions of one request in one launch); a step that reads and appends to the page the step before it wrote while both are in flight; a shared prefix read by two requests of one launch through their own shares; a token with a proposed token, the proposed one then rejected; and (`transfers`) two copies to the host that end in the other order, a restore, and a failed copy that gives its place back. The plan's layouts are in `src/plan.rs` alone. Whoever implements `StepStateBinding` for a new kind of state starts at `src/stores.rs`.

## Trust
None: a test, never reached by a shipped build. The queue that takes a launch's words is a trait (`LaunchQueue`); the tests implement it with one that keeps what it was sent.

## Entry points
- `launch::HybridSession`: the generic launch of two stores
- `example::example_run`: a run over the two example stores
- `cargo test -p coral-witness-hybrid-launch`
