# coral-planner-block-diffusion

## Role

The plan builder of any block-diffusion model whose graph has the form that `plan::build` asks for: one client input, one block
that each round emits, and the weights on a load step. It makes three plans for one device, one request a plan invocation: the
load of the weights, the intake of a request's prompt, and a round. It chooses every kernel from the catalog value that it is
given, and uses no model and no kernel library: whoever serves a model pairs them, as `tests/plans` does with the model of
`std/models/diffusion`.

## Trust

None. The crate is plain untrusted Rust and names no vendor and no kernel. `verify_plan` checks everything that it builds.

## Entry points

- `plan::build`: the plans of a model given by its own graph, with the kernels a catalog offers.
- `plan::{BlockTarget, BlockPlan, BlockPlanRefusal}`: where the plans run, what comes back, and why there is none.
- `BlockPlan::planned`: the deployment as the shared start of a server takes it, with what each plan is for.
