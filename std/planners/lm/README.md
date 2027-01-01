# coral-planner-lm

## Role

The plan builders of any language model with one token a step. `plan` and `walk` place a model's graph on the GPUs, choosing every kernel from the catalog
value they are given. The crate uses no model and no kernel library: a target pairs them. The tests over the served models are in `tests/plans`.

## Trust

- **Any number of cards, any model** (`plan::halves::plans_on_gpus`): the plans of a model with one token a step, from what its crate says of it
  (`coral_plan_schema::token_step::TokenModel`), the catalog and its classes. It names no model; Llama is its first user. One card is a number of them on which nothing is cut but the nodes that a target names (`Parallelism::in_halves`). The cards, the classes and the pool are in `plan::one_card`.
- **A device of whole arrays without graphs** (`Parallelism::on_whole_arrays`): the target says so, and then each buffer has an allocation of its own and no plan is captured. Else the buffers of one step
  share storage where no unit needs both, and a serving plan may be captured. Nothing else in the plans changes.
- **Several ranks on one device** (`Placement::devices` names it more than once): each rank has buffers and a stream of its own. A device has one row in the device table and one table of pages, that of the first rank there. The devices are numbered from 1 on
  without a gap, and the reading host has the row behind them.
- **One unit for many** (`merge`): a pass over finished plans, for a device where each launch is a call of a compiled program. It takes neighbouring units into one with one launch, for as long as it may, and says what stopped it
  (`merge::NotMerged`). A value that nothing outside the unit reads leaves the plan with its buffer; a choice (an operator of discrete results) always stays an output. Several ranks on one device merge the same way. How far it goes is the target's setting (`merge::Merging`), which it may
  choose by what a plan is for, as by its step size: not at all, `n` layers a unit, a whole step. With one layer a unit, a layer's store of keys and values ends a unit. A unit that goes on past a store attends to keys that it has itself stored: the
  attention's port keeps the rows that a request had before the step, and the step's own come from the unit's body (`merge/own_rows.rs`). A read of another form ends the unit (`merge::NotExtended`). A unit whose kernel has such an operand (`OperandWire::Extended`) already stays as it is. No plan of a GPU goes through it. The origin of a merged contract (`Plans::origins`) names its parts, each with its
  own contract and origin; a start computes the contract from them and asks the target which program does what they do (`KernelDeclarations::program`). `merge::in_programs` puts that program's digest in, and refuses a unit without one.
- **What outlives a step** is data of the model (`StoreWire`, `RegionWire` there): stores of units that are taken together, and one buffer
  a region. The builder reads sizes and the graph, never a kind of state. `verify_plan` accepts plans with a state.
- **A kernel that computes and keeps** (`plan::keeps`): the walk keeps a value in front of its first reader. Where the catalog has a kernel that computes and
  keeps, and it covers more steps so than any does as they stand, the keeping goes up to the value. Such a kernel leaves the value in the store alone.
- **A kernel of two stores of pages**: a node may read kept values of two regions, the second of another store. A row of a store may lie in several arrays, each a region: the same nodes read all of them, and the first stands for the row. The kernel is told of the first
  region as `NeedWire::state` and of the second as `second`. It calls that store's tables by their role with `_2` after it, all of them: the page table, the slots, the
  starts, the lengths, the first pages; and its pages' parameter `pages_2`. A session tells stores apart by where their starts, lengths and slots lie, so a fact on
  the second store names no table of the first. A third store is refused.
- **The split over several cards** (`plan::halves::split`): a line for each operator says how the cards compute it
  (`coral_plan_schema::halves::DeviceOpSplit`) and which law judges the split. Llama's lines are `HALVES` of coral-model-llama31. A choice, as of experts, is made by
  the first card alone, and so is what a line says of its kind. The sampled token goes to the other cards for the next step, by one all-gather. Within the
  step only a kernel over both cards can bring such a value there; else the plan verifier refuses a plan in which a node there reads it.
  A state is cut like the value that makes it, and each card's store holds its part. A row that holds several values, as a recurrent layer's `[q | k | v]`,
  is cut inside each of them wherever it is made or kept: the line of the operator that takes it apart says how wide they are. Where one operator with the
  same words is cut in two ways, the second cut has a row of its own in the certificate, whose axis counts smaller units.
- **A kernel over all cards** (`plan::all_ranks`): an entry whose part is `AllRanks` covers a stretch of the graph on every card at once, joins included,
  such as a layer's experts. It is asked for a stretch whole, in one order: between two joins the first card's steps, then the second's. A node that no
  split halves is made once if only such nodes read it, or if it is the last; what the stretch gives is on every card.
- **A drafter, a small network that proposes the next tokens** (`coral_plan_schema::token_step::Proposer`, `plan::build_proposing`): one plan more after each class, whose record
  makes all draft tokens of a round. The network is a list of parts, each with its own graph and a rule that says which rows it has: every row of the record before it, a block of a few for each request, or one for each. It states no value, so `verify_plan` takes it as a plan that only proposes. No server has one. The network's weights are
  leaves of the model's graph that no step reads. That the model's row is still there when such a record runs is the sender's to see to.
- **Auxiliary input of a request** (`plan::build_with_extra_plans`, `plan::made`): one plan more that makes it, launch by launch, in the unit of a store that a number of its record says, and plans for records in which some step reads one.
  Every other plan stays as it is, but that it passes on the weights and has the store's buffer.
- **A plan that reads pages and writes none**: rows of a second kind, such as the rounds of block diffusion, each a step of its own beside the prompt's. Such a row reads the kept values of the steps along one edge of the graph
  without its own (`Reach::Along` with `own: false`), so its plan says of the pages what it finds and nothing at its end. The plan that writes them is an extra one (`plan::build_with_extra_plans`). `tests/external/block-diffusion` has both.
- **Pages and states that go to the host's memory and come back** (`plan::add_moves`): plans after all others, for a server that has such memory. A unit is one copy of the driver, of
  one piece of one page; a page's pieces are read off the first serving plan, and no other plan changes. What a drafter
  keeps in a page stays on the card. A server asks for them by `--host-cache-pages`.
- **The plan builders** (`plan`) are plain untrusted Rust. `verify_plan` checks
  everything they build, so a wrong rewrite, unit or frame is refused, never trusted. They name no vendor and no kernel
  and do not depend on a kernel library. `plans` and `tp2` of coral-model-llama31 build nothing: they are what the builders are told of Llama.

## Entry points

- `plan::Plans::planned`: the deployment as the shared start of a server takes it, with what each plan is for
  (`coral_plan_schema::planned`). `Plans::uses` is that word alone. The roles and the names of buffers stay here.
- `plan::on_one_gpu`: the plans of any model on one GPU.
- `plan::halves::plans_on_gpus`: the plans of any `TokenModel`. The target says on how many cards it serves the model and gives the model's lines.
- `plan::{LAST_PICKS, PREV}`: what a plan has more where a step may take its token from the step before on the device, when the
  host has not read it yet. `TokenModel::fed` (`coral-plan-schema`) puts that edge into any finished model; one served target has it, `tpu-v6e`, which has two steps under way.
  The two are the sampler's buffer, kept from one record to the next,
  and the parameter that says how many entries the last record wrote. The builder follows the graph's feed edge and
  has no switch of its own. On two GPUs one step after the sampler
  gathers the picks to both.

<!-- toolchain-pins: generated by coral/tools/publish.py --pins from the pin files; do not edit -->
## Toolchain

Built and verified with exactly these versions. The linked pin files are the single source of truth.

| Tool | Version | Pinned in |
| --- | --- | --- |
| Verus | release `0.2026.12.27.fb52791` | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`[workspace.metadata.verus] release`) |
| Rust | `1.100.1` | [rust-toolchain.toml](https://github.com/coral-sys/coral/blob/main/rust-toolchain.toml) (`channel`) |
| vstd | `=0.0.0-2026-12-27-0304`, from crates.io | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`vstd`) |
| cargo-strata | `0.16.0`, commit `1218361282d4a1f2cdd45cc665d936c66922ceb4` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`CARGO_STRATA_REV`) |
| verus-lint-ast | `0.8.119`, commit `1c38fa77a26b8a23e09db17682ca8f22cd963322` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_LINT_REV`) |
| cargo-verus-mutants | `0.20.10`, commit `879a7fc276873798407b85db65b89fa5b8cba463` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_MUTANTS_REV`) |

To prove a crate of your own on this one, set `VERUS_Z3_PATH` to the full path of the `z3` that the Verus release has beside its `verus` program. `cargo verus` works without it, but then builds `vstd` and every crate above it again at each call.

The gates (crate layering, source rules, planted controls) run these tools at these commits. Install one with `cargo install --locked --git <repository> --rev <commit> <tool>`; each repository is the `_GIT` line beside its `_REV` in lint-tools.env.
<!-- /toolchain-pins -->
