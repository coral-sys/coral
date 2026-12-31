# config/lint-rules: source rules

Each file here is one verus-lint rule instance, named by its id (`verus-lint.toml` includes the directory). Every rule
has a negative control: a planted input it must refuse, for the intended reason, in `tools/lint_tests/`.

## Two kinds of rule

- **Structural invariants** are permanent. They state a property the design always has: layer purity, the trusted
  inventory, fail-closed FFI, models as data, size caps, closed-by-default specs. Write one as a property of the code's
  shape (what may import what, who may mint a token, what a crate may contain), not as a list of banned names.
- **Migration ratchets** are temporary scaffolding. While a migration runs, a ratchet keeps the old form from growing
  back: a presence ratchet over its remaining uses, or a `deleted-names-*` rule whose `allow` list only shrinks.

A rule at level `note` is a report: its lines are printed, and it refuses nothing. `plain-exec-fns` gives the
executable functions of verified crates that Verus does not check, and `no-plain-calls-requires` the calls of verified
functions with a `requires` from code Verus does not check; a pull request is shown the ones it adds.
`crate-classes` gives each crate its one class: verified, proposer, trusted or shell. Its `tiers` table says which class
may use which, and lists what breaks that today; the list only shrinks.

`no-plain-calls-requires` refuses a call of a verified function with a `requires` from code Verus does not check, except
from the crates its `pending` lists, whose calls are notes until the last one is gone. If two pull requests each remove
one of a crate's last two calls, both pass and main then fails for the crate's leftover line: delete the line.

## Delete a ratchet when its migration is done

A migration is done when the old form is gone from main and no open pull request still migrates off it. The pull
request that finishes it, or the next cleanup, deletes the ratchet, every rule that only bans the old form's names,
their controls and their lint baseline rows. Do not keep a dead name's ban as a tombstone: each one costs lint time,
can collide with a new item that reuses the name, and keeps a removed design visible in the tree. Once the old form
is gone, the structural invariants and review keep it from coming back.

## The zones: what keeps a serving block movable

[docs/architecture.d, section 3](../../docs/architecture.d/40-layers-and-owners.md) defines the zones (Core <- serving blocks <- plugins <-
applications <- the program). These checks hold that, all structural invariants with a shrink-only baseline:

| What | Where | Baseline |
| --- | --- | --- |
| Each crate's zone is its strata layer `name` (runtime/&lt;crate&gt;, std/backends/gpu, std/formats); `dir` stays where the crate is, so promotion edits only `dir`. A block layer lists core, plan and runtime layers only; an engine-agnostic plugin layer lists no layer of the engine under runtime/; only `cli`, `engines/*`, `tools/offline/*` and `tests/*` list `engines/*` layers. | `config/layers/` (cargo-strata, every dependency kind) | the block entries marked `allowance` in their layer file, each a block edge to a plugin or a root-zone test crate; `report_unused_edges` drops one when its last use goes |
| No block reaches a plugin through normal edges, even indirectly. | `strata.toml`: one `[[crate]]` `deny_reach` per block crate (cargo-strata allows `[[crate]]` only in the top file and has no exclude) | none: the list names only the families no block reaches (`coral-backend-*`, which also covers the vendor bindings, `coral-format-*`, `coral-frontend-*`, `coral-model-*`, `coral-ops-*`, `coral-rules*`). `coral-kernel*`, `coral-decode-*` and `coral-laws-*` join when the last block edge to each goes |
| No family name in a block identifier. | `layer-purity.toml`, every block directory | its `exclude` list (`report_unused_exclude`) |

The baselines are the architecture's open gaps 10 to 14 in rule form. A change that removes a gap deletes its
baseline entries in the same pull request; adding an entry needs the lead's OK, like any edit here or in `config/layers/`.
