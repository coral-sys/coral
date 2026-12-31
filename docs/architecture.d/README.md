# Architecture and design rules (contributor reference)

These pages are the one design-rule reference for how Coral is built: its layers, what each layer owns, and the rules every design and code change follows. For a narrative introduction to how Coral works, read [architecture.md](../architecture.md) first. Every design review checks proposals against these pages, guided by [7. Review guidance](70-review.md).

Two things live elsewhere and are not restated here:

- What Coral claims, and what is proved, assumed, or not yet true today: [the guarantee, "What is claimed"](../guarantee/README.md#what-is-claimed).
- The project-wide design principles: [principles.md](../principles.md). The pages below are how the architecture applies them.

**Listing the crates in the tree.** `python3 tools/hygiene.py --crates` prints the full crate table (or run `ls` on the top-level directories: `core/`, `graph/`, `plan/`, `runtime/`, `std/`, `server/`, `engines/`, `cli/`, `sdk/`, `support/`, `trust/`, `tests/`, `tools/`). The rules below govern every crate.

## Which rule page decides what

One page per subsystem, read in this order. A change edits the page of its subsystem; this list changes only with a page.

| Page | What it holds |
| --- | --- |
| [Architecture terms](00-terms.md) | Definitions of verified, trusted, plain Rust, plugin, serving block, serving root, application, program, deployment, Core, and Serving Engine |
| [From the model to the GPU: three graphs](10-three-graphs.md) | Reference model graph (G1), optimized graph (G2), and execution plan (G3): what each is, who makes it, what is checked, what stays trusted, and IR design rationale |
| [1. What the architecture must deliver](20-what-it-must-deliver.md) | One theorem for every deployment, fail closed, speed, the ecosystem |
| [1.1 Platform and ecosystem](21-platform-and-ecosystem.md) | Plugins from outside, the known defects, the three scalability guarantees |
| [2. What is verified and what is trusted: the scientific question rule](30-verified-and-trusted.md) | The scientific question rule |
| [3. Layers and owners](40-layers-and-owners.md) | The zones, the crates of the claim, the gate, the checked execution |
| [3. Layers and owners: serving](41-serving.md) | The serving roots, the seam between a server and an engine |
| [3. Layers and owners: backends](42-backends.md) | The GPU backend, device faults, a refused start, a hung GPU |
| [3. Layers and owners: targets](43-targets.md) | Verified startup, targets, the parts of a boot |
| [3. Layers and owners: captured graphs](44-captured-graphs.md) | What is asked of a captured graph |
| [3. Layers and owners: dependencies](45-dependencies.md) | Who may depend on whom |
| [3.1 The trusted computing base](46-trusted-base.md) | The trusted crates and their rows |
| [3.2 Host offload of KV cache and recurrent state](47-host-memory.md) | Who decides what is offloaded and restored, when a slot may be reused, what is assumed, what refuses it |
| [4. Core and Engine purity](50-purity.md) | What Core and the Serving Engine never contain, how each extension plugs in, Invariant O |
| [5. Orthogonal composition](60-composition.md) | The concerns and how they compose |
| [6. One representation, finished migrations](61-one-representation.md) | One form of each thing |
| [6.1 Naming](62-naming.md) | The term for each concept, rules for new names, and the Rust API naming standard |
| [6.2 Serving-path interfaces](63-serving-interfaces.md) | Five zero-ceiling interface principles so verification puts no ceiling on throughput or latency |
| [7. Review guidance](70-review.md) | The questions of a design review |

## Where the detail lives

| Topic | Doc |
| --- | --- |
| The claim, its status, and its open items | [the guarantee](../guarantee/README.md) |
| Every trust assumption | [trust/README.md](../../trust/README.md) |
| Plugin-openness checklist and development guide | [development.md](../development.md#plugin-scenarios) |
| The performance bar | [performance-curves.md](../performance-curves.md#the-bar) |
