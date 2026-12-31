# Coral architecture and design rules

This page and the pages under [architecture.d/](architecture.d/) are the one reference for how Coral is built: its layers, what each layer owns, and the rules every design and change follows. Every design review checks proposals against them, guided by [7. Review guidance](architecture.d/70-review.md).

Two things live elsewhere and are not restated here:

- What Coral claims, and what is proved, assumed, or not yet true today: [the guarantee, "What is claimed"](guarantee/README.md#what-is-claimed).
- The project-wide design principles: [principles.md](principles.md). The rules below are how the architecture applies them.

What the tree holds, crate by crate, is in [README.md](../README.md): the verification core with its proofs, the plan verifier, the engine's session and end-to-end theorem in `runtime/`, the applications in `engines/`, the program in `cli/`, plugins, the trusted vendor bindings, and data (kernel sources and manifests). The rules below govern every crate.

## Terms

- **Verified:** checked by Verus, with no `assume`, `admit`, or `external_body`.
- **Trusted:** code or a fact that Verus does not check. Each is one assumption (one file) in `trust/assumptions/`, explained in [trust/README.md](../trust/README.md).
- **Plain Rust:** neither verified nor trusted; verified code checks its output before it counts.
- **Plugin:** a crate in `std/<kind>/` that adds exactly one model, trained drafter, planner, op family, rewrite rule, kernel catalog, device backend, collective tuning table, decode rule, weight format, writer of tables, policy, store of device memory in chunks, or executor. A frontend is a plugin too, in `server/frontends/`.
- **Memory pools** (`std/memory/pools/`): verified storage shared by execution and table checks. These pools sit below `runtime/` in dependency order.
- **Serving block** (block, for short): a verified serving mechanism that any engine of the same execution design (continuous batching on stream devices) can reuse unchanged. It names no model, op family, kernel, device, format, or decode rule, and makes no policy choice. Its zone is `runtime/`.
- **Serving root** (root, for short): a checked crate of `engines/shared` or `engines/<model>/<card>-session` that picks the plugins and the pins of one kind of server and gives plain Rust its session.
- **Application:** a model on a device with everything chosen for it: kernels, planner, settings, and measured tables. It is one value (`Application` of `server/startup`) that the shared boot takes. Its zone is `engines/<model>/<device>/`, a library crate for each set of dependencies. `coral serve` knows it by its name, the **target**.
- **Program:** the `coral` binary with the one list of the applications that it serves. Its zone is `cli/`.
- **Deployment:** a model, a plan (how the model is split across GPUs), and a device type.
- **Core** is `core/`: the small verification core and the bottom foundations it rests on. The **Serving Engine** is the serving blocks and the program.

## The pages

One page per subsystem, read in this order. A change edits the page of its subsystem; this list changes only with a page.

| Page | What it holds |
| --- | --- |
| [From the model to the GPU: three graphs](architecture.d/10-three-graphs.md) | Reference model graph (G1), optimized graph (G2), and execution plan (G3): what each is, who makes it, what is checked, what stays trusted, and IR design rationale |
| [1. What the architecture must deliver](architecture.d/20-what-it-must-deliver.md) | One theorem for every deployment, fail closed, speed, the ecosystem |
| [1.1 Platform and ecosystem](architecture.d/21-platform-and-ecosystem.md) | Plugins from outside, the known defects, the three scalability guarantees |
| [2. What is verified and what is trusted: the scientific question rule](architecture.d/30-verified-and-trusted.md) | The scientific question rule |
| [3. Layers and owners](architecture.d/40-layers-and-owners.md) | The zones, the crates of the claim, the gate, the checked execution |
| [3. Layers and owners: serving](architecture.d/41-serving.md) | The serving roots, the seam between a server and an engine |
| [3. Layers and owners: backends](architecture.d/42-backends.md) | The GPU backend, device faults, a refused start, a hung GPU |
| [3. Layers and owners: targets](architecture.d/43-targets.md) | Verified startup, targets, the parts of a boot |
| [3. Layers and owners: captured graphs](architecture.d/44-captured-graphs.md) | What is asked of a captured graph |
| [3. Layers and owners: dependencies](architecture.d/45-dependencies.md) | Who may depend on whom |
| [3.1 The trusted computing base](architecture.d/46-trusted-base.md) | The trusted crates and their rows |
| [3.2 Host offload of KV cache and recurrent state](architecture.d/47-host-memory.md) | Who decides what is offloaded and restored, when a slot may be reused, what is assumed, what refuses it |
| [4. Core and Engine purity](architecture.d/50-purity.md) | What Core and the Serving Engine never contain, how each extension plugs in, Invariant O |
| [5. Orthogonal composition](architecture.d/60-composition.md) | The concerns and how they compose |
| [6. One representation, finished migrations](architecture.d/61-one-representation.md) | One form of each thing |
| [6.1 Naming](architecture.d/62-naming.md) | The term for each concept, rules for new names, and the Rust API naming standard |
| [6.2 Serving-path interfaces](architecture.d/63-serving-interfaces.md) | Five zero-ceiling interface principles so verification puts no ceiling on throughput or latency |
| [7. Review guidance](architecture.d/70-review.md) | The questions of a design review |

## Where the detail lives

| Topic | Doc |
| --- | --- |
| The claim, its status, and its open items | [the guarantee](guarantee/README.md) |
| Every trust assumption | [trust/README.md](../trust/README.md) |
| What the tree holds, crate by crate | [README.md](../README.md) |
| Plugin-openness checklist and development guide | [development.md](development.md#plugin-scenarios) |
| The performance bar | [performance-curves.md](performance-curves.md#the-bar) |
