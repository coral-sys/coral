# Coral architecture and design rules

This page and the pages under [architecture.d/](architecture.d/) are the one reference for how Coral is built: its layers, what each layer owns and the rules every design
and every change follows. Every design review and every hourly Clean Architecture review checks a proposal against
them, guided by section 7. Where another doc disagrees with them, they win, and the other doc is
fixed the same day.

Two things live elsewhere and are not restated here:

- What Coral claims, and what is proved, assumed or not yet true today:
  [the guarantee, "What is claimed"](guarantee/README.md#what-is-claimed).
- The project-wide principles (end-to-end skeleton first, single source of truth, correct by construction, extend
  with data, finish every migration, keep valid hardware speedups): [principles.md](principles.md). The rules below
  are how the architecture applies them.

What the tree holds, crate by crate, is in [README.md](../README.md): the verification core with its proofs, the plan
verifier, the engine's session and end-to-end theorem in `runtime/`, the applications in `engines/`, the program in `cli/`, plugins,
the trusted vendor bindings and data (kernel sources and manifests). The rules below govern
every crate.

Terms used on these pages:

- **Verified**: checked by Verus, with no `assume`, `admit` or `external_body`.
- **Trusted**: code or a fact that Verus does not check. Each is one assumption (one file) in `trust/assumptions/`,
  explained in [trust/README.md](../trust/README.md).
- **Plain Rust**: neither verified nor trusted; verified code checks its output before it counts.
- **Plugin**: a crate in `std/<kind>/` that adds exactly one model, trained drafter, planner, op family, rewrite rule, kernel catalog, device
  backend, a card's measured tables of its collectives, decode rule, weight format, writer of tables, policy, store of device memory in chunks or executor. A frontend is a plugin too, in `server/frontends/`.
- **Memory pools** (`std/memory/pools/`): verified storage shared by execution and table checks. These pools sit below the runtime in the dependency order.
- **Serving block** (block, for short): a verified serving mechanism that any engine of the same execution design
  (continuous batching on stream devices) can reuse unchanged. It names no model, op family, kernel, device, format or
  decode rule, and makes no policy choice. Its zone is `runtime/`.
- **Serving root** (root, for short): a checked crate of `engines/shared` or `engines/<model>/<card>-session` that picks the plugins and the pins of one kind of server and gives plain Rust its session.
- **Application**: a model on a device with everything that was chosen for it: kernels, planner, settings, what was measured. It is one value (`Application` of `server/startup`)
  that the shared boot takes. Its zone is `engines/<model>/<device>/`, a library crate for each set of dependencies. `coral serve` knows it by its name, the **target**.
- **Program**: the `coral` binary with the one list of the applications that it serves. Its zone is `cli/`.
- **Deployment**: a model, a plan (how the model is split across GPUs) and a device type.
- **Core** is `core/`: the tiny verification core and the bottom foundations it rests on. The **Serving Engine** is
  the serving blocks and the program.

## The pages

One page a subsystem, read in this order. A change edits the page of its subsystem; this list changes only with a page.

| Page | What it holds |
| --- | --- |
| [From the model to the GPU: three graphs](architecture.d/10-three-graphs.md) | G1, G2 and G3: what each is, who makes it, what is checked and what stays trusted |
| [1. What the architecture must deliver](architecture.d/20-what-it-must-deliver.md) | one theorem for every deployment, fail closed, speed, the ecosystem |
| [1.1 Platform and ecosystem](architecture.d/21-platform-and-ecosystem.md) | plugins from outside, the known defects, the three scalability guarantees |
| [2. What is verified and what is trusted: the scientific question rule](architecture.d/30-verified-and-trusted.md) | the scientific question rule |
| [3. Layers and owners](architecture.d/40-layers-and-owners.md) | the zones, the crates of the claim, the gate, the checked execution |
| [3. Layers and owners: serving](architecture.d/41-serving.md) | the serving roots, the seam between a server and an engine |
| [3. Layers and owners: backends](architecture.d/42-backends.md) | the GPU backend, device faults, a refused start, a hung GPU |
| [3. Layers and owners: targets](architecture.d/43-targets.md) | verified startup, targets, the parts of a boot |
| [3. Layers and owners: captured graphs](architecture.d/44-captured-graphs.md) | what is asked of a captured graph |
| [3. Layers and owners: dependencies](architecture.d/45-dependencies.md) | who may depend on whom |
| [3.1 The trusted computing base](architecture.d/46-trusted-base.md) | the trusted crates and their rows |
| [3.2 Host offload of KV cache and recurrent state](architecture.d/47-host-memory.md) | who decides what is offloaded and restored, when a slot may be reused, what is assumed, what refuses it |
| [4. Core and Engine purity](architecture.d/50-purity.md) | what Core and the Serving Engine never contain, how each extension plugs in, Invariant O |
| [5. Orthogonal composition](architecture.d/60-composition.md) | the concerns and how they compose |
| [6. One representation, finished migrations](architecture.d/61-one-representation.md) | one form of each thing |
| [6.1 Naming](architecture.d/62-naming.md) | the term for each concept, and the rules for a new name |
| [7. Review guidance](architecture.d/70-review.md) | the questions of a design review |
| [Appendix A. Where the detail lives](architecture.d/90-where-the-detail-lives.md) | the documents and tools behind these pages |
