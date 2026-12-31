# Design craft for verified systems

Look up these principles alongside [`SKILL.md`](SKILL.md) when designing interfaces, specifications, module layouts, state structures, or external-kernel contracts.

## Two-POV parallel design

For non-trivial architectures, explore from two independent viewpoints before committing to a structure:

1. **Incremental refiner:** starts from the existing codebase, identifying concrete friction, unnecessary complexity, and targeted improvements.
2. **First-principles designer:** starts only from end-goal requirements and ignores current internal structure, searching for the cleanest possible design from scratch.

If your tools and user allow parallel readers, run both in fresh contexts; otherwise run them as separate passes and note shared context. Synthesize the minimal primitives from the first-principles view with the migration path from the refiner view, then subject the synthesis to a clean-context adversarial review.

## Minimal orthogonal basis and deep modules

- Find the smallest orthogonal set of primitives that covers the valid design space; prefer composing general primitives over feature-specific flags or special cases.
- Pull complexity downward behind deep modules with narrow, stable interfaces.
- Keep one authoritative source of truth for every invariant, table, and representation.

## Expressiveness test for coding-agent-friendly interfaces

Whenever an interface prevents expressing a design, ask first: **should it be expressible at all?**

- **Invalid or unsafe designs:** rejecting them by construction via typed capabilities and sound APIs is a feature.
- **Valid programs and optimizations:** keep them expressible. Convenience helpers are valuable for common paths as long as they sit above a documented, unconstrained sound basis that callers can use directly.

## No performance ceiling and zero hot-path overhead

Complement [`docs/architecture.d/63-serving-interfaces.md`](../../../docs/architecture.d/63-serving-interfaces.md) and [`docs/principles.md`](../../../docs/principles.md) (principle 9):

- **Avoid structural ceilings:** do not serialize validly overlapping work (such as forcing one stream or one communication group), do not require host round-trips where device-side handoff is sound, and do not hardcode small batch or table caps into verified digests or contracts.
- **Keep the hot path lean:** push validation, layout checks, and lookup precomputation to startup or compile time. Avoid per-step heap allocations, redundant copies, quadratic scans of boot-known data, and write-then-recheck passes. Keep ghost state strictly zero-cost at run time.
- **Avoid spin-lock convoy stalls:** judge shared spin locks between an engine hot thread and client or worker threads by descheduled-holder stall risk, never uncontended mean. Prefer non-blocking per-slot publication or deferred release, backed by a suspended-holder negative control.

## Merge-conflict-avoidant layout

- Give every concern its own file and every independent subsystem its own crate or leaf module.
- Avoid central registries, shared feature lists, or monolithic join files where unrelated parallel edits collide.
- When one shared join point is unavoidable, isolate it into a thin file and keep leaf implementations in disjoint files.

## Tier-compatible plugin seams and multi-actor ownership

- **Verified trait placement:** a verified plugin crate cannot depend on a trusted backend crate. Place shared plugin traits in a verified boundary layer usable by both backends and external plugins, keeping device-specific or trusted teardown glue in the assembly layer.
- **Opaque plugin shapes:** parameterize layout, address, and launch metadata through associated types rather than naming one kernel family's concrete pointer struct or scalar arguments.
- **Multi-actor ownership:** own lockstep state shared across several actors (such as a multi-rank collective workspace) one level above single-actor handles and advance it through one exclusive reference per operation. Never hide multi-actor transitions behind a shared lock across per-actor handles, where single-actor references cannot prove cross-actor invariants.

## Per-concern state splitting and framing

Split large state structs into per-concern sub-structs. Make each invariant clause a closed spec function taking only the parts it reads, and have each transition take `&mut` of only the parts it writes so the borrow checker enforces its write set. Keep cross-concern clauses few and listed explicitly. Unwritten parts carry their clauses over by equality, so a new clause costs proof only in transitions that write its parts.

Framing requires disjoint read sets. A field read by every clause (such as a liveness or used flag) puts every clause in every part's frame, turning a split into pure projection overhead. Factor shared fields out first (for example as an index domain the clauses range over) before splitting. Add carry lemmas (one per step kind preserving untouched clauses) so callers never reveal unrelated invariants.

Plugin invariants enter core contracts only as abstract predicates proved locally by the plugin; add a core clause only for a new class of read, write, or lifetime behavior.

## Verbatim external kernels in Hoare logic

Never rewrite or fork vendor or reference compute kernels solely to satisfy an over-strong specification. Express each external kernel's actual hardware behavior honestly in Hoare logic (precondition, operation, postcondition), keep isolation guarantees as tight as real hardware permits, and derive hardware tests from the contract.

Keep heavy compute kernels (matrix products, attention, mixture-of-experts, norms, collectives) verbatim from reference libraries. Small, self-contained layout-stitching adapters (tens of lines, checked under the same contract and hardware tests) are acceptable when reference libraries lack a minor adapter and working around it costs material launch overhead or throughput.

## Honest hardware-abort boundaries

Never claim a host abort stops already-launched device work if real hardware can keep executing over cleared or recycled buffers. Ground safety in post-completion discard checks combined with open-time memory-disjointness checks over control and pointer metadata, backed by planted overlap negative controls. If a late faulting rank can prevent clean teardown, specify fatal process exit and forbid freeing or remapping memory on the abort path.

## Real-model landing cost and consumer-minimal checks

Treat each new model's landing cost as a recurring design signal:

- **Separate math from engine plumbing:** distinguish reusable model math (new operators and algebraic laws) from one-time engine generalizations and optional speed/memory optimizations. Get a new model serving end to end on the existing path before adding optional engine layers, and justify each optimization with a measured gain.
- **Check what the consumer minimally needs:** before adding a universal layout abstraction or cross-plan scan, test whether a local consumer-side check on staged bytes suffices, comparing net effort, solver cost, per-step host work (words per request vs. words per page), trust impact, and stale-state controls.
- **Falsify against real models:** test frozen boundaries against real pinned configs, masks, kernels, and state semantics rather than toy layouts. Before integrating a fast-path rewrite, verify full parity across served contract features (stop lists, parameterized settings, output kinds, speculation depth).
