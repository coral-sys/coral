# Architecture terms

Vocabulary used across [the architecture overview](../architecture.md) and the subsystem rule pages in [architecture.d/](README.md). For naming rules and banned synonyms, see [6.1 Naming](62-naming.md).

- **Verified:** checked by Verus, with no `assume`, `admit`, or `external_body`.
- **Trusted:** code or a fact that Verus does not check. Each is one assumption (one file) in `trust/assumptions/`, explained in [trust/README.md](../../trust/README.md).
- **Plain Rust:** neither verified nor trusted; verified code checks its output before it counts.
- **Plugin:** a crate in `std/<kind>/` that adds exactly one model, trained drafter, planner, op family, rewrite rule, kernel catalog, device backend, collective tuning table, decode rule, weight format, writer of tables, policy, store of device memory in chunks, or executor. A frontend is a plugin too, in `server/frontends/`.
- **Memory pools** (`std/memory/pools/`): verified storage shared by execution and table checks. These pools sit below `runtime/` in dependency order.
- **Serving block** (block, for short): a verified serving mechanism that any engine of the same execution design (continuous batching on stream devices) can reuse unchanged. It names no model, op family, kernel, device, format, or decode rule, and makes no policy choice. Its zone is `runtime/`.
- **Serving root** (root, for short): a checked crate of `engines/shared` or `engines/<model>/<card>-session` that picks the plugins and the pins of one kind of server and gives plain Rust its session.
- **Application:** a model on a device with everything chosen for it: kernels, planner, settings, and measured tables. It is one value (`Application` of `server/startup`) that the shared boot takes. Its zone is `engines/<model>/<device>/`, a library crate for each set of dependencies. `coral serve` knows it by its name, the **target**.
- **Program:** the `coral` binary with the one list of the applications that it serves. Its zone is `cli/`.
- **Deployment:** a model, a plan (how the model is split across GPUs), and a device type.
- **Core** is `core/`: the small verification core and the bottom foundations it rests on. The **Serving Engine** is the serving blocks and the program.
