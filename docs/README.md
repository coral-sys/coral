# Coral docs: what to read

Read these, in this order. Nothing else under `docs` is a current
description of the system.

| Doc | What it is for |
| --- | --- |
| [the guarantee, "What is claimed"](guarantee/README.md#what-is-claimed) | The claim, and its status today (proved, assumed, not yet true). The one statement of it; other docs link here. The rest of it is the design-independent specification it rests on. |
| [principles.md](principles.md) | The design principles, most important first. |
| [architecture.md](architecture.md), with a page for each subsystem in [architecture.d/](architecture.d/) | The architecture and design rules: the three graphs from the model to the GPU, the platform and its plugin ecosystem, what is verified and what is trusted, the zones and their owners, the Core and Engine purity rules, how concerns compose, and the review guidance. Every design review checks against it. |
| [designs/zero-ceiling-interfaces.md](designs/zero-ceiling-interfaces.md) | Rules every serving-path interface follows so verification puts no ceiling on speed, the Rust API naming standard, and why the IR is shaped as it is. |
| [trust/README.md](../trust/README.md) | Every trust premise of the code, one file each in [`trust/assumptions/`](../trust/assumptions/): the trusted code, wherever it stands. `tools/lint.sh` checks it against the source. |
| [../README.md](../README.md) | The code layout: what each directory of the workspace holds. |
| [getting-started.md](getting-started.md) | Build and start a server with `./coral serve`: requirements, host memory, targets, options, weight pinning, and troubleshooting. |
| [verification.md](verification.md) | Check Coral's Verus proofs on your own machine: the two commands, runtimes, excluded crates, pinned toolchain, and dev container. |
| [development-container.md](development-container.md) | Linux amd64 Docker / VS Code dev container with pinned Rust, Verus, and lint tools for CPU-only builds and proofs. |
| [serving-specification.md](serving-specification.md) | Which streams of answers a client may see for a request, as one definition that knows no model and no engine. |
| [releasing.md](releasing.md) | How a version of Coral is released: the two commands, what each checks, what is done by hand, how to go on after a stop, and what cannot be undone. |
| [release-r4.md](release-r4.md) | Release R4 of the MI210 servers, main of 30 December 2026 with every kernel contract in proved words: each piece of evidence, the commit it was read at, how it reaches the release, what speaks against it, and what is open. |
| [release-r3.md](release-r3.md) | Release R3 of the MI210 servers, main of 30 December 2026: each piece of evidence, the commit it was read at, how it reaches the release, what speaks against it, and what is open. |
| [release-r2.md](release-r2.md) | Release R2 of the MI210 servers: each piece of evidence, the commit it was read at, how it reaches the release, and what is open. |
| [performance.md](performance.md) | The performance bar (1.00x tuned vLLM over the whole range of loads) and how a change is judged against it. |
| [performance-curves.md](performance-curves.md) | Speed for one user against work per GPU at 1 to 32 active users, Coral beside vLLM on recorded coding sessions. |
| [plugin-scenarios.md](plugin-scenarios.md) | Review checklist: future plugins every design is checked against, so no plugin type is shaped around one instance. |

Superseded docs are deleted; git history keeps them.

## Current rules

Any doc, comment or note that says otherwise is out of date:

- **The architecture is [architecture.md](architecture.md).**
  Code under `coral/` follows it; where another doc under `coral/`
  disagrees, architecture.md wins.
