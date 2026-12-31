# Coral documentation

Start with the path that matches what you want to do.

- **Run a server on GPUs:** [getting-started.md](getting-started.md)
- **Run the Verus proofs yourself:** [verification.md](verification.md)
- **Check what is proved, assumed, and not claimed:** [the guarantee ("What is claimed")](guarantee/README.md#what-is-claimed) and [trust/README.md](../trust/README.md)
- **Understand or change the design:** [principles.md](principles.md), [architecture.md](architecture.md) (with [architecture.d/](architecture.d/)), and [development.md](development.md)
- **Inspect benchmarks and release evidence:** [performance.md](performance.md), [performance-curves.md](performance-curves.md), and [release-evidence.md](release-evidence.md)

## All pages

| Doc | What it is for |
| --- | --- |
| [getting-started.md](getting-started.md) | Build and run `./coral serve` on supported AMD MI210 and NVIDIA H100 targets: requirements, host memory, targets, options, weight pinning, and troubleshooting. |
| [verification.md](verification.md) | Check Coral's Verus proofs on your own machine: the two commands, runtimes, excluded crates, pinned toolchain, and dev container. |
| [the guarantee ("What is claimed")](guarantee/README.md#what-is-claimed) | The top-level serving claim, its status today (proved, assumed, not claimed), per-target pages, and the formal specification it rests on. |
| [serving-specification.md](serving-specification.md) | Which client response streams are permitted for a request, as a model- and engine-independent mathematical definition. |
| [principles.md](principles.md) | The nine design principles, most important first. |
| [architecture.md](architecture.md), with [architecture.d/](architecture.d/) | Architecture and design rules: the three graphs from model to GPU, plugin ecosystem, verified vs trusted boundary, layers and owners, purity rules, naming, serving-path interfaces, and review guidance. |
| [development.md](development.md) | Contributor guide: CPU-only Docker / VS Code development container, plugin extension points, kernel onboarding logs, and the plugin-scenarios openness checklist. |
| [performance.md](performance.md) | The performance bar (1.00x live tuned vLLM 0.34.0), MI210 release R4 verdicts, and how performance changes are judged. |
| [performance-curves.md](performance-curves.md) | Full 1-to-32-user benchmark tables (29 December MI210 live sweep and 30 December `main` / H100 runs) and measurement methodology. |
| [release-evidence.md](release-evidence.md) | MI210 release R4 proof, negative-control, kernel-contract, replay, speed, and accuracy evidence, plus the H100-R5 candidate (not a release) and earlier MI210 releases R3 and R2. |
| [releasing.md](releasing.md) | How a Coral release is staged, copied to the public repository, and uploaded to crates.io. |
| [trust/README.md](../trust/README.md) | Index of every trust premise in [`trust/assumptions/`](../trust/assumptions/), checked against source by `tools/lint.sh`. |
| [../README.md](../README.md) | Top-level overview and workspace layout. |

## Current rules

Where another doc disagrees with [architecture.md](architecture.md) and its pages in [architecture.d/](architecture.d/), `architecture.md` wins. Superseded docs are deleted; git history keeps them.
