# Coral documentation

Pick the path that fits what you want to do:

- **Run a server:** [getting-started.md](getting-started.md) to build and start `./coral serve`, and [serving-reference.md](serving-reference.md) for its targets, options, managed clusters and troubleshooting.
- **Understand how it works:** [architecture.md](architecture.md) for a walkthrough of the system, and [principles.md](principles.md) for the design principles behind it.
- **Check the proofs and what is claimed:** [understanding-serving.md](understanding-serving.md) for what counts as a right answer, [verification.md](verification.md) to run Verus yourself, [the guarantee ("What is claimed")](guarantee/README.md#what-is-claimed) for the formal claim and its limits, and [trust/README.md](../trust/README.md) for every trust assumption.
- **Build on it:** [development.md](development.md) for the dev container and plugin guide, and [architecture.d/README.md](architecture.d/README.md) for the subsystem design rules and review checklist.
- **Results and evidence:** [performance-curves.md](performance-curves.md) (including [the performance bar](performance-curves.md#the-bar)) and [release-evidence.md](release-evidence.md).

Also here: [serving-specification.md](serving-specification.md) (model-independent client stream specification), [releasing.md](releasing.md) (how releases are staged and published), and [../README.md](../README.md) (top-level overview).

Where another doc disagrees with the design rules in [architecture.d/](architecture.d/README.md), those rule pages win (over [architecture.md](architecture.md) too). Superseded docs are deleted; git history keeps them.
