# Coral

Formally verified LLM serving in Rust and Verus.

Coral verifies that a serving engine executes the right operations on the right inputs, memory footprints, and layouts while keeping the trusted computing base (TCB) small and audited.

> **Status:** Early pre-release (`0.1.0-alpha.0`). Public source migration is in progress.

## Crates

| Crate | Purpose |
| --- | --- |
| `coral-spec` | Implementation-independent serving specification, model pins, and core domain types |
| `coral-runtime` | Composable verified building blocks (memory permissions, layouts, scheduling, graph capture, kernel contracts) |
| `coral-tcb` | Audited top and bottom I/O shells (HTTP server entrypoint and accelerator FFI boundaries) |
| `coral-serve` | Reference extensible verified LLM serving engine built on `coral-spec`, `coral-runtime`, and `coral-tcb` |
| `cargo-coral` | CLI for verifying and linting Coral engines with pinned Verus, `verus-lint`, and `cargo-strata` toolchains |

## License

MIT. See [LICENSE](LICENSE).
