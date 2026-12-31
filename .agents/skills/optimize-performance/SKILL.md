---
name: optimize-performance
description: "Plans, places, verifies, and lands a serving performance change (kernel fusion, collectives, scheduling, graph capture, memory layout, lowering, batching) with a measured hypothesis, profile, plugin placement, numerics gates, and hardware benchmarks. Use when making serving faster or cheaper, or when a profile, trace, or benchmark motivates a change. For cheaply testing an unproven speedup idea first, use perf-trial."
---

# Optimize performance

A performance change lands only with a measured gain, unchanged formal guarantees, and no core framework edits unless a written design finding justifies one. Before investing in proofs and gates, trial unproven ideas cheaply with [perf-trial](../perf-trial/SKILL.md).

## Reference docs

- Performance bar and curves: [performance-curves.md](../../../docs/performance-curves.md#the-bar)
- How a performance change is judged: [development.md](../../../docs/development.md#how-a-performance-change-is-judged)
- Graph placement and purity: [10-three-graphs.md](../../../docs/architecture.d/10-three-graphs.md), [50-purity.md](../../../docs/architecture.d/50-purity.md)
- Zero-ceiling serving interfaces: [63-serving-interfaces.md](../../../docs/architecture.d/63-serving-interfaces.md)
- Per-target baseline example: `engines/llama31/mi210/SPEED.md`

## Procedure

1. **State a hypothesis in real units.** Specify what changes, the expected gain (milliseconds per step, tokens per second, bytes moved, or launches per step) at named batch sizes and context lengths, and the implementation and proof cost, derived from bandwidth, FLOPs, or launch counts. Work the largest expected gain per hour first and re-rank after each measurement.
2. **Profile first (requires target GPU).** Measure the baseline on your own target hardware and workload before editing code, attributing step time to kernels, collectives, host work, and idle gaps. Use `tools/trace/trace_check.py` and `tools/trace/launch_diff.py` (see [tools/trace/README.md](../../../tools/trace/README.md)). If the profile does not show the cost your hypothesis targets, revise the hypothesis.
3. **Place the change as a plugin.** Follow [verification-design](../verification-design/SKILL.md) and place the work in the right layer:
   - Fused or faster kernel: contract and catalog entry under `std/kernels/` ([onboard-kernel](../onboard-kernel/SKILL.md)).
   - Graph split or algebraic rewrite: exact real-valued law in `std/rewrites/` and certificate in `std/planners/lm/src/plan/`.
   - Launch order, streams, buffers, or per-size kernel choice: the plan builder (plans name their kernels; nothing is picked while serving).
   - Request admission or chunk sizing: `server/scheduling-policy/` and `server/worker/`.
   - Per-step host overhead: verified engine crates under `runtime/`.
   - Never add per-step host work for proof convenience. Any core framework edit needs a design finding naming the general capability, the scenarios it serves, and why a plugin cannot express it.
4. **Check numerics gates.** State the numeric bound first: bitwise equal to the old path, or a specific ulp/absolute bound with its cause (reordered reduction, different accumulation width). Verify kernels against exact math with `tools/hardware/check_kernel.sh`. Run the end-to-end token judge unchanged; a failure is a bug or a numerics finding ([spec-and-trust-change](../spec-and-trust-change/SKILL.md)), never a reason to change the judge.
5. **Measure on hardware (requires target GPU).** Run the cheapest checks first: host time per step on CPU, a device microbenchmark, low-noise component measures (CUDA/HIP events per shape class), then the end-to-end guard on your own target GPU(s). Use `tests/hardware/bench/bench_openai.py`, `tests/hardware/bench/abba.py` (interleaved cold A/B/B/A pairs against vLLM), or the one-command scripts in [tests/hardware/bench/repro/README.md](../../../tests/hardware/bench/repro/README.md). For scheduling order changes, also run `tests/hardware/bench/repro/lib/harm.py` to check whether long prompts wait longer, with and without user pauses. Apply these rules to every number:
   - **Tokens before the clock:** score tokens from the exact timed binary at every batch size and prompt step size it can launch, with long prompts in every row, before trusting timings.
   - **End to end:** a kernel or component gain counts only by the end-to-end serving improvement it produces.
   - **Same build and same session:** before and after differ only in the change; measure the baseline in the same session on the same machine and record both commit hashes.
   - **Rival at its best:** check what the baseline engine derives from flags (for example, vLLM derives its largest captured prompt graph from `--max-num-seqs`) and try plain defaults. Treat a lead over ~1.5x as a setup fault until explained.
   - **Used server:** evaluate serving-loop changes on a warmed server with a full page pool and concurrent arrivals, not only a fresh server.
   - **State the noise and evidence:** report spread across repetitions (a difference inside the spread is no gain) and meet the repetition bar on real hardware (see [How a performance change is judged](../../../docs/development.md#how-a-performance-change-is-judged)).
   - **Captured graphs and trust:** compare new plans as captured graphs on hardware before serving them (`release/replays/`). Any new trusted device call needs a trust assumption in `trust/assumptions/` and a hardware test.
6. **Land cleanly.** Put one change per commit with its before/after measurements and prediction in the commit message (see [commit](../commit/SKILL.md)), keeping host names, local paths, and credentials out of the repository.
