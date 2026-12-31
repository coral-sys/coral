---
name: add-plugin
description: "Guides adding a plugin or model to Coral: a model (data plus any missing operator or kernel plugins), an optimization (a graph rewrite checked by a law certificate), or a device backend, from design checks and CPU tests through hardware smoke runs. Use when adding or onboarding a model, rewrite optimization, or GPU backend. Not for adding new sizes to existing operators (use onboard-sizes) or vendoring a single kernel (use onboard-kernel)."
---

# Add a plugin

A plugin adds one model kind, operator kind, kernel, optimization, store, policy, or backend on Coral's existing proof paths. A model is data plus plugins for any kinds it lacks. Follow every step in order; complete the CPU steps before running on a GPU.

## Reference docs

- Crate layout: `python3 tools/hygiene.py --crates`
- Plugin contracts and external crates: [21-platform-and-ecosystem.md](../../../docs/architecture.d/21-platform-and-ecosystem.md), [sdk/README.md](../../../sdk/README.md), [std/README.md](../../../std/README.md), and standalone examples in [tests/external/README.md](../../../tests/external/README.md)
- Core purity rules: [50-purity.md](../../../docs/architecture.d/50-purity.md)
- Plugin scenarios checklist: [development.md](../../../docs/development.md#plugin-scenarios)
- Design principles: [principles.md](../../../docs/principles.md)

## CPU steps (no GPU required)

1. **Run design checks first.** For a new interface, operator, rewrite, or backend, follow [verification-design](../verification-design/SKILL.md), check against [Plugin scenarios](../../../docs/development.md#plugin-scenarios), and confirm that proof effort stays linear in instances, every instance fact is defined once, and no framework crate is edited without a written justification. Short path for a model built purely from existing operators with no new interface: skip the full design note and check [Plugin scenarios](../../../docs/development.md#plugin-scenarios) alone (you still follow the trust step under [Model](#model)). Give each new concern its own file; split a mixed file before two plugins share it. When several plugins will touch the same code, clean it up first.
2. **Build and test end to end on CPU.** Every step needs a CPU test before any GPU run. Record any check that only a GPU can run as pending, with its exact command.
3. **Wire onto the serving path.** Done means the plugin runs on the serving path with a served CPU test under `tests/plans/` or `tests/fake-driver/`, not only a library lemma. For fake-driver served tests, run `bash tests/fake-driver/run.sh` (plain `cargo test` does not set `--cfg coral_fake_driver`; see [tests/fake-driver/README.md](../../../tests/fake-driver/README.md)). For a new model, reach the first served start (semantics, kernels, serve) before building optional memory-saving layers.
4. **Verify intended layout offline.** For a new model or parallel configuration, write the intended per-rank layout (splits per layer type, collectives per decode step, capacity at target context), build the plans without a GPU, and resolve every mismatch. Compare against the reference engine's startup log when one exists.
5. **Run pre-PR checks.** Run formatting, the two public lint commands, clippy, tests, and Verus on each changed crate as listed in [open-pr](../open-pr/SKILL.md#required-checks-and-running-them-locally) (never run a plain `tools/lint.sh` without flags on the public tree). Follow [commit](../commit/SKILL.md) and [open-pr](../open-pr/SKILL.md) to land.

## GPU smoke run (requires target hardware)

Hardware checks require your own target GPU(s) with the pinned vendor runtime and model weights (see [getting-started.md](../../../docs/getting-started.md) and [tests/hardware/bench/repro/README.md](../../../tests/hardware/bench/repro/README.md)).

6. **Run hardware smoke checks promptly.** Start the server on the target GPU(s). Serve one request, then 16 concurrent prompts (add longer prompts if a window or chunk size exceeds the longest prompt), then one request at a time, because some faults appear only under concurrency or after several hundred prompt tokens. Score every step size the target can launch against the reference model: a rare size has its own launch and its own faults. Then rerun one existing model on the same hardware as a regression check. Keep host names, local paths, and credentials out of the repository.
7. **Never weaken the judge.** A failing check is a bug or a numerics finding (see [spec-and-trust-change](../spec-and-trust-change/SKILL.md)), never a reason to loosen the tolerance or judge.

## Per-kind steps

### Model

1. **Model crate and hygiene.** Copy a sibling such as `std/models/llama31` into `std/models/<model>/` and read `config.json` with the fail-closed `ConfigReader`. Build plans in `std/planners/`. Wire one model on one device by copying a sibling such as `engines/llama31/mi210` into `engines/<model>/<device>/`, adding its dependency in `cli/Cargo.toml`, and registering it in `SERVED` in `cli/src/lib.rs`. A trained drafter lives in `std/drafters/` without naming a model; the model crate joins the two. Every new workspace crate must pass `tools/hygiene.py` rules 5 and 6: add a `README.md` (with `## Role`, `## Trust`, and `## Entry points`, at most 60 lines for internal crates), set `package.description`, and assign the crate to exactly one layer in `config/layers/`.
2. **Trust disclosure (required).** A model's hand-written reference graph (`ModelSpec::reference`) is **trusted**, tested against the authors' implementation rather than proved. Trusted along with the graph are its operator words, its number formats, its decode rule, and the map from checkpoint tensor names to weights. Wherever the graph uses a different formula from the authors' implementation, the claim speaks of the graph's formula and row REF must name each such place. Any new kernels also extend the trusted kernel declarations (assumption `kernel-declarations` under `trust/assumptions/`) at every size they allow. Extend row REF in [50-trust.md](../../../docs/guarantee/50-trust.md) and the target's guarantee page under `docs/guarantee/`, state explicitly in the PR that the reference graph is trusted and tested (not proved), and follow [spec-and-trust-change](../spec-and-trust-change/SKILL.md).
3. **Operators and rewrites.** Add new operator families in `std/ops/` and graph rewrites with their laws in `std/rewrites/`.
4. **Kernels.** Vendor new kernels with [onboard-kernel](../onboard-kernel/SKILL.md). Add new widths, step sizes, or GPU counts for existing operators with [onboard-sizes](../onboard-sizes/SKILL.md).
5. **CPU tests.** Include a prompt longer than the sliding window (if any) and two concurrent requests of different lengths (a mixed prefill batch).
6. **Cross-step state.** If the model reads what an earlier step produced (a recurrent state, sliding window, prompt chunk, or refinement round), check the table in [21-platform-and-ecosystem.md](../../../docs/architecture.d/21-platform-and-ecosystem.md) for what to implement and which refusal a fault produces.

### Optimization (graph rewrite)

1. Implement the rewrite in `std/rewrites/` as an untrusted selector checked by a verified law certificate. Read only operator kinds, attributes, and widths, never model names.
2. If no existing law can express the rewrite, write a design finding first (see [verification-design](../verification-design/SKILL.md)).
3. Add the optimization to a served CPU test with every existing optimization enabled.

### Device backend

1. Follow [42-backends.md](../../../docs/architecture.d/42-backends.md) (vendor binding and backend crate) and [43-targets.md](../../../docs/architecture.d/43-targets.md) (verified startup in `std/devices/<card>/`, serving root, and card support in `server/devices/<card>/`).
2. Record every vendor behavior the backend relies on as a trust assumption in `trust/assumptions/` (see [trust/README.md](../../../trust/README.md)).
3. Onboard the device's kernels with [onboard-kernel](../onboard-kernel/SKILL.md).
4. Run the hardware smoke check on a model already served on another card.
