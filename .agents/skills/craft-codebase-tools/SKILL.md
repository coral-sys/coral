---
name: craft-codebase-tools
description: "Finds, builds, and maintains tools that inspect Coral's codebase structure (crate ownership, deprecated forms, change impact, claim reachability, trusted code) and keeps them fast, deterministic, and trusted. Use when the same codebase question keeps recurring, when a late bug could have been caught structurally, or when writing or revising a repository check or tool."
---

# Craft codebase tools

A tool that understands Coral's structure answers in seconds what a reader would inspect dozens of files to guess, gives every contributor the same answer, and catches domain-specific mistakes that generic compilers miss.

## Existing tools to check first

Extend an existing tool before adding a new one. Coral's lint gates run pinned open-source tools (`tools/lint-tools.env`: `cargo-strata`, `verus-lint-ast`, `cargo-verus-mutants`) via `tools/lint.sh`, tested by `tools/test_lint.py` and `tools/lint_tests/`. Prefer putting a general lint rule into one of those tools rather than an ad-hoc script.

| Question | Existing command or tool |
| --- | --- |
| Every crate, its layer, and its role | `python3 tools/hygiene.py --crates` |
| Direct reverse dependencies of a crate | `cargo tree --offline -i CRATE --depth 1` |
| Crates and proofs affected by changed paths | `python3 tools/public_ci/verify_plan.py --changed --out plan.json < PATHS` |
| Public callers and planted faults affected by a diff | `python3 tools/callers.py` (see its docstring) |
| Definitions the top-level claim reads | Read `core/spec/src/claim.rs` and `tools/claim_roots.toml` |
| Trusted code linked by a binary | `cargo run -q -p cargo-coral -- coral tcb --bin coral` |
| Blocking removed paths or names | `doc-paths` (`tools/hygiene.py`) for dead paths in `.md` files; `config/lint-rules/*-in-text.toml` (or a dedicated rule) for names (`named-paths` does not run on the public tree) |

## What is worth building

- Recurring structural questions: who owns a piece of state, what still uses an old form, what a change affects, or what remains unproved.
- Mistakes discovered late that the code's structure already revealed.
- Hand-maintained lists or docs that the code can generate.
- Manual multi-step checks that can be automated cleanly.

## How to build a good tool

- **Use real structure.** Query the compiler, verifier, build graph (`cargo metadata`), or runtime recordings whenever available; fall back to text search only when no structural source exists.
- **Inspect the real artifact.** Run against the real workspace, built server, or served configuration, not a detached copy.
- **Speak the codebase's names.** Accept and print crate names, file paths, and symbol names as the repo uses them.
- **Answer one question well.** Derive inputs from the tree instead of maintaining parallel lists.
- **Wire into the default path.** Make the tool part of `tools/lint.sh`, CI (`CI` / `Main` / `Verify` / nightly), or the documented workflow so it actually runs. Place checks where their value beats their CPU cost (see [optimize-integration-velocity](../optimize-integration-velocity/SKILL.md#public-ci-layout-in-coral)).
- **Test and evolve with the code.** Keep the tool in `tools/` with unit tests so structural changes fail loudly. Delete tools that go unused.

Bad: answering "what is wired into serving" by grepping function names (counts dead code, misses trait dispatch, mixes tests with serving). Good: querying the crate dependency graph from the served binary or comparing executed paths against verified roots.

## Performance budgets

Set a budget before writing code:

- Inner-loop check: under 10 seconds
- Per-PR check: under 2 minutes
- Full-tree check: under 5 minutes

Work only on changed files when possible, cache by input hash, run independent parts in parallel, and stop early on cheap checks. Going over budget is a defect to fix, never a reason to raise a timeout. Print elapsed time and add a test that fails if a fixed fixture exceeds the budget.

## Deterministic, fail-closed, and actionable

- **Fail closed and deterministic:** same inputs produce the same output; safe to rerun or interrupt. Exit `0` on pass, `1` on findings, `2` when the tool cannot decide.
- **Prove it works with controls:** include known-bad cases it must reject for the stated reason, known-good cases it must accept ([negative-controls](../negative-controls/SKILL.md)), and at least one case with a known ground-truth answer.
- **Verify integration:** test that the check runs where it is wired in and that its failure is visible there.
- **Actionable output:** keep output short by default; each finding names what failed, where, and how to fix it. Document the tool once with its measured runtime.
