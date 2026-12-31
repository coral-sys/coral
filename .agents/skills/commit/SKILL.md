---
name: commit
description: Formats commit messages, pull request titles, and squash-commit subjects using Conventional Commits, including the proof type for verification-only changes. Use when writing a commit message or PR title, or when checking commit format before opening a pull request.
---

# Commit messages

Use Conventional Commits for pull request titles, squash-commit subjects, and
commits meant for `main`. Work-in-progress commits inside a feature branch do
not need to be policed.

## Format

```text
type(optional-scope)[!]: imperative summary
```

- `type`: one of the types below, lowercase.
- `(optional-scope)`: optional crate, subsystem, or area name (for example
  `runtime`, `plan`, `ci`, `docs`).
- `!`: optional, placed right before `:` to mark a breaking change.
- `imperative summary`: short, lowercase start, no trailing period, written in
  the imperative mood ("show", "fix", "add", not "added" or "fixes").

## Types

- `feat`: add user-visible behavior, an operator, a model, or a new capability.
- `fix`: correct a bug in runtime, compiler, or tool behavior.
- `proof`: change a specification, lemma, or proof with no runtime behavior
  change, only where the statement stays as strong or gets stronger.
- `perf`: improve speed, memory use, or GPU utilization without changing
  behavior.
- `refactor`: restructure code without changing behavior or proof strength.
- `test`: add, fix, or update tests or negative controls.
- `docs`: update documentation, comments, or guides.
- `ci`: change workflows, CI scripts, or verification harness automation.
- `build`: change build configuration, dependencies, or toolchain pins.
- `chore`: routine maintenance that does not fit another type.
- `style`: formatting or whitespace changes with no semantic effect.
- `revert`: revert a previous commit.

For a changed trust assumption or a weakened statement, do not use `proof`: use
the type of the change that causes it (`feat`, `fix`, or `refactor`), add `!`
where a promise to users changes, and always include the **Trust impact** line
in the body.

## Examples

```text
proof(runtime): show that requests use disjoint buffers
feat(std): add sliding-window page reuse policy
fix(cli): fail closed when checkpoint manifest is missing
refactor(plan)!: require explicit stream sync edges on multi-stream plans
```

## Body and trailers

Add a short body when the subject alone is not enough:

- **Why:** the motivation or problem being solved, not a list of edited files.
- **Evidence:** exact checks run (Verus crates, tests, clippy, lints) or why a
  check was skipped.
- **Trust impact:** state plainly if the change touches trusted code,
  assumptions, or premises under `trust/` or `docs/guarantee/50-trust.md`.

Preserve existing git trailers (`Co-authored-by:`, `Signed-off-by:`, and
similar) at the end of the message, separated by a blank line.
