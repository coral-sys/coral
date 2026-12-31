---
name: negative-controls
description: Adds and runs negative controls (fixtures that must fail) for checks, proofs, validators, lints, and refusal paths, and reruns them after code deletion. Use when adding a check or refusal path, deleting a function or feature gate, or investigating a control that passes for a suspicious reason.
---

# Negative controls

A check without a fixture that must fail is untested. Every proof check, runtime refusal, and lint rule needs a negative control that proves the check actually catches the fault it claims to prevent.

## Procedure

1. **Require the named failure kind.** Give each new check a fixture that fails with the exact expected failure kind at one marked line and nowhere else. A timeout, a solver-budget error, a refused Cargo flag, "0 verified, 0 errors", or an unrelated compile error is not a refusal and counts as a failed control.
2. **Mutate the real production path.** Remove or break the clause under test in the production code. A control that fails only by contradicting a `requires` or `ensures` it states itself is vacuous. Name the broken clause in the pull request.
3. **Never accept a stub pass.** A control that passes only because a stub or test double skips the check counts as a failure. Fix the stub or record the gap.
4. **Rerun after deletions.** After deleting code, rerun controls for every touched crate (and all controls after a broad deletion). Callers gated by a feature or `cfg` flag are not built by plain checks; controls are what build them.
5. **Cover vacuity shapes.** Always add a negative control for:
   - a checker that restates the guard it checks;
   - an oracle shared by the transition and the check;
   - an invariant that accepts poisoned states;
   - an atomic step that hides interleavings.
6. **Cover syntactic equivalents for lints.** When adding a lint or static check for a restricted construct (such as an uninterpreted spec function or trusted escape), add controls for every syntactic way to express the same semantics (for example, an `external_body` spec function returning an arbitrary value).
7. **Report full counts.** Never report a cancelled, timed-out, or partially executed control sweep as passing or zero-finding. Always report judged, unfinished, and undecided counts together, and validate control target sites statically before merge.

## Planted controls for Verus proofs

A new planted proof control lives outside the source tree in one file, `config/planted-faults/PF-<package>.mut-<name>.toml`:

```toml
# Control: what is broken.
[planted_features.expect."PF-<package>.mut-<name>"]
site = "path.rs::function"        # the place that must refuse it; add `by = "compiler"` if rustc refuses it
[[planted_features.expect."PF-<package>.mut-<name>".edit]]
file = "path.rs"
fn = "function"
replace = 'let r = i < n;'        # must match exactly once, compared as Rust tokens
with = 'let r = true;'
```

- `site` is where Verus reports the error, not where the edit is made. For a trait impl whose `ensures` is on the trait, write `path/of/trait.rs::Trait::function` (copy the site from the tool's `refused at FILE:LINE in fn F` output).
- Use `after = "function"` with `with` to plant a new function instead of replacing lines.
- Only a crate's first control edits its `Cargo.toml` (add `mutant = []` under `[features]`) and its `src/lib.rs` (add the `compile_error!` guard; copy an existing crate's).
- Do not add new in-source `#[cfg(all(feature = "mutant", coral_mut = "mut-<name>"))]` blocks. `tools/lint.sh`'s `sites` step refuses new in-source controls; see `.verus-mutants.toml` for moving an older in-source control out with `convert-planted`.

## Running controls

- **One proof control by name and site:**
  ```sh
  tools/run_control.sh mut-<name> <function>
  ```
  It passes only when `cargo verus-mutants` (pinned in `tools/lint-tools.env`) confirms Verus or rustc refused the control at the expected function on a crate whose clean code verifies. Never write a script that runs raw `cargo verus` and checks for a nonzero exit: Cargo ignores `--cfg` changes in its fingerprint and a raw nonzero exit accepts timeouts, bad flags, and errors in the wrong function.
- **By package, changed packages, or control id:**
  ```sh
  cargo run -q -p cargo-coral -- coral mutate -p <package> --mutant PF-<package>.mut-<name>
  cargo run -q -p cargo-coral -- coral mutate --changed origin/main
  ```
- **Static site validation** (no build): `tools/lint.sh --no-base --only sites` checks that every control file parses, matches its source tokens once, and names a valid site.
- **Lint-rule controls:** plant the fault in the tree, run the lint that should catch it (`tools/lint.sh --no-base --only ast` for a source rule; see [open-pr](../open-pr/SKILL.md#required-checks-and-running-them-locally) for the other lint gates), confirm it is refused by the rule's name, and remove the planted fault.
- **Plain or trusted Rust controls (judged by tests):** add a `[[manual_mutant]]` entry in `.verus-mutants.toml`.
- **External third-party plugin controls:** place under `tests/external/planted-faults/`.
