---
name: large-refactor
description: "Plans and executes a multi-file or cross-crate refactor or migration (replacing a mechanism, interface, representation, or naming scheme) until the old form is completely removed and blocked from returning. Use when a requirement change or design gap calls for a new structure, when a migration is stalled, or when two forms of one mechanism coexist."
---

# Large refactor

A refactor is done when the old form is gone from `main` and mechanically blocked from returning, not when the new form first compiles (see [principles.md](../../../docs/principles.md), principles 7 and 8).

## Design

1. **Design as if from day one.** Ask what structure you would have built had you known the requirement at the start, and move directly to it. Do not tack a fix beside the old structure (for example, when a second GPU target arrives, introduce a shared target interface rather than branching on the target name in callers).
2. **Check accepted designs first.** Read [architecture.d/README.md](../../../docs/architecture.d/README.md) and its pages before proposing a new structure. If an accepted migration is already underway, finish it before starting a new design; any replacement design must explain why the accepted one does not fit.

## Plan

3. **Count old uses by script.** Measure the migration on `origin/main` with a whole-word or parser query rather than guessing by reading:
   ```sh
   git grep -c -w -E 'NAME1|NAME2' origin/main -- '*.rs' '*.toml' '*.py'
   ```
   Include current docs if they name the old form, and exclude recorded logs or baselines that inflate counts. Record the count per file and rerun it as your progress metric.
4. **Keep one owner.** Assign one owner for the plan, the count, and the landing order so parallel partial moves do not collide.
5. **Land the migration first.** Merge foundation moves ahead of feature work; feature branches rebase onto the migration, not the reverse. Lock the new structure with a mechanical check before new callers fan out on the old paths.

## Land

6. **Split independent callers, never a serial chain.** Caller groups that can land in any order belong in separate small PRs. A scripted mechanical move or a single-subsystem rewrite where every step depends on the previous one belongs in one branch and one PR so you pay CI and merge latency once.
   - Each piece must migrate its callers and delete their old-form uses in the same PR so the count strictly decreases.
   - Never merge scaffolding that adds the new form without removing old uses; land it together with its first removal.
   - When many concurrent changes contend on one registry or doc file, split it into a directory of topic-scoped files first.
7. **No compatibility layers.** Do not leave adapters, aliases, re-exports, or shims that keep old callers working.
8. **Update crates, rights, and docs in the same change.**
   - After moving or renaming a crate, run `python3 tools/hygiene.py --write-crates`.
   - Delete or rewrite docs describing the old form in the same PR; git preserves history.
   - Check that moved code gains no new permissions and loses no lint guards: `tools/move_rights.py` (`tools/lint.sh` gate `rights`) checks moved files at both paths, and compare `may_depend_on` and `external_allow` in `config/layers/` before and after any layer move.
   - Follow [commit](../commit/SKILL.md) and [open-pr](../open-pr/SKILL.md).

## Done criteria

A migration is complete only when all of the following hold on `main`:

- The old-form count is zero.
- A mechanical check refuses reintroduction of the old form (`doc-paths` in `tools/hygiene.py` catches removed paths in `.md` files; `config/lint-rules/*-in-text.toml` or a dedicated rule under `config/lint-rules/` catches removed names; `named-paths` does not run on the public tree), verified by a negative control that plants an old path or name ([negative-controls](../negative-controls/SKILL.md)).
- Every moved file keeps its original lint guards and gains no unintended layer rights, verified with a planted violation at the new path.

Until every criterion holds, report the migration as in progress with its current count.
