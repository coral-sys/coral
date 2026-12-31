---
name: add-skill
description: Adds, edits, or restructures an agent skill under .agents/skills, and decides where a new engineering lesson belongs. Use when creating or updating a skill, or when deciding whether a rule should be a check, a doc, or a skill.
---

# Add a skill

Write each lesson once in the strongest place that fits it, and link to it from
everywhere else.

## Where a lesson goes

Pick the earliest level that can carry the rule:

1. **A check (tooling first).** If a script or lint can enforce a rule, put it
   in repository tooling: crate-layer rules in `strata.toml`, AST lint rules in
   `config/lint-rules/` (run by `tools/lint.sh`), or a test with a negative
   control ([`negative-controls`](../negative-controls/SKILL.md)). Skills stay
   short and point at the check.
2. **A doc.** Cross-cutting design principles belong in
   [`docs/principles.md`](../../../docs/principles.md). Architecture and naming
   rules belong in [`docs/architecture.d/README.md`](../../../docs/architecture.d/README.md).
   Contributor setup and workflow belong in
   [`docs/development.md`](../../../docs/development.md).
3. **A skill.** Put repeatable, ordered procedures for one kind of task (with
   the checks specific to that task) in a skill under `.agents/skills/<name>/`.

Keep each lesson in one place. Do not copy rules from `docs/principles.md` or
another skill; link them instead.

## Location and layout

- **Directory:** `.agents/skills/<name>/SKILL.md`. `.claude/skills` is a
  symlink to `../.agents/skills`, so skills placed there work for both paths.
- **Naming:** use lowercase verb-object or object-task folder names (such as
  `open-pr`, `add-skill`, `verus-proof-cost`).
- **Companion files:** keep each skill in a single `SKILL.md`. Add a companion
  `.md` file next to `SKILL.md` only for a long reference table, checklist, or
  model that is needed occasionally rather than on every run. Name companions
  by content (for example `models.md`). Do not add separate repo-facts files,
  `README.md` files, or scripts inside a skill folder.

## Writing rules

- **Frontmatter:** include exactly `name:` (matching the folder name) and
  `description:` (one line, third person, under 500 characters: what the skill
  does, when to use it, and when not if a sibling skill is close). Wrap
  `description` in double quotes if it contains `: `.
- **Length and tone:** keep `SKILL.md` under about 150 lines. Use imperative
  steps, short sentences, plain words, and no em dashes. Explain or link
  project terms the first time they appear.
- **Links:** use relative paths from the skill file: `../../../docs/...` for
  repository docs and `../<name>/SKILL.md` for sibling skills. That depth works
  under both `.agents/skills` and `.claude/skills`.
- **Reader:** write for any engineer or coding agent working in a clone of this
  repository. Do not assume a specific model, product, private service, or
  permission to spawn agents, push, or merge without asking.
- **Trust:** never weaken a proof, trust assumption, or check relative to
  [`docs/principles.md`](../../../docs/principles.md) and
  [`docs/guarantee/README.md`](../../../docs/guarantee/README.md). Never call
  something proved when it is only tested.

## Check before finishing

- Run the two lint commands in [`open-pr`](../open-pr/SKILL.md#required-checks-and-running-them-locally)
  (they check skills too, refusing broken paths or links via `doc-paths` and
  nonexistent crates via `packages-in-text`).
- Verify every command and flag against the repository (`git ls-files` or read
  the referenced script), and confirm relative links resolve from
  `.agents/skills/<name>/SKILL.md`.
- Confirm frontmatter has only `name` and `description` and `SKILL.md` stays
  concise.
- Format the commit and PR title with [`commit`](../commit/SKILL.md) (for
  example `docs(skills): add workflow for ...`) and follow
  [`open-pr`](../open-pr/SKILL.md) when opening a pull request.
