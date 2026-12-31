---
name: create-issue
description: Investigates, scopes, and files well-structured GitHub issues for bug reports, engineering changes, or proof gaps. Use when asked to draft or open a GitHub issue, or to turn findings or TODOs into tracked issues.
---

# Create an issue

File an issue only after checking that the work is not already tracked or
implemented. Leave prioritization to maintainers.

## Workflow

1. **Confirm write scope:** if the user asked only for a draft, do not create
   or edit GitHub issues.
2. **Search before filing:**
   - Search the codebase for existing implementations or fixes.
   - Search both open and closed GitHub issues (`gh issue list --state all --search ...`)
     and related pull requests (`gh pr list --state all --search ...`).
   - If the work is already tracked or implemented, stop and report the
     supporting issue, PR, and code paths instead of filing a duplicate.
3. **Choose the issue kind** (there are no issue forms in this repository) and
   draft a clear, outcome-oriented title and body using the structure below.
4. **Redact sensitive data:** strip credentials, tokens, private paths, and
   sensitive logs before posting.
5. **File and verify** (only when asked to create the issue):
   - Create the issue with `gh issue create`.
   - Link related issues or PRs where relevant.
   - Re-read the created issue to verify its title, body, and labels, then
     return its URL.

## Authoring rules

- **One issue, one outcome:** make each issue independently closable.
- **Lead with the problem:** state the symptom, evidence, or gap first rather
  than jumping straight to a proposed implementation.
- **State non-goals:** bound work that could otherwise expand indefinitely.
- **Observable criteria:** write acceptance criteria as checkboxes that a
  reviewer or test can check objectively.
- **Be honest about checks:** never claim that searches, code inspection, or
  reproductions happened unless you actually ran them.

## What each kind of issue includes

### Bug report

- **Summary and impact:** what fails and who or what it affects.
- **Reproduction:** exact commit, target or environment, and minimal commands
  to reproduce.
- **Expected vs. actual behavior:** concrete output or redacted error logs.
- **Acceptance criteria:** checkbox list for the fix and regression test.

### Engineering change

- **Problem and motivation:** why the current behavior or structure falls short.
- **Proposed scope and non-goals:** what changes and what stays out of scope.
- **Affected areas:** crates, layers, or interfaces touched (see
  [`docs/architecture.d/40-layers-and-owners.md`](../../../docs/architecture.d/40-layers-and-owners.md)).
- **Acceptance criteria:** observable checks, tests, or measurements that
  define done.

### Proof gap

- **Location:** exact crate, file path, and spec, predicate, or function names.
- **Current gap:** what is assumed, unproved, or missing today.
- **Soundness or guarantee impact:** how the gap affects what Coral claims (see
  [`docs/guarantee/README.md`](../../../docs/guarantee/README.md)).
- **Acceptance criteria:** exact theorem, lemma, or check required to close the
  gap without weakening [`docs/principles.md`](../../../docs/principles.md).
