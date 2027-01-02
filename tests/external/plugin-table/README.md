# Plugin-owned block table example

## Role

An attention kernel told how far to scan. Each batch token gets one word: how many pages of its request hold a row the token sees. The plugin's `PagesToSee` (`BlockTable`) defines that word, and Coral writes it into the step's block with no edit to Coral and no new trusted code.

Without the word, `run/`'s version of `../session`'s attention scans all 16 pages a request can have. With it, attention scans only as many pages as the word gives (200 places instead of 1,472 in the test, with the same answers).

Its contract keeps the same cells and result as `../session` and states three facts on the word: at least 0, at most 16, and enough pages for the token's visible rows using Coral's own length tables. Coral asks all three on every finished block, so a word that is too small is refused before launch, while one that is larger than needed, up to 16, only adds work.

| File | Contents |
|---|---|
| `src/lib.rs` | `PagesToSee` (`BlockTable`), `Library` (adds the table to `../session` via `WithTables`), and `start` |
| `run/src/lib.rs` | Attention contract, declaration, kernel (`attend`), and `run` |
| `run/tests/table.rs` | Work counts and answers for allowed words, plus planted faults |

## Planted faults

In `run/tests/table.rs`, each caught for its own reason. At a step: a word one page too small, and one above the page limit. At startup: a column overlapping a Coral table, outside the block, with too few words, or with a gap; a read guarded by the word or by a copy in scratch memory; the word as a launch argument; and a table named by no library.

`../planted-faults/PF-external-plugin-table.*` is for Verus: the table returns a different word than its spec says.

## Proved

By Verus, on `PagesToSee`: each word matches its spec and fits its column, and the column lies in the block it was found for. `start` proves the same claim as `../session`.

## What it does not show

- That the attention obeys its contract is the author's word, as for every kernel (here, skipping no visible row when the facts hold).
- A word that changes a result, such as a bias or scale; no contract can make a result depend on the table.
- Kernels that write anything other than 32-bit or `bf16` float results: a launch may read a table only if all that it writes is 32-bit or `bf16` float results ([platform and ecosystem](../../../docs/architecture.d/21-platform-and-ecosystem.md)).
- Places are counted in this example's code, not on a GPU.

## Trust

None: test code outside the claim.

## Entry points

`PagesToSee`, `Library`, and `start` (`src/lib.rs`); `catalog`, `opens`, `attend`, and `run` (`run/src/lib.rs`).
