# Examples from outside

## Role

A third party's view of Coral: crates that stand outside this repository's workspace and use only items that Coral's crates export (`pub`). Each folder here is one example, and says in its own README what it shows. If your model reads what an earlier step made, start at the table on the page [Platform and ecosystem](../../docs/architecture.d/21-platform-and-ecosystem.md). Coral exposes open plugin interfaces for models, operators, algebraic rewrites, kernels, hardware backends, and scheduling policies. Without modifying Coral's core, use [`coral-sdk`](../../sdk/README.md) to build a model, kernel, device, or session of your own, and [`coral-std`](../../std/README.md) for the reference models, operators, rewrite laws, and GPU drivers.

What each needs (none asks for a package of Coral's from a registry: the tests take them from a copy of the workspace; the page "Platform and ecosystem" of `docs/architecture.d/` lists what the packages made ready for one are for):

- **The SDK alone** (`coral-sdk`, with `vstd` for a proof): `sdk-rust`, `sdk-verus`, `sdk-kernel`, `session`, and `ops`, `library` and `model` of `mamba2` and `rwkv7`, and `library` of `block-diffusion`. `session` is the one that answers requests with nothing else. **With the standard library too** (`coral-std`): `std-models`, `std-rewrite` with its `llama`, and `session/cached`, which answers with the prefix cache.
- **Those packages alone**: the crates of all folders that are not named below. `composed-engine` runs a session of one's own through `coral-runtime-serving` with them.
- **A checkout, for Coral's simulated device or test plans, or to drive the checked execution by hand**: `kernels` and `run` of `mamba2` and `rwkv7`, `state/session/run`, `composed-engine/run`, `restarted-round`, and the tests of `limits`, `state/plan` and `simulator/eager`.

`tools/external_build.sh` copies this directory out of the checkout and points its `CORAL_ROOT/` path dependencies at a copy of the workspace, both at one fixed place in the build folder. The crates are not workspace members: they are built only from the copy, as their own workspace. A second run builds only what changed.

## Adding an example

Add one folder, its name of `a-z`, `0-9`, `-` and `_`. No list names it: script, workflow and tests read the folders.

1. A crate is a folder with a `Cargo.toml`, at any depth: one example may have several. Name Coral's crates by `{ path = "CORAL_ROOT/<folder in coral/>" }`, and `vstd = { workspace = true }`.
2. A crate with checked code says `[package.metadata.verus]`, `verify = true`. Without it Verus skips the crate, so that is refused.
3. A README of at most 60 lines, with `## Role`, `## Trust` and `## Entry points`.
4. Ask before the merge: `external_build.sh --verus <folder>`, `external_build.sh --test`.

Three things stay by hand, for each says something that a folder cannot: a use of code that nobody proved (`strata.toml`, with its reason), a planted fault (`mutants.toml` or a file `PF-<crate>.<fault>.toml` in `planted-faults/`), and a line under `paths` in the workflow where a crate here stands on one of Coral's that no line there reaches, straight or through another (a test names it).

## What is asked

- `external_build.sh` (lint.sh step `external`) runs `cargo check`, with `--check` of `plugin` and `engine` alone (a test of lint.sh plants private names in those two). It fails when something these crates need is private, renamed or only there under a feature they do not turn on. It does not see a `#[doc(hidden)]` item, which the lint `public-surface-hidden` refuses inside the tree, and it proves nothing.
- `external_build.sh --verus` proves each crate here whose manifest asks for Verus, against the same names. The verdict is the count Verus prints. It runs after each push to main that touches what these crates are proved against (`.github/workflows/coral-main-external.yml`, in the jobs that `--parts` makes of the folders, by `tools/external_times.tsv`; it says when a new folder needs a line there. A line is `part<TAB>seconds`. With `<TAB>other part` behind that, the part goes into the other one's job and its seconds are those on what that one has built).
- `external_build.sh --test` runs their tests, after the same pushes and every 3 hours. `--packaged` builds `claim/` and `mamba2/model` against Coral's archives in place of the checkout (`claim/README.md`), after the same pushes.

## What Verus takes on faith

Verus says 0 errors of a crate that is told to believe something, and never sees code that a build script writes. So before the proofs `--verus` asks:

- every rule of Coral's lint, by the same files, but for those that `not-asked.toml` names with a reason. A new rule is asked without an edit here. So no body or axiom is
  believed, no ghost value comes out of nothing, each loop ends and no other solver judges;
- of the graph of crates that cargo resolves (`strata.toml`, read by cargo-strata): each is a member of this workspace, a member of Coral's, or a package that Coral is built with; none here has a build script or is a macro
  crate; and a proved one uses nothing that is not proved, of Coral's no trusted, proposer or shell crate either, but for the `may_use` entries there, each with its reason. Of each path through the SDK and through `coral-std` it asks the same of the crate that has the item (step `through_facades`): both hold names of proved and of plain crates.

Verus skips an impl that a macro without a `verus!` of its own writes, and says 0 errors. Checked code that reaches the impl through a type parameter still believes what its trait promises; only code that names a definition of the impl directly is refused. So after Verus two tools look for such an impl: `verus-lint` reads the text (rule `ghost-trait-impls`), and `verus-lint-impls` compares what rustc and Verus built.
A crate outside this repository is read by nobody here: who links one runs the same.

## Planted faults

`mutants.toml` (`.verus-mutants.toml` in the copy) and `planted-faults/` hold them. `external_build.sh --sites` (a step of lint.sh, before each merge) builds nothing and fails when a fault does not find its place or its text any more, or quotes a line that no source has. `external_build.sh --check CRATE..`, which a request's check asks when it edits a type that these crates name, compiles every one of `planted-faults/` with the fault in it, and proves nothing. `external_build.sh --mutants` first proves clean each part that holds one, and fails unless each fault is refused with its own words; `--mutants PART..` plants those of these folders alone. The README of the folder that a fault stands in says what it is.
A file there holds one fault and has its name. A fault that no job would plant is red: one in a crate that does not ask for Verus or lacks the feature `mutant`, or in a file with another name. The workflow plants them every 3 hours and in a run by hand, behind the proofs of the same run, in the jobs of the proofs that hold a fault (`--parts faults`), each in the build folder that its proofs left. The two take turns.

## What nobody checks

An operator or a format returns the digest of its own meaning (`meaning_exec`). `cargo coral meanings` compares the digests of Coral's own plugins with their text; it does not read a plugin from outside.
An operator names its class (`class`). For one that rounds, a result of the right length is accepted, and how near a kernel comes to the exact value is tested, not proved. `may_hand_on` is its own plain word that a kernel of it hands no input on; nobody checks that word for an operator from outside.

## Trust

None: test code outside the claim.

## Entry points

`tools/external_build.sh`, and the README of each folder.
