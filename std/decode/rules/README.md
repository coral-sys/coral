# coral-decode-rules

Coral's decode rules, one module each.

## token

### Role

The token step rules: how a left-to-right token request advances, and what its client is told. `SampleOne` is the token rule. A record adds one step to a request, fed
the token committed before it, always kept. It admits a request with good parameters whose prompt is tokens of its vocabulary (`params_check`,
`prompt_check`), so a prompt token past the vocabulary is refused as invalid whatever frontend sent it, and so is a positive temperature or min-p
below 2^-126, the smallest normal f32 (0 is taken: greedy, or no min-p). The cut (`shared::token_cut`) ends a request
at one of its stop tokens or once its budget of new tokens is spent; a step after that sends nothing and ends the request as `Failed`. A client of a server with one step a record gets
one token a chunk (`cut::one_by_one`); every client is told that its answer is whole exactly when it is (`cut::done_when_whole`). `SampleOne::lemma_answer_read` says each
clean token of an answer (nothing it was computed from faulted or missed) is a result the `Sample` op (`coral-op-dense`) accepts on that step's logits,
settings and position.

**Draft tokens are the same rule with one word more**, the most steps of a record (`rule::steps_in`): a request's last token and draft tokens behind it. Each step gives a token. The draft tokens count
up to the first wrong one (a draft token is right if it is the token that the step before it gave; `counted`), so a record gives one token at least, and a chunk may have several. Such a row is refused if a step takes its token on the
device. Without the word a record adds one step, so a server's row says whether it takes draft tokens, and one serving root serves both.

### Trust

No trusted code (`#![forbid(unsafe_code)]`). `SampleOne::lemma_answer_read` reads the core's one-client statement (`answer_by`). It asks `rule_checked` (what the
plan verifier checked of the rule: the op table's policy is the op list's, op ids are distinct, `matches_deployment`, `output_kept`), that the deployment's
graph is the reference's, and that the reference's policy accepts no more than the deployment's at the output node's operator (`accepts_no_more`).

### Entry points

- `SampleOne: StepRule`; what a client was told, in the rule's own terms (`lemma_answer_read`)
- `counted::outputs`; `counted::{lemma_counted_steps, lemma_rejected_drafts_preserve_outputs}`
- Modules: `rule` (what the rule reads from the deployment), `sample_one`, `counted` (which steps of a record count), `stream` (the delivery history), `shared` (the feed, commit and cut rules), `values`

### Open

What is said of a token's value covers only clean tokens (`clean`); any other token is said to be in the vocabulary, not to be a result `Sample` accepts. With draft tokens it says that they come in order, no more than asked for and none after a stop token, and that the answer is called whole exactly when it is (`tokens_in_order`).

## block

### Role

Block refinement: a request gets one block of places, filled in any order over a fixed number of rounds. The crate holds the step rule, its four ops (`unmask`, `block_ids`, `block_places`, `block_marks`), the graph shape they need, and what a client is promised. A kernel of `unmask` that finds a logit that is not a finite number stores a number that is no id, a negative one: the rule keeps no such block (`block_tensor`), so its request ends as a fault and no client gets it.

### Trust

No trusted code. `BlockRefine::lemma_answer_read` reads the core's one-client statement (`answer_by`). It asks `rule_checked` (it gives `block_params_ok`: the rule's words are the graph's, which `deploy` checks), that the deployment's graph and certificate are the reference's, and that the reference's policy accepts no more than the deployment's at `unmask` and `block_ids` (`accepts_no_more`).

### Entry points

- `BlockRefine: StepRule`, and what a client was told, in the rule's own terms (`lemma_answer_read`), for an op list that has `Unmask` and `BlockIds`
- `families::{Unmask, BlockIds, BlockPlaces, BlockMarks}: OpSpec`
- `rule::{BlockParams, block_params_ok, block_outputs_cut_ok}`
- `toy::run` (a run whose valuation satisfies `Valued::ok`, on which `rule::answer` rests) and `toy::run::controls` (what is refused)

### Open

`tests/witness/block` has the evidence that the premises of the claim can hold together for this rule. A test sees a real session on the CPU backend reach a state that has a run in which everything holds that the claim assumes; that every state of that form has such a run is proved, that the session reaches one is not. That example has one made-up operation in place of a model. So no row of the premise ledger is open for this rule. That does not mean that it is served: no target serves it, no GPU kernel for its operations exists, and `coral serve` would refuse such a target, since its contracts are on no list of tested ones and no committed list names its plans as compared.

<!-- toolchain-pins: generated by coral/tools/publish.py --pins from the pin files; do not edit -->
## Toolchain

Built and verified with exactly these versions. The linked pin files are the single source of truth.

| Tool | Version | Pinned in |
| --- | --- | --- |
| Verus | release `0.2026.12.27.fb52791` | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`[workspace.metadata.verus] release`) |
| Rust | `1.100.1` | [rust-toolchain.toml](https://github.com/coral-sys/coral/blob/main/rust-toolchain.toml) (`channel`) |
| vstd | `=0.0.0-2026-12-27-0304`, from crates.io | [Cargo.toml](https://github.com/coral-sys/coral/blob/main/Cargo.toml) (`vstd`) |
| cargo-strata | `0.16.0`, commit `1218361282d4a1f2cdd45cc665d936c66922ceb4` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`CARGO_STRATA_REV`) |
| verus-lint-ast | `0.8.119`, commit `1c38fa77a26b8a23e09db17682ca8f22cd963322` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_LINT_REV`) |
| cargo-verus-mutants | `0.20.10`, commit `879a7fc276873798407b85db65b89fa5b8cba463` | [tools/lint-tools.env](https://github.com/coral-sys/coral/blob/main/tools/lint-tools.env) (`VERUS_MUTANTS_REV`) |

To prove a crate of your own on this one, set `VERUS_Z3_PATH` to the full path of the `z3` that the Verus release has beside its `verus` program. `cargo verus` works without it, but then builds `vstd` and every crate above it again at each call.

The gates (crate layering, source rules, planted controls) run these tools at these commits. Install one with `cargo install --locked --git <repository> --rev <commit> <tool>`; each repository is the `_GIT` line beside its `_REV` in lint-tools.env.
<!-- /toolchain-pins -->
