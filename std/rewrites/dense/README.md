# coral-rewrite-dense

## Role

Rewrite laws that a deployment's certificate may use. Module `partition` checks one partition of the graph's table: an op
split across ranks, its parts, the slices they read and the combine. It proves that the split computes exactly what
the whole op computes. Splits proved today: a matrix product, and the products of a row with the matrices of the
experts it takes (`expert-product`), by the matrices' rows (the output: heads or columns) and by their columns (the reduction: partial
sums that are added); a slice by its columns, where it takes one of several equal blocks of each row; a gated product by
columns (`gated-silu`, `gated-gelu-tanh`), by heads a rotation and attention (`attention`, `attention-scaled`; over one key head by any runs of its query heads), and by
rows every op that makes row `r` of its result from row `r` of its inputs: the norm of each head by one weight (`rms-norm`,
`rms-norm-plus-one`), `slice`, `concat` and `gated-sigmoid`. Every split that a 2-GPU plan
of Llama or of Gemma 3 uses is here. Of Qwen3.6's, those of its convolution and of its
memory are under a second law (below), and its experts can be split within every expert but not into whole experts.
A part is the whole's op.

A split keeps the op's number format. Each op says which one it has: a word of its own
names it, it is always the same, or the op is a copy and rounds nothing. An op that says nothing is refused.

Rows that hold several values, as a recurrent layer's `[q | k | v]`, are split by a run of each section under a second law,
`partition::section_law`: the short convolution and the shift of its state (`conv-step`, `conv-shift`), channel by channel; the one
product that makes such a row, whose parts take the same runs of the weight's rows (three sections, or four with the gate's); and the
memory's step and read (`gated-delta`, `gated-delta-read`), by key heads with all their value heads. A library without such rows links neither that law nor its operators.

A third law, `row_of_rows`, splits nothing: it replaces one node. The join of many pieces is the join of a few joins, each of neighbouring pieces. A partition cannot say that, since no operator makes one run of pieces out of
all inputs. It refuses a node that reads one input twice, for which it would be false. No server's list holds it; a test that compares two graphs of one model does.

A fourth law, `first_of_equals`, replaces one node too: a product that gives one number is made several times over, of the very same inputs, the numbers are put side by side, and the first is taken. So a graph can say whose number
counts for all ranks. That the numbers are equal is no premise: each is the replaced node itself, and one that is made of another input is refused. No server's list holds it; the same test does.

## Trust

No trusted code. The statements are exact mathematics over the reals; nothing here speaks of rounding. Op meanings come
from `coral-op-dense`, sums and products from `coral-math`. Planted controls stand beside the
checks and lemmas they test (`partition::runs`, `partition::small_ops`, `partition::norm`, `partition::format`, `partition::law`,
`partition::section_rows`, `partition::section_product`, `partition::channels`, `partition::reads`, `partition::products`,
`partition::heads`, `partition::sliced`, `row_of_rows`, `first_of_equals`).

## Entry points

- `partition::laws::{PartitionLaws, operator_descriptions}`: the two laws as one list, and what a server says of the operators that they add to a plan.
- `partition::law::Partition`: the law (`LawSpec`). A refused row reports the phrase of its `PartitionRefusal`.
- `partition::section_law::SectionPartition`: the law for splits by sections (`LawSpec`). A refused row reports the phrase of its `SectionRefusal`.
- `row_of_rows::RowOfRows`: the law of a row put together from rows (`LawSpec::check_rewrite`). A refused use reports the phrase of its `RowRefusal`; `lemma_row_of_rows` is the mathematics.
- `first_of_equals::FirstOfEquals`: the law of the first of equal numbers (`LawSpec::check_rewrite`). A refused use reports the phrase of its `FirstRefusal`; `lemma_first_of_equals` is the mathematics.
- `partition::channels::ChannelOp`: what an op that works channel by channel has to say to be split by sections. The proof is shared. An input may be read whole, and a crate may say it of another crate's op. `partition::channel_add` says it of a sum.
- `partition::section_product`: the split of a product by the sections of its row. It knows no scales: that a part of an 8-bit weight has
  whole blocks is a quantized operator's law.
- `partition::heads::HeadOp`: what an op that works value head by value head has to say to be split by heads. The proof is shared.
- `partition::division::Division`: how one input is cut; an op whose inputs are cut in different ways names one for each (`partition::sliced`).
- `partition::small_ops`: the small ops of a partition, and `lemma_output_closes`, which turns an op's own split facts into core's
  statement. A split of another op needs only those facts.
- `partition::format::Formatted`: what an op has to say of its number format to be split.
- `partition::by_rows::RowOp`: what an op that works row by row has to say to be split by rows.
- `partition::products::ProductOp`: what an op whose every row is one matrix times one vector has to say to be split both ways.
- `partition::reads::OpSplit`: the words of an op and its parts, and by which rows the parts read each input. Three facts of the op's own
  about it (`gives_cuts` or `gives_sums`, and `part_fixes_shape`) give core's statement.
- `partition::gated::Pairwise` and `partition::attention::Attends`: what a new gate, or a new attention that changes only its queries'
  entries, has to say to be split. The proof is shared.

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
