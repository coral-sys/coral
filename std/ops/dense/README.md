# coral-op-dense

## Role

The operators of a decoder model, the token choice included: what each computes over exact reals, its attribute words, and how far a kernel's result may be from the exact one. The table of operators is in `src/lib.rs`.

## Trust

No trusted code. The activation and the angles use `exp`, `sin`, `cos` and `pi` of `coral-real-axioms` (trust assumption `real-functions`). An operator's `exact` and `class`, and the `decides` of one that chooses, are what the claim speaks of: read them. That a kernel meets `rel` is tested on a card, not proved. `meaning_exec` returns the digest that `cargo coral meanings` computes from that text; `--check` compares them.

## Entry points

- `operators::{DenseOperators, DensePositions}`: the operators that the servers of dense models share, as one list, and the position of each
- `leaf::{ClientWord, Weight}`, `copy::{Lookup, Slice, RepeatSlice, Concat}`, `linear::{Matmul, Add}`, `norm::RmsNorm`, `norm_plus_one::RmsNormPlusOne`, `activation::GatedSilu`, `angles::{RopeCos, RopeSin}`, `rotate::Rotate`, `attention::Attend`: one `OpSpec` each
- `sections::{SectionSlice, SectionConcat}`: a run of each section of a row, and the join of such parts, for a row that holds several values. `sections::entries` says which number of the row each number of a part is
- `OpSpec::class`: `Exact` for an operator that moves values, `Decision` for one that chooses, `Rounded` for one that computes. A kernel of a `Rounded` one is asked to keep a float's bits (the tester's class K) unless the operator says no to `may_hand_on`. All do but `RopeCos`, `RopeSin` and `YarnFrequency`, of which nobody has shown that they give new numbers, and an `Add` of one addend. `tests/plans/tests/rounded_rows.rs` computes every other row of the plans and finds no number of its inputs in the result
- `gated::GatedGeluTanh`, `scale::Scale`, `attention_scaled::AttendScaled`: a gate of the newer models, a tensor times a fixed fraction, and attention with a divisor of its own
- `affine::AffineMap`, `swap_axes::SwapAxes`, `layer_norm::LayerNorm`, `gelu::GeluTanh`, `mean_rows::MeanRows`: what a picture's encoder adds: bytes as numbers from -1 to 1, two axes
  exchanged (the picture cut into patches, a transpose), the norm by mean and variance with a bias, the activation without a gate, and the mean of groups of rows. A layer norm has
  a value on every input (`lemma_layer_norm_total`)
- `lookup_or_auxiliary::LookupOrAuxiliary`: a token's row of the table, scaled, or the row of a value that the request supplied, unchanged, for the token that stands for it. It hands that
  row on, so its kernels are asked to keep a float's bits
- `sample::Sample`: the token choice, with `MAX_VOCAB` and `SAMPLE_CUT_BAND_INVERSE`, the band top-p and min-p are stated with (a tested constant, not proved)
- `first_largest::FirstLargest`: the first index of the largest logit, by which a drafter picks its token
- `feed_token::FeedToken`: the token a step takes in, from its input leaf or from the step before on the device
- `choice::BlockChoice`, `routed::{RoutedChoice, RoutedWeights}`: the best few entries of a long text, and DeepSeek-V4's router. Both choices are held to one relation, `choice::chooses`.
- `choice_in_parts::{BlockChoicePart, ChoiceOfParts}`: the best few entries found in parts, and the best of the parts' bests. `lemma_choice_of_parts`: the two are a `BlockChoice` of the whole, within the same slack. `lemma_choice_fits_a_word`: regardless of what the parts return, each chosen index is a whole number that fits in an `i32` (at most `2^31 - 1`).
- `experts::{choice::ExpertChoice, weights::ExpertWeights, product::ExpertProduct, sum::ExpertSum}`: mixture of experts. The choice is right for some scores within the slack `EXPERT_CHOICE_SLACK_BITS` (a chosen number that each kernel is tested against) of the exact ones.
- `rotate::RotatePairs`, `angles::{TurnCos, TurnSin}`: the turning by neighbouring pairs, and its cosines and sines from frequencies that are an input. `angles::YarnFrequency`: what the pinned file of those frequencies is tested against
- `attention::window`: attention with a window has the same value over the last steps as over all of them, for `Attend` and `AttendScaled` (`lemma_window_enough`, `lemma_scaled_window_enough`), and a graph input that reads the last steps reads those (`lemma_last_steps`)
- `attention_rows::AttendRows`: attention without an order for some of the rows, each over the keys and values of all: what one device computes of a picture whose rows are split. With all rows it is `Attend` (`lemma_attention_is_of_all_rows`)
- `lookup_rows::LookupRows`: a lookup in a run of a table's rows, and zeros for a number whose row stands in another run: what one device computes of a lookup in a table that is split over several.
- `mla::AttendLatent`: attention whose cache holds one short vector a token, the latent
- `gate::GatedSigmoid`: the sigmoid gate
- `recurrent::conv::{ConvStep, ConvShift}`, `recurrent::delta::{GatedDelta, GatedDeltaRead}`: the recurrent layers' operators, one `OpSpec` each; `ConvShift` is a copy
- `examples`: one worked example an operator, which its planted control breaks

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
