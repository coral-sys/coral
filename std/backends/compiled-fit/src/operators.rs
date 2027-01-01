//! **Which operators make numbers of their own** (`makes_numbers`). All others hand on numbers that
//! they were given, and a chip that hands on a 16-bit float turns the smallest ones into 0.
//!
//! A contract names an operator by its number, the plan has its name, and its class (`OpClass`) is
//! the operator library's. The names here are those of the library whose class is another than
//! `Exact`, and those that choose among floats and give a whole number. A name that is not here is
//! held as one that hands on: a forgotten one refuses a start and lets nothing pass.
//!
//! Two of them choose among floats and accept one answer alone, `coral/first-largest` and
//! `coral/choice-by-scores`; the other choices accept each answer within a slack. **A choice among
//! floats is exact among numbers that a program of the chips has computed; of numbers below the
//! smallest normal one that come in as bits it is not: they are compared as 0.** A computed number
//! of that size is 0 already. `tests/plans/tests/mesh_operators.rs` holds the names to the library.
use coral_graph_ir::plugin::text::same_text;
use vstd::prelude::*;

verus! {

/// The same of the operators of DeepSeek-V4, for a model whose entries stand for blocks of tokens
/// and whose rows are mixed from several copies. `coral/lookup-back` and `coral/lookup-in-block`
/// are not here: they give a row of a table as it stands there.
#[verifier::opaque]
pub open spec fn makes_numbers_of_blocks(id: Seq<char>) -> bool {
    ||| id == "coral/attend-blocks"@
    ||| id == "coral/attend-taken-blocks"@
    ||| id == "coral/unrotate-pairs"@
    ||| id == "coral/grouped-matmul"@
    ||| id == "coral/block-entry"@
    ||| id == "coral/hyper-weights"@
    ||| id == "coral/hyper-last"@
    ||| id == "coral/hyper-in"@
    ||| id == "coral/hyper-out"@
    ||| id == "coral/rms-scale"@
    ||| id == "coral/cut-gated-silu"@
    ||| id == "coral/quant-mx"@
    ||| id == "coral/mx-codes"@
    ||| id == "coral/mx-scales"@
    ||| id == "coral/rounded-experts-and-product"@
    ||| id == "coral/routed-choice"@
    ||| id == "coral/routed-weights"@
    ||| id == "coral/block-scores"@
    ||| id == "coral/choice-by-scores"@
}

/// The operator `id` makes the numbers that it gives, so it may take floats.
#[verifier::opaque]
pub open spec fn makes_numbers(id: Seq<char>) -> bool {
    ||| id == "coral/matmul"@
    ||| id == "coral/add"@
    ||| id == "coral/rotate"@
    ||| id == "coral/gated-silu"@
    ||| id == "coral/attention"@
    ||| id == "coral/rms-norm"@
    ||| id == "coral/sample"@
    ||| id == "coral/rope-cos"@
    ||| id == "coral/rope-sin"@
    ||| id == "coral/rms-norm-plus-one"@
    ||| id == "coral/gated-gelu-tanh"@
    ||| id == "coral/attention-scaled"@
    ||| id == "coral/scale"@
    ||| id == "coral/mla-attend-latent"@
    ||| id == "coral/rotate-pairs"@
    ||| id == "coral/turn-cos"@
    ||| id == "coral/turn-sin"@
    ||| id == "coral/expert-choice"@
    ||| id == "coral/expert-weights"@
    ||| id == "coral/expert-product"@
    ||| id == "coral/expert-sum"@
    ||| id == "coral/conv-step"@
    ||| id == "coral/gated-delta"@
    ||| id == "coral/gated-delta-read"@
    ||| id == "coral/gated-sigmoid"@
    ||| id == "coral/affine"@
    ||| id == "coral/layer-norm"@
    ||| id == "coral/gelu-tanh"@
    ||| id == "coral/mean-rows"@
    ||| id == "coral/lookup-or-auxiliary"@
    ||| id == "coral/attention-rows"@
    ||| id == "coral/first-largest"@
    ||| makes_numbers_of_blocks(id)
}

/// `makes_numbers_of_blocks`, decided.
fn check_makes_numbers_of_blocks(id: &str) -> (r: bool)
    ensures
        r == makes_numbers_of_blocks(id@),
{
    proof {
        reveal(makes_numbers_of_blocks);
    }
    same_text(id, "coral/attend-blocks") || same_text(id, "coral/attend-taken-blocks") || same_text(
        id,
        "coral/unrotate-pairs",
    ) || same_text(id, "coral/grouped-matmul") || same_text(id, "coral/block-entry") || same_text(
        id,
        "coral/hyper-weights",
    ) || same_text(id, "coral/hyper-last") || same_text(id, "coral/hyper-in") || same_text(
        id,
        "coral/hyper-out",
    ) || same_text(id, "coral/rms-scale") || same_text(id, "coral/cut-gated-silu") || same_text(
        id,
        "coral/quant-mx",
    ) || same_text(id, "coral/mx-codes") || same_text(id, "coral/mx-scales") || same_text(
        id,
        "coral/rounded-experts-and-product",
    ) || same_text(id, "coral/routed-choice") || same_text(id, "coral/routed-weights") || same_text(
        id,
        "coral/block-scores",
    ) || same_text(id, "coral/choice-by-scores")
}

/// `makes_numbers`, decided.
pub fn check_makes_numbers(id: &str) -> (r: bool)
    ensures
        r == makes_numbers(id@),
{
    proof {
        reveal(makes_numbers);
    }
    same_text(id, "coral/matmul") || same_text(id, "coral/add") || same_text(id, "coral/rotate")
        || same_text(id, "coral/gated-silu") || same_text(id, "coral/attention") || same_text(
        id,
        "coral/rms-norm",
    ) || same_text(id, "coral/sample") || same_text(id, "coral/rope-cos") || same_text(
        id,
        "coral/rope-sin",
    ) || same_text(id, "coral/rms-norm-plus-one") || same_text(id, "coral/gated-gelu-tanh")
        || same_text(id, "coral/attention-scaled") || same_text(id, "coral/scale") || same_text(
        id,
        "coral/mla-attend-latent",
    ) || same_text(id, "coral/rotate-pairs") || same_text(id, "coral/turn-cos") || same_text(
        id,
        "coral/turn-sin",
    ) || same_text(id, "coral/expert-choice") || same_text(id, "coral/expert-weights") || same_text(
        id,
        "coral/expert-product",
    ) || same_text(id, "coral/expert-sum") || same_text(id, "coral/conv-step") || same_text(
        id,
        "coral/gated-delta",
    ) || same_text(id, "coral/gated-delta-read") || same_text(id, "coral/gated-sigmoid")
        || same_text(id, "coral/affine") || same_text(id, "coral/layer-norm") || same_text(
        id,
        "coral/gelu-tanh",
    ) || same_text(id, "coral/mean-rows") || same_text(id, "coral/lookup-or-auxiliary")
        || same_text(id, "coral/attention-rows") || same_text(id, "coral/first-largest")
        || check_makes_numbers_of_blocks(id)
}

} // verus!
/// How many operators `makes_numbers` names. A test of the library counts its own against this, so
/// that no name stands here that it has not.
pub const NAMED: usize = 51;

#[cfg(test)]
mod tests {
    use super::*;

    /// The number is that of the names in the statement, and each stands once.
    #[test]
    fn the_names_are_counted() {
        let own = include_str!("operators.rs");
        let named: std::collections::BTreeSet<&str> = own
            .lines()
            .filter_map(|l| l.trim().strip_prefix("||| id == "))
            .collect();
        assert_eq!(named.len(), NAMED);
    }
}
