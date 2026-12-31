//! Term constructors for the miniature's affine forms (the core keeps only the structs).
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// `constant + sum terms`, no stride terms.
pub open spec fn lin(constant: int, terms: Seq<(int, Var)>) -> Linear {
    Linear { constant, terms, stride_terms: Seq::empty() }
}

/// A linear part plus word terms.
pub open spec fn aff(l: Linear, words: Seq<(int, Word)>) -> Affine {
    Affine { linear: l, words }
}

/// Coordinate `k` of the point.
pub open spec fn dim(k: nat) -> Var {
    Var::Dim(DimId(k))
}

} // verus!
