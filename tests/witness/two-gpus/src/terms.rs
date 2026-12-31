//! Short constructors for the index terms the contracts are written in.
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// `constant` plus the sum of `terms`.
pub open spec fn lin(constant: int, terms: Seq<(int, Var)>) -> Linear {
    Linear { constant, terms, stride_terms: Seq::empty() }
}

/// `l` plus the sum of `words`, each read from memory.
pub open spec fn aff(l: Linear, words: Seq<(int, Word)>) -> Affine {
    Affine { linear: l, words }
}

/// Coordinate `k` of a point.
pub open spec fn dim(k: nat) -> Var {
    Var::Dim(DimId(k))
}

} // verus!
