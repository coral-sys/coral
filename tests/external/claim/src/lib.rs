//! A third party's proof about the words of Coral's claim, with `coral-spec` as its only crate of
//! Coral's.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{lemma_pinned, pinned, Pin};
use vstd::prelude::*;

pub mod input_leaf;

verus! {

/// Two pins that are held alike are one pin. What `pinned` holds is closed, so only Coral's own
/// lemma says it.
pub proof fn lemma_held_alike(a: Pin, b: Pin)
    requires
        pinned(a) == pinned(b),
    ensures
        a == b,
{
    lemma_pinned(a);
    lemma_pinned(b);
}

} // verus!
