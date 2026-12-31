//! The key of a token of text reads no value (that it is computed alone:
//! `next_key::lemma_plain_alone`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
use super::*;

verus! {

/// **A key below every place token** has no number of any kind.
pub proof fn lemma_text_key(vs: Seq<ValueLink>, x: nat)
    requires
        !valued(vs, x),
    ensures
        forall|k: int| #[trigger] number_of(vs, x, k) is None,
{
}

} // verus!
