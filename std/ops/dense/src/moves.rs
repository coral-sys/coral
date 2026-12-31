//! **Operators that move values accept only their exact value** (`lemma_moves_exactly`). Each
//! operator states its own class, and for most of them no other proof depends on it. If `class` and
//! `class_exec` of `feed-word`, `section-slice` or `section-concat` said `Rounded`, any numbers of
//! the right length would be an acceptable result, and of all proofs only this lemma would fail.
#[cfg(verus_keep_ghost)]
use crate::copy::{Concat, Lookup, RepeatSlice, Slice};
#[cfg(verus_keep_ghost)]
use crate::feed_token::FeedToken;
#[cfg(verus_keep_ghost)]
use crate::recurrent::conv::ConvShift;
#[cfg(verus_keep_ghost)]
use crate::sections::{SectionConcat, SectionSlice};
#[cfg(verus_keep_ghost)]
use crate::swap_axes::SwapAxes;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, OpSpec};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// For each of these operators, the acceptable results are its exact value and nothing else.
pub proof fn lemma_moves_exactly(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor)
    ensures
        acceptable::<Lookup>(w, ins, out) <==> Lookup::exact(w, ins) == Some(out),
        acceptable::<Slice>(w, ins, out) <==> Slice::exact(w, ins) == Some(out),
        acceptable::<RepeatSlice>(w, ins, out) <==> RepeatSlice::exact(w, ins) == Some(out),
        acceptable::<Concat>(w, ins, out) <==> Concat::exact(w, ins) == Some(out),
        acceptable::<SectionSlice>(w, ins, out) <==> SectionSlice::exact(w, ins) == Some(out),
        acceptable::<SectionConcat>(w, ins, out) <==> SectionConcat::exact(w, ins) == Some(out),
        acceptable::<FeedToken>(w, ins, out) <==> FeedToken::exact(w, ins) == Some(out),
        acceptable::<ConvShift>(w, ins, out) <==> ConvShift::exact(w, ins) == Some(out),
        acceptable::<SwapAxes>(w, ins, out) <==> SwapAxes::exact(w, ins) == Some(out),
{
}

} // verus!
