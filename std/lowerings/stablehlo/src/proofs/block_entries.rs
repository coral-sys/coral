//! **What a piece of entries shows the rows of a group** (`piece_of_entries`): the words that the
//! readers of entries meet with the attention over them.
//!
//! The places of such a piece may be the entries of the request in their order, of which a row sees
//! those that are closed or that it has taken; or the entries of a list, each at the place that the
//! list has for it. So nothing is said of which entry stands where, but of what it comes to: **the
//! sum over the places that a row sees is the sum over the closed entries that it reads**, of
//! whatever is made of an entry.
//!
//! It is asked where the request's entries are numbers and what its rows have taken is right.
#[cfg(verus_keep_ghost)]
use super::{
    block_asks::*, block_attention::*, block_rounds::*, block_softmax::*, block_step::*,
    entries_told::*,
};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, RunStart};
#[cfg(verus_keep_ghost)]
use coral_math::sum::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// The sum of `f` over the closed entries that row `t` of request `r` reads.
pub(crate) open spec fn over_its_entries(
    a: BlocksAsked,
    at: (RunStart, int),
    (t, r): (int, int),
    f: spec_fn(Tensor) -> real,
) -> real {
    sum_range(
        |k: int|
            if a.reads(at, t, k) {
                f(a.entry(at, r, k))
            } else {
                0real
            },
        0,
        (a.far)(at.0, at.1).has(t),
    )
}

/// **What the piece `q` shows the row at place `p` of group `m`**, a row of request `r`: every
/// truth of the group is known; a place that some row of the group sees has numbers, and no mark;
/// and the places that the row sees sum up to the closed entries that it reads.
pub(crate) open spec fn shows_its_entries(
    a: BlocksAsked,
    l: RowsLaid,
    at: (RunStart, int),
    (m, p, r): (int, int, int),
    (z, q): (RoundSizes, PieceAt),
) -> bool {
    let (c, t) = (at.1, l.row_at(at, (m, p)));
    &&& forall|b: int, k: int|
        0 <= b < z.rows && 0 <= k < z.places ==> is_truth(#[trigger] at3(q.sees, c, m, b, k))
    &&& forall|k: int, e: int|
        0 <= k < z.places && 0 <= e < z.width && is_read(z, q, c, m, k) ==> (#[trigger] at3(
            q.keys,
            c,
            m,
            k,
            e,
        )) is Real
    &&& q.marked matches Some(v) ==> forall|k: int|
        0 <= k < z.places && is_read(z, q, c, m, k) ==> #[trigger] at2(v, c, m, k) == HloNum::Int(0)
    &&& forall|h: int, f: spec_fn(Tensor) -> real| #[trigger]
        shown(z, q, HeadAt { c, m, b: p, h }).over(f) == over_its_entries(a, at, (t, r), f)
}

/// **The piece has the entries that the rows `l` read**, for every row that counts, of a request
/// whose entries are numbers and whose rows have taken what they may. `z` are the sizes of the
/// attention; the places are the piece's own.
#[verifier::opaque]
pub(crate) open spec fn piece_of_entries(
    a: BlocksAsked,
    l: RowsLaid,
    z: RoundSizes,
    piece: spec_fn(RunStart) -> PieceAt,
) -> bool {
    forall|at: (RunStart, int), live: int, m: int, p: int, r: int|
        #![trigger of_one_request(l, StepAsks::Entries(a).call(at), at, live), StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, p)), r)]
        at.0.exact && StepAsks::Entries(a).lists_right(at, live) && of_one_request(
            l,
            StepAsks::Entries(a).call(at),
            at,
            live,
        ) && 0 <= m < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)) && StepAsks::Entries(
            a,
        ).call(at).is_row_of(l.row_at(at, (m, p)), r) && a.entries_known(at, r) && a.choice_known(
            at,
            r,
        ) ==> shows_its_entries(a, l, at, (m, p, r), (with_places(z, piece(at.0)), piece(at.0)))
}

} // verus!
