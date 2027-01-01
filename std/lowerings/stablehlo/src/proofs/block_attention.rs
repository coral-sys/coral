//! **The attention over all its pieces** (`attend` in `emit/blocks.rs`): the begin, one round a
//! piece and the end, and that a head's row gets the operator's quotient over all places that the
//! pieces show it (`lemma_attended`). What a round does is in [`super::block_rounds`], the two ends
//! in [`super::block_ends`].
//!
//! That the places shown are those that the operator speaks of, each once, is the readers' to show:
//! here they are what the pieces have.
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::HloValue;
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{block_ends::*, block_rounds::*, block_softmax::*};
use vstd::prelude::*;

verus! {

/// The sizes with the places that this piece has.
pub(crate) open spec fn with_places(z: RoundSizes, p: PieceAt) -> RoundSizes {
    RoundSizes { places: p.keys.ty.shape[1], ..z }
}

/// What a row goes on with behind the pieces `ps`.
pub(crate) open spec fn rounds(
    w: RunStart,
    z: RoundSizes,
    (query, sinks): (HloValue, HloValue),
    ps: Seq<PieceAt>,
) -> SoFarAt
    decreases ps.len(),
{
    if ps.len() == 0 {
        begun(w, z, sinks)
    } else {
        let p = ps.last();
        round(w, with_places(z, p), query, rounds(w, z, (query, sinks), ps.drop_last()), p)
    }
}

/// **What `attend` gives.**
pub(crate) open spec fn attended_blocks(
    w: RunStart,
    z: RoundSizes,
    given: (HloValue, HloValue),
    ps: Seq<PieceAt>,
) -> HloValue {
    ended(w, z, rounds(w, z, given, ps))
}

/// What the pieces show a row, in their order.
pub(crate) open spec fn all_shown(z: RoundSizes, ps: Seq<PieceAt>, at: HeadAt) -> Seq<ShownPlaces> {
    ps.map_values(|p: PieceAt| shown(with_places(z, p), p, at))
}

/// Each piece fits and is right for the row.
pub(crate) open spec fn pieces_right(
    z: RoundSizes,
    query: HloValue,
    ps: Seq<PieceAt>,
    at: HeadAt,
) -> bool {
    forall|k: int|
        0 <= k < ps.len() ==> {
            let p = #[trigger] ps[k];
            sized(with_places(z, p), query, p, at) && piece_right(with_places(z, p), query, p, at)
        }
}

/// **Behind all pieces a head's row has what they showed it.**
proof fn lemma_rounds(
    w: RunStart,
    z: RoundSizes,
    (query, sinks): (HloValue, HloValue),
    ps: Seq<PieceAt>,
    (at, e): (HeadAt, int),
    sink: real,
)
    requires
        w.exact && 0 <= e < z.width && pieces_right(z, query, ps, at),
        (sinks.at)(at.c, seq![at.h]) == HloNum::Real(sink),
    ensures
        so_far_is(
            rounds(w, z, (query, sinks), ps),
            at,
            e,
            all_shown(z, ps, at),
            (scores(query_at(z, query, at), z.width), sink),
        ),
        rounds(w, z, (query, sinks), ps).out.ty == z.wide(),
    decreases ps.len(),
{
    let score = scores(query_at(z, query, at), z.width);
    if ps.len() == 0 {
        lemma_begins(w, (z, sinks), (at, e), (score, sink));
        assert(all_shown(z, ps, at) =~= Seq::empty());
    } else {
        let (before, p) = (ps.drop_last(), ps.last());
        let of = with_places(z, p);
        assert(pieces_right(z, query, before, at)) by {
            assert forall|k: int| 0 <= k < before.len() implies ({
                let p = #[trigger] before[k];
                sized(with_places(z, p), query, p, at) && piece_right(
                    with_places(z, p),
                    query,
                    p,
                    at,
                )
            }) by {
                assert(before[k] == ps[k]);
            }
        }
        assert(p == ps[ps.len() - 1]);
        lemma_rounds(w, z, (query, sinks), before, (at, e), sink);
        assert(query_at(of, query, at) == query_at(z, query, at));
        let s = rounds(w, z, (query, sinks), before);
        lemma_round((w, of), query, s, p, (at, e), all_shown(z, before, at), sink);
        assert(all_shown(z, ps, at) =~= all_shown(z, before, at).push(shown(of, p, at)));
    }
}

/// **What the attention gives a head's row**: number `e` of the operator's quotient, over the
/// places that the pieces show the row. Rows and heads are laid one behind the other.
pub(crate) proof fn lemma_attended(
    w: RunStart,
    z: RoundSizes,
    (query, sinks): (HloValue, HloValue),
    ps: Seq<PieceAt>,
    (at, e): (HeadAt, int),
    sink: real,
)
    requires
        w.exact && float_format(z.element) && pieces_right(z, query, ps, at),
        (sinks.at)(at.c, seq![at.h]) == HloNum::Real(sink),
        0 <= at.m < z.groups && 0 <= at.b < z.rows && 0 <= at.h < z.heads && 0 <= e < z.width,
        z.groups * z.rows <= u64::MAX && z.heads * z.width <= u64::MAX,
    ensures
        (attended_blocks(w, z, (query, sinks), ps).at)(
            at.c,
            seq![at.m * z.rows + at.b, at.h * z.width + e],
        ) == HloNum::Real(
            answer(all_shown(z, ps, at), (scores(query_at(z, query, at), z.width), sink), e),
        ),
{
    lemma_rounds(w, z, (query, sinks), ps, (at, e), sink);
    let s = rounds(w, z, (query, sinks), ps);
    let score = scores(query_at(z, query, at), z.width);
    lemma_ends(w, (z, s), (at, e), all_shown(z, ps, at), (score, sink));
}

} // verus!
