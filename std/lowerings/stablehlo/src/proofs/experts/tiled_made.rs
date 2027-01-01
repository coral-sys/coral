//! **What `emit::experts::tiled` shows of the call that it makes**: from the types that it has
//! tested, and from what its parts promise, that the program hands over what the rule for the sum
//! needs (`lemma_hands_over`, for `Handed::hands_over`).
#[cfg(verus_keep_ghost)]
use super::{
    score_shares::are_near, tile_calls::*, tile_choices::lists_the_choices, tiled_call::*,
    tiled_row::*,
};
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::is_listed, PinnedCall};
#[cfg(verus_keep_ghost)]
use crate::emit::experts::tiles::TileSizes;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::RunStart;
#[cfg(verus_keep_ghost)]
use crate::proofs::{elements::same_numbers, rounding::row::lowers_within, rows::*};
#[cfg(verus_keep_ghost)]
use coral_op_dense::linear::Matmul;
#[cfg(verus_keep_ghost)]
use coral_op_quant::mx::QuantMx;
use vstd::prelude::*;

verus! {

/// The words and the sizes are ones that the kernel computes by (`Handed::fits`).
pub(crate) open spec fn words_and_sizes_fit(w: Seq<nat>, s: TileSizes) -> bool {
    &&& w.len() == 15 && w[1] == 6 && w[2] == 4096 && w[3] == 2048 && w[4] == 10 && w[5] == 1
    &&& w[6] == 128 && w[8] == 32 && w[12] == 0 && 113 <= w[13] <= 128
    &&& w[9] == s.first && w[10] == s.count && s.chosen == 6 && s.tile == 64
    &&& 0 < s.rows && 0 < s.count && s.moved + s.count <= i32::MAX
}

/// Input `i` of the call has this type.
pub(crate) open spec fn takes(call: PinnedCall, i: int, element: Element, shape: Seq<u64>) -> bool {
    call.inputs@[i].spec() == Ty { element, shape }
}

/// The call is a listed one of this role, for so many rows, places and tiles, and over arrays that
/// have the layer's experts.
pub(crate) open spec fn takes_these(call: PinnedCall, s: TileSizes) -> bool {
    let (places, tiles) = ((s.rows * s.chosen) as u64, listed(s) as u64);
    let held = call.inputs@[6].spec().shape[0];
    &&& is_listed(call.kernel()) && call.role is ExpertsTiled
    &&& call.inputs@.len() == 10 && call.outputs@.len() == 1
    &&& s.rows * s.chosen <= u64::MAX && listed(s) <= u64::MAX && s.moved + s.count <= held
    &&& takes(call, 0, Element::Bf16, seq![s.rows, 4096u64])
    &&& takes(call, 1, Element::I32, seq![places]) && takes(call, 2, Element::I32, seq![tiles])
    &&& takes(call, 3, Element::I32, seq![tiles]) && takes(call, 4, Element::I32, seq![tiles])
    &&& takes(call, 5, Element::F32, seq![places])
    &&& takes(call, 6, Element::U8, seq![held, 2u64, 2048u64, 2048u64])
    &&& takes(call, 7, Element::U8, seq![held, 2u64, 2048u64, 128u64])
    &&& takes(call, 8, Element::U8, seq![held, 4096u64, 1024u64])
    &&& takes(call, 9, Element::U8, seq![held, 4096u64, 64u64])
    &&& call.outputs@[0].spec() == Ty { element: Element::F32, shape: seq![s.rows, 4096u64] }
}

/// **So every chip calls the kernel as it wants to be called.**
proof fn lemma_is_called(h: Handed, w: RunStart, c: int)
    requires
        words_and_sizes_fit(h.words, h.sizes) && takes_these(h.call, h.sizes),
        forall|i: int|
            0 <= i < 10 ==> typed_as(#[trigger] h.operands()[i], h.call.inputs@[i].spec()),
    ensures
        h.is_called(w, c),
{
    let (x, call, s) = (h.on(w, c), h.call, h.sizes);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(x.xs.len(), |i: int| of(x.xs[i].ty.shape));
    let elements = Seq::new(x.xs.len(), |i: int| x.xs[i].ty.element);
    let held = call.inputs@[6].spec().shape[0];
    assert(x.xs.len() == 10);
    assert forall|i: int| 0 <= i < 10 implies (#[trigger] x.xs[i]).ty == call.inputs@[i].spec() by {
        assert(x.xs[i] == h.operands()[i](w));
        assert(typed_as(h.operands()[i], call.inputs@[i].spec()));
        reveal(typed_as);
    }
    let (places, tiles) = ((s.rows * s.chosen) as u64, listed(s) as u64);
    assert(x.xs[0].ty.shape == seq![s.rows, 4096u64] && x.xs[1].ty.shape == seq![places]);
    assert(x.xs[2].ty.shape == seq![tiles] && x.xs[3].ty.shape == seq![tiles]);
    assert(x.xs[4].ty.shape == seq![tiles] && x.xs[5].ty.shape == seq![places]);
    assert(x.xs[6].ty.shape == seq![held, 2u64, 2048u64, 2048u64]);
    assert(x.xs[7].ty.shape == seq![held, 2u64, 2048u64, 128u64]);
    assert(x.xs[8].ty.shape == seq![held, 4096u64, 1024u64]);
    assert(x.xs[9].ty.shape == seq![held, 4096u64, 64u64]);
    assert(x.rows() == s.rows && x.places() == places && x.tiles() == tiles && x.experts() == held);
    assert(of(x.xs[0].ty.shape) =~= seq![x.rows(), width()]);
    assert(of(x.xs[1].ty.shape) =~= seq![x.places()] && of(x.xs[5].ty.shape) =~= seq![x.places()]);
    assert(of(x.xs[2].ty.shape) =~= seq![x.tiles()] && of(x.xs[3].ty.shape) =~= seq![x.tiles()]);
    assert(of(x.xs[4].ty.shape) =~= seq![x.tiles()]);
    assert(of(x.xs[6].ty.shape) =~= seq![x.experts(), 2, inner(), width() / 2]);
    assert(of(x.xs[7].ty.shape) =~= seq![x.experts(), 2, inner(), width() / 32]);
    assert(of(x.xs[8].ty.shape) =~= seq![x.experts(), width(), inner() / 2]);
    assert(of(x.xs[9].ty.shape) =~= seq![x.experts(), width(), inner() / 32]);
    assert(shapes =~= seq![
        seq![x.rows(), width()],
        seq![x.places()],
        seq![x.tiles()],
        seq![x.tiles()],
        seq![x.tiles()],
        seq![x.places()],
        seq![x.experts(), 2, inner(), width() / 2],
        seq![x.experts(), 2, inner(), width() / 32],
        seq![x.experts(), width(), inner() / 2],
        seq![x.experts(), width(), inner() / 32],
    ]);
    assert(elements =~= seq![
        Element::Bf16,
        Element::I32,
        Element::I32,
        Element::I32,
        Element::I32,
        Element::F32,
        Element::U8,
        Element::U8,
        Element::U8,
        Element::U8,
    ]);
    reveal(is_tiled);
}

/// **The program hands over what the rule for the sum needs.**
pub(crate) proof fn lemma_hands_over(h: Handed, chips: int)
    requires
        words_and_sizes_fit(h.words, h.sizes) && takes_these(h.call, h.sizes),
        forall|i: int|
            0 <= i < 10 ==> typed_as(#[trigger] h.operands()[i], h.call.inputs@[i].spec()),
        lowers_within::<QuantMx>(
            h.rounding_words(),
            h.sizes.rows as int,
            seq![OperandMeaning::Rows(h.rows.0)],
            h.rows.1,
        ),
        are_near(h.ids.1, h.ids.0) && same_numbers(h.shares.1, h.shares.0),
        makes_a_list(h.list, h.ids.1, h.sizes, chips),
        lists_the_choices(h.list, h.share, (h.ids.1, h.shares.1), h.sizes, chips),
        lowers::<Matmul>(
            h.product_words(),
            h.sizes.rows as int,
            seq![OperandMeaning::Rows(h.inside.0), OperandMeaning::Flat(h.inside.1)],
            h.product,
        ),
    ensures
        h.hands_over(chips),
{
    reveal(Handed::hands_over);
    let first = h.words.subrange(0, 14);
    assert(first.len() == 14 && forall|k: int| 0 <= k < 14 ==> first[k] == h.words[k]);
    assert forall|w: RunStart, c: int|
        w.chips == chips && 0 <= c < chips implies #[trigger] h.is_called(w, c) by {
        lemma_is_called(h, w, c);
    }
}

} // verus!
