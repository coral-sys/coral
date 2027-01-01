//! **What is believed of the kernel of V4's experts holds too of what it gives whatever is not
//! known** ([`crate::proofs::unknown_filled`]): `lemma_adds_known`.
//!
//! The statement speaks of a row only where all that its sum is made of is known: the list, the
//! row, the shares and the weights of its experts. Operands that fill these are the same there
//! (`lemma_same_asked`) and give the same sum (`lemma_same_sum`), so the kernel gives one number
//! for all of them.
#[cfg(verus_keep_ghost)]
use super::tiled_call::*;
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::HloNum, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    a_run::lemma_volume_is_none_below, array_places::lemma_index_of, attention_fillings::knowing,
    rows::real_of, unknown_filled::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::sum::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// Call `b` of the kernel is call `a` with its unknown elements filled in.
spec fn is_filled(a: TiledCall, b: TiledCall) -> bool {
    fills(b.xs, a.xs) && a.chip == b.chip && a.xs.len() == 10
}

/// An element that is known is the same.
proof fn lemma_same_element(a: TiledCall, b: TiledCall, operand: int, i: HloIndex)
    requires
        is_filled(a, b) && 0 <= operand < 10,
        !(a.element(operand, i) is Unknown),
    ensures
        b.element(operand, i) == a.element(operand, i),
{
    reveal(fills);
}

/// So are the sizes.
proof fn lemma_same_sizes(a: TiledCall, b: TiledCall)
    requires
        is_filled(a, b),
    ensures
        b.rows() == a.rows() && b.places() == a.places(),
        b.tiles() == a.tiles() && b.experts() == a.experts(),
        forall|operand: int|
            0 <= operand < 10 ==> (#[trigger] b.xs[operand]).ty == a.xs[operand].ty,
{
    reveal(fills);
}

/// And the list, if it is in order.
proof fn lemma_same_list(a: TiledCall, b: TiledCall)
    requires
        is_filled(a, b) && a.tiles_right(),
    ensures
        b.tiles_right(),
        forall|g: int|
            0 <= g < a.tiles() ==> #[trigger] b.size(g) == a.size(g) && b.begin(g) == a.begin(g)
                && b.expert(g) == a.expert(g),
        forall|g: int, n: int, r: int| #[trigger] b.names(g, n, r) == a.names(g, n, r),
{
    lemma_same_sizes(a, b);
    reveal(TiledCall::tiles_right);
    assert forall|table: int, g: int| 2 <= table < 5 && 0 <= g < a.tiles() implies (
    #[trigger] b.at1(table, g)) == a.at1(table, g) && a.at1(table, g) is Int by {
        reveal(TiledCall::tables_known);
        assert(a.at1(table, g) is Int);
        lemma_same_element(a, b, table, seq![g]);
    }
    assert forall|g: int| 0 <= g < a.tiles() implies #[trigger] b.size(g) == a.size(g) && b.begin(g)
        == a.begin(g) && b.expert(g) == a.expert(g) by {
        assert(b.at1(2, g) == a.at1(2, g) && b.at1(3, g) == a.at1(3, g) && b.at1(4, g) == a.at1(
            4,
            g,
        ));
    }
    assert forall|g: int, n: int| 0 <= g < a.tiles() && 0 <= n < a.size(g) implies (
    #[trigger] b.at1(1, a.begin(g) + n)) == a.at1(1, a.begin(g) + n) && a.at1(
        1,
        a.begin(g) + n,
    ) is Int by {
        reveal(TiledCall::tables_known);
        assert(a.at1(1, a.begin(g) + n) is Int);
        lemma_same_element(a, b, 1, seq![a.begin(g) + n]);
    }
    assert(b.tables_known()) by {
        reveal(TiledCall::tables_known);
        assert forall|g: int, n: int| 0 <= g < b.tiles() && 0 <= n < b.size(g) implies (
        #[trigger] b.at1(1, b.begin(g) + n)) is Int by {
            assert(b.size(g) == a.size(g));
            assert(b.at1(1, a.begin(g) + n) == a.at1(1, a.begin(g) + n));
        }
    }
    assert forall|g: int, n: int| 0 <= g < b.tiles() && 0 <= n < b.size(g) implies 0
        <= #[trigger] b.row_at(b.begin(g) + n) < b.rows() by {
        assert(b.size(g) == a.size(g));
        assert(b.at1(1, a.begin(g) + n) == a.at1(1, a.begin(g) + n));
        assert(0 <= a.row_at(a.begin(g) + n) < a.rows());
    }
    assert(b.size(b.tiles() - 1) == a.size(a.tiles() - 1));
    assert forall|g: int, h: int| 0 <= g < h < b.tiles() && 0 < #[trigger] b.size(h) implies 0
        < #[trigger] b.size(g) by {
        assert(a.size(h) == b.size(h) && a.size(g) == b.size(g));
    }
    assert forall|g: int, n: int, r: int| #[trigger] b.names(g, n, r) == a.names(g, n, r) by {
        if 0 <= g < a.tiles() {
            assert(b.size(g) == a.size(g));
            if 0 <= n < a.size(g) {
                assert(b.at1(1, a.begin(g) + n) == a.at1(1, a.begin(g) + n));
            }
        }
    }
}

/// An index of one expert's part of an array is one of the array.
proof fn lemma_of_one_inside(shape: Seq<u64>, q: int, k: int)
    requires
        0 < shape.len() && 0 <= q < shape[0] && 0 <= k < volume(shape.skip(1)),
    ensures
        inside(shape, seq![q] + unflat(shape.skip(1), k)),
{
    let (rest, i) = (shape.skip(1), unflat(shape.skip(1), k));
    lemma_index_of(rest, k);
    reveal(inside);
    let all = seq![q] + i;
    assert forall|d: int| 0 <= d < all.len() implies 0 <= #[trigger] all[d] < shape[d] by {
        if 0 < d {
            assert(all[d] == i[d - 1] && shape[d] == rest[d - 1]);
        }
    }
}

/// The bytes of an expert whose weights are known are the same.
proof fn lemma_same_bytes(a: TiledCall, b: TiledCall, operand: int, q: int, shift: nat)
    requires
        is_filled(a, b) && a.weights_right(q, shift) && 6 <= operand < 10,
        0 < a.xs[operand].ty.shape.len() && 0 <= q < a.xs[operand].ty.shape[0],
    ensures
        b.bytes(operand, q) == a.bytes(operand, q),
{
    lemma_same_sizes(a, b);
    let shape = a.xs[operand].ty.shape;
    assert(b.xs[operand].ty == a.xs[operand].ty);
    assert forall|k: int| 0 <= k < volume(shape.skip(1)) implies b.element(
        operand,
        seq![q] + unflat(shape.skip(1), k),
    ) == a.element(operand, seq![q] + unflat(shape.skip(1), k)) by {
        let i = seq![q] + unflat(shape.skip(1), k);
        lemma_of_one_inside(shape, q, k);
        assert(a.element(operand, i) is Int) by {
            reveal(TiledCall::weights_right);
        }
        lemma_same_element(a, b, operand, i);
    }
    let (one, other) = (a.bytes(operand, q), b.bytes(operand, q));
    lemma_volume_is_none_below(shape.skip(1));
    assert(other.len() == one.len() && one.len() == volume(shape.skip(1)));
    assert forall|k: int| 0 <= k < one.len() implies other[k] == one[k] by {
        let i = seq![q] + unflat(shape.skip(1), k);
        assert(b.element(operand, i) == a.element(operand, i));
        assert(one[k] == real_of(a.element(operand, i)));
        assert(other[k] == real_of(b.element(operand, i)));
    }
    assert(other =~= one);
}

/// Its four arrays have that expert.
spec fn has_expert(a: TiledCall, q: int) -> bool {
    forall|operand: int|
        6 <= operand < 10 ==> 0 < (#[trigger] a.xs[operand]).ty.shape.len() && 0 <= q
            < a.xs[operand].ty.shape[0]
}

/// The weights of an expert that are known are as right as they were.
proof fn lemma_same_weights(a: TiledCall, b: TiledCall, q: int, shift: nat)
    requires
        is_filled(a, b) && a.weights_right(q, shift) && has_expert(a, q),
    ensures
        b.weights_right(q, shift),
        forall|operand: int|
            6 <= operand < 10 ==> #[trigger] b.bytes(operand, q) == a.bytes(operand, q),
{
    lemma_same_sizes(a, b);
    assert forall|operand: int| 6 <= operand < 10 implies #[trigger] b.bytes(operand, q) == a.bytes(
        operand,
        q,
    ) by {
        assert(0 < a.xs[operand].ty.shape.len());
        lemma_same_bytes(a, b, operand, q, shift);
    }
    assert(b.bytes(7, q) == a.bytes(7, q) && b.bytes(9, q) == a.bytes(9, q));
    reveal(TiledCall::weights_right);
    assert forall|operand: int, i: HloIndex|
        6 <= operand < 10 && inside(b.xs[operand].ty.shape, i) && i[0] == q implies (
    #[trigger] b.element(operand, i)) is Int && b.element(operand, i) == a.element(operand, i) by {
        assert(b.xs[operand].ty == a.xs[operand].ty);
        assert(a.element(operand, i) is Int);
        lemma_same_element(a, b, operand, i);
    }
}

/// A tile's expert is one of the arrays'.
proof fn lemma_has_expert(call: PinnedCall, a: TiledCall, g: int)
    requires
        is_tiled(call, a) && a.tiles_right() && 0 <= g < a.tiles(),
    ensures
        a.xs.len() == 10 && has_expert(a, a.expert(g)),
{
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(a.xs.len(), |i: int| of(a.xs[i].ty.shape));
    let q = a.expert(g);
    assert(0 <= q < a.experts()) by {
        reveal(TiledCall::tiles_right);
        assert(0 <= a.size(g));
    }
    reveal(is_tiled);
    assert(shapes.len() == 10);
    assert forall|operand: int| 6 <= operand < 10 implies 0 < (
    #[trigger] a.xs[operand]).ty.shape.len() && 0 <= q < a.xs[operand].ty.shape[0] by {
        let own = a.xs[operand].ty.shape;
        assert(shapes[operand] == of(own));
        assert(of(own).len() == own.len() && of(own)[0] == a.experts());
        assert(of(own)[0] == own[0] as int);
    }
}

/// **What the statement asks of a call it finds in one that fills it.**
proof fn lemma_same_asked(
    call: PinnedCall,
    (a, b): (TiledCall, TiledCall),
    words: Seq<nat>,
    u: Tensor,
    (r, e): (int, int),
)
    requires
        is_filled(a, b) && is_tiled(call, a) && may_add(a, words, u, r, e),
    ensures
        is_tiled(call, b) && may_add(b, words, u, r, e),
{
    lemma_same_sizes(a, b);
    lemma_same_list(a, b);
    assert(is_tiled(call, b)) by {
        reveal(is_tiled);
        let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
        assert(b.xs.len() == a.xs.len()) by {
            reveal(fills);
        }
        assert(Seq::new(b.xs.len(), |i: int| of(b.xs[i].ty.shape)) =~= Seq::new(
            a.xs.len(),
            |i: int| of(a.xs[i].ty.shape),
        ));
        assert(Seq::new(b.xs.len(), |i: int| b.xs[i].ty.element) =~= Seq::new(
            a.xs.len(),
            |i: int| a.xs[i].ty.element,
        ));
    }
    assert(b.row_whole(words, u, r)) by {
        reveal(TiledCall::row_whole);
        assert forall|n: int| 0 <= n < width() implies #[trigger] b.at2(0, r, n) == a.at2(
            0,
            r,
            n,
        ) by {
            assert(a.at2(0, r, n) is Real);
            lemma_same_element(a, b, 0, seq![r, n]);
        }
        assert forall|g: int, n: int| #[trigger] b.names(g, n, r) implies b.at1(
            5,
            b.begin(g) + n,
        ) is Real && b.weights_right(b.expert(g), words[13]) by {
            assert(a.names(g, n, r));
            assert(b.size(g) == a.size(g));
            lemma_same_element(a, b, 5, seq![a.begin(g) + n]);
            lemma_has_expert(call, a, g);
            lemma_same_weights(a, b, a.expert(g), words[13]);
        }
    }
}

/// **And it gives the same sum.**
proof fn lemma_same_sum(
    call: PinnedCall,
    (a, b): (TiledCall, TiledCall),
    words: Seq<nat>,
    u: Tensor,
    (r, e): (int, int),
)
    requires
        is_filled(a, b) && is_tiled(call, a) && may_add(a, words, u, r, e),
    ensures
        b.row_sum(words, u, r, e) == a.row_sum(words, u, r, e),
{
    lemma_same_sizes(a, b);
    lemma_same_list(a, b);
    let one = |g: int| sum_range(|n: int| a.place_adds(words, u, (r, e), (g, n)), 0, a.size(g));
    let other = |g: int| sum_range(|n: int| b.place_adds(words, u, (r, e), (g, n)), 0, b.size(g));
    assert forall|g: int| 0 <= g < a.tiles() implies #[trigger] one(g) == other(g) by {
        let (p, q) = (
            |n: int| a.place_adds(words, u, (r, e), (g, n)),
            |n: int| b.place_adds(words, u, (r, e), (g, n)),
        );
        assert(b.size(g) == a.size(g));
        assert forall|n: int| 0 <= n < a.size(g) implies #[trigger] p(n) == q(n) by {
            assert(b.names(g, n, r) == a.names(g, n, r));
            if a.names(g, n, r) {
                let (own, place) = (a.expert(g), a.begin(g) + n);
                assert(a.at1(5, place) is Real && a.weights_right(own, words[13])) by {
                    reveal(TiledCall::row_whole);
                }
                lemma_same_element(a, b, 5, seq![place]);
                lemma_has_expert(call, a, g);
                lemma_same_weights(a, b, own, words[13]);
                let share = real_of(a.at1(5, place));
                assert(b.bytes(6, own) == a.bytes(6, own) && b.bytes(7, own) == a.bytes(7, own));
                assert(b.bytes(8, own) == a.bytes(8, own) && b.bytes(9, own) == a.bytes(9, own));
                assert(a.alone(u, own, share) == b.alone(u, own, share));
            }
        }
        lemma_sum_range_ext(p, q, 0, a.size(g));
    }
    lemma_sum_range_ext(one, other, 0, a.tiles());
    assert(a.row_sum(words, u, r, e) == sum_range(one, 0, a.tiles()));
    assert(b.row_sum(words, u, r, e) == sum_range(other, 0, b.tiles()));
}

/// **If the kernels keep to what is believed of the call, so does what they give whatever is not
/// known.**
pub proof fn lemma_adds_known(w: RunStart, call: PinnedCall)
    requires
        kernel_adds_the_experts(w, call),
    ensures
        kernel_adds_the_experts(knowing(w), call),
{
    let (v, k) = (knowing(w), call.kernel());
    reveal(kernel_adds_the_experts);
    assert forall|x: TiledCall, words: Seq<nat>, u: Tensor, r: int, e: int|
        v.exact && is_tiled(call, x) && 0 <= x.chip < v.chips && may_add(
            x,
            words,
            u,
            r,
            e,
        ) implies #[trigger] adds_up(v.kernels, k, x, (words, u), (r, e)) by {
        let (i, sum) = (seq![r, e], HloNum::Real(x.row_sum(words, u, r, e)));
        assert(x.xs.len() == 10) by {
            reveal(is_tiled);
            let elements = Seq::new(x.xs.len(), |i: int| x.xs[i].ty.element);
            assert(elements.len() == 10);
        }
        assert forall|more: Seq<HloValue>| fills(more, x.xs) implies #[trigger] (w.kernels)(
            k,
            more,
            0,
        )(x.chip, i) == sum by {
            let y = TiledCall { xs: more, chip: x.chip };
            assert(is_filled(x, y));
            lemma_same_asked(call, (x, y), words, u, (r, e));
            lemma_same_sum(call, (x, y), words, u, (r, e));
            assert(adds_up(w.kernels, k, y, (words, u), (r, e)));
        }
        assert(!only_integers(x.xs)) by {
            assert(x.at2(0, r, 0) is Real) by {
                reveal(TiledCall::row_whole);
            }
            reveal(only_integers);
            assert((x.xs[0].at)(x.chip, seq![r, 0]) is Real);
        }
        lemma_known_says(w.kernels, k, x.xs, 0, (x.chip, i), sum);
    }
}

} // verus!
