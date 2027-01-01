//! **From what the program hands to the pinned kernel of DeepSeek-V4's experts to what the kernel
//! gives** (`lemma_kernel_row`): the premises of what is believed of it ([`super::tiled_call`])
//! hold for a row, where the program's list is in order and has the step's choices, the row's
//! operands are known, and the arrays have the chip's experts.
#[cfg(verus_keep_ghost)]
use super::{tile_calls::*, tile_choices::*, tile_list::*, tiled_alone::*, tiled_call::*, tiled_sum::*};
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::emit::experts::tiles::TileSizes;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::HloNum, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::{lemma_index_of, lemma_place_of},
    recurrent_left::lemma_flat_front,
    rows::{cell, flat_of, is_flat, is_known, real_of},
};
#[cfg(verus_keep_ghost)]
use coral_math::sum::sum_range;
#[cfg(verus_keep_ghost)]
use coral_op_quant::{
    experts::{is_scale, scales_ok},
    mx::mx_row,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The list
/// **A list in order is one that the kernel may rest on.**
pub(crate) proof fn lemma_list_is_right(x: TiledCall, z: ListRoom)
    requires
        list_in_order(list_of(x), z),
        z.rows == x.rows() && z.places == x.places() && z.tiles == x.tiles(),
        z.experts <= x.experts() && z.most == 64,
    ensures
        x.tiles_right(),
{
    let t = list_of(x);
    reveal(list_in_order);
    reveal(TiledCall::tables_known);
    reveal(TiledCall::tiles_right);
    assert forall|g: int| 0 <= g < x.tiles() implies {
        &&& x.at1(2, g) is Int && x.at1(3, g) is Int && x.at1(4, g) is Int
        &&& 0 <= #[trigger] x.size(g) <= 64 && 0 <= x.begin(g) && x.begin(g) + x.size(g)
            <= x.places() && 0 <= x.expert(g) < x.experts()
    } by {
        assert(tile_fits(t, z, g));
    }
    assert forall|table: int, g: int| 2 <= table < 5 && 0 <= g < x.tiles() implies (
    #[trigger] x.at1(table, g)) is Int by {
        assert(0 <= x.size(g) <= 64);
    }
    assert forall|g: int, n: int| 0 <= g < x.tiles() && 0 <= n < x.size(g) implies (
    #[trigger] x.at1(1, x.begin(g) + n)) is Int && 0 <= x.row_at(x.begin(g) + n) < x.rows() by {
        assert(0 <= x.size(g) <= 64);
        assert(entry(t.order, t.chip, x.begin(g) + n) is Int);
    }
    assert forall|g: int, h: int| 0 <= g < h < x.tiles() && 0 < #[trigger] x.size(h) implies 0
        < #[trigger] x.size(g) by {
        assert(places_of(t, h) == x.size(h) && places_of(t, g) == x.size(g));
    }
    assert(places_of(t, z.tiles - 1) == x.size(x.tiles() - 1));
}

// ---------------------------------------------------------------- The weights
/// **The array's element at `b` of part `q`**, of its first dimension: it lies behind `q` parts.
proof fn lemma_part_of_first(shape: Seq<u64>, q: int, b: int)
    requires
        0 < shape.len() && 0 <= q < shape[0] && 0 <= b < volume(shape.skip(1)),
    ensures
        ({
            let (many, i) = (volume(shape.skip(1)), seq![q] + unflat(shape.skip(1), b));
            &&& inside(shape, i) && i[0] == q && unflat(shape, q * many + b) == i
            &&& 0 <= q * many && q * many + many <= volume(shape)
        }),
{
    let (rest, many) = (shape.skip(1), volume(shape.skip(1)));
    let (j, i) = (unflat(rest, b), seq![q] + unflat(rest, b));
    lemma_index_of(rest, b);
    assert(inside(shape, i)) by {
        reveal(inside);
        assert forall|d: int| 0 <= d < i.len() implies 0 <= #[trigger] i[d] < shape[d] by {
            if 0 < d {
                assert(i[d] == j[d - 1] && shape[d] == rest[d - 1]);
            }
        }
    }
    assert(j.len() == rest.len()) by {
        reveal(inside);
    }
    lemma_flat_front(shape[0], rest, q, j);
    assert(seq![shape[0]] + rest =~= shape);
    lemma_place_of(shape, i);
    lemma_mul_inequality(q + 1, shape[0] as int, many);
    lemma_mul_is_distributive_add_other_way(many, q, 1);
    lemma_mul_nonnegative(q, many);
}

/// The bytes of expert `q` in an array that is known whole: each is the number that lies there, one
/// expert's bytes behind the other's.
proof fn lemma_bytes_there(x: TiledCall, operand: int, q: int, b: int)
    requires
        0 < x.xs[operand].ty.shape.len() && 0 <= q < x.xs[operand].ty.shape[0],
        is_flat(x.xs[operand], x.chip) && !float_format(x.xs[operand].ty.element),
        0 <= b < volume(x.xs[operand].ty.shape.skip(1)),
    ensures
        ({
            let (v, many) = (x.xs[operand], volume(x.xs[operand].ty.shape.skip(1)));
            let i = seq![q] + unflat(v.ty.shape.skip(1), b);
            &&& 0 <= q * many && q * many + many <= volume(v.ty.shape)
            &&& x.element(operand, i) is Int && inside(v.ty.shape, i) && i[0] == q
            &&& x.bytes(operand, q).len() == many && x.bytes(operand, q)[b] == real_of(
                x.element(operand, i),
            )
            &&& flat_of(v, x.chip)[q * many + b] == x.bytes(operand, q)[b]
        }),
{
    let v = x.xs[operand];
    let (shape, many) = (v.ty.shape, volume(v.ty.shape.skip(1)));
    lemma_part_of_first(shape, q, b);
    reveal(is_flat);
    reveal(flat_of);
    let at = unflat(shape, q * many + b);
    assert(is_known(v.ty.element, (v.at)(x.chip, unflat(shape, q * many + b))));
}

/// **A part of such an array has the experts' bytes**: those of `count` experts from `moved` on.
pub(crate) proof fn lemma_has_part(
    x: TiledCall,
    operand: int,
    (moved, count): (int, int),
    part: Tensor,
    q: int,
)
    requires
        0 < x.xs[operand].ty.shape.len() && 0 <= moved && moved + count
            <= x.xs[operand].ty.shape[0],
        is_flat(x.xs[operand], x.chip) && !float_format(x.xs[operand].ty.element),
        0 <= q < count,
        ({
            let many = volume(x.xs[operand].ty.shape.skip(1));
            &&& 0 < many
            &&& part == flat_of(x.xs[operand], x.chip).subrange(
                moved * many,
                moved * many + count * many,
            )
        }),
    ensures
        has_part(part, x.bytes(operand, moved + q), q),
{
    let v = x.xs[operand];
    let many = volume(v.ty.shape.skip(1));
    let own = x.bytes(operand, moved + q);
    lemma_bytes_there(x, operand, moved + q, 0);
    lemma_mul_is_distributive_add_other_way(many, moved, q);
    lemma_mul_is_distributive_add_other_way(many, q, 1);
    lemma_mul_inequality(q + 1, count, many);
    lemma_mul_nonnegative(q, many);
    lemma_mul_nonnegative(moved, many);
    lemma_last_part(x, operand, (moved, count));
    assert(part.len() == count * many);
    reveal(has_part);
    assert forall|b: int| 0 <= b < own.len() implies #[trigger] part[q * own.len() + b]
        == own[b] by {
        lemma_bytes_there(x, operand, moved + q, b);
        assert(part[q * many + b] == flat_of(v, x.chip)[moved * many + (q * many + b)]);
    }
}

/// The experts of the part lie in the array.
proof fn lemma_last_part(x: TiledCall, operand: int, (moved, count): (int, int))
    requires
        0 < x.xs[operand].ty.shape.len() && 0 <= moved && 0 < count,
        moved + count <= x.xs[operand].ty.shape[0],
        is_flat(x.xs[operand], x.chip) && !float_format(x.xs[operand].ty.element),
        0 < volume(x.xs[operand].ty.shape.skip(1)),
    ensures
        ({
            let many = volume(x.xs[operand].ty.shape.skip(1));
            &&& moved * many + count * many <= flat_of(x.xs[operand], x.chip).len()
            &&& 0 <= moved * many && 0 <= count * many
        }),
{
    let many = volume(x.xs[operand].ty.shape.skip(1));
    lemma_bytes_there(x, operand, moved + count - 1, 0);
    lemma_mul_is_distributive_add_other_way(many, moved + count - 1, 1);
    lemma_mul_is_distributive_add_other_way(many, moved, count);
    lemma_mul_nonnegative(moved, many);
    lemma_mul_nonnegative(count, many);
    reveal(flat_of);
}

/// Each element of an expert's bytes is one of them.
proof fn lemma_element_of_expert(x: TiledCall, operand: int, q: int, i: HloIndex)
    requires
        0 < x.xs[operand].ty.shape.len() && 0 <= q < x.xs[operand].ty.shape[0],
        is_flat(x.xs[operand], x.chip) && !float_format(x.xs[operand].ty.element),
        inside(x.xs[operand].ty.shape, i) && i[0] == q,
    ensures
        ({
            let b = flat(x.xs[operand].ty.shape.skip(1), i.skip(1));
            &&& x.element(operand, i) is Int && 0 <= b < x.bytes(operand, q).len()
            &&& x.bytes(operand, q)[b] == real_of(x.element(operand, i))
        }),
{
    let rest = x.xs[operand].ty.shape.skip(1);
    assert(inside(rest, i.skip(1))) by {
        reveal(inside);
        assert forall|d: int| 0 <= d < i.skip(1).len() implies 0 <= #[trigger] i.skip(1)[d]
            < rest[d] by {
            assert(i.skip(1)[d] == i[d + 1]);
        }
    }
    lemma_place_of(rest, i.skip(1));
    assert(seq![q] + i.skip(1) =~= i) by {
        reveal(inside);
    }
    lemma_bytes_there(x, operand, q, flat(rest, i.skip(1)));
}

/// **The weights of an expert are right for the kernel** where its arrays are known and its scales
/// are ones that the operator takes, with a shift of which the kernel holds every scale.
pub(crate) proof fn lemma_weights_are_right(x: TiledCall, q: int, shift: nat)
    requires
        forall|operand: int|
            6 <= operand < 10 ==> {
                let v = #[trigger] x.xs[operand];
                &&& 0 < v.ty.shape.len() && 0 <= q < v.ty.shape[0] && v.ty.element is U8
                &&& is_flat(v, x.chip)
            },
        scales_ok(x.bytes(7, q), 0, shift) && scales_ok(x.bytes(9, q), 0, shift),
        113 <= shift <= 128,
    ensures
        x.weights_right(q, shift),
{
    reveal(TiledCall::weights_right);
    assert forall|operand: int, i: HloIndex|
        6 <= operand < 10 && inside(x.xs[operand].ty.shape, i) && i[0] == q implies (
    #[trigger] x.element(operand, i)) is Int by {
        lemma_element_of_expert(x, operand, q, i);
    }
    assert forall|operand: int, i: HloIndex|
        (operand == 7 || operand == 9) && inside(x.xs[operand].ty.shape, i) && i[0] == q implies 114
        <= (#[trigger] x.element(operand, i))->Int_0 <= 140 by {
        lemma_element_of_expert(x, operand, q, i);
        let b = flat(x.xs[operand].ty.shape.skip(1), i.skip(1));
        let n = x.element(operand, i)->Int_0;
        assert((n as real).floor() == n);
        reveal(scales_ok);
        assert(is_scale(x.bytes(operand, q)[b].floor() + 0, shift));
    }
}

// ---------------------------------------------------------------- The row
/// What is known of the row that is asked for, as the kernel needs it: it was rounded by the
/// operator's rule, its shares are numbers, and the chip's experts are right.
pub(crate) open spec fn row_is_known(x: TiledCall, a: AskedRow, s: TileSizes) -> bool {
    &&& a.ins[0][0].len() == width()
    &&& forall|e: int|
        0 <= e < width() ==> #[trigger] x.at2(0, a.r, e) == HloNum::Real(
            mx_row(a.ins[0][0], a.words[6], 8, a.words[7])[e],
        )
    &&& forall|j: int| 0 <= j < s.chosen ==> #[trigger] cell(a.shares, x.chip, a.r, j) is Real
    &&& forall|q: int| 0 <= q < s.count ==> #[trigger] x.weights_right(s.moved + q, a.words[13])
}

/// **All that the kernel computes the row from is known.**
proof fn lemma_row_is_whole(x: TiledCall, a: AskedRow, s: TileSizes)
    requires
        a.fits(x, s) && row_is_known(x, a, s),
        places_have_choices(list_of(x), x.xs[5], (a.ids, a.shares), s),
    ensures
        x.row_whole(a.words, a.ins[0][0], a.r),
{
    let (t, given) = (list_of(x), (a.ids, a.shares));
    reveal(TiledCall::row_whole);
    assert forall|g: int, n: int| #[trigger] x.names(g, n, a.r) implies x.at1(
        5,
        x.begin(g) + n,
    ) is Real && x.weights_right(x.expert(g), a.words[13]) by {
        reveal(places_have_choices);
        assert(places_of(t, g) == x.size(g));
        assert(has_one_there((t, x.xs[5]), given, s, (g, n)));
        let q = choose|q: int| #[trigger] is_choice_there((t, x.xs[5]), given, s, (g, n, q));
        let (i, j) = (q / (s.chosen as int), q % (s.chosen as int));
        assert(i == a.r);
        assert(cell(a.shares, x.chip, a.r, j) is Real);
        let e = own_expert(a.ids, x.chip, s, q);
        assert(x.weights_right(s.moved + e, a.words[13]));
        assert(x.expert(g) == e + s.moved);
    }
}

/// **So the kernel gives the row the operator's sum**, in a run in which it does what is believed
/// of it.
pub(crate) proof fn lemma_kernel_row(
    w: RunStart,
    call: PinnedCall,
    x: TiledCall,
    a: AskedRow,
    (s, z): (TileSizes, ListRoom),
    e: int,
)
    requires
        w.exact && is_tiled(call, x) && 0 <= x.chip < w.chips && kernel_adds_the_experts(w, call),
        list_in_order(list_of(x), z) && z == room_of(s),
        z.rows == x.rows() && z.places == x.places() && z.experts <= x.experts() && z.most == 64,
        a.fits(x, s) && a.is_given(x, s) && row_is_known(x, a, s),
        has_the_choices(list_of(x), x.xs[5], (a.ids, a.shares), s),
        places_have_choices(list_of(x), x.xs[5], (a.ids, a.shares), s),
        0 <= e < width(),
    ensures
        (w.kernels)(call.kernel(), x.xs, 0)(x.chip, seq![a.r, e]) == HloNum::Real(
            sum_range(a.parts(e), 0, s.chosen as int),
        ),
{
    let u = a.ins[0][0];
    lemma_list_is_right(x, z);
    lemma_row_is_whole(x, a, s);
    lemma_adds_the_row(x, a, s, e);
    assert(may_add(x, a.words, u, a.r, e));
    assert(adds_up(w.kernels, call.kernel(), x, (a.words, u), (a.r, e))) by {
        reveal(kernel_adds_the_experts);
    }
}

} // verus!
