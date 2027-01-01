//! **The box of a weight of codes and scales** (`lemma_box_stands`): from what the bounds, the
//! conditions and the two cells of a view are worth at each point follows that the point of each
//! number has its code and the scale of its block, which is what a port owes
//! (`stands_scaled` of [`super::scaled_port`]).
//!
//! The box is that of `flat_by_blocks` in plan/contract-builders. Behind item, member and number
//! `e` it has six coordinates more: the row and the column of the number, the block of rows with
//! the row inside it, and the block of columns with the column inside it. Three equations tie them
//! to `e`. So no term has to divide, and whatever point the contract finds for a number, its
//! coordinates are the ones that `e` says.
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, readings::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{paged_view::lemma_found_is, scaled_port::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::lemma_fundamental_div_mod_converse, mul::*};
use vstd::prelude::*;

verus! {

/// The equations between a point's coordinates.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each view's proof names
pub open spec fn is_tied(at: ScaledRun, pt: Point) -> bool {
    &&& pt[2] == at.len * pt[3] + pt[4]
    &&& pt[3] == at.rows * pt[5] + pt[6]
    &&& pt[4] == at.columns * pt[7] + pt[8]
}

/// **The view has this box**, with the code in its first cell and the scale in its second. It is
/// said of what its terms are worth, so a check of the terms shows it.
#[verifier::opaque]
pub open spec fn is_block_box(v: View, at: ScaledRun) -> bool {
    &&& v.rank == 9 && v.bounds.len() == 9 && v.cells.len() == 2
    &&& forall|args: Args, pt: Point|
        pt.len() >= 2 ==> (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(at.count as int)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[4])) == Some(at.len)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[6])) == Some(at.rows)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[8])) == Some(at.columns)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 9 && #[trigger] guards_hold(m, args, pt, v.guards) ==> is_tied(at, pt)
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 9 ==> #[trigger] eval_affine(m, args, pt, v.cells[0].offset) == Some(
            at.codes.start + pt[2] * width(at.codes.element),
        )
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 9 ==> #[trigger] eval_affine(m, args, pt, v.cells[1].offset) == Some(
            at.scales.start + (pt[5] * at.across + pt[7]) * width(at.scales.element),
        )
}

/// A point of the view has the coordinates that its number says.
proof fn lemma_block_only((m, args, v): (Mem, Args, View), at: ScaledRun, pt: Point)
    requires
        is_block_box(v, at) && point_ok(m, args, v, pt),
        0 < at.len && 0 < at.rows && 0 < at.columns,
    ensures
        pt.len() == 9,
        pt[5] == pt[2] / at.len / at.rows,
        pt[7] == pt[2] % at.len / at.columns,
{
    reveal(is_block_box);
    assert(is_tied(at, pt));
    assert(eval_linear(args, pt, v.bounds[4]) == Some(at.len) && 0 <= pt[4] < at.len);
    assert(eval_linear(args, pt, v.bounds[6]) == Some(at.rows) && 0 <= pt[6] < at.rows);
    assert(eval_linear(args, pt, v.bounds[8]) == Some(at.columns) && 0 <= pt[8] < at.columns);
    lemma_mul_is_commutative(at.len, pt[3]);
    lemma_mul_is_commutative(at.rows, pt[5]);
    lemma_mul_is_commutative(at.columns, pt[7]);
    lemma_fundamental_div_mod_converse(pt[2], at.len, pt[3], pt[4]);
    lemma_fundamental_div_mod_converse(pt[3], at.rows, pt[5], pt[6]);
    lemma_fundamental_div_mod_converse(pt[4], at.columns, pt[7], pt[8]);
}

/// **A port with this box reads the weight.**
pub(crate) proof fn lemma_box_stands(p: Port, rd: ByteReading, at: ScaledRun)
    requires
        p.zero.len() == 0 && is_block_box(p.view, at),
        0 < at.len && 0 < at.rows && 0 < at.columns,
        p.view.cells[0].buffer == at.codes.buffer && p.view.cells[0].dtype.width == width(
            at.codes.element,
        ),
        p.view.cells[1].buffer == at.scales.buffer && p.view.cells[1].dtype.width == width(
            at.scales.element,
        ),
        has_forms(at) && numbers_by(rd, p.view.codec, CellReading::Weighed),
        forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, p, i) == 1,
    ensures
        stands_scaled(p, rd, at),
{
    let v = p.view;
    assert(v.bounds.len() == 9 && v.cells.len() == 2) by {
        reveal(is_block_box);
    }
    assert forall|args: Args, i: int| #[trigger] member_len(args, v, i, 0) == at.count by {
        reveal(is_block_box);
        assert(seq![i, 0int].len() == 2);
        assert(eval_linear(args, seq![i, 0int], v.bounds[2]) == Some(at.count as int));
    }
    assert forall|m: Mem, args: Args, i: int, e: int| 0 <= e < at.count implies (
    #[trigger] elem_point(m, args, v, i, 0, e) matches Some(pt) ==> {
        &&& eval_linear(args, pt, v.lane) == Some(0int)
        &&& eval_affine(m, args, pt, v.cells[0].offset) == Some(
            at.codes.start + e * width(at.codes.element),
        )
        &&& eval_affine(m, args, pt, v.cells[1].offset) == Some(
            at.scales.start + scale_at(at, e) * width(at.scales.element),
        )
    }) by {
        reveal(elem_point);
        let head = seq![i, 0int, e];
        lemma_found_is(m, args, v, head);
        if let Some(pt) = first_point(m, args, v, head) {
            assert(pt[2] == head[2]);
            lemma_block_only((m, args, v), at, pt);
            reveal(is_block_box);
        }
    }
    reveal(stands_scaled);
}

} // verus!
