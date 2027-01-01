//! **A port's proof is about real views** (`crate::proofs::ports`): the view that a unit of rows
//! has, with a step for each item or without one, of an array that begins anywhere in its buffer,
//! reads the run that `stands_in` speaks of. Its items are those below the view's first bound.
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::num::width;
#[cfg(verus_keep_ghost)]
use crate::proofs::ports::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;

verus! {

/// The first byte of an item's numbers, and how far it is to the next item's, for numbers of `w`
/// bytes.
spec fn run_offset(at: RowRun, w: int) -> Affine {
    let number = (w, Var::Dim(DimId(2)));
    Affine {
        linear: Linear {
            constant: at.array.start + (at.row * at.width + at.first) * w,
            terms: if at.shared {
                seq![number]
            } else {
                seq![(at.width * w, Var::Dim(DimId(0))), number]
            },
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// The view of such a run, for `items` items.
spec fn run_view(at: RowRun, rd: ByteReading, items: int) -> View {
    let cell = Cell {
        buffer: at.array.buffer,
        offset: run_offset(at, width(at.array.element) as int),
        dtype: DType { width: width(at.array.element) },
    };
    View {
        rank: 3,
        bounds: seq![just(items), just(1), just(at.count as int)],
        guards: Seq::empty(),
        cells: seq![cell],
        write_units: seq![cell],
        codec: (rd.codec)(at.array.element),
        lane: just(0),
    }
}

/// Where number `e` of item `i` begins, as a step for each item and one for each number.
proof fn lemma_steps(at: RowRun, w: int, i: int, e: int)
    requires
        !at.shared,
    ensures
        (at.row * at.width + at.first) * w + (at.width * w) * i + w * e == number_at(at, i, e) * w,
{
    let start = at.row * at.width + at.first;
    lemma_mul_is_distributive_add_other_way(at.width, at.row, i);
    assert(number_at(at, i, e) == start + e + i * at.width);
    lemma_mul_is_distributive_add_other_way(w, start + e, i * at.width);
    lemma_mul_is_distributive_add_other_way(w, start, e);
    lemma_mul_is_commutative(w, e);
    assert((at.width * w) * i == (i * at.width) * w) by {
        lemma_mul_is_commutative(at.width * w, i);
        lemma_mul_is_associative(i, at.width, w);
    }
}

/// The same for numbers that all items share.
proof fn lemma_shared_steps(at: RowRun, w: int, i: int, e: int)
    requires
        at.shared,
    ensures
        (at.row * at.width + at.first) * w + w * e == number_at(at, i, e) * w,
{
    let start = at.row * at.width + at.first;
    assert(number_at(at, i, e) == start + e);
    lemma_mul_is_distributive_add_other_way(w, start, e);
    lemma_mul_is_commutative(w, e);
}

/// The value of the offset at the point.
proof fn lemma_offset_value(m: Mem, args: Args, at: RowRun, w: int, i: int, e: int)
    ensures
        eval_affine(m, args, point_of(i, e), run_offset(at, w)) == Some(
            at.array.start + (at.row * at.width + at.first) * w + (if at.shared {
                0
            } else {
                (at.width * w) * i
            }) + w * e,
        ),
{
    let pt = point_of(i, e);
    let ts = run_offset(at, w).linear.terms;
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
    assert(pt[0] == i && pt[2] == e && pt.len() == 3);
    if at.shared {
        assert(ts.len() == 1 && ts[0] == (w, Var::Dim(DimId(2))));
    } else {
        assert(ts.len() == 2 && ts[0] == (at.width * w, Var::Dim(DimId(0))) && ts[1] == (
            w,
            Var::Dim(DimId(2)),
        ));
    }
}

/// The offset of element `e` of item `i`.
proof fn lemma_run_offset(m: Mem, args: Args, at: RowRun, w: int, i: int, e: int)
    ensures
        eval_affine(m, args, point_of(i, e), run_offset(at, w)) == Some(
            at.array.start + number_at(at, i, e) * w,
        ),
{
    lemma_offset_value(m, args, at, w, i, e);
    if at.shared {
        lemma_shared_steps(at, w, i, e);
    } else {
        lemma_steps(at, w, i, e);
    }
}

/// **The view of a run reads the run.**
proof fn a_view_of_rows_reads_its_run(at: RowRun, rd: ByteReading, items: int)
    ensures
        stands_in(port(run_view(at, rd, items), just_term(1)), rd, at),
        forall|args: Args, i: int|
            0 <= i < items ==> #[trigger] has_item(
                port(run_view(at, rd, items), just_term(1)),
                args,
                i,
            ),
{
    let p = port(run_view(at, rd, items), just_term(1));
    let v = p.view;
    assert forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, p, i) == 1 by {
        lemma_no_pin();
        lemma_just(m, args, seq![i], 1);
    }
    let nothing = Mem { bytes: IMap::empty() };
    assert forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[1])) == Some(1int) by {
        lemma_just(nothing, args, pt, 1);
    }
    assert forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(at.count as int) by {
        lemma_just(nothing, args, pt, at.count as int);
    }
    assert forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int) by {
        lemma_just(nothing, args, pt, 0);
    }
    assert forall|m: Mem, args: Args, i: int, e: int|
        0 <= e < at.count implies #[trigger] eval_affine(m, args, point_of(i, e), v.cells[0].offset)
        == Some(at.array.start + number_at(at, i, e) * width(at.array.element)) by {
        lemma_run_offset(m, args, at, width(at.array.element) as int, i, e);
    }
    reveal(stands_in);
    assert forall|args: Args, i: int| 0 <= i < items implies #[trigger] has_item(p, args, i) by {
        reveal(has_item);
        assert forall|e: int| #[trigger] in_items(v, args, point_of(i, e)) by {
            lemma_just(nothing, args, point_of(i, e), items);
        }
    }
}

/// **A view of one item reads a run that all items share**, though it has a step from item to item:
/// the emitter leaves out a coordinate that is always 0 (`compose/view.rs`), and so reads it so.
proof fn a_view_of_one_item_reads_a_shared_run(at: RowRun, rd: ByteReading)
    ensures
        stands_in(port(run_view(at, rd, 1), just_term(1)), rd, RowRun { shared: true, ..at }),
{
    let p = port(run_view(at, rd, 1), just_term(1));
    let v = p.view;
    a_view_of_rows_reads_its_run(at, rd, 1);
    let nothing = Mem { bytes: IMap::empty() };
    assert forall|args: Args, i: int, e: int| #[trigger] in_items(v, args, point_of(i, e)) implies i
        == 0 by {
        lemma_just(nothing, args, point_of(i, e), 1);
    }
    reveal(stands_in);
    let one = RowRun { shared: true, ..at };
    assert forall|m: Mem, args: Args, i: int, e: int|
        0 <= e < at.count && in_items(v, args, point_of(i, e)) implies #[trigger] eval_affine(
        m,
        args,
        point_of(i, e),
        v.cells[0].offset,
    ) == Some(at.array.start + number_at(one, i, e) * width(at.array.element)) by {
        assert(number_at(one, i, e) == number_at(at, i, e));
    }
}

} // verus!
