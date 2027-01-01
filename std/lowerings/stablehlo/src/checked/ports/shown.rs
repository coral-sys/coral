//! **From where a value stands to what a port reads** (`port_is`), for one unit: the view reads a
//! run of an array, the value has the numbers of that very array, and place by place they are the
//! same. One lemma for rows of its own, one for an array that all items share, and one for rows
//! that index words name.
use super::super::origin::ArgumentNumbers;
#[cfg(verus_keep_ghost)]
use super::super::{origin::*, places::*};
#[cfg(verus_keep_ghost)]
use super::port_is;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*, unit::*, HloMeaning};
use crate::proofs::array_places::ArrayIn;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::*, compose::*, outputs::as_port, picked::*, ports::*, rows::*, words::*,
};
use crate::proofs::picked::{PickedRun, WordLimit};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_is_distributive_add_other_way};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

// ---------------------------------------------------------------- The contract's side
/// A port of this view that has one member an item, no zeros and no pin.
pub(crate) open spec fn reads_view(p: Port, v: View) -> bool {
    p.view == v && p.zero.len() == 0 && p.members == as_port(v).members && p.pin == as_port(v).pin
}

/// It reads what the view reads as a port.
pub(crate) proof fn lemma_same_port(rd: ByteReading, p: Port, v: View)
    requires
        reads_view(p, v),
    ensures
        forall|at: RowRun| #[trigger] stands_in(as_port(v), rd, at) ==> stands_in(p, rd, at),
        forall|at: PickedRun, below: Linear| #[trigger]
            stands_picked(as_port(v), rd, at, below) ==> stands_picked(p, rd, at, below),
{
    let q = as_port(v);
    assert forall|m: Mem, args: Args, i: int| #[trigger]
        member_count(m, args, p, i) == member_count(m, args, q, i) by {}
    assert forall|at: RowRun| #[trigger] stands_in(q, rd, at) implies stands_in(p, rd, at) by {
        reveal(stands_in);
        assert forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, p, i) == 1 by {
            assert(member_count(m, args, q, i) == 1);
        }
    }
    assert forall|at: PickedRun, below: Linear| #[trigger]
        stands_picked(q, rd, at, below) implies stands_picked(p, rd, at, below) by {
        reveal(stands_picked);
        assert forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, p, i) == 1 by {
            assert(member_count(m, args, q, i) == 1);
        }
    }
}

/// An element of such a port, where the contract has it at all, is read from the number's bytes.
pub(crate) proof fn lemma_run_element(
    rd: ByteReading,
    m: Mem,
    args: Args,
    p: Port,
    at: RowRun,
    (i, e): (int, int),
)
    requires
        stands_in(p, rd, at),
        args.base.contains_key(at.array.buffer),
        0 <= e < at.count,
        elem_at(rd.codecs, m, args, p, i, 0, e) is Some,
    ensures
        bytes_in(at, m, args, i, e) is Some,
        elem_at(rd.codecs, m, args, p, i, 0, e) == Some(
            (rd.codecs.decode)(
                (rd.codec)(at.array.element),
                0,
                seq![bytes_in(at, m, args, i, e)->0],
            ),
        ),
{
    let (v, pt) = (p.view, point_of(i, e));
    assert(v.rank == 3 && v.bounds.len() == 3 && eval_linear(args, pt, v.lane) == Some(0int)
        && v.codec == (rd.codec)(at.array.element) && !zero_at(m, args, p, pt)) by {
        reveal(stands_in);
    }
    lemma_element_point(rd.codecs, m, args, p, ItemElement { i, e });
    lemma_at_cell(rd, m, args, p, at, i, e);
    lemma_one_cell(rd.codecs, m, args, v, pt);
}

/// **What the contract has of a port that reads a run**: item `i`'s one tensor, the run's numbers.
/// That the item is one of the view's follows, since each of its numbers is there.
proof fn lemma_reads_run(rd: ByteReading, m: Mem, args: Args, p: Port, at: RowRun, i: int)
    requires
        stands_in(p, rd, at),
        args.base.contains_key(at.array.buffer),
        port_tensors(rd.codecs, m, args, p, i) is Some,
    ensures
        run_known(rd, at, m, args, i),
        port_tensors(rd.codecs, m, args, p, i) == Some(seq![run_of(rd, at, m, args, i)]),
{
    let (cx, v) = (rd.codecs, p.view);
    assert(member_count(m, args, p, i) == 1 && member_len(args, v, i, 0) == at.count) by {
        reveal(stands_in);
        assert(seq![i, 0int].len() == 2);
    }
    let one = member_tensor(cx, m, args, p, i, 0);
    assert(one is Some);
    assert forall|e: int| 0 <= e < at.count implies (#[trigger] bytes_in(at, m, args, i, e)) is Some
        && float_of(rd, at.array.element, bytes_in(at, m, args, i, e)->0) == HloNum::Real(
        one->0[e],
    ) by {
        assert(elem_at(cx, m, args, p, i, 0, e) matches Some(Scalar::Finite(_)));
        lemma_run_element(rd, m, args, p, at, (i, e));
    }
    reveal(run_known);
    reveal(run_of);
    assert(one->0 =~= run_of(rd, at, m, args, i));
    assert(port_tensors(cx, m, args, p, i)->0 =~= seq![run_of(rd, at, m, args, i)]);
}

// ---------------------------------------------------------------- One unit
/// What the check has of a port and of the value beside it, in one unit.
pub(crate) open spec fn is_port(u: Lowered, p: int, at: ArgumentNumbers, a: ArrayIn) -> bool {
    &&& 0 <= p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs
    &&& at.is_in(u, a) && has_numbers(u.rd, at.element)
}

/// The launch has a place for the buffer of such an array.
pub(crate) proof fn lemma_has_base(u: Lowered, r: ProgramLaunch, at: ArgumentNumbers, a: ArrayIn)
    requires
        u.happened(r),
        at.is_in(u, a),
    ensures
        r.args.base.contains_key(a.buffer),
{
    let (l, t) = (launch_of(u.k), at.take as int);
    assert(taken_at(u.p, l, r.args, r.m0, t) is Some) by {
        reveal(Lowered::happened);
        reveal(placed);
    }
    lemma_points_to(l, u.p.takes[t].slot, a, r.args, r.m0);
}

/// No launch has more items than so many rows.
#[verifier::opaque]
pub(crate) open spec fn has_rows_for(u: Lowered, rows: int) -> bool {
    forall|r: ProgramLaunch, i: int| #[trigger] u.item(r, i) && u.happened(r) ==> i < rows
}

/// An item whose inputs are there has something at each port.
proof fn lemma_port_there(u: Lowered, r: ProgramLaunch, i: int, p: int)
    requires
        u.item(r, i),
        0 <= p < u.k.inputs.len(),
    ensures
        port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) is Some,
{
}

/// One number of a row of its own: it is the array's, at the place that the run has for it.
proof fn lemma_own_cell(
    u: Lowered,
    (z, chip): (HloMeaning, int),
    (at, a): (ArgumentNumbers, ArrayIn),
    run: RowRun,
    it: LaunchItem,
    e: int,
)
    requires
        u.happened(it.r) && at.is_in(u, a),
        is_placed(u.p, z, chip, at) && at.read(a) == run.array,
        at.shape@.len() == 2 && 0 <= it.i < at.shape@[0] && 0 <= e < at.shape@[1],
        at.element_at(it.i, e) == number_at(run, it.i, e),
    ensures
        cell(z(u.start(it.r)), chip, it.i, e) == number_in(
            run.array,
            u,
            it.r,
            number_at(run, it.i, e),
        ),
{
    let j = seq![it.i, e];
    assert(inside(at.shape@, j)) by {
        reveal(inside);
    }
    assert((z(u.start(it.r)).at)(chip, j) == number_in(at.read(a), u, it.r, at.place(j))) by {
        reveal(is_placed);
        reveal(numbers_of);
    }
}

/// All numbers of such a row, and the value's type.
proof fn lemma_own_row(
    u: Lowered,
    (z, chip): (HloMeaning, int),
    (at, a): (ArgumentNumbers, ArrayIn),
    run: RowRun,
    it: LaunchItem,
)
    requires
        u.happened(it.r) && at.is_in(u, a),
        is_placed(u.p, z, chip, at) && at.read(a) == run.array,
        at.shape@.len() == 2 && at.shape@[1] == run.count && 0 <= it.i < at.shape@[0],
        forall|i: int, e: int|
            0 <= i < at.shape@[0] && 0 <= e < run.count ==> #[trigger] at.element_at(i, e)
                == number_at(run, i, e),
    ensures
        z(u.start(it.r)).ty.element == run.array.element,
        z(u.start(it.r)).ty.shape.len() == 2 && z(u.start(it.r)).ty.shape[1] == run.count,
        forall|e: int|
            0 <= e < run.count ==> #[trigger] cell(z(u.start(it.r)), chip, it.i, e) == number_in(
                run.array,
                u,
                it.r,
                number_at(run, it.i, e),
            ),
{
    assert(z(u.start(it.r)).ty == (Ty { element: at.element, shape: at.shape@ })) by {
        reveal(is_placed);
        reveal(numbers_of);
    }
    assert forall|e: int| 0 <= e < run.count implies #[trigger] cell(
        z(u.start(it.r)),
        chip,
        it.i,
        e,
    ) == number_in(run.array, u, it.r, number_at(run, it.i, e)) by {
        assert(at.element_at(it.i, e) == number_at(run, it.i, e));
        lemma_own_cell(u, (z, chip), (at, a), run, it, e);
    }
}

/// So the rows are to the item the run's one tensor.
proof fn lemma_rows_tensor(u: Lowered, (z, chip): (HloMeaning, int), run: RowRun, it: LaunchItem)
    requires
        has_numbers(u.rd, run.array.element),
        z(u.start(it.r)).ty.element == run.array.element,
        z(u.start(it.r)).ty.shape.len() == 2 && z(u.start(it.r)).ty.shape[1] == run.count,
        run_known(u.rd, run, it.r.m0, it.r.args, it.i),
        forall|e: int|
            0 <= e < run.count ==> #[trigger] cell(z(u.start(it.r)), chip, it.i, e) == number_in(
                run.array,
                u,
                it.r,
                number_at(run, it.i, e),
            ),
    ensures
        tensors_at(OperandMeaning::Rows(z), u.start(it.r), chip, it.i) == Some(
            seq![run_of(u.rd, run, it.r.m0, it.r.args, it.i)],
        ),
{
    reveal(tensors_at);
    lemma_cells_are_run(u, run, z(u.start(it.r)), chip, it);
    reveal(tensor_of);
}

/// **Rows of its own**: row `i` of the value is what the view reads for item `i`.
pub(crate) proof fn lemma_rows_are_port(
    u: Lowered,
    (p, chip): (int, int),
    z: HloMeaning,
    (at, a): (ArgumentNumbers, ArrayIn),
    run: RowRun,
)
    requires
        is_port(u, p, at, a) && stands_in(u.k.inputs[p], u.rd, run),
        is_placed(u.p, z, chip, at) && at.read(a) == run.array,
        at.shape@.len() == 2 && at.shape@[1] == run.count,
        has_rows_for(u, at.shape@[0] as int),
        forall|i: int, e: int|
            0 <= i < at.shape@[0] && 0 <= e < run.count ==> #[trigger] at.element_at(i, e)
                == number_at(run, i, e),
    ensures
        port_is(u, p, chip, OperandMeaning::Rows(z)),
{
    reveal(tensors_at);
    reveal(port_is);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let ts = tensors_at(OperandMeaning::Rows(z), u.start(r), chip, i);
        ts is Some && port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == ts
    } by {
        assert(i < at.shape@[0]) by {
            reveal(has_rows_for);
        }
        lemma_port_there(u, r, i, p);
        lemma_has_base(u, r, at, a);
        lemma_reads_run(u.rd, r.m0, r.args, u.k.inputs[p], run, i);
        lemma_own_row(u, (z, chip), (at, a), run, LaunchItem { r, i });
        lemma_rows_tensor(u, (z, chip), run, LaunchItem { r, i });
    }
}

/// **An array that all items share**, as it lies: its numbers in order are those of the view.
pub(crate) proof fn lemma_flat_is_port(
    u: Lowered,
    (p, chip): (int, int),
    z: HloMeaning,
    (at, a): (ArgumentNumbers, ArrayIn),
    run: RowRun,
)
    requires
        is_port(u, p, at, a) && stands_in(u.k.inputs[p], u.rd, run) && run.shared,
        is_placed(u.p, z, chip, at) && at.read(a) == run.array,
        volume(at.shape@) == run.count && in_order_of(at.shape@, at.strides@),
        at.origin == number_at(run, 0, 0),
    ensures
        port_is(u, p, chip, OperandMeaning::Flat(z)),
{
    reveal(tensors_at);
    reveal(port_is);
    let shape = at.shape@;
    let f = |i: HloIndex| at.place(i);
    assert(numbers_of(z, u, run.array, chip, shape, f)) by {
        reveal(is_placed);
    }
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let ts = tensors_at(OperandMeaning::Flat(z), u.start(r), chip, i);
        ts is Some && port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == ts
    } by {
        let v = z(u.start(r));
        assert(port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) is Some);
        lemma_has_base(u, r, at, a);
        lemma_reads_run(u.rd, r.m0, r.args, u.k.inputs[p], run, i);
        assert(v.ty == (Ty { element: run.array.element, shape })) by {
            reveal(numbers_of);
        }
        assert forall|e: int| 0 <= e < run.count implies is_known(
            v.ty.element,
            #[trigger] (v.at)(chip, unflat(shape, e)),
        ) && real_of((v.at)(chip, unflat(shape, e))) == run_of(u.rd, run, r.m0, r.args, i)[e] by {
            let j = unflat(shape, e);
            lemma_index_of(shape, e);
            lemma_in_order(at.origin as int, shape, at.strides@, j);
            assert(f(j) == number_at(run, i, e));
            assert((v.at)(chip, j) == number_in(run.array, u, r, f(j))) by {
                reveal(numbers_of);
            }
            reveal(run_known);
            reveal(run_of);
            assert(bytes_in(run, r.m0, r.args, i, e) is Some);
            lemma_known_number(u.rd, run.array.element, bytes_in(run, r.m0, r.args, i, e)->0);
        }
        assert(is_flat(v, chip)) by {
            reveal(is_flat);
        }
        assert(flat_of(v, chip) =~= run_of(u.rd, run, r.m0, r.args, i)) by {
            reveal(flat_of);
            reveal(run_of);
        }
        reveal(tensor_of);
    }
}

/// The two arrays of a value of picked rows, and how the view goes over them.
pub ghost struct PickedPort {
    /// The rows.
    pub of: ArgumentNumbers,
    /// The array of the rows.
    pub a: ArrayIn,
    /// The numbers that name them.
    pub by: ArgumentNumbers,
    /// The table of the numbers.
    pub t: ArrayIn,
    /// What the view reads.
    pub run: PickedRun,
    /// How far its words go.
    pub limit: WordLimit,
}

impl PickedPort {
    /// The two sides speak of one array and of one table, place by place.
    pub(crate) open spec fn agrees(self) -> bool {
        let PickedPort { of, a, by, t, run, limit } = self;
        &&& of.read(a) == run.array && by.read(t) == run.table && by.element == by.kept
        &&& word_in(run.table.element) == Some(run.kind)
        &&& of.shape@.len() == 2 && of.shape@[1] == run.count && 0 < run.count
        &&& limit.entries == of.shape@[0] && of.shape@[0] - 1 <= i32::MAX
        &&& by.shape@.len() == 1 && by.strides@.len() == 1 && by.origin == run.column
        &&& by.shape@[0] <= 1 || by.strides@[0] == run.words
        &&& forall|n: int, e: int|
            0 <= n < of.shape@[0] && 0 <= e < run.count ==> #[trigger] of.element_at(n, e)
                == run.first + n * run.width + e
    }
}

/// The sum that the view's words stay below is no more than the array's rows, in each launch.
#[verifier::opaque]
pub(crate) open spec fn fits_always(u: Lowered, limit: WordLimit) -> bool {
    forall|r: ProgramLaunch| #[trigger] u.happened(r) ==> limit.fits(r.args)
}

/// One number of a row that a word names: it is that of row `n` of the array, which the word is.
proof fn lemma_named_cell(
    u: Lowered,
    (z, chip): (HloMeaning, int),
    x: PickedPort,
    it: LaunchItem,
    (n, e): (int, int),
)
    requires
        u.happened(it.r) && x.of.is_in(u, x.a) && x.by.is_in(u, x.t),
        is_picked(u.p, z, chip, x.of, x.by) && x.agrees(),
        0 <= it.i < x.by.shape@[0] && 0 <= n < x.of.shape@[0] && 0 <= e < x.run.count,
        number_in(x.by.read(x.t), u, it.r, x.by.place(seq![it.i])) == HloNum::Int(n),
    ensures
        cell(z(u.start(it.r)), chip, it.i, e) == number_in(
            x.run.array,
            u,
            it.r,
            number_at(run_at(x.run, n), it.i, e),
        ),
{
    let (of, by, j) = (x.of, x.by, seq![it.i, e]);
    let shape = by.shape@ + of.shape@.drop_first();
    assert(shape =~= seq![by.shape@[0], of.shape@[1]]);
    assert(inside(shape, j)) by {
        reveal(inside);
    }
    assert(j[0] == it.i && j.update(0, n) =~= seq![n, e]);
    assert((z(u.start(it.r)).at)(chip, j) == number_in(
        of.read(x.a),
        u,
        it.r,
        of.place(j.update(0, n)),
    )) by {
        reveal(is_picked);
    }
    assert(of.element_at(n, e) == number_at(run_at(x.run, n), it.i, e));
}

/// All numbers of such a row, and the value's type.
proof fn lemma_named_row(
    u: Lowered,
    (z, chip): (HloMeaning, int),
    x: PickedPort,
    it: LaunchItem,
    n: int,
)
    requires
        u.happened(it.r) && x.of.is_in(u, x.a) && x.by.is_in(u, x.t),
        is_picked(u.p, z, chip, x.of, x.by) && x.agrees(),
        0 <= it.i < x.by.shape@[0] && 0 <= n < x.of.shape@[0],
        number_in(x.by.read(x.t), u, it.r, x.by.place(seq![it.i])) == HloNum::Int(n),
    ensures
        z(u.start(it.r)).ty.element == x.run.array.element,
        z(u.start(it.r)).ty.shape.len() == 2 && z(u.start(it.r)).ty.shape[1] == x.run.count,
        forall|e: int|
            0 <= e < x.run.count ==> #[trigger] cell(z(u.start(it.r)), chip, it.i, e) == number_in(
                x.run.array,
                u,
                it.r,
                number_at(run_at(x.run, n), it.i, e),
            ),
{
    assert(z(u.start(it.r)).ty == (Ty {
        element: x.of.element,
        shape: x.by.shape@ + x.of.shape@.drop_first(),
    })) by {
        reveal(is_picked);
    }
    assert forall|e: int| 0 <= e < x.run.count implies #[trigger] cell(
        z(u.start(it.r)),
        chip,
        it.i,
        e,
    ) == number_in(x.run.array, u, it.r, number_at(run_at(x.run, n), it.i, e)) by {
        lemma_named_cell(u, (z, chip), x, it, (n, e));
    }
}

/// **Rows that index words name**: row `i` of the value is the row that the contract's word for
/// item `i` names.
pub(crate) proof fn lemma_picked_is_port(
    u: Lowered,
    (p, chip): (int, int),
    z: HloMeaning,
    x: PickedPort,
)
    requires
        is_port(u, p, x.of, x.a) && x.by.is_in(u, x.t),
        stands_picked(u.k.inputs[p], u.rd, x.run, x.limit.below),
        is_picked(u.p, z, chip, x.of, x.by) && x.agrees(),
        has_rows_for(u, x.by.shape@[0] as int) && fits_always(u, x.limit),
    ensures
        port_is(u, p, chip, OperandMeaning::Rows(z)),
{
    reveal(tensors_at);
    reveal(port_is);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let ts = tensors_at(OperandMeaning::Rows(z), u.start(r), chip, i);
        ts is Some && port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == ts
    } by {
        assert(i < x.by.shape@[0]) by {
            reveal(has_rows_for);
        }
        assert(x.limit.fits(r.args)) by {
            reveal(fits_always);
        }
        lemma_port_there(u, r, i, p);
        lemma_has_base(u, r, x.of, x.a);
        lemma_picked_reads(u.rd, r.m0, r.args, u.k.inputs[p], x.run, x.limit, i);
        let n = word_of(x.run, r.m0, r.args, i)->0;
        lemma_word_is_named(u, r, x, i);
        lemma_named_row(u, (z, chip), x, LaunchItem { r, i }, n);
        lemma_rows_tensor(u, (z, chip), run_at(x.run, n), LaunchItem { r, i });
    }
}

/// The value's number for row `i` is the contract's word for item `i`.
pub(crate) proof fn lemma_word_is_named(u: Lowered, r: ProgramLaunch, x: PickedPort, i: int)
    requires
        x.agrees() && 0 <= i < x.by.shape@[0],
        word_of(x.run, r.m0, r.args, i) is Some,
    ensures
        number_in(x.by.read(x.t), u, r, x.by.place(seq![i])) == HloNum::Int(
            word_of(x.run, r.m0, r.args, i)->0,
        ),
{
    let (by, run) = (x.by, x.run);
    assert(by.place(seq![i]) == i * run.words + run.column) by {
        let (none, first) = (by.strides@.drop_last(), seq![i].drop_last());
        assert(strided(by.origin as int, none, first) == by.origin);
        assert(by.place(seq![i]) == by.origin + i * by.strides@[0]);
        if by.shape@[0] <= 1 {
            assert(i == 0);
            lemma_mul_basics(by.strides@[0] as int);
            lemma_mul_basics(run.words);
        }
    }
    reveal(word_of);
    let bytes = element_bytes(
        r.m0,
        run.table.begins(r.args),
        run.table.element,
        i * run.words + run.column,
    );
    lemma_word_is_element(u.rd, run.table.element, run.kind, bytes->0);
}

/// The places of a run of rows, as the walk's numbers have them.
pub(crate) proof fn lemma_run_places(row: int, width: int, i: int)
    ensures
        (row + i) * width == row * width + i * width,
{
    lemma_mul_is_distributive_add_other_way(width, row, i);
}

} // verus!
