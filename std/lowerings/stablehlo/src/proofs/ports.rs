//! **A port is the operand that the emitter takes** (`Lowered::operand_is` for a port): what a view
//! of rows reads of memory is what the program's value holds, since both speak of one array.
//!
//! The two sides meet in one record, [`RowRun`], the emitter's own normal form of such a view
//! (`Columns` in `compose/dense.rs`). `stands_in` says that a view reads such a run. That a value
//! of the program holds the same numbers is said by `numbers_of` ([`crate::proofs::array_places`]).
//! Neither speaks of the other, so a view of another shape needs its own first half alone.
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, ops::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::*, compose::*, rows::*, words::*};
use crate::proofs::array_places::ArrayIn;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Scalar, Tensor};
use vstd::prelude::*;

verus! {

/// Item `i` has the numbers `first .. first + count` of row `row + i` of an array that is read as
/// rows of `width` numbers. With `shared` every item has those of row `row`: a weight, a table.
pub ghost struct RowRun {
    /// The array, of numbers (`has_numbers`).
    pub array: ArrayIn,
    /// The row of item 0.
    pub row: int,
    /// The first column.
    pub first: int,
    /// Numbers of a whole row.
    pub width: int,
    /// How many an item has.
    pub count: nat,
    /// The same for every item.
    pub shared: bool,
}

/// Number `e` of item `i`, counted from the array's first.
// verus-lint: allow(no-new-open-spec): one place, which both halves of a port's proof unfold
pub open spec fn number_at(at: RowRun, i: int, e: int) -> int {
    let own = if at.shared {
        at.row
    } else {
        at.row + i
    };
    own * at.width + at.first + e
}

/// The point of element `e` of item `i`'s one member.
// verus-lint: allow(no-new-open-spec): one point, which each view's proof names
pub open spec fn point_of(i: int, e: int) -> Point {
    seq![i, 0, e]
}

/// The bytes of a number of the run.
// verus-lint: allow(bytes): a number of an array is its bytes in memory
// verus-lint: allow(no-new-open-spec): one place, which both halves of a port's proof unfold
pub open spec fn bytes_in(at: RowRun, m: Mem, args: Args, i: int, e: int) -> Option<Seq<u8>> {
    element_bytes(m, at.array.begins(args), at.array.element, number_at(at, i, e))
}

/// Point `pt` is of an item that the view has.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each view's proof names
pub open spec fn in_items(v: View, args: Args, pt: Point) -> bool {
    match eval_linear(args, pt, v.bounds[0]) {
        Some(n) => 0 <= pt[0] < n,
        None => false,
    }
}

/// **Port `p` reads the run**: item `i`'s one member has `count` numbers, and number `e` is one
/// cell at its place, in the format of the run's type. It says nothing of memory, so a check of the
/// view's terms shows it. The places are asked of the view's items alone: a view of one item may
/// have a step from item to item, and has its numbers in one place for all that.
#[verifier::opaque]
pub open spec fn stands_in(p: Port, rd: ByteReading, at: RowRun) -> bool {
    let v = p.view;
    &&& p.zero.len() == 0 && v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0
    &&& v.cells.len() == 1 && v.cells[0].buffer == at.array.buffer && v.cells[0].dtype.width
        == width(at.array.element)
    &&& v.codec == (rd.codec)(at.array.element)
    &&& forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, p, i) == 1
    &&& forall|args: Args, pt: Point|
        pt.len() == 3 ==> (#[trigger] eval_linear(args, pt, v.bounds[1])) == Some(1int)
    &&& forall|args: Args, pt: Point|
        pt.len() >= 2 ==> (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(at.count as int)
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& forall|m: Mem, args: Args, i: int, e: int|
        0 <= e < at.count && in_items(v, args, point_of(i, e)) ==> #[trigger] eval_affine(
            m,
            args,
            point_of(i, e),
            v.cells[0].offset,
        ) == Some(at.array.start + number_at(at, i, e) * width(at.array.element))
}

/// Item `i` is one of the view's.
#[verifier::opaque]
pub open spec fn has_item(p: Port, args: Args, i: int) -> bool {
    forall|e: int| #[trigger] in_items(p.view, args, point_of(i, e))
}

/// What a view of one cell reads at a point.
pub(crate) proof fn lemma_one_cell(cx: CodecEnv, m: Mem, args: Args, v: View, pt: Point)
    requires
        v.cells.len() == 1,
        eval_linear(args, pt, v.lane) == Some(0int),
    ensures
        view_scalar(cx, m, args, v, pt) == match cell_value(m, args, pt, v.cells[0]) {
            Some(bs) => Some((cx.decode)(v.codec, 0, seq![bs])),
            None => None,
        },
{
    let there = cell_value(m, args, pt, v.cells[0]);
    if let Some(bs) = there {
        let cells = Seq::new(v.cells.len(), |k: int| cell_value(m, args, pt, v.cells[k]).unwrap());
        assert(cells =~= seq![bs]);
    }
}

/// A point of three coordinates below their bounds is one of a view without conditions.
proof fn lemma_in_view(m: Mem, args: Args, v: View, pt: Point, below: (int, int, int))
    requires
        v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0 && pt.len() == 3,
        eval_linear(args, pt, v.bounds[0]) == Some(below.0) && 0 <= pt[0] < below.0,
        eval_linear(args, pt, v.bounds[1]) == Some(below.1) && 0 <= pt[1] < below.1,
        eval_linear(args, pt, v.bounds[2]) == Some(below.2) && 0 <= pt[2] < below.2,
    ensures
        point_ok(m, args, v, pt),
{
    assert forall|k: int| 0 <= k < 3 implies match #[trigger] eval_linear(args, pt, v.bounds[k]) {
        Some(b) => 0 <= pt[k] < b,
        None => false,
    } by {
        assert(k == 0 || k == 1 || k == 2);
    }
}

/// A whole point of the view is the first one that begins with it.
proof fn lemma_first_there(m: Mem, args: Args, v: View, pt: Point)
    requires
        point_ok(m, args, v, pt),
    ensures
        first_point(m, args, v, pt) == Some(pt),
{
    reveal_with_fuel(first_point, 1);
}

/// Element `e` of item `i` is at its point.
proof fn lemma_at_point(rd: ByteReading, m: Mem, args: Args, p: Port, at: RowRun, i: int, e: int)
    requires
        stands_in(p, rd, at),
        has_item(p, args, i),
        0 <= e < at.count,
    ensures
        elem_point(m, args, p.view, i, 0, e) == Some(point_of(i, e)),
{
    let (v, pt) = (p.view, point_of(i, e));
    let items = eval_linear(args, pt, v.bounds[0]);
    assert(in_items(v, args, pt)) by {
        reveal(has_item);
    }
    assert(v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0 && eval_linear(
        args,
        pt,
        v.bounds[1],
    ) == Some(1int) && eval_linear(args, pt, v.bounds[2]) == Some(at.count as int)) by {
        reveal(stands_in);
    }
    lemma_in_view(m, args, v, pt, (items->0, 1, at.count as int));
    lemma_first_there(m, args, v, pt);
    reveal(elem_point);
}

/// Its one cell has the number's bytes.
pub(crate) proof fn lemma_at_cell(
    rd: ByteReading,
    m: Mem,
    args: Args,
    p: Port,
    at: RowRun,
    i: int,
    e: int,
)
    requires
        stands_in(p, rd, at),
        in_items(p.view, args, point_of(i, e)),
        args.base.contains_key(at.array.buffer),
        0 <= e < at.count,
    ensures
        p.view.cells.len() == 1,
        cell_value(m, args, point_of(i, e), p.view.cells[0]) == bytes_in(at, m, args, i, e),
{
    reveal(stands_in);
    let (c, place) = (p.view.cells[0], number_at(at, i, e) * width(at.array.element));
    assert(eval_affine(m, args, point_of(i, e), c.offset) == Some(at.array.start + place));
    assert(cell_addr(m, args, point_of(i, e), c) == Some(addr_plus(at.array.begins(args), place)));
}

/// One element of the port, as the contract reads it.
proof fn lemma_element(rd: ByteReading, m: Mem, args: Args, p: Port, at: RowRun, i: int, e: int)
    requires
        stands_in(p, rd, at),
        has_item(p, args, i),
        args.base.contains_key(at.array.buffer),
        0 <= e < at.count,
    ensures
        elem_at(rd.codecs, m, args, p, i, 0, e) == match bytes_in(at, m, args, i, e) {
            Some(bs) => Some((rd.codecs.decode)((rd.codec)(at.array.element), 0, seq![bs])),
            None => None,
        },
{
    let (v, pt) = (p.view, point_of(i, e));
    lemma_at_point(rd, m, args, p, at, i, e);
    assert(in_items(v, args, pt)) by {
        reveal(has_item);
    }
    lemma_at_cell(rd, m, args, p, at, i, e);
    assert(eval_linear(args, pt, v.lane) == Some(0int) && v.codec == (rd.codec)(at.array.element)
        && !zero_at(m, args, p, pt)) by {
        reveal(stands_in);
    }
    lemma_one_cell(rd.codecs, m, args, v, pt);
}

/// The numbers of item `i`, where memory has them.
#[verifier::opaque]
pub open spec fn run_of(rd: ByteReading, at: RowRun, m: Mem, args: Args, i: int) -> Tensor {
    Seq::new(
        at.count,
        |e: int| real_of(float_of(rd, at.array.element, bytes_in(at, m, args, i, e)->0)),
    )
}

/// Each number of item `i` is there, and is a number.
#[verifier::opaque]
pub open spec fn run_known(rd: ByteReading, at: RowRun, m: Mem, args: Args, i: int) -> bool {
    forall|e: int|
        0 <= e < at.count ==> (#[trigger] bytes_in(at, m, args, i, e)) is Some && float_of(
            rd,
            at.array.element,
            bytes_in(at, m, args, i, e)->0,
        ) is Real
}

/// **What the contract has of the port**: item `i`'s one tensor, the run's numbers, and none if one
/// is missing or no number.
pub proof fn lemma_port_reads(rd: ByteReading, m: Mem, args: Args, p: Port, at: RowRun, i: int)
    requires
        stands_in(p, rd, at),
        has_item(p, args, i),
        args.base.contains_key(at.array.buffer),
        port_tensors(rd.codecs, m, args, p, i) is Some,
    ensures
        run_known(rd, at, m, args, i),
        port_tensors(rd.codecs, m, args, p, i) == Some(seq![run_of(rd, at, m, args, i)]),
{
    let cx = rd.codecs;
    assert(member_count(m, args, p, i) == 1 && p.view.bounds.len() == 3 && member_len(
        args,
        p.view,
        i,
        0,
    ) == at.count) by {
        reveal(stands_in);
        assert(seq![i, 0int].len() == 2);
    }
    let one = member_tensor(cx, m, args, p, i, 0);
    assert(one is Some);
    assert forall|e: int| 0 <= e < at.count implies (#[trigger] bytes_in(at, m, args, i, e)) is Some
        && float_of(rd, at.array.element, bytes_in(at, m, args, i, e)->0) == HloNum::Real(
        one->0[e],
    ) by {
        lemma_element(rd, m, args, p, at, i, e);
        assert(elem_at(cx, m, args, p, i, 0, e) matches Some(Scalar::Finite(_)));
    }
    reveal(run_known);
    reveal(run_of);
    assert(one->0 =~= run_of(rd, at, m, args, i));
    assert(port_tensors(cx, m, args, p, i)->0 =~= seq![run_of(rd, at, m, args, i)]);
}

// ---------------------------------------------------------------- The program's side
/// Every launch that has item `i` has it at port `p`, over a buffer that has a place.
#[verifier::opaque]
pub open spec fn port_has_items(u: Lowered, p: nat, at: RowRun) -> bool {
    forall|r: ProgramLaunch, i: int| #[trigger]
        u.item(r, i) && u.happened(r) ==> has_item(u.k.inputs[p as int], r.args, i)
            && r.args.base.contains_key(at.array.buffer)
}

/// Operand `a` of node `b` is port `p`, and the port reads the run.
#[verifier::opaque]
pub open spec fn operand_reads(u: Lowered, b: int, a: int, p: nat, at: RowRun) -> bool {
    &&& 0 <= b < u.k.body.len() && 0 <= a < u.k.body[b].args.len() && u.k.body[b].args[a]
        == Operand::Input(p) && p < u.k.inputs.len()
    &&& u.rd.codecs == u.sem.codecs && at.count > 0 && has_numbers(u.rd, at.array.element)
    &&& stands_in(u.k.inputs[p as int], u.rd, at) && port_has_items(u, p, at)
}

/// What the contract has of such an operand for item `i`, and that all of it is there.
proof fn lemma_operand_reads(
    u: Lowered,
    b: int,
    a: int,
    p: nat,
    at: RowRun,
    r: ProgramLaunch,
    i: int,
)
    requires
        operand_reads(u, b, a, p, at),
        u.happened(r),
        u.item(r, i),
    ensures
        run_known(u.rd, at, r.m0, r.args, i),
        operand_vals(
            u.k,
            u.unit(r),
            item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0,
            i,
            u.k.body[b].args[a],
        ) == seq![run_of(u.rd, at, r.m0, r.args, i)],
{
    reveal(operand_reads);
    reveal(port_has_items);
    let port = u.k.inputs[p as int];
    assert(port_tensors(u.rd.codecs, r.m0, r.args, port, i) is Some);
    lemma_port_reads(u.rd, r.m0, r.args, port, at, i);
}

/// The row of item `i` is the run's numbers, where they are all there.
proof fn lemma_row_shown(
    u: Lowered,
    at: RowRun,
    x: HloMeaning,
    n: PlacedNumbers,
    r: ProgramLaunch,
    i: int,
)
    requires
        u.happened(r),
        numbers_of(x, u, n.array, n.chip, n.shape, n.place) && n.array == at.array,
        has_numbers(u.rd, at.array.element) && n.shape.len() == 2 && n.shape[1] == at.count && 0
            <= i < n.shape[0],
        run_known(u.rd, at, r.m0, r.args, i),
        forall|e: int|
            0 <= e < at.count ==> (n.place)(seq![i, e]) == #[trigger] number_at(at, i, e),
    ensures
        is_row(x(u.start(r)), n.chip, i),
        row_of(x(u.start(r)), n.chip, i) == run_of(u.rd, at, r.m0, r.args, i),
{
    let (c, shape) = (n.chip, n.shape);
    let v = x(u.start(r));
    assert(v.ty == (Ty { element: at.array.element, shape })) by {
        reveal(numbers_of);
    }
    assert forall|e: int| 0 <= e < at.count implies is_known(
        v.ty.element,
        #[trigger] cell(v, c, i, e),
    ) && real_of(cell(v, c, i, e)) == run_of(u.rd, at, r.m0, r.args, i)[e] by {
        assert(inside(shape, seq![i, e])) by {
            reveal(inside);
        }
        assert(cell(v, c, i, e) == number_in(at.array, u, r, number_at(at, i, e))) by {
            reveal(numbers_of);
        }
        reveal(run_known);
        reveal(run_of);
        assert(bytes_in(at, r.m0, r.args, i, e) is Some);
        lemma_known_number(u.rd, at.array.element, bytes_in(at, r.m0, r.args, i, e)->0);
    }
    reveal(is_row);
    assert(row_of(v, c, i) =~= run_of(u.rd, at, r.m0, r.args, i)) by {
        reveal(row_of);
        reveal(run_of);
    }
}

/// **Rows of a port are the operand**: `x` has a row for each item, and element `e` of row `i` is
/// the number that the view reads there.
pub proof fn lemma_port_rows(
    u: Lowered,
    b: int,
    a: int,
    p: nat,
    at: RowRun,
    x: HloMeaning,
    n: PlacedNumbers,
)
    requires
        operand_reads(u, b, a, p, at),
        numbers_of(x, u, n.array, n.chip, n.shape, n.place),
        n.array == at.array && n.chip == u.nodes[b].chip,
        n.shape.len() == 2 && n.shape[1] == at.count,
        forall|r: ProgramLaunch, i: int| #[trigger]
            u.item(r, i) && u.happened(r) ==> i < n.shape[0],
        forall|i: int, e: int|
            0 <= i < n.shape[0] && 0 <= e < at.count ==> (n.place)(seq![i, e])
                == #[trigger] number_at(at, i, e),
    ensures
        u.operand_is(b, a, OperandMeaning::Rows(x)),
{
    reveal(tensors_at);
    reveal(Lowered::operand_is);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && #[trigger] u.nodes_known(r, i, b) implies {
        let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        let t = tensor_of(OperandMeaning::Rows(x), u.start(r), u.nodes[b].chip, i);
        t is Some && operand_vals(u.k, u.unit(r), ins, i, u.k.body[b].args[a]) == seq![t->0]
    } by {
        lemma_operand_reads(u, b, a, p, at, r, i);
        assert(has_numbers(u.rd, at.array.element)) by {
            reveal(operand_reads);
        }
        lemma_row_shown(u, at, x, n, r, i);
        reveal(tensor_of);
    }
}

/// **An array that all items share is the operand** as it lies, a weight or a table: its numbers in
/// order are those that the view reads.
pub proof fn lemma_port_flat(
    u: Lowered,
    b: int,
    a: int,
    p: nat,
    at: RowRun,
    x: HloMeaning,
    shape: Seq<u64>,
)
    requires
        operand_reads(u, b, a, p, at),
        at.shared,
        numbers_of(
            x,
            u,
            at.array,
            u.nodes[b].chip,
            shape,
            |i: HloIndex| number_at(at, 0, 0) + flat(shape, i),
        ),
        volume(shape) == at.count,
    ensures
        u.operand_is(b, a, OperandMeaning::Flat(x)),
{
    reveal(tensors_at);
    reveal(Lowered::operand_is);
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && #[trigger] u.nodes_known(r, i, b) implies {
        let ins = item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0;
        let t = tensor_of(OperandMeaning::Flat(x), u.start(r), u.nodes[b].chip, i);
        t is Some && operand_vals(u.k, u.unit(r), ins, i, u.k.body[b].args[a]) == seq![t->0]
    } by {
        let (c, v) = (u.nodes[b].chip, x(u.start(r)));
        let place = |i: HloIndex| number_at(at, 0, 0) + flat(shape, i);
        lemma_operand_reads(u, b, a, p, at, r, i);
        assert(v.ty == (Ty { element: at.array.element, shape }) && has_numbers(
            u.rd,
            at.array.element,
        )) by {
            reveal(numbers_of);
            reveal(operand_reads);
        }
        assert forall|e: int| 0 <= e < at.count implies is_known(
            v.ty.element,
            #[trigger] (v.at)(c, unflat(shape, e)),
        ) && real_of((v.at)(c, unflat(shape, e))) == run_of(u.rd, at, r.m0, r.args, i)[e] by {
            lemma_index_of(shape, e);
            assert(place(unflat(shape, e)) == number_at(at, i, e));
            assert((v.at)(c, unflat(shape, e)) == number_in(
                at.array,
                u,
                r,
                place(unflat(shape, e)),
            )) by {
                reveal(numbers_of);
            }
            reveal(run_known);
            reveal(run_of);
            assert(bytes_in(at, r.m0, r.args, i, e) is Some);
            lemma_known_number(u.rd, at.array.element, bytes_in(at, r.m0, r.args, i, e)->0);
        }
        assert(is_flat(v, c)) by {
            reveal(is_flat);
        }
        assert(flat_of(v, c) =~= run_of(u.rd, at, r.m0, r.args, i)) by {
            reveal(flat_of);
            reveal(run_of);
        }
        reveal(tensor_of);
    }
}

} // verus!
