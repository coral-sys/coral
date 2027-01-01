//! **A port of bytes whose format names the least and the greatest** (`check_bounded`): the scales
//! of V4's experts, `coral/u8-within` from 118 to 129. To the program such an array is bytes, each
//! the integer that it is. To the contract a byte outside the bounds is no number: an item that
//! reads one has no inputs, and nothing is owed to it. **Wherever the contract has a number, it is
//! the byte's own** (`lemma_byte_within`). So for every item that has its inputs the array is the
//! port's tensor. Of the bounds the check asks only that the format has them.
#[cfg(verus_keep_ghost)]
use super::super::{
    asked::array_at,
    origin::is_placed,
    places::{in_order_of, lemma_in_order},
};
use super::super::{
    asked::{Asked, No},
    origin::ArgumentNumbers,
};
#[cfg(verus_keep_ghost)]
use super::words::{by_codec, lemma_one_tensor};
use super::*;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::meaning::readings::byte_bounds;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::element_of,
    num::HloNum,
    ops::{unflat, volume, HloIndex},
    readings::{is_value_row, reads_by, CellReading},
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::*, table_reads::lemma_made_row};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecId, Scalar};

verus! {

/// Where a format with bounds gives a byte a number, the number is the byte.
proof fn lemma_byte_within(
    rd: ByteReading,
    c: CodecId,
    (least, most): (int, int),
    b: Seq<u8>,
    x: real,
)
    requires
        reads_by(rd, c, CellReading::ByteWithin(least, most)),
        b.len() == 1 && (rd.codecs.decode)(c, 0, seq![b]) == Scalar::Finite(x),
    ensures
        element_of(rd, Element::U8, b) is Int && real_of(element_of(rd, Element::U8, b)) == x,
{
    reveal(reads_by);
    let (r, one) = (CellReading::ByteWithin(least, most), seq![b]);
    assert(one.len() == r.cells().len() && one[0].len() == width(r.cells()[0]));
    let xs = Seq::new(r.cells().len(), |k: int| element_of(rd, r.cells()[k], one[k]));
    assert((rd.codecs.decode)(c, 0, one) == r.number(xs));
    assert(xs[0] == element_of(rd, Element::U8, b));
}

/// An example: of the scales' format, from 118 to 129, the bytes 117 and 130 are no numbers, and
/// 118 and 129 are the numbers that they are. So an item that reads one of the first two has no
/// inputs.
proof fn scales_at_their_bounds()
    ensures
        ({
            let r = CellReading::ByteWithin(118, 129);
            &&& r.number(seq![HloNum::Int(117)]) is NonFinite
            &&& r.number(seq![HloNum::Int(118)]) == Scalar::Finite(118real)
            &&& r.number(seq![HloNum::Int(129)]) == Scalar::Finite(129real)
            &&& r.number(seq![HloNum::Int(130)]) is NonFinite
        }),
{
}

/// The port reads this run of bytes, the same for all items, by codec `c`, which has these bounds.
spec fn stands_bounded(
    p: Port,
    rd: ByteReading,
    (c, least, most): (CodecId, int, int),
    run: RowRun,
) -> bool {
    &&& stands_in(p, by_codec(rd, c), run) && run.shared && run.array.element is U8
    &&& reads_by(rd, c, CellReading::ByteWithin(least, most))
}

/// The value's array is the one that the port reads, whole and in order.
spec fn lies_there(
    u: Lowered,
    p: int,
    (at, a): (ArgumentNumbers, ArrayIn),
    by: (CodecId, int, int),
    run: RowRun,
) -> bool {
    &&& 0 <= p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs && at.is_in(u, a)
    &&& stands_bounded(u.k.inputs[p], u.rd, by, run) && at.read(a) == run.array
    &&& volume(at.shape@) == run.count && in_order_of(at.shape@, at.strides@)
    &&& at.origin == number_at(run, 0, 0)
}

/// For one item of one run the array is the port's one tensor.
proof fn lemma_bounded_item(
    u: Lowered,
    (p, chip): (int, int),
    z: HloMeaning,
    (at, a): (ArgumentNumbers, ArrayIn),
    by: (CodecId, int, int),
    run: RowRun,
    (r, i): (ProgramLaunch, int),
)
    requires
        lies_there(u, p, (at, a), by, run) && is_placed(u.p, z, chip, at) && u.happened(r),
        port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) is Some,
    ensures
        is_flat(z(u.start(r)), chip),
        port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == Some(
            seq![flat_of(z(u.start(r)), chip)],
        ),
{
    let (v, shape) = (z(u.start(r)), at.shape@);
    let f = |i: HloIndex| at.place(i);
    assert(numbers_of(z, u, run.array, chip, shape, f)) by {
        reveal(is_placed);
    }
    lemma_has_base(u, r, at, a);
    let one = lemma_one_tensor(u.rd, r.m0, r.args, u.k.inputs[p], (by.0, run), i);
    assert(v.ty == (Ty { element: Element::U8, shape })) by {
        reveal(numbers_of);
    }
    assert forall|e: int| 0 <= e < run.count implies (#[trigger] (v.at)(
        chip,
        unflat(shape, e),
    )) is Int && real_of((v.at)(chip, unflat(shape, e))) == one[e] by {
        let j = unflat(shape, e);
        lemma_index_of(shape, e);
        lemma_in_order(at.origin as int, shape, at.strides@, j);
        assert(f(j) == number_at(run, i, e));
        assert((v.at)(chip, j) == number_in(run.array, u, r, f(j))) by {
            reveal(numbers_of);
        }
        let there = bytes_in(run, r.m0, r.args, i, e);
        assert(there is Some);
        lemma_byte_within(u.rd, by.0, (by.1, by.2), there->0, one[e]);
    }
    assert(is_flat(v, chip)) by {
        reveal(is_flat);
    }
    assert(flat_of(v, chip) =~= one) by {
        reveal(flat_of);
    }
}

/// **The array as it lies is what the port reads**, for every item.
proof fn lemma_bounded_is_port(
    u: Lowered,
    (p, chip): (int, int),
    z: HloMeaning,
    (at, a): (ArgumentNumbers, ArrayIn),
    by: (CodecId, int, int),
    run: RowRun,
)
    requires
        lies_there(u, p, (at, a), by, run) && is_placed(u.p, z, chip, at),
    ensures
        port_is(u, p, chip, OperandMeaning::Flat(z)),
{
    reveal(tensors_at);
    reveal(port_is);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let ts = tensors_at(OperandMeaning::Flat(z), u.start(r), chip, i);
        ts is Some && port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == ts
    } by {
        assert(port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) is Some);
        lemma_bounded_item(u, (p, chip), z, (at, a), by, run, (r, i));
        reveal(tensor_of);
    }
}

/// The same for one unit, by what the check has read: `columns` is what the port's view reads of
/// the array that begins at `to`, and `at` what the value is of it.
proof fn lemma_unit_reads(
    asked: Asked<'_>,
    u: Lowered,
    (port, p, chip): (PortWire, int, int),
    z: HloMeaning,
    (at, to): (ArgumentNumbers, (BufferIxWire, i64)),
    columns: Columns,
    (least, most): (int, int),
)
    requires
        0 <= p < asked.contract.inputs@.len() && asked.contract.inputs@[p] == port,
        is_held(u, u.p, *asked.contract, asked.codecs@),
        at.is_in(u, array_at(to.0, to.1, at.kept)) && is_placed(u.p, z, chip, at),
        at.element is U8 && in_order_of(at.shape@, at.strides@),
        reads_view(read_port(port), read_view(port.view)),
        read_view(port.view).cells.len() == 1,
        read_view(port.view).cells[0].buffer == BufferId(to.0.0 as nat),
        read_view(port.view).cells[0].dtype.width == width(Element::U8),
        reads_columns(read_view(port.view), columns, true, to.1 as int),
        columns.width == 0 && columns.row == 0 && columns.first == at.origin,
        columns.count == volume(at.shape@),
        port.view.codec < asked.codecs@.len(),
        is_value_row(asked.codecs@[port.view.codec as int], CellReading::ByteWithin(least, most)),
    ensures
        port_is(u, p, chip, OperandMeaning::Flat(z)),
{
    let (v, c) = (read_view(port.view), CodecId(port.view.codec as nat));
    let (rd, a) = (by_codec(u.rd, c), array_at(to.0, to.1, at.kept));
    let run = run_of_columns(v, columns, true, Element::U8, to.1 as int);
    lemma_port_read(asked, u, port, p);
    let own = u.k.inputs[p];
    assert(v.codec == c) by {
        reveal(read_view);
    }
    assert(stands_in(as_port(v), rd, run)) by {
        reveal(reads_columns);
        assert((rd.codec)(Element::U8) == v.codec);
    }
    assert(stands_in(own, rd, run)) by {
        lemma_same_port(rd, own, v);
    }
    assert(reads_by(u.rd, c, CellReading::ByteWithin(least, most))) by {
        lemma_made_row(
            u.rd,
            asked.codecs@,
            port.view.codec as int,
            CellReading::ByteWithin(least, most),
        );
    }
    assert(stands_bounded(own, u.rd, (c, least, most), run));
    assert(at.read(a) == run.array);
    assert(run.count == volume(at.shape@));
    assert(at.origin == number_at(run, 0, 0)) by {
        lemma_mul_basics(0);
    }
    assert(u.rd.codecs == u.sem.codecs);
    assert(lies_there(u, p, (at, a), (c, least, most), run));
    lemma_bounded_is_port(u, (p, chip), z, (at, a), (c, least, most), run);
}

/// The bounds that the format of a view gives its bytes, if it has any.
pub(super) fn bounds_of_bytes(asked: Asked<'_>, view: &ViewWire) -> (r: Option<(u64, u64)>)
    ensures
        r matches Some((least, most)) ==> view.codec < asked.codecs@.len() && is_value_row(
            asked.codecs@[view.codec as int],
            CellReading::ByteWithin(least as int, most as int),
        ),
{
    if view.codec >= asked.codecs.len() as u64 {
        return None;
    }
    byte_bounds(&asked.codecs[view.codec as usize])
}

/// **Whether port `p` reads an array of bytes that all items share, by a format with bounds.**
/// `first`, `count`: what the view reads of the array.
pub(super) fn check_bounded(
    asked: Asked<'_>,
    (port, p): (&PortWire, usize),
    (at, to): (&ArgumentNumbers, (BufferIxWire, i64)),
    (first, count): (u64, u64),
    seen: Ghost<SeenBy>,
) -> (r: Result<(), No>)
    requires
        p < asked.contract.inputs@.len() && asked.contract.inputs@[p as int] == *port,
        asked.right() && seen@.0 ==> {
            let v = read_view(port.view);
            &&& reads_view(read_port(*port), v) && v.cells.len() == 1
            &&& v.cells[0].buffer == BufferId(to.0.0 as nat) && v.cells[0].dtype.width == width(
                at.element,
            )
            &&& forall|u: Lowered| #[trigger]
                is_held(u, seen@.1, *asked.contract, asked.codecs@) ==> at.is_in(
                    u,
                    array_at(to.0, to.1, at.kept),
                )
            &&& is_placed(seen@.1, seen@.3, seen@.2, *at)
            &&& reads_columns(v, Columns { width: 0, row: 0, first, count }, true, to.1 as int)
        },
    ensures
        asked.right() && seen@.0 && r is Ok ==> port_right(
            seen@.1,
            *asked.contract,
            asked.codecs@,
            (p as int, seen@.2),
            OperandMeaning::Flat(seen@.3),
        ),
{
    let Some((least, most)) = bounds_of_bytes(asked, &port.view) else {
        return Err("numbers of another format than the port's");
    };
    if !same_element(at.element, Element::U8) {
        return Err("a port of bytes with bounds, and an array of other elements");
    }
    let all = match at.count() {
        Some(n) => n == count,
        None => false,
    };
    if !at.in_a_row() || !all || at.origin != first {
        return Err("other numbers of the array than the port's");
    }
    proof {
        let (known, program, chip, z) = seen@;
        if asked.right() && known {
            reveal(port_right);
            let columns = Columns { width: 0, row: 0, first, count };
            assert forall|u: Lowered| #[trigger]
                is_held(u, program, *asked.contract, asked.codecs@) implies port_is(
                u,
                p as int,
                chip,
                OperandMeaning::Flat(z),
            ) by {
                assert(u.p == program);
                assert(at.is_in(u, array_at(to.0, to.1, at.kept)));
                lemma_unit_reads(
                    asked,
                    u,
                    (*port, p as int, chip),
                    z,
                    (*at, to),
                    columns,
                    (least as int, most as int),
                );
            }
        }
    }
    Ok(())
}

} // verus!
