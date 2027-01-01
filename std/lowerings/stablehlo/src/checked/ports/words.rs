//! **A port of 64-bit numbers whose array lies in 32-bit words** (`check_words`): V4's table of the
//! experts that its first layers name for a token. A chip has no integers of 64 bits. So the launch
//! gives the array as one of i32 whose last length is twice as long, over the same bytes, and
//! number `i` of the port is in the elements `2i` and `2i + 1`, the low word first.
//!
//! The port's format has to say that its numbers lie between two bounds, the greater below 2^31
//! (`coral/i64-within`; the two words of the row are unsigned, so none is below 0). Then the
//! contract has a number there only where the high word is 0, and it is the low word's
//! (`lemma_within_by_halves`). Of a plain i64 that is false, and such a port is refused. So are an
//! array of another length, one that not every item reads whole, and one of other elements.
//!
//! What is shown is that the port reads the numbers that the pairs are
//! ([`crate::proofs::low_words`]). Which of them a program takes is the node's matter.
use super::super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::super::{
    asked::array_at,
    origin::is_placed,
    places::{in_order_of, lemma_in_order},
};
#[cfg(verus_keep_ghost)]
use super::super::origin::ArgumentNumbers;
use super::super::origin::{Origin, Steps};
use super::*;
use crate::compose::dense::{stands, Stands, Starts};
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
use crate::meaning::readings::word_bounds;
use crate::proofs::ports::RowRun;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::{element_bytes, element_of},
    num::HloNum,
    ops::{flat, inside, unflat, volume, HloIndex, HloValue},
    readings::{is_value_row, reads_by, CellReading},
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::*,
    indices::{lemma_split_row, lemma_two},
    low_words::*,
    table_reads::lemma_made_row,
    words::{lemma_within_by_halves, number_of_halves},
};
#[cfg(verus_keep_ghost)]
use coral_spec::{
    execution::memory::{addr_plus, Addr, Args, Mem},
    model::eval::{Scalar, Tensor},
};
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_associative;

verus! {

/// The reading whose i64 is read by codec `c`. A view of a format with bounds goes over its array
/// as one of plain i64 does, so what is shown of any reading's own format is said of it too.
pub(super) open spec fn by_codec(rd: ByteReading, c: CodecId) -> ByteReading {
    ByteReading { codecs: rd.codecs, codec: |e: Element| c, kernels: rd.kernels }
}

/// The port's array: where it lies, the numbers that it has for an item, and their bounds.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
ghost struct WordsPort {
    /// The codec of the port.
    pub codec: CodecId,
    /// The least number and the greatest.
    pub bounds: (int, int),
    /// The run of 64-bit numbers that the view reads.
    pub run: RowRun,
}

impl WordsPort {
    /// The port reads this run, from the array's first number on, by a codec with these bounds.
    spec fn stands(self, p: Port, rd: ByteReading) -> bool {
        let (least, most) = self.bounds;
        &&& stands_in(p, by_codec(rd, self.codec), self.run)
        &&& self.run.array.element is I64 && self.run.shared
        &&& self.run.row == 0 && self.run.width == 0 && self.run.first == 0
        &&& reads_by(rd, self.codec, CellReading::Within(least, most))
        &&& 0 <= least && most < 0x8000_0000
    }
}

// ---------------------------------------------------------------- The contract's side
/// What the contract has for an item of a port that reads run `at` by codec `c`: one tensor, each
/// number of which the run's bytes are to that codec.
pub(super) proof fn lemma_one_tensor(
    rd: ByteReading,
    m: Mem,
    args: Args,
    p: Port,
    (c, at): (CodecId, RowRun),
    i: int,
) -> (one: Tensor)
    requires
        stands_in(p, by_codec(rd, c), at),
        args.base.contains_key(at.array.buffer),
        port_tensors(rd.codecs, m, args, p, i) is Some,
    ensures
        port_tensors(rd.codecs, m, args, p, i) == Some(seq![one]),
        one.len() == at.count,
        forall|e: int|
            0 <= e < at.count ==> {
                let there = #[trigger] bytes_in(at, m, args, i, e);
                there is Some && (rd.codecs.decode)(c, 0, seq![there->0]) == Scalar::Finite(one[e])
            },
{
    let (cx, v, by) = (rd.codecs, p.view, by_codec(rd, c));
    assert(member_count(m, args, p, i) == 1 && member_len(args, v, i, 0) == at.count) by {
        reveal(stands_in);
        assert(seq![i, 0int].len() == 2);
    }
    let one = member_tensor(cx, m, args, p, i, 0)->0;
    assert(member_tensor(cx, m, args, p, i, 0) is Some);
    assert forall|e: int| 0 <= e < at.count implies {
        let there = #[trigger] bytes_in(at, m, args, i, e);
        there is Some && (cx.decode)(c, 0, seq![there->0]) == Scalar::Finite(one[e])
    } by {
        assert(elem_at(cx, m, args, p, i, 0, e) matches Some(Scalar::Finite(_)));
        lemma_run_element(by, m, args, p, at, (i, e));
    }
    assert(port_tensors(cx, m, args, p, i)->0 =~= seq![one]);
    one
}

/// The eight bytes of number `e` are those of the elements `2e` and `2e + 1` of an i32 array that
/// begins at the same byte.
proof fn lemma_two_words(m: Mem, a: Addr, e: int)
    requires
        element_bytes(m, a, Element::I64, e) is Some,
    ensures
        ({
            let b = element_bytes(m, a, Element::I64, e)->0;
            &&& b.len() == 8
            &&& element_bytes(m, a, Element::I32, 2 * e) == Some(b.subrange(0, 4))
            &&& element_bytes(m, a, Element::I32, 2 * e + 1) == Some(b.subrange(4, 8))
        }),
{
    let b = element_bytes(m, a, Element::I64, e)->0;
    let (all, low, high) = (
        addr_plus(a, e * 8),
        addr_plus(a, (2 * e) * 4),
        addr_plus(a, (2 * e + 1) * 4),
    );
    assert forall|k: int| 0 <= k < 4 implies #[trigger] m.bytes.contains_key(addr_plus(low, k))
        && m.bytes[addr_plus(low, k)] == b[k] by {
        assert(addr_plus(low, k) == addr_plus(all, k));
    }
    assert forall|k: int| 0 <= k < 4 implies #[trigger] m.bytes.contains_key(addr_plus(high, k))
        && m.bytes[addr_plus(high, k)] == b[k + 4] by {
        assert(addr_plus(high, k) == addr_plus(all, k + 4));
    }
    assert(element_bytes(m, a, Element::I32, 2 * e)->0 =~= b.subrange(0, 4));
    assert(element_bytes(m, a, Element::I32, 2 * e + 1)->0 =~= b.subrange(4, 8));
}

// ---------------------------------------------------------------- The program's side
/// Number `e` of a table of `rows` rows of `width` numbers is in the elements `2e` and `2e + 1` of
/// the array of its words.
proof fn lemma_word_places(rows: u64, width: u64, twice: u64, e: int)
    requires
        0 <= e < rows * width && twice == 2 * width,
    ensures
        ({
            let (words, j) = (seq![rows, twice], unflat(seq![rows, width], e));
            &&& inside(words, word_at(j, 0)) && flat(words, word_at(j, 0)) == 2 * e
            &&& inside(words, word_at(j, 1)) && flat(words, word_at(j, 1)) == 2 * e + 1
        }),
{
    lemma_split_row(rows, width, e);
    let (n, q) = (e / width as int, e % width as int);
    lemma_two(rows, width, n, q);
    lemma_two(rows, twice, n, 2 * q);
    lemma_two(rows, twice, n, 2 * q + 1);
    assert(n * twice == 2 * (n * width)) by {
        lemma_mul_is_associative(n, width as int, 2);
    }
    assert(word_at(seq![n, q], 0) =~= seq![n, 2 * q]);
    assert(word_at(seq![n, q], 1) =~= seq![n, 2 * q + 1]);
    reveal(inside);
}

/// In a run, number `e` of the pairs is the contract's, where the contract has one.
proof fn lemma_number_there(
    u: Lowered,
    (z, chip): (HloMeaning, int),
    (at, a): (ArgumentNumbers, ArrayIn),
    port: WordsPort,
    (rows, width, twice): (u64, u64, u64),
    (r, i, e): (ProgramLaunch, int, int),
    x: real,
)
    requires
        u.happened(r) && at.is_in(u, a) && is_placed(u.p, z, chip, at),
        at.element is I32 && at.origin == 0 && at.shape@ == seq![rows, twice],
        in_order_of(at.shape@, at.strides@) && twice == 2 * width,
        port.run.array == (ArrayIn { buffer: a.buffer, start: a.start, element: Element::I64 }),
        port.run.shared && port.run.row == 0 && port.run.width == 0 && port.run.first == 0,
        reads_by(u.rd, port.codec, CellReading::Within(port.bounds.0, port.bounds.1)),
        0 <= port.bounds.0 && port.bounds.1 < 0x8000_0000,
        0 <= e < rows * width,
        bytes_in(port.run, r.m0, r.args, i, e) is Some,
        (u.rd.codecs.decode)(port.codec, 0, seq![bytes_in(port.run, r.m0, r.args, i, e)->0])
            == Scalar::Finite(x),
    ensures
        ({
            let n = (low_words(z)(u.start(r)).at)(chip, unflat(seq![rows, width], e));
            n is Int && real_of(n) == x
        }),
{
    let (begins, own) = (port.run.array.begins(r.args), at.read(a));
    let b = bytes_in(port.run, r.m0, r.args, i, e)->0;
    let j = unflat(seq![rows, width], e);
    assert(number_at(port.run, i, e) == e);
    lemma_two_words(r.m0, begins, e);
    lemma_within_by_halves(u.rd, port.codec, port.bounds, b);
    lemma_word_places(rows, width, twice, e);
    lemma_in_order(0, at.shape@, at.strides@, word_at(j, 0));
    lemma_in_order(0, at.shape@, at.strides@, word_at(j, 1));
    let y = z(u.start(r));
    let (low, high) = ((y.at)(chip, word_at(j, 0)), (y.at)(chip, word_at(j, 1)));
    assert(low == number_in(own, u, r, 2 * e) && high == number_in(own, u, r, 2 * e + 1)) by {
        reveal(is_placed);
        assert(numbers_of(z, u, own, chip, at.shape@, |i: HloIndex| at.place(i)));
        reveal(numbers_of);
        assert(at.place(word_at(j, 0)) == 2 * e && at.place(word_at(j, 1)) == 2 * e + 1);
    }
    assert(own.begins(r.args) == begins);
    assert(low == element_of(u.rd, Element::I32, b.subrange(0, 4)));
    assert(high == element_of(u.rd, Element::I32, b.subrange(4, 8)));
    assert(number_of_halves((low, high), port.bounds.0, port.bounds.1) == Scalar::Finite(x));
}

/// A table of integers whose elements are the numbers of `one` is that tensor.
proof fn lemma_flat_numbers(v: HloValue, chip: int, (rows, width): (u64, u64), one: Tensor)
    requires
        v.ty == (Ty { element: Element::I32, shape: seq![rows, width] }),
        one.len() == rows * width,
        forall|e: int|
            0 <= e < one.len() ==> (#[trigger] (v.at)(chip, unflat(v.ty.shape, e))) is Int
                && real_of((v.at)(chip, unflat(v.ty.shape, e))) == one[e],
    ensures
        is_flat(v, chip) && flat_of(v, chip) == one,
{
    let shape = seq![rows, width];
    assert(volume(shape) == rows * width) by {
        reveal_with_fuel(volume, 3);
        assert(shape.drop_last() =~= seq![rows]);
        assert(seq![rows].drop_last() =~= Seq::<u64>::empty());
    }
    reveal(is_flat);
    reveal(flat_of);
    assert(flat_of(v, chip) =~= one);
}

/// The type of the numbers that an array of pairs is.
proof fn lemma_numbers_typed(
    u: Lowered,
    (z, chip): (HloMeaning, int),
    (at, a): (ArgumentNumbers, ArrayIn),
    (rows, width, twice): (u64, u64, u64),
    r: ProgramLaunch,
)
    requires
        u.happened(r) && at.is_in(u, a) && is_placed(u.p, z, chip, at),
        at.element is I32 && at.shape@ == seq![rows, twice] && twice == 2 * width,
    ensures
        low_words(z)(u.start(r)).ty == (Ty { element: Element::I32, shape: seq![rows, width] }),
{
    assert(z(u.start(r)).ty == (Ty { element: Element::I32, shape: at.shape@ })) by {
        reveal(is_placed);
        assert(numbers_of(z, u, at.read(a), chip, at.shape@, |i: HloIndex| at.place(i)));
        reveal(numbers_of);
    }
    assert(low_words(z)(u.start(r)).ty.shape =~= seq![rows, width]);
}

/// What the array of pairs has to do with the port: the one is where the other reads, two words a
/// number, in order from the first byte on.
spec fn lies_as(
    u: Lowered,
    p: int,
    (at, a): (ArgumentNumbers, ArrayIn),
    port: WordsPort,
    (rows, width, twice): (u64, u64, u64),
) -> bool {
    &&& 0 <= p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs && at.is_in(u, a)
    &&& at.element is I32 && at.origin == 0 && at.shape@ == seq![rows, twice]
    &&& in_order_of(at.shape@, at.strides@) && twice == 2 * width
    &&& port.stands(u.k.inputs[p], u.rd) && port.run.count == rows * width
    &&& port.run.array == (ArrayIn { buffer: a.buffer, start: a.start, element: Element::I64 })
}

/// For one item of one run the numbers of the pairs are the port's one tensor.
proof fn lemma_words_for_item(
    u: Lowered,
    (p, chip): (int, int),
    z: HloMeaning,
    (at, a): (ArgumentNumbers, ArrayIn),
    port: WordsPort,
    (rows, width, twice): (u64, u64, u64),
    (r, i): (ProgramLaunch, int),
)
    requires
        lies_as(u, p, (at, a), port, (rows, width, twice)) && is_placed(u.p, z, chip, at),
        u.happened(r),
        port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) is Some,
    ensures
        is_flat(low_words(z)(u.start(r)), chip),
        port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == Some(
            seq![flat_of(low_words(z)(u.start(r)), chip)],
        ),
{
    let (v, shape) = (low_words(z)(u.start(r)), seq![rows, width]);
    lemma_has_base(u, r, at, a);
    let one = lemma_one_tensor(u.rd, r.m0, r.args, u.k.inputs[p], (port.codec, port.run), i);
    lemma_numbers_typed(u, (z, chip), (at, a), (rows, width, twice), r);
    assert forall|e: int| 0 <= e < one.len() implies (#[trigger] (v.at)(
        chip,
        unflat(shape, e),
    )) is Int && real_of((v.at)(chip, unflat(shape, e))) == one[e] by {
        assert(bytes_in(port.run, r.m0, r.args, i, e) is Some);
        lemma_number_there(u, (z, chip), (at, a), port, (rows, width, twice), (r, i, e), one[e]);
    }
    lemma_flat_numbers(v, chip, (rows, width), one);
}

/// **An array of such pairs, as it lies, has the numbers that the port reads**, for every item.
proof fn lemma_words_are_port(
    u: Lowered,
    (p, chip): (int, int),
    z: HloMeaning,
    (at, a): (ArgumentNumbers, ArrayIn),
    port: WordsPort,
    (rows, width, twice): (u64, u64, u64),
)
    requires
        lies_as(u, p, (at, a), port, (rows, width, twice)) && is_placed(u.p, z, chip, at),
    ensures
        port_is(u, p, chip, OperandMeaning::Flat(low_words(z))),
{
    reveal(tensors_at);
    reveal(port_is);
    let x = OperandMeaning::Flat(low_words(z));
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let ts = tensors_at(x, u.start(r), chip, i);
        ts is Some && port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) == ts
    } by {
        assert(port_tensors(u.sem.codecs, r.m0, r.args, u.k.inputs[p], i) is Some);
        lemma_words_for_item(u, (p, chip), z, (at, a), port, (rows, width, twice), (r, i));
        reveal(tensor_of);
    }
}

// ---------------------------------------------------------------- What the check reads
/// The bounds of the numbers of a port of such a format, if its numbers lie as low words: one cell
/// of eight bytes, whose greatest number is below 2^31.
fn bounds_of(asked: Asked<'_>, view: &ViewWire) -> (r: Result<(u64, u64), No>)
    ensures
        r matches Ok((least, most)) ==> {
            &&& view.cells@.len() == 1 && view.cells@[0].width == 8 && most < 0x8000_0000
            &&& view.codec < asked.codecs@.len() && is_value_row(
                asked.codecs@[view.codec as int],
                CellReading::Within(least as int, most as int),
            )
        },
{
    if view.cells.len() != 1 || view.cells[0].width != 8 {
        return Err("a table in words of other numbers than those of 64 bits");
    }
    if view.codec >= asked.codecs.len() as u64 {
        return Err("a format that the plan has not");
    }
    let Some((least, most)) = word_bounds(&asked.codecs[view.codec as usize]) else {
        return Err("a table in words whose format gives its numbers no bounds");
    };
    if most > i32::MAX as u64 {
        return Err("a table in words with numbers of 2^31 or more");
    }
    Ok((least, most))
}

/// **Whether port `p` reads the 64-bit numbers that `x` has as pairs of words**: all of an array of
/// i32 whose rows are twice as long as the contract's, number `i` in its elements `2i` and
/// `2i + 1`, the low word first.
#[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
pub(crate) fn check_words(
    asked: Asked<'_>,
    steps: &Steps<'_>,
    (p, chip): (usize, u64),
    x: Val,
) -> (r: Result<(), No>)
    requires
        p < asked.contract.inputs@.len(),
    ensures
        asked.right() && steps.right() && r is Ok ==> port_right(
            steps.it().program(),
            *asked.contract,
            asked.codecs@,
            (p as int, chip as int),
            OperandMeaning::Flat(low_words((steps.values().m)(x))),
        ),
{
    let port = &asked.contract.inputs[p];
    let view = &port.view;
    if !is_plain_port(port) {
        return Err("a table in words at a port with a pin, zeros or members of its own");
    }
    let bounds = bounds_of(asked, view)?;
    let at = match steps.numbers_seen(x, chip, None) {
        Ok(Origin::Placed(at)) => at,
        Ok(Origin::Picked { .. }) => return Err("rows that numbers name, taken as one array"),
        Err(why) => return Err(why),
    };
    let to = begins(asked, steps, &at)?;
    if view.cells[0].buffer.0 != to.0.0 {
        return Err("a table in words in another buffer than the port's");
    }
    if !same_element(at.element, Element::I32) {
        return Err("a table in words that is no array of i32");
    }
    let found = stands(view, &asked.contract.items.linear, Starts { array: to.1, table: 0 })?;
    let Stands::Shared { first, count } = found else {
        return Err("a table in words that not every item reads whole");
    };
    if at.shape.len() != 2 || at.shape[1] % 2 != 0 {
        return Err("a table in words whose rows are not twice as long as the port's");
    }
    let (rows, twice) = (at.shape[0], at.shape[1]);
    let width = twice / 2;
    if first != 0 || at.origin != 0 || !at.in_a_row() || rows.checked_mul(width) != Some(count) {
        return Err("a table in words that is not the port's whole array, two words a number");
    }
    proof {
        let (program, c) = (steps.it().program(), *asked.contract);
        let z = (steps.values().m)(x);
        if asked.right() && steps.right() {
            reveal(port_right);
            lemma_one_cell_read(*view);
            assert(at.shape@ =~= seq![rows, twice]);
            assert forall|u: Lowered| #[trigger]
                is_held(u, program, c, asked.codecs@) implies port_is(
                u,
                p as int,
                chip as int,
                OperandMeaning::Flat(low_words(z)),
            ) by {
                let v = read_view(*view);
                let columns = Columns { width: 0, row: 0, first, count };
                let a = array_at(to.0, to.1, at.kept);
                let run = run_of_columns(v, columns, true, Element::I64, to.1 as int);
                let (least, most) = (bounds.0 as int, bounds.1 as int);
                let codec = CodecId(view.codec as nat);
                let own = WordsPort { codec, bounds: (least, most), run };
                lemma_port_read(asked, u, *port, p as int);
                lemma_same_port(by_codec(u.rd, codec), u.k.inputs[p as int], v);
                assert(v.codec == codec) by {
                    reveal(read_view);
                }
                assert(stands_in(as_port(v), by_codec(u.rd, codec), run)) by {
                    reveal(reads_columns);
                }
                lemma_made_row(
                    u.rd,
                    asked.codecs@,
                    view.codec as int,
                    CellReading::Within(least, most),
                );
                assert(own.stands(u.k.inputs[p as int], u.rd));
                lemma_words_are_port(
                    u,
                    (p as int, chip as int),
                    z,
                    (at, a),
                    own,
                    (rows, width, twice),
                );
            }
        }
    }
    Ok(())
}

} // verus!
